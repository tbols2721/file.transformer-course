# 10 Regularization, dropout, and stopping decisions

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged; where an original line has a fault, the layer leaves it in place and adds a labelled note. After each numbered section there is a "Step by step" part that slows the section down: how to say each formula aloud, the questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line (exact fractions first, then NumPy, then PyTorch where the main program uses it), and a picture. One small experiment runs through the whole layer: a network with 4353 parameters is trained on 12 noisy points until it overfits, and each remedy of the chapter (a penalty, decoupled weight decay, dropout, early stopping) is switched on alone and measured on the same training, validation and test rows. Those runs are practice runs written for this layer; they are not course evidence and not NN09 observations. Run every snippet yourself, and predict its output before you run it.

**A note on links in the original text.** Several original links point into `prereq/staging/` and `prereq/verification/`: the planning proposal and its source notes, the staged ML03 and ML04 lessons, the frozen NN09 `training.py` and `model.py`, the panel specification with its preview and handoff files, and two acceptance records. Those folders are not in this checkout, so the links lead nowhere; the original lines are kept as they are. The two lessons exist at [ML03 training-only feature state](../machine_learning/lessons/ml03_features_and_owned_preprocessing.md) and [ML04 ridge conventions](../machine_learning/lessons/ml04_regularized_regression_and_capacity.md). The layer below points only at files that exist here, and it opened each one before citing a line number.

**Mechanisms-only chapter.** This chapter derives finite hand examples. The separate designed panels evaluate finite hand equations; they implement no general optimizer, dropout-enabled dense trainer, stopping workflow or task study. The optional experiment in the preserved planning proposal (not included in public edition) is unselected and unapproved. No number below is an NN09 training observation. Read [the math-first code guide](regularization_mechanisms/README.md) and the inspected source/API boundaries (not included in public edition) when moving from an equation to existing code. Ordinary separate practice with your own arrays needs no agent approval; keep its outputs separate from immutable course evidence.

## Prerequisites

Begin with [NN07 minibatches and held-out evaluation](07_minibatches_and_held_out_evaluation.md), [NN08 initialization and signal propagation](08_initialization_and_signal_propagation.md), and [NN09 forward/reverse and complete training state](09_trainable_deep_dense_networks.md). A regularization procedure needs the same shape, ownership, short-batch reduction and evaluation boundaries as an unregularized one.

The mathematical prerequisites are [045 multivariable derivatives](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [046 reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [048 gradient descent](../../lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md), [053 finite joint laws](../../lessons/06_probability/053_random_variables_joint_and_marginal_laws.md), [054 conditional expectation](../../lessons/06_probability/054_expectation_and_conditional_expectation.md), [055 variance and covariance](../../lessons/06_probability/055_variance_covariance_and_correlation.md), and [073 stable logits](../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md). [058 fixed-sample bounds](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) explains the conditional test argument; [074 finite-class bounds](../../lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) explains why a continuous network family is not a finite class.

Read [Adam's corrected moments](../../documents/02_adam/TUTORIAL.md), staged ML03 training-only feature state (not included in public edition), and staged ML04 ridge conventions (not included in public edition). Each term is defined again locally; those lessons supply its derivation and implementation background.

## Learning goals

Derive a selected-coordinate squared penalty and its gradient, including the half factor and actual batch denominator. State when plain SGD makes penalty and decay identical, then compute why coupled Adam and decoupled decay generally have different parameters and moments. Enumerate dropout masks, derive conditional/unconditional moments, construct nonlinear counterexamples, and reverse the exact forward mask through multiple layers. Explain a fixed stopping policy, its selected and terminal states, and its held-out limits.

Work the eight examples before [the 24 transfers](regularization_mechanisms/EXERCISES.md). Predict each intermediate quantity before consulting [the complete solutions](regularization_mechanisms/SOLUTIONS.md). This unit teaches mechanisms and domains; it supplies no accuracy ranking or guarantee that regularization improves a task.

## Mental model

A penalty changes the objective. Decay changes the parameter transition. Dropout changes the sampled forward function. Early stopping changes the stopping time and selected checkpoint. These are related tools with different mathematical objects and state requirements.

A small weight norm is an observed property of parameters, not a proof of good predictions. A conditional mean identity is a statement about a declared random law, not about one realized mask. A lower validation value is a selection measurement, not untouched test evidence. Keep these statements separate when reading a graph or a code line.

## Speaking the language

| Object | Read aloud | Local definition |
| --- | --- | --- |
| `θ_t∈R^P` | theta at committed step t | Owned flat parameter vector in a saved layout |
| `a_j∈{0,1}` | a sub j selects coordinate j | Fixed penalty/decay mask; biases are excluded here |
| `B` | actual batch rows | May be one on a short last batch |
| `L_B(θ)` | batch mean data loss | `(1/B)Σ_i ℓ_i(θ)` |
| `R(θ)` | penalty R | `(λ/2)Σ_j a_j θ_j²`, λ≥0 |
| `g` | data gradient | `∇L_B(θ)` at the old parameters |
| `α`, `κ` | step size, fractional decay | Here decoupled κ=αλ_d, explicitly a local convention |
| `r`, `d` | retention, drop probability | `0<r≤1`, `d=1−r` |
| `M`, `S=M/r` | binary mask, multiplier | Bernoulli retention mask and its scaled value |
| `H`, `H̃` | before-mask and after-mask activations | `H̃=H⊙S` |
| `dH`, `dZ` | loss partials at H and Z | Entrywise reverse adjoints, not forward perturbations |
| `v_e` | validation loss after epoch e | Evaluation-mode mean data loss |
| best checkpoint, terminal checkpoint | chosen predictor, state where training stopped | Different identities even within one run |
| patience | allowed consecutive nonimproving checks | A fixed integer policy setting |

`⊙` means entrywise multiplication of same-shaped arrays; scalar multiplication broadcasts only where explicitly stated. Layer l, row i and coordinate j name different axes. Read `∂J/∂W_l,uj` as “the change of objective J per unit change of input-coordinate u to output-coordinate j weight in layer l.” A gradient is the array of those partial derivatives in the saved layout.

A finite random law assigns weights to outcomes; an expectation is their weighted sum. Conditional expectation fixes information first. Variance is `E[(X−E[X])²]`, not `E[X²]`. Every moment statement here assumes finite moments of the indicated order. A training activation can be random because of prior masks; the next mask's independence must be stated, not inferred from its shape or generator name.

## 1. Define a penalty before updating a parameter

For a nonempty batch, define `J_B=L_B+R`, with

`R=(λ/2)Σ_j a_j θ_j²`.

The mask a is a fixed part of the procedure. This chapter selects every weight entry and excludes every bias. Other choices are possible but define other penalties. Differentiating one coordinate gives

`∂R/∂θ_j=λ a_j θ_j`, hence `∇J_B=g+λa⊙θ`.

The factor two from differentiating a square cancels the half in the objective. No sample sum is present in R, so its gradient is not divided by B. The data mean has one division by actual B. The penalty is added once after assembling the full data gradient, rather than once per example followed by an accidental extra division.

**Worked example 1: half factor, bias and short batch.** Let `θ=(2,−1,3)`, `a=(1,1,0)`, `λ=1/2`, and data gradient `g=(0,2,4)`. The selected squares sum to 5, so R=5/4. Its derivative is `(1,−1/2,0)` and the total gradient is `(1,3/2,4)`. Coordinate three represents an excluded bias; it still receives its data gradient four. On a one-row batch, that same penalty gradient is added. On a 32-row batch, it is still the same penalty gradient; the data mean can differ because its examples differ.

Report data loss, penalty, and total objective separately. A lower penalized training objective can trade larger data loss for smaller weights. Validation selection in this proposed chapter uses validation mean **data** loss without R: otherwise two candidates with different λ would be compared using different scoring objectives. This is a declared selection convention, not a theorem that every research study must use it.

### Connect objective units to ML04

**Notation for the next paragraph.** `SSE` is the sum of squared prediction errors, `Σ_i(x_iᵀw−y_i)²`, over `m` rows. `‖w‖²` is the squared weight norm, `Σ_jw_j²`.

ML04 uses `J_sum=SSE+λ_sum‖w‖²`. Dividing the entire objective by m rows produces `SSE/m+(λ_sum/m)‖w‖²`. Our half-square convention matches when `λ=2λ_sum/m`. The corresponding mean-SSE coefficient is λ_mean=λ_sum/m, so λ=2λ_mean.

Multiplying a whole objective by a positive constant preserves its minimizers. It rescales its gradients and does not automatically preserve finite optimizer steps. With Adam's nonzero epsilon, even positive rescaling of the entire gradient history is not exact scale invariance.

**Worked example 2: feature units.** If a fixed input feature changes from x to u=2x, the same affine function uses w_u=w_x/2. To preserve the original penalty `λ_x w_x²/2`, choose λ_u=4λ_x, since `4λ_x(w_x/2)²/2=λ_x w_x²/2`. Keeping the same numeric λ imposes one-quarter the penalty on the same function in u coordinates. With x and x² together, preserving their original penalties requires factors 4 and 16; one scalar coefficient cannot generally preserve both. A training-fitted scale and exact feature/parameter order therefore belong to the model state.

### Step by step: a penalty is a second term in the objective, and its gradient is one extra vector

**A correction to the text above.** In the ML04 paragraph, `SSE=Σ_i(x_iᵀw−y_i)²` means the sum of squared errors, and `‖w‖²=Σ_jw_j²` means the sum of squared weights. The stated conversion `λ=2λ_sum/m` matches **full MSE**, `SSE/m`, plus the half-square penalty. The running experiment below uses **half-MSE**, `SSE/(2m)`. Divide the whole ML04 objective by `2m` to match it: `(SSE+λ_sum‖w‖²)/(2m)=SSE/(2m)+(λ_sum/(2m))‖w‖²`. Matching the penalty `(λ/2)‖w‖²` now gives `λ=λ_sum/m`. For `λ_sum=3` and `m=8`, full MSE needs `λ=3/4=0.75`; half-MSE needs `λ=3/8=0.375`. Always name both the data-loss and penalty conventions.

This part slows down section 1 and its subsection on ML04 units. It does four things: it reads the penalty and its gradient aloud, it redoes worked example 1 by hand and checks it by a second route, it shows two ways to add the penalty wrongly, and it starts the experiment that runs through this layer: a small network that overfits, measured before any remedy and then with the penalty switched on alone.

**The experiment that runs through this chapter.** The task: draw 12 training inputs `x` uniformly from the interval `[−1,1]`, and set `y=sin(3x)+noise`, where the noise is normal with mean 0 and standard deviation 0.3. Draw 200 validation rows and 1000 test rows the same way. The model: a dense network with widths `1→64→64→1`, tanh in both hidden banks, a linear output, Xavier-scale starting weights (NN09) and zero biases; 4353 parameters for 12 rows. The data loss is the **half mean squared error** `L=(1/B)Σ_i(ŷ_i−y_i)²/2`: square each row's error, halve it, and average over the `B` rows. Training is full-batch Adam (every one of the 12 rows is in every batch) with `α=0.01`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`, for 3000 steps. Each remedy is switched on alone: the coupled penalty (this section), decoupled weight decay (section 3), dropout (section 4) and early stopping (section 7). Section 7 puts all of them in one table. These runs are practice runs written for this layer. They are not course evidence and not NN09 observations, which is the boundary the chapter's opening paragraph draws.

**Say it aloud.** Read `J_B=L_B+R` and `R=(λ/2)Σ_j a_j θ_j²` in two ways.

- Symbol by symbol: "J sub B equals L sub B plus R. R equals lambda over two, times the sum over j of a sub j times theta sub j squared."
- By meaning: "the quantity training lowers is the batch's mean data loss plus a charge on the size of the selected parameters. The charge is half of lambda times the sum of the squares of the coordinates the mask selects."
- `a_j` is read "a sub j": a fixed number, 1 if coordinate `j` is penalized and 0 if it is not. Say "the mask a selects coordinate j". Do not say "a is a weight": `a` is a switch, not a parameter that training changes.
- `λ≥0` is read "lambda is at least zero". It is the **penalty strength**: a number you choose before training, not one training learns. A number of this kind is called a **hyperparameter**.
- Read `∂R/∂θ_j=λa_jθ_j` as "the partial derivative of R with respect to theta j equals lambda times a j times theta j". By meaning: "nudging a selected coordinate up by a small amount raises the penalty by about lambda times that coordinate times the nudge; nudging an excluded coordinate changes nothing".
- Read `∇J_B=g+λa⊙θ` as "the gradient of J B equals g plus lambda times a, entrywise times theta". The symbol `⊙` is "entrywise times": multiply the two vectors position by position. Do not say "a dot theta": a dot product would add the products into one number, and here the result is a vector.

**How to think about it.**

1. What kind of object is `R`? A function from the flat parameter vector `θ∈R^P` (a list of `P` real numbers) to one nonnegative number. `J_B` is also a function to one number. Their gradients are vectors of length `P`, in the same layout as `θ`.
2. What is fixed and what varies? `λ` and the mask `a` are fixed for the whole run. `θ` varies from step to step. The batch, and so `L_B` and `g`, varies from batch to batch. `R` does not depend on the batch at all.
3. Where is `B`? In `L_B=(1/B)Σ_iℓ_i` only. `R` contains no sum over rows, so nothing in `R` or its gradient is divided by `B`. This is the fact behind the section's sentence "its gradient is not divided by B".
4. Why the half? Differentiating `θ_j²` gives `2θ_j`. The half in front cancels that 2, so the gradient is `λθ_j` and not `2λθ_j`. The half is a convention for a tidy gradient. Another reference may write `λ‖w‖²` without the half (ML04 does); then its `λ` means something different, and the subsection on ML04 converts between the two.
5. What is the smallest example? One weight and no data: `R=(λ/2)θ²`, gradient `λθ`. Gradient descent with step `α` gives `θ←θ−αλθ=(1−αλ)θ`: for nonzero `θ`, the magnitude ratio is `|1−αλ|`. It is below 1 exactly when `0<αλ<2`; shrinkage without a sign change needs `0<αλ<1`. At `αλ=1` the weight becomes zero; at `αλ=3`, `θ=1` becomes `−2`, so its magnitude grows. Section 2 uses the same update identity, which remains true outside the shrinkage range.
6. What would break it? Penalizing a coordinate you meant to exclude (a bias); adding the penalty once per row and then dividing by a nominal batch size; comparing two runs with different `λ` by their penalized objective (the section's selection rule says: compare validation data loss without `R`).
7. What does it NOT say? It does not say that small weights predict well. The chapter's mental model says it directly: a small weight norm is an observed property of parameters, not a proof of good predictions.

**By hand, every step.** Worked example 1: `θ=(2,−1,3)`, `a=(1,1,0)`, `λ=1/2`, data gradient `g=(0,2,4)`.

1. Select the coordinates: `a₁θ₁=2`, `a₂θ₂=−1`, `a₃θ₃=0`. (The mask multiplies; coordinate 3 is the excluded bias.)
2. Square the selected coordinates: `2²=4` and `(−1)²=1`. (Definition of a square.)
3. Add them: `4+1=5`. This is `Σ_j a_jθ_j²`.
4. Multiply by `λ/2=(1/2)/2=1/4`: `R=5·(1/4)=5/4`. (Definition of `R`.)
5. Differentiate one coordinate at a time. Coordinate 1: `∂R/∂θ₁=λ·a₁·θ₁=(1/2)·1·2=1`. (Power rule: the derivative of `(λ/2)θ₁²` is `λθ₁`.)
6. Coordinate 2: `(1/2)·1·(−1)=−1/2`.
7. Coordinate 3: `(1/2)·0·3=0`. The excluded coordinate gets no penalty gradient.
8. Add the data gradient entry by entry: `(0+1, 2−1/2, 4+0)=(1,3/2,4)`. (Gradient of a sum is the sum of the gradients.)
9. Check by a different route. A **centred difference** estimates a slope as `(R(θ+he_j)−R(θ−he_j))/(2h)` for a small `h`, where `e_j` is the vector with 1 in position `j` and 0 elsewhere (lesson 045 and NN04). For a quadratic it is exact up to rounding. The snippet below prints `+1.000000`, `−0.500000`, `+0.000000`: the same three numbers as steps 5 to 7.

**In Python, line by line.** First the exact arithmetic with `fractions.Fraction`, then the centred-difference check with ordinary floats.

<!-- run:NN10-01 -->
```python
from fractions import Fraction as F

# Worked example 1 of the chapter, in exact fractions.
theta = [F(2), F(-1), F(3)]          # coordinates 1 and 2 are weights, coordinate 3 is a bias
a = [1, 1, 0]                        # the fixed mask: 1 = penalized, 0 = excluded
lam = F(1, 2)                        # lambda
g = [F(0), F(2), F(4)]               # data gradient at the old theta

selected_squares = sum(a_j * t_j ** 2 for a_j, t_j in zip(a, theta))
R = lam / 2 * selected_squares
dR = [lam * a_j * t_j for a_j, t_j in zip(a, theta)]
total = [g_j + d_j for g_j, d_j in zip(g, dR)]
print("selected squares:", selected_squares)
print("R =", R)
print("dR/dtheta =", [str(x) for x in dR])
print("total gradient =", [str(x) for x in total])

# A different route: the slope of R by a centred difference, one coordinate at a time.
def R_of(t):
    return 0.25 * (t[0] ** 2 + t[1] ** 2)          # (lambda/2) * (theta_1^2 + theta_2^2), lambda = 1/2

h = 1e-6
point = [2.0, -1.0, 3.0]
for j in range(3):
    plus = list(point); plus[j] += h
    minus = list(point); minus[j] -= h
    print(f"coordinate {j + 1}: centred difference {(R_of(plus) - R_of(minus)) / (2 * h):+.6f}")
```
<!-- out:NN10-01 -->
```text
selected squares: 5
R = 5/4
dR/dtheta = ['1', '-1/2', '0']
total gradient = ['1', '3/2', '4']
coordinate 1: centred difference +1.000000
coordinate 2: centred difference -0.500000
coordinate 3: centred difference +0.000000
```

- `from fractions import Fraction as F` imports the exact rational type under the short name `F`. `F(1, 2)` is exactly one half, with no rounding.
- `theta`, `a`, `lam`, `g` hold the example's values. `a` holds plain integers 1 and 0 because it only switches.
- `selected_squares = sum(a_j * t_j ** 2 for ...)` walks the two lists in step (`zip` pairs position 1 with position 1, and so on) and adds `a_j·θ_j²`. Say: "the sum of a j times theta j squared". It holds `5`.
- `R = lam / 2 * selected_squares` holds `5/4`.
- `dR = [lam * a_j * t_j ...]` is the list of partial derivatives, `[1, −1/2, 0]`. `total` adds `g` entry by entry: `[1, 3/2, 4]`. `str(x)` prints a fraction as `3/2` rather than `Fraction(3, 2)`.
- `R_of(t)` is the same penalty written with floats: `0.25·(θ₁²+θ₂²)`, because `λ/2=1/4` and coordinate 3 is excluded.
- The loop builds `plus` and `minus` copies of the point (`list(point)` makes a new list, so changing `plus` does not change `point`), moves coordinate `j` by `±h`, and prints the centred difference. The printed slopes are the gradient of step 5 to 7.

**Common mistake.** Adding the penalty in a place that the batch size `B` can reach. Two wrong versions are common. The first divides the whole gradient, penalty included, by `B`. The second adds the penalty to every row's loss and then divides by a fixed nominal batch size of 32. The snippet uses a linear model with one weight `w=2` and one bias `b=3`, `λ=1/2`, so the correct penalty part of `∂J/∂w` is `λw=1`, at every batch size.

<!-- run:NN10-02 -->
```python
import numpy as np

# A linear model with one weight w and one bias b; row loss (w*x + b - y)^2 / 2.
# Penalty (lambda/2) * w^2 on the weight only.
lam, w, b = 0.5, 2.0, 3.0
rng = np.random.default_rng(0)
x_all = rng.standard_normal(32)
y_all = rng.standard_normal(32)


def gradients(x, y, rule):
    B = len(x)
    residual = w * x + b - y                     # one number per row
    sum_dw = float((residual * x).sum())         # sum over rows of d(row loss)/dw
    sum_db = float(residual.sum())
    if rule == "right":                          # mean of data partials, then one penalty
        return sum_dw / B + lam * w, sum_db / B
    if rule == "penalty divided by B":           # (sum + penalty) / B
        return (sum_dw + lam * w) / B, sum_db / B
    if rule == "per row, nominal 32":            # penalty added to every row, divided by 32
        return (sum_dw + B * lam * w) / 32, sum_db / 32


for B in (32, 1):
    x, y = x_all[:B], y_all[:B]
    data_dw = float(((w * x + b - y) * x).mean())
    print(f"B = {B}: data part of dJ/dw = {data_dw:+.4f}, penalty part should be lambda*w = {lam * w:.4f}")
    for rule in ("right", "penalty divided by B", "per row, nominal 32"):
        dw, db = gradients(x, y, rule)
        print(f"   {rule:22s} dJ/dw = {dw:+.4f}   difference from mean data gradient = {dw - data_dw:+.4f}   dJ/db = {db:+.4f}")
```
<!-- out:NN10-02 -->
```text
B = 32: data part of dJ/dw = +0.9657, penalty part should be lambda*w = 1.0000
   right                  dJ/dw = +1.9657   difference from mean data gradient = +1.0000   dJ/db = +2.4105
   penalty divided by B   dJ/dw = +0.9969   difference from mean data gradient = +0.0312   dJ/db = +2.4105
   per row, nominal 32    dJ/dw = +1.9657   difference from mean data gradient = +1.0000   dJ/db = +2.4105
B = 1: data part of dJ/dw = +0.4288, penalty part should be lambda*w = 1.0000
   right                  dJ/dw = +1.4288   difference from mean data gradient = +1.0000   dJ/db = +3.4107
   penalty divided by B   dJ/dw = +1.4288   difference from mean data gradient = +1.0000   dJ/db = +3.4107
   per row, nominal 32    dJ/dw = +0.0447   difference from mean data gradient = -0.3842   dJ/db = +0.1066
```

Read the "difference from mean data gradient" column: it subtracts the correct data mean from the computed total, so it includes any error in the data scaling. On the full batch of 32 rows the right rule and the per-row rule both give `+1.0000`, and the "divide by B" rule gives `+0.0312`, the rounded display of `1/32=0.03125`. On a short batch of one row the "divide by B" rule happens to be right (dividing by 1 changes nothing) and the per-row rule gives `−0.3842`: it adds the penalty once and divides it by 32, and it also divides the one-row data sum by 32 instead of 1 (look at its `dJ/db = +0.1066` against the correct `+3.4107`). Each wrong rule passes a test on one batch size and fails on the other. For the nominal-32 rule at `B=1`, the actual penalty contribution is positive, `λw/32=0.03125`; `−0.3842` is not that contribution. How to notice: check the data term against its actual-batch mean, then check the separate penalty term against `λa⊙θ`, on both batch sizes. The repair: average the data partials over the actual `B`, then add `λa⊙θ` once.

**Picture.**

![Two panels. Left: the objective (w minus 3) squared over 2 plus lambda over 2 times w squared, for lambda 0, 0.5 and 2; the minimizers at w equals 3, 2 and 1 are marked. Right: the minimizer 3 over 1 plus lambda falling from 3 toward 0.6 as lambda grows to 4, and the penalty slope lambda times w at the minimizer rising, with grey dots for 3 minus w lying on the same rising curve.](../../figures/NN10_penalty_objective.png)

Look at the left panel first. The horizontal axis is one weight `w`; the vertical axis is the objective `J(w)=(w−3)²/2+(λ/2)w²`, a data loss whose best weight is 3 plus a penalty. The solid line (`λ=0`) has its lowest point at `w=3`. The dashed line (`λ=0.5`) has it at 2, and the dotted line (`λ=2`) at 1: each marker sits at `3/(1+λ)`. Set the derivative to zero to see why: `(w−3)+λw=0`, so `w=3/(1+λ)`. The right panel reads that equation as a balance. At the minimizer the penalty pulls toward 0 with slope `λw` (dashed line) and the data pulls toward 3 with slope `3−w` (grey dots); the dots sit on the dashed line because the two pulls are equal there. Conclude: a penalty does not set weights to zero; it moves the minimizer to the point where the data's pull equals `λw`.

**The experiment, before any remedy.** Here the running experiment is defined and measured. The first 74 lines of this snippet (the task, the starting weights, the forward and reverse pass with an optional dropout mask, and the Adam training loop with an optional remedy) are repeated unchanged in every later snippet of the experiment, so that each snippet runs alone.

<!-- run:NN10-03 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


(Xt, yt), (Xv, yv), (Xs, ys) = make_task()
print("rows: train", len(yt), " validation", len(yv), " test", len(ys))
print("parameters:", sum(p.size for p in start()))
floor = float(((np.sin(3 * Xv) - yv) ** 2).mean() / 2)
print("validation loss of the true curve sin(3x) itself:", round(floor, 4))

params, history = train("none")
print("step   train    validation")
for t, train_loss, val_loss in history:
    if t in (20, 100, 240, 500, 1000, 2000, 3000):
        print(f"{t:<6d} {train_loss:.4f}   {val_loss:.4f}")
best = min(history, key=lambda row: row[2])
print("lowest validation loss", round(best[2], 4), "at step", best[0])
t, train_loss, val_loss = history[-1]
print(f"after {t} steps: train {train_loss:.1e}, validation {val_loss:.4f}, gap {val_loss - train_loss:.4f}")
```
<!-- out:NN10-03 -->
```text
rows: train 12  validation 200  test 1000
parameters: 4353
validation loss of the true curve sin(3x) itself: 0.0496
step   train    validation
20     0.0858   0.1547
100    0.0826   0.1599
240    0.0359   0.0593
500    0.0235   0.1493
1000   0.0043   0.1741
2000   0.0003   0.2054
3000   0.0000   0.2016
lowest validation loss 0.0593 at step 240
after 3000 steps: train 3.5e-05, validation 0.2016, gap 0.2015
```

- `make_task` draws the rows. `rng.uniform(-1.0, 1.0, (n, 1))` draws an `(n,1)` array of inputs; `np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))` adds normal noise with standard deviation 0.3. Training rows are drawn first, then validation, then test, from one generator with seed 0, so the three sets never share a row.
- `start` returns the list `[W1, b1, W2, b2, W3, b3]` with shapes `(1,64)`, `(64,)`, `(64,64)`, `(64,)`, `(64,1)`, `(1,)`. Count them: `64+64+4096+64+64+1=4353`, the printed parameter count.
- `loss_and_grads` is NN09's forward and reverse pass for this network. `params[0:-2:2]` is every second entry before the output bank (the hidden weight matrices) and `params[1:-2:2]` the hidden biases. In each bank it computes `A=tanh(H W + b)`, draws a multiplier `S` (section 4 explains it; with `mask_rng=None` it is all ones), caches `(H, A, S)` and passes `A*S` on. The output is linear. `dO=(O−y)/B` is the derivative of the half mean squared error with respect to the predictions: the half cancels the 2 from the square, and the mean divides by `B` once. The reverse loop walks the cache backwards; `dZ = dH * S * (1.0 - A ** 2)` multiplies by the same stored `S` and by the tanh slope `1−A²` (NN09, section 4).
- `half_mse` calls `loss_and_grads` without a mask generator. That is evaluation mode: no mask and no random draw.
- `train` runs Adam (NN09, section 6) on all 12 rows. `is_weight = i % 2 == 0` is the mask `a` of this section: even positions in the list are weight matrices (penalized), odd positions are biases (excluded). The `if remedy == "l2"` line adds `λθ` to the gradient: the coupled penalty. The `if remedy == "adamw"` line is section 3's decoupled decay. Every 20 steps it records the step, the training loss and the validation loss, both in evaluation mode and both without `R`.
- The tail prints the sizes, the validation loss of the true curve `sin(3x)` itself (0.0496: the noise alone costs about `0.3²/2=0.045`, and this sample of 200 rows gives 0.0496), and the losses at chosen steps.

Read the output as a researcher. The training loss falls from 0.0858 to `3.5·10⁻⁵` (`3.6·10⁻⁴` on the second machine of the note below; either is far below the 0.045 that the noise alone costs): the network passes through all 12 points, noise included. The validation loss is lowest, 0.0593, at step 240, close to the 0.0496 of the true curve; by step 3000 it is 0.2016, four times the true curve's value. The **generalization gap** (validation loss minus training loss) is 0.2015. This is **overfitting**: the fit to the training rows improves while the fit to new rows from the same distribution gets worse.

**On another machine.** The rows for steps 1000, 2000 and 3000 and the last line belong to the machine that recorded them: an x86_64 processor (the 64-bit Intel and AMD family) with torch 2.15.0 installed, on 2026-12-08. On the same day an aarch64 machine (the 64-bit ARM family) with the same NumPy version printed the first eight lines identically (the sizes, the true curve's 0.0496, and every row up to step 500) and then:

```text
1000   0.0047   0.1802
2000   0.0002   0.2050
3000   0.0004   0.2032
lowest validation loss 0.0593 at step 240
after 3000 steps: train 3.6e-04, validation 0.2032, gap 0.2029
```

This run is the baseline of the whole chapter: the rows with no remedy in NN10-04, NN10-11, NN10-15 and NN10-23 are this same run, and so are the numbers 0.2016 and 506.05 there. Why another machine prints other digits, one step at a time:

1. The start is the same. `default_rng(0)` gives the same 12, 200 and 1000 rows and the same starting weights on every machine, bit for bit. The seed fixes the random numbers; it does not fix the rounding.
2. Every Adam step builds its gradient from matrix products such as `H @ W` and `H_in.T @ dZ`. NumPy hands these to a linear-algebra library that orders the additions to suit the processor and may fuse a multiply and an add into one rounded operation. Every partial sum is rounded, so the two machines' gradients differ in the last bit, about one part in `10¹⁶`.
3. Training is a feedback loop: each step starts from the weights and the Adam averages `m` and `v` that the step before produced. A last-bit difference made early is inside every later step.
4. How fast it grows depends on the stretch of training. A check on the recording machine shows it. The same run was started a second time from weights moved by about `10⁻¹²` (a stand-in for a different rounding, since no one can reproduce another processor's rounding on this one). The two runs' validation losses differed by `4·10⁻¹⁴` at step 240, `5·10⁻⁹` at step 500 and `1·10⁻³` at step 1000; the first check at which they differed by more than `10⁻⁴` was step 600. Up to about step 500 the network is fitting the broad shape of the curve, and nearby runs stay together. After that it is bending itself through 12 noisy points: the sum of squared weights, 67 at the start and 195 at step 500, reaches about 506 by step 3000, and in that stretch nearby runs separate. The moved run ended at validation 0.2050 and training loss `4.7·10⁻⁴`: a third set of late digits, of the same kind as the other two.
5. A penalty slows this down. In the same check, with AdamW at `λ_d = 10` the two runs still agreed to `6·10⁻⁹` at step 3000, and with L2 at `λ = 0.01` to `4·10⁻⁶`. That is what the second machine showed as well: in the later tables the strongly regularized rows agree to every printed digit or nearly, and the rows without a remedy or with a weak one differ the most. Holding the weights near a smaller set is also what holds two nearby runs together.

What is the same on both machines: every row up to step 500, and the lowest validation loss, 0.0593 at step 240, which early stopping selects later in the chapter. So every conclusion of the paragraph above holds on both: the training loss goes to almost zero (`3.5·10⁻⁵` or `3.6·10⁻⁴`), the validation loss is lowest at step 240 and then rises to about 0.20 at step 3000 (0.2016 or 0.2032, about four times the true curve's 0.0496), and the gap is about 0.20. What does not carry over is the digits of the late numbers. The training loss at step 3000 differs by a factor of 10 between the two machines, so never compare such a tiny loss between runs by its value; compare it with the noise level, as above.

**The penalty, switched on alone.** The same run with the coupled penalty `R=(λ/2)Σ_jθ_j²` over the weight matrices only, for three values of `λ`.

<!-- run:NN10-04 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


(Xt, yt), (Xv, yv), _ = make_task()
print("coupled L2 penalty inside Adam, weights only; train and validation are data loss without R")
print("lambda    train    validation   gap      weight norm^2")
for lam in (0.0, 0.001, 0.01, 0.1):
    params, history = train("l2" if lam > 0 else "none", lam)
    t, train_loss, val_loss = history[-1]
    norm2 = sum(float((p ** 2).sum()) for p in params[0::2])
    print(f"{lam:<9g} {train_loss:.4f}   {val_loss:.4f}       {val_loss - train_loss:.4f}   {norm2:.2f}")
```
<!-- out:NN10-04 -->
```text
coupled L2 penalty inside Adam, weights only; train and validation are data loss without R
lambda    train    validation   gap      weight norm^2
0         0.0000   0.2016       0.2015   506.05
0.001     0.0310   0.0773       0.0462   17.66
0.01      0.0444   0.0815       0.0372   7.49
0.1       0.1020   0.1906       0.0885   2.00
```

- `train("l2" if lam > 0 else "none", lam)` runs the same 3000 steps with `g` replaced by `g+λa⊙θ`.
- `norm2` adds the squares of all weight entries, `params[0::2]` being the weight matrices: `Σ_j a_jθ_j²`, the quantity the penalty charges.
- Train and validation columns are data loss only, without `R`, as the chapter's selection convention says.

Three facts in the output. First, the penalty shrinks the weights: the sum of squares falls from 506.05 with no penalty to 17.66, 7.49 and 2.00. Second, `λ=0.001` and `λ=0.01` cut the validation loss from 0.2016 to 0.0773 and 0.0815 and the gap from 0.2015 to 0.0462 and 0.0372. Third, `λ=0.1` is too strong: the training loss rises to 0.1020 and the validation loss to 0.1906. Its gap, 0.0885, is smaller than the baseline's, yet the model is bad. A small gap is not the goal; a low validation loss is. A model can have a small gap because it fits neither set (this is called **underfitting**).

**On another machine.** The `λ = 0` row is the baseline run of NN10-03, and like the other rows it belongs to the recording machine (x86_64, torch 2.15.0, 2026-12-08). An aarch64 machine with the same NumPy version printed, the same day:

```text
0         0.0004   0.2032       0.2029   504.40
0.001     0.0311   0.0774       0.0463   17.58
0.01      0.0444   0.0816       0.0372   7.49
0.1       0.1019   0.1907       0.0888   2.01
```

The reason is the one explained after NN10-03. Notice the pattern it predicts: the unpenalized row differs most, the penalized rows only in the third or fourth decimal. All three facts above hold on both machines: the penalty shrinks the sum of squared weights from about 505 to about 18, 7.5 and 2.0; `λ = 0.001` and `0.01` cut the validation loss from about 0.20 to about 0.08; `λ = 0.1` is too strong, with a gap smaller than the baseline's and validation loss much higher than at `λ=0.001` or `0.01`, though still lower than the unpenalized baseline.

**Common mistake.** Choosing `λ` by the penalized training objective `L+R`. Larger `λ` always charges more, so this rule compares different objectives and says nothing about new rows. The section's convention compares candidates by validation data loss without `R`, and the table above does that.

**Connect objective units to ML04, by hand.** ML04 writes `J_sum=SSE+λ_sum‖w‖²`, where `SSE=Σ_i(x_iᵀw−y_i)²` and `‖w‖²=Σ_jw_j²`. First match full MSE, then the half-MSE used in the experiment.

1. Divide the whole objective by `m`: `SSE/m+(λ_sum/m)‖w‖²`. (Dividing by the positive number `m` keeps the same minimizer.)
2. This chapter writes a data mean plus `(λ/2)‖w‖²`. With data mean `SSE/m`, the two penalty terms agree when `λ/2=λ_sum/m`.
3. Multiply both sides by 2: `λ=2λ_sum/m`. (Multiply both sides of an equation by 2.)
4. With `λ_mean=λ_sum/m`, this is `λ=2λ_mean`.
5. Numbers: `λ_sum=3`, `m=8` give `λ=2·3/8=0.75`.
6. For half-MSE instead, divide the entire ML04 objective by `2m`: the coefficient becomes `λ=λ_sum/m=3/8=0.375` and the gradient is `Xᵀ(Xw−y)/m+λw`.
7. Check by a different route: solve ML04's problem in closed form, then use gradient descent with each matching convention. All three weight vectors should agree. Keeping `λ=0.75` with half-MSE would instead solve `(XᵀX+6I)w=Xᵀy`.

**Worked example 2 by hand: feature units.** Let `u=2x`.

1. The same affine function needs `w_u u=w_x x`, so `w_u·2x=w_x x` and `w_u=w_x/2`.
2. With the same `λ` the penalty in `u` units is `λ(w_x/2)²/2=λw_x²/8`, one quarter of `λw_x²/2`.
3. To keep the penalty equal, multiply `λ` by 4: `4λ(w_x/2)²/2=4λw_x²/8=λw_x²/2`.
4. A feature `x²` becomes `u²=4x²`, so its weight is divided by 4 and its square by 16; the factor needed is 16. One shared `λ` cannot supply 4 for one feature and 16 for another.

<!-- run:NN10-05 -->
```python
from fractions import Fraction as F
import numpy as np

# Part A: match ML04's SSE + lam_sum*||w||^2 using full MSE, then half-MSE.
rng = np.random.default_rng(0)
m = 8
X = rng.standard_normal((m, 2))
y = rng.standard_normal(m)
lam_sum = 3.0
lam = 2 * lam_sum / m                      # the conversion lambda = 2 * lam_sum / m
print("lam_sum =", lam_sum, " m =", m, " lambda =", lam)

# ML04 minimizer: set the gradient 2 X^T (Xw - y) + 2 lam_sum w to zero.
w_ml04 = np.linalg.solve(X.T @ X + lam_sum * np.eye(2), X.T @ y)
# Full-MSE minimizer by a different route: gradient descent on SSE/m + (lam/2)||w||^2.
w = np.zeros(2)
for _ in range(5000):
    grad = 2 * X.T @ (X @ w - y) / m + lam * w
    w = w - 0.1 * grad
print("ML04 closed form:      ", np.round(w_ml04, 8))
print("full MSE, 5000 GD steps:", np.round(w, 8))
lam_half = lam_sum / m
w_half = np.zeros(2)
for _ in range(5000):
    grad = X.T @ (X @ w_half - y) / m + lam_half * w_half
    w_half = w_half - 0.1 * grad
print("half-MSE lambda:", lam_half)
print("half-MSE, 5000 GD steps:", np.round(w_half, 8))

# Part B: worked example 2, feature units. u = 2x, so w_u = w_x / 2.
lam_x, w_x = F(1, 3), F(5)                 # any values work; these are exact
w_u = w_x / 2
print("penalty in x units:            ", lam_x * w_x ** 2 / 2)
print("same lambda in u units:        ", lam_x * w_u ** 2 / 2, " (one quarter)")
print("lambda_u = 4 lambda_x in u units:", 4 * lam_x * w_u ** 2 / 2)
# Feature x^2 becomes u^2 = 4 x^2, so its weight is divided by 4 and its penalty needs factor 16.
w_sq = F(7)
print("x^2 feature: factor needed =", (w_sq ** 2) / (w_sq / 4) ** 2)
```
<!-- out:NN10-05 -->
```text
lam_sum = 3.0  m = 8  lambda = 0.75
ML04 closed form:       [0.04565187 0.1806704 ]
full MSE, 5000 GD steps: [0.04565187 0.1806704 ]
half-MSE lambda: 0.375
half-MSE, 5000 GD steps: [0.04565187 0.1806704 ]
penalty in x units:             25/6
same lambda in u units:         25/24  (one quarter)
lambda_u = 4 lambda_x in u units: 25/6
x^2 feature: factor needed = 16
```

- Part A builds 8 rows with 2 features and sets `lam = 2 * lam_sum / m`, which prints `0.75`.
- `np.linalg.solve(X.T @ X + lam_sum * np.eye(2), X.T @ y)` is ML04's ridge minimizer: setting the gradient `2Xᵀ(Xw−y)+2λ_sum w` to zero gives `(XᵀX+λ_sum I)w=Xᵀy`. `np.eye(2)` is the 2×2 identity matrix.
- The loop runs 5000 gradient-descent steps on `SSE/m+(λ/2)‖w‖²`; its gradient is `2Xᵀ(Xw−y)/m+λw`. The second loop uses half-MSE with `lam_half=0.375` and gradient `Xᵀ(Xw−y)/m+λw`. Both loops and the closed form print `[0.04565187 0.1806704]`: the same minimizer to eight decimals.
- Part B uses exact fractions. With `λ_x=1/3` and `w_x=5` the penalty is `25/6`; the same `λ` in `u` units gives `25/24`, a quarter; `4λ_x` restores `25/6`. The last line prints the factor 16 for the squared feature.

**Scaling a whole objective, inside Adam, by hand.** The subsection says that multiplying an objective by a positive constant `c` keeps its minimizers but does not keep Adam's steps exact, because of `ε`. One coordinate, first step from zero moments, so `m̂=cg` and `sqrt(v̂)=c|g|`:

1. The step is `u=α·cg/(c|g|+ε)`. (Section 3's first-step formula with gradient `cg`.)
2. With `g=10⁻⁸`, `ε=10⁻⁸`, `c=1`: `u=α·10⁻⁸/(10⁻⁸+10⁻⁸)=α/2`.
3. With `c=100`: `u=α·10⁻⁶/(10⁻⁶+10⁻⁸)=α/1.01≈0.990α`.
4. Without `ε` both would be `α`: then `c` would cancel. With `ε>0` the same objective, rescaled, moves this coordinate about 1.98 times as far (`(100/101)/(1/2)=200/101≈1.98`). For gradients much larger than `ε` the difference is negligible; for tiny gradients it is not.

**Why a researcher cares.** Every training run of a large model carries a penalty or a decay, and the two decisions that matter are written in one or two lines: which coordinates are selected, and what the coefficient means. In this project, `make_optimizer` in [`code/lab_gpt/train_gpt.py`](../../../code/lab_gpt/train_gpt.py) (lines 72 to 81) builds the mask with PyTorch **parameter groups** (a list of dictionaries, each with its own options): tensors with at least two dimensions except the embedding are decayed, and every other tensor (biases, normalization gains, the embedding) gets `weight_decay` 0.0. [Chapter 18, section 18.7](../../../tutorial/18_optimization_deep_dive.md#187-weight-decay-and-regularization-block-f) explains each exclusion. By contrast, [`code/03_train_tiny_gpt.py`](../../../code/03_train_tiny_gpt.py) (lines 120 and 121) passes `model.parameters()` to AdamW with `weight_decay=0.1`: there every bias and every LayerNorm gain is decayed too. They define different decay masks: the first excludes biases, normalization gains and the embedding; the second decays all supplied parameters. Both constructors use AdamW, so neither adds an explicit penalty `R` to the loss. Holding the raw-gradient adaptive update `u_j` fixed, an excluded coordinate follows `θ_j,new=θ_j−u_j`; a selected coordinate follows `θ_j,new=(1−αλ_d)θ_j−u_j`. A paper that reports "weight decay 0.1" without the mask has not said which transition it used. The units subsection matters in the same way: a coefficient copied from a reference that sums instead of averages, or that omits the half, is off by a factor of `2/m` or 2.

## 2. Plain SGD equivalence has explicit hypotheses

For plain SGD with no momentum or adaptive preconditioner, old theta and old data gradient g, coupled penalty gives

`θ_new=θ−α(g+λa⊙θ)`
`=(1−αλa)⊙θ−αg`.

Thus a decoupled old-state fractional decay κ=αλ gives exactly the same mathematical step. If a reference defines decay κ directly per update, its objective coefficient is λ=κ/α for α>0. A symbol named “weight decay” does not specify which convention was used. The published AdamW discussion makes this rescaling explicit for plain SGD; the present calculation uses its own stated coefficient names. [Primary paper, section 2](https://arxiv.org/pdf/1711.05101).

**Worked example 3: update order.** Apply α=1/10 to example 1. Coupled SGD gives `(2,−1,3)−(1/10)(1,3/2,4)=(19/10,−23/20,13/5)`. Decaying selected old coordinates by 1/20 then subtracting αg gives the same result.

If instead the entire data-updated vector is shrunk, the expression is `(1−αλa)⊙(θ−αg)`. Expanding gives the correct old-state expression plus `α²λa⊙g`. Here the extra term is `(0,1/100,0)`, so the second coordinate is −1.14 instead of −1.15. This difference is deterministic algebra, not floating-point noise. Exact equivalence requires the same objective scaling, exclusions, old state, rate, and order. It does not transfer automatically to momentum or Adam.

### Step by step: one SGD update by hand, the decay that equals it, and the order that breaks it

This part redoes worked example 3 with every operation written out, checks the equivalence over many steps in exact arithmetic, and then shows why the bare words "weight decay 0.1" do not define a number.

**Say it aloud.** Read `θ_new=θ−α(g+λa⊙θ)=(1−αλa)⊙θ−αg` in two ways.

- Symbol by symbol: "theta new equals theta minus alpha times, g plus lambda a entrywise theta. That equals one minus alpha lambda a, entrywise times theta, minus alpha g."
- By meaning: "one gradient-descent step on the penalized objective is the same as two moves made from the old parameters: shrink every selected coordinate by the fraction alpha times lambda, and step against the data gradient."
- `κ` is read "kappa": the **fractional decay per step**, the share of a selected coordinate removed at each step. Here `κ=αλ`. Say "kappa equals alpha lambda", and say which convention you mean when you use the word "decay".
- `(1−αλa)` is a vector: `1−αλ` in selected positions and exactly 1 in excluded positions.
- Do not read `(1−αλa)⊙(θ−αg)` as the same thing. Say "shrink the data-updated vector": it is a different update, and the hand calculation below measures the difference.

**How to think about it.**

1. What is being compared? Two procedures that each produce `θ_new` from `θ` and `g`. "Equivalent" here means: equal outputs for every input, not similar behaviour on average.
2. Which values are old? Both `θ` and `g` are taken at the old parameters. The penalty gradient `λa⊙θ` uses the old `θ`; the decay `κa⊙θ` uses the old `θ`.
3. Which hypotheses does the equality use? Plain SGD (no momentum, no adaptive scaling), the same mask, the same objective scaling, `κ=αλ`, and the old-state order. Drop any one and the equality can fail.
4. What is the smallest example? One coordinate with `g=0`: `θ_new=(1−αλ)θ` by both routes.
5. What does the equality NOT say? It does not carry over to momentum or Adam. Section 3 measures the failure for Adam.

**By hand, every step.** Worked example 3: `θ=(2,−1,3)`, `a=(1,1,0)`, `λ=1/2`, `g=(0,2,4)`, `α=1/10`.

1. From section 1, the total gradient is `g+λa⊙θ=(1,3/2,4)`.
2. Multiply by `α=1/10`: `(1/10, 3/20, 4/10)`. (Multiply each entry by 1/10; `(3/2)·(1/10)=3/20`.)
3. Subtract from `θ`: `2−1/10=19/10`; `−1−3/20=−20/20−3/20=−23/20`; `3−4/10=30/10−4/10=26/10=13/5`. Coupled result `(19/10, −23/20, 13/5)`.
4. Now the decoupled route. `κ=αλ=(1/10)(1/2)=1/20`.
5. Shrink the old selected coordinates: `(1−1/20)·2=(19/20)·2=19/10`; `(19/20)·(−1)=−19/20`; the bias stays `3`.
6. Subtract `αg=(0, 2/10, 4/10)`: `19/10−0=19/10`; `−19/20−2/10=−19/20−4/20=−23/20`; `3−4/10=13/5`. The same vector as step 3.
7. The wrong order: first the data step `θ−αg=(2, −1−1/5, 3−2/5)=(2, −6/5, 13/5)`.
8. Then shrink: `(19/20)·2=19/10`; `(19/20)·(−6/5)=−114/100=−57/50`; the bias stays `13/5`.
9. Compare coordinate 2: `−57/50=−1.14` against `−23/20=−1.15`. The difference is `−57/50−(−23/20)=−114/100+115/100=1/100`.
10. Check by the general formula. Expand `(1−αλa)⊙(θ−αg)=(1−αλa)⊙θ−αg+α²λa⊙g`. The extra term is `α²λa⊙g=(1/100)(1/2)(0,2,0)=(0,1/100,0)`. The same `1/100` as step 9.

**In Python, line by line.**

<!-- run:NN10-06 -->
```python
from fractions import Fraction as F

theta = [F(2), F(-1), F(3)]
a = [1, 1, 0]
lam, alpha = F(1, 2), F(1, 10)
g = [F(0), F(2), F(4)]
kappa = alpha * lam                                   # fractional decay per step
print("kappa = alpha * lambda =", kappa)

coupled = [t - alpha * (gj + lam * aj * t) for t, gj, aj in zip(theta, g, a)]
decoupled = [(1 - kappa * aj) * t - alpha * gj for t, gj, aj in zip(theta, g, a)]
wrong_order = [(1 - kappa * aj) * (t - alpha * gj) for t, gj, aj in zip(theta, g, a)]
show = lambda v: [str(x) for x in v]
print("coupled SGD:            ", show(coupled))
print("decay old theta, then g:", show(decoupled))
print("data step, then shrink: ", show(wrong_order))
print("wrong minus right:      ", show([w - c for w, c in zip(wrong_order, coupled)]))
print("alpha^2 * lambda * a * g:", show([alpha ** 2 * lam * aj * gj for aj, gj in zip(a, g)]))
print("as decimals, coordinate 2:", float(coupled[1]), "against", float(wrong_order[1]))

# Many steps: coupled and decoupled SGD stay identical in exact arithmetic.
# Data loss (theta_1 - 1)^2 / 2 + (theta_2 + 2)^2 / 2 + (theta_3 - 5)^2 / 2, so g = theta - (1, -2, 5).
target = [F(1), F(-2), F(5)]
c, d = list(theta), list(theta)
for step in range(20):
    gc = [t - s for t, s in zip(c, target)]
    gd = [t - s for t, s in zip(d, target)]
    c = [t - alpha * (gj + lam * aj * t) for t, gj, aj in zip(c, gc, a)]
    d = [(1 - kappa * aj) * t - alpha * gj for t, gj, aj in zip(d, gd, a)]
print("after 20 steps, identical:", c == d, "  theta_1 =", float(c[0]))
print("fixed point of coordinate 1: 1 / (1 + lambda) =", float(1 / (1 + lam)))
```
<!-- out:NN10-06 -->
```text
kappa = alpha * lambda = 1/20
coupled SGD:             ['19/10', '-23/20', '13/5']
decay old theta, then g: ['19/10', '-23/20', '13/5']
data step, then shrink:  ['19/10', '-57/50', '13/5']
wrong minus right:       ['0', '1/100', '0']
alpha^2 * lambda * a * g: ['0', '1/100', '0']
as decimals, coordinate 2: -1.15 against -1.14
after 20 steps, identical: True   theta_1 = 0.7183460414460191
fixed point of coordinate 1: 1 / (1 + lambda) = 0.6666666666666666
```

- `kappa = alpha * lam` holds `1/20`.
- `coupled` applies `t − α(g_j + λa_jt)` entry by entry; `decoupled` applies `(1 − κa_j)t − αg_j`; `wrong_order` applies `(1 − κa_j)(t − αg_j)`. The list comprehensions read like the formulas.
- The first two printed vectors are identical fractions, `['19/10', '-23/20', '13/5']`. The third differs only in coordinate 2, `-57/50`, and the difference `1/100` equals `α²λa⊙g`.
- The second part runs 20 steps on the data loss `Σ_j(θ_j−c_j)²/2` with `c=(1,−2,5)`, whose gradient is `θ−c`. The comparison `c == d` compares exact fractions, so `True` means equal to the last digit, not close.
- `theta_1 = 0.718…` is on its way to the minimizer of `(θ₁−1)²/2+(λ/2)θ₁²`, which is `1/(1+λ)=2/3`: the same balance as the picture in section 1.

**Common mistake.** Copying "weight decay 0.1" from one setting to another. The snippet reads the same number under two conventions, using the learning rate `3·10⁻³` of `code/03_train_tiny_gpt.py`.

<!-- run:NN10-07 -->
```python
import math

# "weight_decay = 0.1" read in three conventions, with the learning rate of code/03_train_tiny_gpt.py.
lr, wd = 3e-3, 0.1
per_step_pytorch = lr * wd           # torch.optim.AdamW: theta <- theta - lr * wd * theta
per_step_fraction = wd               # 0.1 read as the fraction removed per step (paper Algorithm 2, eta_t = 1)
print("PyTorch AdamW shrink factor per step:", 1 - per_step_pytorch)
print("per-step-fraction shrink factor:      ", 1 - per_step_fraction)
for steps in (1, 100, 1000):
    print(f"after {steps:4d} steps with no data gradient: PyTorch {(1 - per_step_pytorch) ** steps:.4f}"
          f"   per-step fraction {(1 - per_step_fraction) ** steps:.3e}")
print("time constant 1 / (lr * wd) =", round(1 / per_step_pytorch), "steps")
# The plain-SGD objective coefficient that gives the same per-step decay: lambda = kappa / alpha.
kappa = per_step_pytorch
for alpha in (3e-3, 0.1):
    print(f"SGD at alpha = {alpha}: penalty coefficient lambda = kappa / alpha = {kappa / alpha:.4g}")
print("geometric against exponential after 1000 steps:", round((1 - kappa) ** 1000, 6), round(math.exp(-kappa * 1000), 6))
```
<!-- out:NN10-07 -->
```text
PyTorch AdamW shrink factor per step: 0.9997
per-step-fraction shrink factor:       0.9
after    1 steps with no data gradient: PyTorch 0.9997   per-step fraction 9.000e-01
after  100 steps with no data gradient: PyTorch 0.9704   per-step fraction 2.656e-05
after 1000 steps with no data gradient: PyTorch 0.7408   per-step fraction 1.748e-46
time constant 1 / (lr * wd) = 3333 steps
SGD at alpha = 0.003: penalty coefficient lambda = kappa / alpha = 0.1
SGD at alpha = 0.1: penalty coefficient lambda = kappa / alpha = 0.003
geometric against exponential after 1000 steps: 0.740785 0.740818
```

Under PyTorch's AdamW convention (`θ←θ−lr·wd·θ`, the chapter's `κ=αλ_d`) the shrink factor per step is `1−0.003·0.1=0.9997`, and a weight with no data gradient keeps 0.7408 of its size after 1000 steps; the time constant `1/(lr·wd)` is 3333 steps. Read as a fraction removed per step, as in Hanson and Pratt's equation (1) quoted in the AdamW paper and in that paper's Algorithm 2 with schedule multiplier `η_t=1`, the same 0.1 leaves `1.7·10⁻⁴⁶` after 1000 steps. The plain-SGD penalty coefficient that gives the PyTorch decay is `λ=κ/α`: 0.1 at `α=0.003`, but 0.003 at `α=0.1`. How to notice: write the per-step shrink factor down as a number before comparing runs. The repair: state the convention (`κ`, `λ`, or `λ_d` with its learning rate) next to every decay value. The last line shows that `(1−κ)^T` and `e^(−κT)` agree to four decimals here, which is the approximation Chapter 18 uses.

**Picture.** The left panel of the figure in section 3 shows this decay as a curve: a weight with no data gradient shrinking by the factor `1−αλ_d` at every step (the blue lines).

**Why a researcher cares.** To translate the AdamW paper, call its equation (1) decay coefficient `λ_p`. Its per-update fraction is `κ=λ_p`, so Proposition 1 matches plain SGD with objective coefficient `λ=λ_p/α` for `α>0`. Our PyTorch convention instead writes `κ=αλ_d`, hence `λ_p=αλ_d`. In Algorithm 2 the paper adds a schedule multiplier `η_t`: its fraction is `κ_t=η_tλ_p` and its learning rate is `α_t=η_tα₀`. Matching PyTorch therefore needs `λ_d=λ_p/α₀` for positive base rate `α₀`. Say: "the paper coefficient is the base learning rate times the PyTorch coefficient." Holding the paper coefficient fixed removes the explicit base-rate factor from decay; holding PyTorch’s `λ_d` fixed does not. For example, to keep `κ=0.0003` while changing `α` from `0.003` to `0.1`, change `λ_d` from `0.1` to `0.003`, as NN10-07 calculates. Decoupling from adaptive moments and independence from the learning-rate factor are distinct claims. The paper reports more independent best settings in its experiments, not a guarantee that the best settings never interact. [Chapter 18, section 18.3(e)](../../../tutorial/18_optimization_deep_dive.md#e-adamw-why-l2-regularization-is-not-weight-decay-under-adam) checks both updates on `w=2`, `g=0.5`, and section 18.7 gives the decay table for `η=3·10⁻⁴`, `λ=0.1`. With a learning-rate schedule, the decay follows the schedule too: in `code/03_train_tiny_gpt.py` the warmup and cosine schedule (lines 122 to 124) multiply `lr`, so the per-step decay `lr_t·0.1` is small at the start and at the end of training.

## 3. Coupled Adam and decoupled decay affect different state

Adam's corrected-moment convention is

`m_t=β₁m_(t−1)+(1−β₁)g_t`,
`v_t=β₂v_(t−1)+(1−β₂)g_t²`,
`m̂_t=m_t/(1−β₁^t)`, `v̂_t=v_t/(1−β₂^t)`,
`u_t=αm̂_t/(sqrt(v̂_t)+ε)`.

The second moment is raw, not centered variance; epsilon is positive and outside the square root. Coupled penalty substitutes `g_t=∇L_B+λa⊙θ_old`, so both moments include penalty contributions. A proposed decoupled transition uses `g_t=∇L_B` in those moments and `θ_new=θ_old−u_t−κa⊙θ_old` with κ=αλ_d. The separate decay term is not secretly fed into g. These routes generally differ. [Primary AdamW paper, Algorithm 2](https://arxiv.org/pdf/1711.05101).

**Worked example 4: compute every first-step value.** Use θ,a,g,λ from example 1; set β₁=1/2, β₂=3/4, α=1/10, ε=1/100 and zero moments/time zero. Coupled g is `(1,3/2,4)`. Its moments become `(1/2,3/4,2)` and `(1/4,9/16,4)`. Corrections divide by 1/2 and 1/4 respectively, giving m̂=g and v̂=g². Updates are `(10/101,15/151,40/401)` and theta becomes `(192/101,−166/151,1163/401)`.

The raw-data route has m=(0,1,2), v=(0,1,4), corrected m̂=(0,2,4), v̂=(0,4,16). Adaptive updates are `(0,20/201,40/401)`. Applying κ=1/20 to the selected old coordinates gives `(19/10,−19/20−20/201,1163/401)`. The first coordinates differ and both moment arrays differ. The excluded bias matches because its gradient history and absence of decay match in this hand first step; that observation is not a general statement about bias trajectories after different networks have evolved.

A zero current data gradient can coexist with an adaptive update from earlier nonzero moments. At initial zero moments and g=0, decoupled raw moments stay zero while selected theta shrinks; coupled λtheta creates nonzero moments. “Zero gradient means no parameter movement” therefore needs a precise gradient/state/algorithm definition.

### Read existing code without inventing an API

In [the accepted Adam module](../../documents/02_adam/adam.py), inspect `step`: it forms m and v from its supplied gradient, corrects them, computes u, validates candidate arrays and then commits. It accepts no decay coefficient or mask. `parameters` returns an owned copy; changing that copy does not change the optimizer. `state_dict` and `from_state_dict` expose complete copied state, not a parameter setter.

A future decoupled adapter would need its own version, selected-coordinate mask, coefficient convention, transaction and complete continuation state. Cloning Adam, evaluating raw-gradient moments, combining old-state decay, validating the candidate and committing once is a proposed construction, not existing support. Frozen NN09 training (not included in public edition) has neither this adapter nor a regularization argument. The original engine must remain unchanged.

<div data-nn10-panel="objective"></div>

### Step by step: the first Adam step on both routes, every value, then PyTorch, then the overfitting run

This part redoes worked example 4 with every moment written out, confirms it with PyTorch's `Adam` and `AdamW`, measures one striking consequence (inside Adam, the L2 penalty's strength can stop mattering), and switches decoupled decay on in the running experiment.

**Say it aloud.** Read the four Adam lines as NN09 taught them, then the two routes.

- `m_t=β₁m_(t−1)+(1−β₁)g_t`: "m t equals beta one times m t minus one, plus one minus beta one times g t". By meaning: "a running average of the gradients, weighting the newest by one minus beta one".
- `v_t=β₂v_(t−1)+(1−β₂)g_t²`: the same for the squared gradient. The square is entrywise. Say "raw second moment", not "variance": nothing is subtracted.
- `m̂_t=m_t/(1−β₁^t)`: "m hat t equals m t over one minus beta one to the power t": the correction for starting the average at zero.
- `u_t=αm̂_t/(sqrt(v̂_t)+ε)`: "u t equals alpha m hat t over, the square root of v hat t plus epsilon". Epsilon is outside the square root.
- Coupled route: `g_t=∇L_B+λa⊙θ_old`. Say "the penalty gradient is added before the moments, so the moments see it".
- Decoupled route: `θ_new=θ_old−u_t−κa⊙θ_old` with `g_t=∇L_B`. Say "the moments see only the data gradient; the decay is a separate subtraction from the old parameters".

**How to think about it.**

1. What state does each route change? Both change `θ`, `m`, `v` and `t`. The coupled route puts `λθ` into `m` and `v`; the decoupled route never does. So after one step the two routes can differ in all of `θ`, `m` and `v`.
2. What does Adam do to a gradient's size? On the first step from zero moments, `m̂=g` and `v̂=g²`, so `u=αg/(|g|+ε)`: about `α` times the sign of `g` whenever `|g|` is much larger than `ε`. The size of `g` drops out. That includes the `λθ` part of a coupled gradient.
3. What follows? A coupled penalty is divided by the same `sqrt(v̂)` as the data gradient. A coordinate with large data gradients has a large `sqrt(v̂)` and gets little shrinkage; on the first step from zero moments and zero data gradient, `u=αλθ/(λ|θ|+ε)`. This is approximately `α sign(θ)` only when `λ|θ|` is much larger than `ε`. Later steps also depend on the moment history. For `θ=1`, `α=0.01`, `ε=10⁻⁸`, `λ=10⁻¹²`, the first update is only `1/1000100≈9.999×10⁻⁷`. The AdamW paper's Proposition 2 states the general fact: for an optimizer that scales gradients by a matrix that is not a multiple of the identity, no L2 coefficient reproduces decoupled decay.
4. What is the smallest example? A single weight with `g_data=0` (snippet NN10-10 below).
5. What does it NOT say? It does not say which route generalizes better on a given task. That is an empirical question; the running experiment measures one case.

**By hand, every step.** Worked example 4: `θ=(2,−1,3)`, `a=(1,1,0)`, `g_data=(0,2,4)`, `λ=1/2`, `β₁=1/2`, `β₂=3/4`, `α=1/10`, `ε=1/100`, `m₀=v₀=0`, `t=1`.

Coupled route.

1. `g=g_data+λa⊙θ=(0+1, 2−1/2, 4+0)=(1,3/2,4)`. (Section 1.)
2. `m₁=(1−β₁)g=(1/2)g=(1/2, 3/4, 2)`. (`m₀=0`, so the first term vanishes.)
3. `v₁=(1−β₂)g²=(1/4)(1, 9/4, 16)=(1/4, 9/16, 4)`. (Square each entry, then multiply by 1/4.)
4. `1−β₁¹=1/2`, so `m̂=m₁/(1/2)=2m₁=(1,3/2,4)=g`. (Divide by 1/2 means multiply by 2.)
5. `1−β₂¹=1/4`, so `v̂=4v₁=(1,9/4,16)=g²`.
6. `sqrt(v̂)=(1,3/2,4)`. Add `ε`: `(101/100, 151/100, 401/100)`.
7. `u₁=α·m̂/(sqrt(v̂)+ε)`. Coordinate 1: `(1/10)·1/(101/100)=(1/10)·(100/101)=10/101`. Coordinate 2: `(1/10)·(3/2)·(100/151)=15/151`. Coordinate 3: `(1/10)·4·(100/401)=40/401`.
8. `θ_new=θ−u`: `2−10/101=202/101−10/101=192/101`; `−1−15/151=−166/151`; `3−40/401=1163/401`.

Decoupled route.

9. `g=g_data=(0,2,4)`.
10. `m₁=(1/2)(0,2,4)=(0,1,2)`; `v₁=(1/4)(0,4,16)=(0,1,4)`.
11. `m̂=(0,2,4)`; `v̂=(0,4,16)`; `sqrt(v̂)+ε=(1/100, 201/100, 401/100)`.
12. `u₁`: coordinate 1 is `0/(1/100)=0`; coordinate 2 is `(1/10)·2·(100/201)=20/201`; coordinate 3 is `40/401`.
13. `κ=αλ_d=(1/10)(1/2)=1/20`. Decay on the old selected coordinates: `κθ=(1/10, −1/20, 0)` (coordinate 3 is excluded).
14. `θ_new=θ−u−κa⊙θ`: `2−0−1/10=19/10`; `−1−20/201+1/20=−19/20−20/201`; `3−40/401−0=1163/401`.
15. Put coordinate 2 over one denominator: `−19/20−20/201=−(19·201+20·20)/4020=−(3819+400)/4020=−4219/4020≈−1.0495`.
16. Compare: coordinate 1 is `192/101≈1.90099` coupled against `1.9` decoupled; coordinate 2 is `−166/151≈−1.09934` against `−1.04950`; coordinate 3 agrees. The moments differ too: `m=(1/2,3/4)` against `(0,1)` on the two weights.
17. Check by a different route: the next two snippets compute the same numbers with exact fractions and with PyTorch.

**In Python, line by line.** Exact fractions first.

<!-- run:NN10-08 -->
```python
from fractions import Fraction as F
import math

theta = [F(2), F(-1), F(3)]
a = [1, 1, 0]
lam = F(1, 2)
g_data = [F(0), F(2), F(4)]
b1, b2, alpha, eps, t = F(1, 2), F(3, 4), F(1, 10), F(1, 100), 1
show = lambda v: "(" + ", ".join(str(x) for x in v) + ")"


def sqrt_exact(q):
    """Square root of a Fraction that is a perfect square of a Fraction (true for every value here)."""
    n, d = math.isqrt(q.numerator), math.isqrt(q.denominator)
    assert F(n, d) ** 2 == q
    return F(n, d)


def adam_first_step(g):
    m = [(1 - b1) * x for x in g]                  # m_0 = 0
    v = [(1 - b2) * x * x for x in g]              # v_0 = 0
    m_hat = [x / (1 - b1 ** t) for x in m]
    v_hat = [x / (1 - b2 ** t) for x in v]
    u = [alpha * mh / (sqrt_exact(vh) + eps) for mh, vh in zip(m_hat, v_hat)]
    return m, v, m_hat, v_hat, u


print("COUPLED (L2 inside Adam)")
g = [gd + lam * aj * th for gd, aj, th in zip(g_data, a, theta)]
m, v, m_hat, v_hat, u = adam_first_step(g)
print("  g =", show(g), " m =", show(m), " v =", show(v))
print("  m_hat =", show(m_hat), " v_hat =", show(v_hat))
print("  u =", show(u))
coupled = [th - uj for th, uj in zip(theta, u)]
print("  theta_new =", show(coupled))

print("DECOUPLED (AdamW, kappa = alpha * lambda)")
m, v, m_hat, v_hat, u = adam_first_step(g_data)
print("  g =", show(g_data), " m =", show(m), " v =", show(v))
print("  m_hat =", show(m_hat), " v_hat =", show(v_hat))
print("  u =", show(u))
kappa = alpha * lam
decoupled = [th - uj - kappa * aj * th for th, uj, aj in zip(theta, u, a)]
print("  kappa =", kappa, " theta_new =", show(decoupled))
print("  coordinate 2 written as in the chapter: -19/20 - 20/201 =", F(-19, 20) - F(20, 201))
print("difference coupled - decoupled:", show([c - d for c, d in zip(coupled, decoupled)]))
print("as decimals:", [round(float(x), 6) for x in coupled], [round(float(x), 6) for x in decoupled])
```
<!-- out:NN10-08 -->
```text
COUPLED (L2 inside Adam)
  g = (1, 3/2, 4)  m = (1/2, 3/4, 2)  v = (1/4, 9/16, 4)
  m_hat = (1, 3/2, 4)  v_hat = (1, 9/4, 16)
  u = (10/101, 15/151, 40/401)
  theta_new = (192/101, -166/151, 1163/401)
DECOUPLED (AdamW, kappa = alpha * lambda)
  g = (0, 2, 4)  m = (0, 1, 2)  v = (0, 1, 4)
  m_hat = (0, 2, 4)  v_hat = (0, 4, 16)
  u = (0, 20/201, 40/401)
  kappa = 1/20  theta_new = (19/10, -4219/4020, 1163/401)
  coordinate 2 written as in the chapter: -19/20 - 20/201 = -4219/4020
difference coupled - decoupled: (1/1010, -30251/607020, 0)
as decimals: [1.90099, -1.099338, 2.900249] [1.9, -1.049502, 2.900249]
```

- `sqrt_exact` takes the square root of a fraction whose numerator and denominator are perfect squares (`math.isqrt` is the integer square root) and checks the result with `assert`. All four `v̂` values here are perfect squares, so the whole calculation stays exact.
- `adam_first_step(g)` writes the four Adam lines for `t=1` and zero moments, one list per line.
- The coupled block feeds `g_data + λa⊙θ`; the decoupled block feeds `g_data` and then subtracts `kappa * aj * th` from the old `θ`.
- Every printed value matches the hand steps: `u=(10/101, 15/151, 40/401)` and `θ=(192/101, −166/151, 1163/401)` coupled; `u=(0, 20/201, 40/401)` and `θ=(19/10, −4219/4020, 1163/401)` decoupled. The line "coordinate 2 written as in the chapter" confirms that the chapter's `−19/20−20/201` is the same number.

Now the same step in PyTorch, in 64-bit floats, with the data gradient written into `.grad` by hand.

<!-- run:NN10-09 -->
```python
import torch

torch.set_default_dtype(torch.float64)
settings = dict(lr=0.1, betas=(0.5, 0.75), eps=0.01)


def one_step(optimizer_class, decay):
    weights = torch.tensor([2.0, -1.0], requires_grad=True)     # penalized coordinates
    bias = torch.tensor([3.0], requires_grad=True)              # excluded coordinate
    groups = [{"params": [weights], "weight_decay": decay},     # parameter groups: the mask a
              {"params": [bias], "weight_decay": 0.0}]
    opt = optimizer_class(groups, **settings)
    weights.grad = torch.tensor([0.0, 2.0])                     # the data gradient g, set by hand
    bias.grad = torch.tensor([4.0])
    opt.step()
    state = opt.state[weights]
    return torch.cat([weights.detach(), bias.detach()]), state["exp_avg"], state["exp_avg_sq"]


for name, cls in (("torch.optim.Adam(weight_decay=0.5)", torch.optim.Adam),
                  ("torch.optim.AdamW(weight_decay=0.5)", torch.optim.AdamW)):
    theta, m, v = one_step(cls, 0.5)
    print(name)
    print("   theta_new:", [round(x, 6) for x in theta.tolist()])
    print("   weight moments m:", m.tolist(), " v:", v.tolist())

print("exact coupled:  ", [round(192 / 101, 6), round(-166 / 151, 6), round(1163 / 401, 6)])
print("exact decoupled:", [round(19 / 10, 6), round(-4219 / 4020, 6), round(1163 / 401, 6)])
```
<!-- out:NN10-09 -->
```text
torch.optim.Adam(weight_decay=0.5)
   theta_new: [1.90099, -1.099338, 2.900249]
   weight moments m: [0.5, 0.75]  v: [0.25, 0.5625]
torch.optim.AdamW(weight_decay=0.5)
   theta_new: [1.9, -1.049502, 2.900249]
   weight moments m: [0.0, 1.0]  v: [0.0, 1.0]
exact coupled:   [1.90099, -1.099338, 2.900249]
exact decoupled: [1.9, -1.049502, 2.900249]
```

- `torch.set_default_dtype(torch.float64)` makes new tensors 64-bit, so the comparison with the fractions is fair.
- `groups = [...]` is the mask `a` in PyTorch's form: one parameter group for the weights with `weight_decay=decay`, one for the bias with `weight_decay=0.0`.
- `weights.grad = torch.tensor([0.0, 2.0])` sets the data gradient directly; no loss is computed. `opt.step()` then applies one update.
- `opt.state[weights]` holds the optimizer's state for that tensor; `exp_avg` is `m` and `exp_avg_sq` is `v`.
- The output: `torch.optim.Adam(weight_decay=0.5)` reproduces the coupled route (`m=[0.5, 0.75]`, `v=[0.25, 0.5625]`, `θ=[1.90099, −1.099338, 2.900249]`), and `torch.optim.AdamW(weight_decay=0.5)` reproduces the decoupled route (`m=[0, 1]`, `θ=[1.9, −1.049502, 2.900249]`). The PyTorch 2.15 documentation says the same for the default `decoupled_weight_decay=False`: `Adam`'s `weight_decay` is "weight decay (L2 penalty)", added as `g_t←g_t+λθ_(t−1)`, and `AdamW`'s algorithm subtracts `γλθ_(t−1)` with `γ` the learning rate.

**Common mistake.** Writing `torch.optim.Adam(params, weight_decay=0.1)` and calling it AdamW. The output above is the evidence: with the options shown, the two classes take the same argument name and produce different parameters and different moments after one step. PyTorch 2.15 also offers `Adam(..., decoupled_weight_decay=True)`, which uses the AdamW route; the snippets use its default `False`. A second mistake hides in the convention: the AdamW paper's Algorithm 2, line 12, multiplies the decay by the schedule multiplier `η_t` only, while PyTorch's `AdamW` multiplies it by the learning rate. The chapter's `κ=αλ_d` is the PyTorch convention, which is why the chapter calls it "explicitly a local convention".

**The penalty strength has little effect in this range, measured.** One weight, `θ₀=1`, with no data gradient at all, for 300 Adam steps at `α=0.01`.

<!-- run:NN10-10 -->
```python
import numpy as np

# One weight that receives NO data gradient: g_data = 0 at every step. Start at theta = 1.
alpha, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8


def run(lam, route, steps=300):
    theta, m, v, path = 1.0, 0.0, 0.0, []
    for t in range(1, steps + 1):
        g = lam * theta if route == "coupled" else 0.0        # only the penalty can create a gradient
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = alpha * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        theta = theta - u - (alpha * lam * theta if route == "decoupled" else 0.0)
        path.append(theta)
    return path


print("lambda    route       theta after 1, 10, 100, 300 steps")
for lam in (1e-4, 1e-2, 1.0):
    for route in ("coupled", "decoupled"):
        p = run(lam, route)
        print(f"{lam:<9g} {route:10s}  {p[0]:.6f}  {p[9]:.6f}  {p[99]:.6f}  {p[299]:.6f}")
print("decoupled formula (1 - alpha*lambda)^300 for lambda = 1:", round((1 - alpha * 1.0) ** 300, 6))
```
<!-- out:NN10-10 -->
```text
lambda    route       theta after 1, 10, 100, 300 steps
0.0001    coupled     0.990001  0.900360  0.224511  0.000184
0.0001    decoupled   0.999999  0.999990  0.999900  0.999700
0.01      coupled     0.990000  0.900350  0.224447  0.000183
0.01      decoupled   0.999900  0.999000  0.990049  0.970444
1         coupled     0.990000  0.900350  0.224446  0.000183
1         decoupled   0.990000  0.904382  0.366032  0.049041
decoupled formula (1 - alpha*lambda)^300 for lambda = 1: 0.049041
```

- `run(lam, route)` applies Adam with `g=λθ` on the coupled route and `g=0` on the decoupled route, which then subtracts `αλθ` separately.
- Read the coupled rows: `λ=10⁻⁴`, `10⁻²` and `1` give `0.990001`, `0.990000`, `0.990000` after one step and `0.000184`, `0.000183`, `0.000183` after 300 steps. A factor of ten thousand in `λ` changes almost nothing, because the moments scale with the penalty gradients and epsilon is small in these runs. The first step is close to `α=0.01`, not exactly equal; the first-step formula above states when that approximation applies.
- Read the decoupled rows: the weight keeps `0.9997`, `0.9704` and `0.0490` of its size after 300 steps. These are `(1−αλ)^300`; the last line checks `0.049041` for `λ=1`.

**Picture.**

![Two panels. Left: a weight with no data gradient over 300 steps. Three red lines for L2 inside Adam with lambda 0.0001, 0.01 and 1 lie on top of one another and fall from 1 to about 0 by step 250; blue lines for AdamW fall slowly for lambda 0.01 and geometrically to about 0.05 for lambda 1. Right: validation loss over 3000 steps of the overfitting run, on a log scale; the grey line with no remedy rises to about 0.2, the red dashed line with L2 0.001 stays near 0.06 to 0.08, and the blue dash-dot line with AdamW 1 stays near 0.08.](../../figures/NN10_coupled_vs_decoupled.png)

Look at the left panel first. The horizontal axis is the step and the vertical axis the value of a weight that receives no data gradient. The three red lines (L2 inside Adam, `λ` from `10⁻⁴` to 1, marked with circles, squares and triangles) nearly overlap at this plot scale: they fall about `α` per step at first and reach about zero by step 250 for these three coefficients. The blue lines (AdamW, open markers) fall by the fixed fraction `αλ_d` per step: slowly for `λ_d=0.01`, faster for `λ_d=1`. The right panel is the running experiment: validation loss over the 3000 steps with no remedy (grey), with the coupled penalty `λ=0.001` (red dashed) and with AdamW `λ_d=1` (blue dash-dot). Conclude: on the left, changing `λ` has little effect on this weight in the tested range; on the right, both routes stop the validation loss from climbing to 0.2.

**The experiment with decoupled decay switched on alone.**

<!-- run:NN10-11 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


print("decoupled weight decay (AdamW convention kappa = alpha * lambda_d), weights only")
print("lambda_d  kappa    train    validation   gap      weight norm^2")
for lam_d in (0.0, 0.1, 1.0, 10.0):
    params, history = train("adamw" if lam_d > 0 else "none", lam_d)
    t, train_loss, val_loss = history[-1]
    norm2 = sum(float((p ** 2).sum()) for p in params[0::2])
    print(f"{lam_d:<9g} {0.01 * lam_d:<8g} {train_loss:.4f}   {val_loss:.4f}       {val_loss - train_loss:.4f}   {norm2:.2f}")
```
<!-- out:NN10-11 -->
```text
decoupled weight decay (AdamW convention kappa = alpha * lambda_d), weights only
lambda_d  kappa    train    validation   gap      weight norm^2
0         0        0.0000   0.2016       0.2015   506.05
0.1       0.001    0.0009   0.1536       0.1526   309.51
1         0.01     0.0188   0.0834       0.0646   91.88
10        0.1      0.0643   0.1184       0.0541   13.45
```

- The `train("adamw", lam_d)` call uses the decoupled line `params[i] = p - alpha * strength * p - u` on weight matrices only.
- `kappa` is printed as `0.01·λ_d`: the fraction removed per step.
- `λ_d=0.1` (`κ=0.001`) is too weak here: validation 0.1536. `λ_d=1` (`κ=0.01`) gives validation 0.0834 and gap 0.0646. `λ_d=10` (`κ=0.1`) gives a higher training loss, 0.0643, and validation 0.1184.

Compare with snippet NN10-04: the best coupled run reached validation 0.0773 at `λ=0.001`, the best decoupled run 0.0834 at `λ_d=1`. One task, one seed and three values per method do not rank the two methods; the section's claim is narrower and is proved by the hand step: the two routes are different algorithms with different state.

**On another machine.** The first three rows of NN10-11 belong to the recording machine (x86_64, torch 2.15.0, 2026-12-08); the row `λ_d = 10` was identical on an aarch64 machine with the same NumPy version, which printed for the others:

```text
0         0        0.0004   0.2032       0.2029   504.40
0.1       0.001    0.0014   0.1505       0.1492   308.42
1         0.01     0.0185   0.0846       0.0661   92.93
```

The mechanism is the one explained after NN10-03, and again the strongest decay differs least. What holds on both machines: `λ_d = 0.1` is too weak (validation about 0.15), `λ_d = 1` is the best of the three (0.0834 or 0.0846), `λ_d = 10` raises the training loss. The comparison with NN10-04 reads 0.0773 against 0.0834 here and 0.0774 against 0.0846 there: the same order, a gap of 0.006 or 0.007, and the same conclusion, that one seed does not rank the methods. A gap between two methods that is not much larger than the difference between two machines' runs of the same method is not evidence for either.

**Reading the existing Adam module, line by line.** The subsection "Read existing code without inventing an API" makes claims about [`adam.py`](../../documents/02_adam/adam.py). Open it and check each one; these are the lines as they stand today.

- Line 4 of its docstring says "No weight decay, AMSGrad, schedule, clipping, or external framework is involved."
- `parameters` (lines 60 to 62) is a property that returns `self._theta.copy()`: a new array. Changing it changes nothing inside the optimizer.
- `step(self, gradient)` (line 64) takes one argument besides `self`: the gradient. It forms `m`, `v`, `mhat`, `vhat`, `update` and `theta` on lines 71 to 76, checks them, and only then, on line 82, assigns all four state values at once; the comment on line 81 says "Commit only after every computation and shape/finite check succeeds."
- `state_dict` (line 85) returns copies of `theta`, `m`, `v`, `t` and the four settings.

How to think about it: because `step` accepts any gradient, the **coupled** route needs no new code. Pass `g+λa⊙θ`, computed from the current `parameters`, and the moments will include the penalty, exactly as in the hand step. The **decoupled** route cannot be written with this interface: the subtraction `κa⊙θ_old` happens outside the moments, and `step` has no argument for it and no way to set `θ`. That is why the chapter calls a decoupled adapter "a proposed construction, not existing support".

**Why a researcher cares.** Modern language models are trained with AdamW, not with Adam plus an L2 term. `code/03_train_tiny_gpt.py` uses `torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.1)` (lines 120 and 121), and `code/lab_gpt/train_gpt.py` uses AdamW with parameter groups (lines 79 to 81). [Chapter 18, section 18.3(e)](../../../tutorial/18_optimization_deep_dive.md#e-adamw-why-l2-regularization-is-not-weight-decay-under-adam) runs the tutorial's own one-step example (two weights with gradients 100 and 0.01) and states that default `Adam(weight_decay=λ)` is the L2 version. Reproducing a paper with the wrong class changes the regularization of every weight, and the error is silent: the code runs and the loss falls.

## 4. Inverted dropout is a conditional finite law

Let retention `0<r≤1` and `M∼Bernoulli(r)`: M=1 with probability r and zero otherwise. Define `S=M/r`. This convention rescales retained training activations and uses identity at evaluation. The primary dropout paper explicitly describes this alternative scaling convention. [Publisher PDF, printed page 1951](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf).

Its finite law gives

`E[S]=r(1/r)+(1−r)0=1`,
`E[S²]=r/r²=1/r`,
`Var(S)=E[S²]−E[S]²=(1−r)/r`.

For fixed h, `H̃=Sh` therefore satisfies

`E[H̃ | h]=h`, `E[H̃² | h]=h²/r`,
`Var(H̃ | h)=h²(1−r)/r`.

At r=1, S is identically one and variance is zero. A sensible identity path consumes no random draw. Retention zero is undefined; it is not an “all-zero mask” boundary of inverted dropout. An all-zero realization at a valid r is a legal event with zero output and reverse contribution for those entries.

**Worked example 5: mean, second moment and unconditional variance.** With h=2,r=1/2, H̃ is 0 or 4 with equal probabilities: mean 2, second moment 8, variance 4. Those are law summaries; one realized value need not equal the mean.

Now suppose H is itself 1 or 3 with equal probability and the current mask is independent of it. E[H]=2, E[H²]=5 and Var(H)=1. H̃ has values 0,2,6 with probabilities 1/2,1/4,1/4. Its mean 2, second moment 10 and variance 6. Total variance derives the same result:

`Var(SH)=E[Var(SH | H)]+Var(E[SH | H])`
`=(1−r)E[H²]/r+Var(H)`.

At r=1/2 this is 5+1=6. The shortcut Var(H)/r would give 2 and omit the mean contribution. Finite second moments and independence of the new mask from H are essential to the displayed unconditional formula.

### Step by step: the mask, the rescaling by 1/r, and why the expected activation is unchanged

This part reads the dropout law aloud, derives its three moments by hand, redoes worked example 5 by enumeration, measures the law with NumPy and with `torch.nn.Dropout` in training and evaluation mode, shows what goes wrong without the rescaling, and switches dropout on in the running experiment.

**Say it aloud.**

- `M∼Bernoulli(r)`: "M has the Bernoulli distribution with parameter r". By meaning: "M is a coin that shows 1 with probability r and 0 otherwise". The symbol `∼` means "has the distribution", not "approximately". [Lesson 056](../../lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) teaches the Bernoulli law; it is not listed among this chapter's prerequisites, so this paragraph and the next carry all of it that is needed here.
- `r` is the **retention probability** (keep), `d=1−r` the **drop probability**. Say which one you mean every time: the dropout paper calls the keep probability `p`, and PyTorch calls the drop probability `p`.
- `S=M/r`: "S equals M over r". By meaning: "the multiplier is 1 over r when the unit is kept and 0 when it is dropped".
- `E[S]=r(1/r)+(1−r)0=1`: "the expected value of S is r times one over r plus one minus r times zero, which is one". By meaning: "on average over the coin, the multiplier is exactly one".
- `E[H̃ | h]=h`: "the expected value of H tilde given h equals h". By meaning: "with the activation h held fixed and only the mask random, the masked activation is h on average". Do not say "dropout keeps every activation the same": each draw is 0 or `h/r`.
- `Var(H̃ | h)=h²(1−r)/r`: "the conditional variance of H tilde given h is h squared times one minus r over r". Variance is `E[(X−E[X])²]`, the average squared distance from the mean.
- `H̃=H⊙S` in training mode; `H̃=H` in **evaluation mode** (the mode used for validation, testing and prediction, where no mask is drawn).

**How to think about it.**

1. What kind of object is `S`? A random variable with two values, `1/r` and `0`, for each unit and each row. In an array of shape `(B,n)` there are `B·n` of them, independent under the chapter's law.
2. What is random and what is fixed? In `E[H̃ | h]` the mask is random and `h` is fixed. In the unconditional moments `H` is random too (it depends on the input and on earlier masks).
3. Why divide by `r`? To make the mean multiplier 1 in training. Then the next layer receives, on average, the same input in training and in evaluation, and evaluation can use the network unchanged. This is called **inverted dropout**. The dropout paper's main description does the opposite: no rescaling in training, and outgoing weights multiplied by the keep probability at test time; its section 10 (printed page 1951) describes the inverted form as "another way to achieve the same effect".
4. What would break it? Forgetting the division (then training inputs are `r` times smaller on average than evaluation inputs); dividing at evaluation too; staying in training mode at evaluation (predictions can change from call to call); `r=0` (division by zero; not a valid setting).
5. What is the smallest example? One unit, `h=2`, `r=1/2`: `H̃` is 0 or 4, each with probability 1/2.
6. What does it NOT say? It does not say that a nonlinear function of `H̃` has mean equal to the function of `h`. Section 5 gives the counterexample.

**By hand, every step.** The three moments of `S`.

1. List the outcomes and probabilities: `S=1/r` with probability `r`; `S=0` with probability `1−r`. The probabilities add to `r+(1−r)=1`.
2. `E[S]=(1/r)·r+0·(1−r)=1+0=1`. (Definition of expectation for a finite law: the weighted sum of the values.)
3. `E[S²]=(1/r)²·r+0²·(1−r)=r/r²=1/r`. (Square the values, keep the probabilities.)
4. `Var(S)=E[S²]−E[S]²=1/r−1=(1−r)/r`. (The shortcut formula for variance, lesson 055; `1=r/r`.)
5. With `h` fixed, `H̃=Sh`. Expectation is linear: `E[Sh]=hE[S]=h`. `E[(Sh)²]=h²E[S²]=h²/r`. `Var(Sh)=h²Var(S)=h²(1−r)/r`.
6. At `r=1`: `S` is 1 with probability 1, so `Var(S)=0/1=0`. At `r=4/5`: `E[S²]=5/4`, `Var(S)=(1/5)/(4/5)=1/4`.

Worked example 5, first part: `h=2`, `r=1/2`.

7. `H̃=Sh` takes `2·2=4` (kept) or 0 (dropped), each with probability 1/2.
8. Mean `4·(1/2)+0·(1/2)=2`. Second moment `16·(1/2)=8`. Variance `8−2²=4`. Check with step 5: `h²(1−r)/r=4·1=4`.

Second part: `H` is 1 or 3 with probability 1/2 each, the mask independent of `H`.

9. List the four joint outcomes. `H=1,M=1`: `H̃=2`, probability `1/2·1/2=1/4`. `H=1,M=0`: 0, probability 1/4. `H=3,M=1`: 6, probability 1/4. `H=3,M=0`: 0, probability 1/4. (Independence: multiply the probabilities.)
10. Merge equal values: `H̃=0` with probability `1/4+1/4=1/2`; 2 with 1/4; 6 with 1/4.
11. Mean `0+2/4+6/4=2`. Second moment `4/4+36/4=10`. Variance `10−4=6`.
12. Check by the total-variance formula. `E[H²]=(1+9)/2=5`, `Var(H)=5−2²=1`. First term `E[Var(SH | H)]=E[H²(1−r)/r]=5·1=5`. Second term `Var(E[SH | H])=Var(H)=1`. Sum 6. The same.
13. The shortcut `Var(H)/r=1/(1/2)=2` is wrong: it leaves out the variance the mask adds to a nonzero mean.

**In Python, line by line.** Exact enumeration first.

<!-- run:NN10-12 -->
```python
from fractions import Fraction as F

# The law of the multiplier S = M / r, with M = 1 (probability r) or 0 (probability 1 - r).
for r in (F(1, 2), F(4, 5), F(1)):
    law = {F(1) / r: r, F(0): 1 - r}                    # value -> probability
    ES = sum(p * s for s, p in law.items())
    ES2 = sum(p * s * s for s, p in law.items())
    print(f"r = {r}: E[S] = {ES}, E[S^2] = {ES2}, Var(S) = {ES2 - ES ** 2}, formula (1-r)/r = {(1 - r) / r}")

# Worked example 5, first part: fixed h = 2, r = 1/2.
r, h = F(1, 2), F(2)
law = {h * 2: F(1, 2), F(0): F(1, 2)}                   # H~ = S h is 4 or 0
mean = sum(p * x for x, p in law.items())
second = sum(p * x * x for x, p in law.items())
print("fixed h = 2: mean", mean, " second moment", second, " variance", second - mean ** 2)

# Second part: H is 1 or 3 with probability 1/2 each; the mask is independent of H.
joint = {}
for H, pH in ((F(1), F(1, 2)), (F(3), F(1, 2))):
    for M, pM in ((1, r), (0, 1 - r)):
        value = M * H / r
        joint[value] = joint.get(value, 0) + pH * pM
print("law of H~:", {str(k): str(v) for k, v in sorted(joint.items())})
mean = sum(p * x for x, p in joint.items())
second = sum(p * x * x for x, p in joint.items())
print("random H: mean", mean, " second moment", second, " variance", second - mean ** 2)
EH, EH2 = F(2), F(5)
VarH = EH2 - EH ** 2
print("total variance (1-r) E[H^2] / r + Var(H) =", (1 - r) * EH2 / r + VarH)
print("wrong shortcut Var(H) / r =", VarH / r)
```
<!-- out:NN10-12 -->
```text
r = 1/2: E[S] = 1, E[S^2] = 2, Var(S) = 1, formula (1-r)/r = 1
r = 4/5: E[S] = 1, E[S^2] = 5/4, Var(S) = 1/4, formula (1-r)/r = 1/4
r = 1: E[S] = 1, E[S^2] = 1, Var(S) = 0, formula (1-r)/r = 0
fixed h = 2: mean 2  second moment 8  variance 4
law of H~: {'0': '1/2', '2': '1/4', '6': '1/4'}
random H: mean 2  second moment 10  variance 6
total variance (1-r) E[H^2] / r + Var(H) = 6
wrong shortcut Var(H) / r = 2
```

- `law = {F(1) / r: r, F(0): 1 - r}` is the finite law as a dictionary from value to probability. At `r=1` the entry for 0 has probability 0, which is harmless.
- `ES`, `ES2` are weighted sums; the printed `Var(S)` equals the formula `(1−r)/r` for all three `r`.
- The joint loop runs over the two values of `H` and the two values of `M`, multiplies their probabilities, and adds the probability of equal values: `joint.get(value, 0)` returns the probability collected so far, or 0. The printed law is `{0: 1/2, 2: 1/4, 6: 1/4}`, the hand result of step 10.

Now the law measured by sampling, in NumPy and in PyTorch.

<!-- run:NN10-13 -->
```python
import numpy as np
import torch

# Part A: NumPy. Draw many masks for one activation h = 2 with retention r = 0.5.
rng = np.random.default_rng(0)
r, h, n = 0.5, 2.0, 1_000_000
M = rng.random(n) < r                    # True with probability r
S = M / r                                # 2.0 where kept, 0.0 where dropped
print("share kept:", M.mean(), "  values of S:", sorted(set(S.tolist())))
print("mean of S*h:", round(float((S * h).mean()), 4), "  mean of (S*h)^2:", round(float(((S * h) ** 2).mean()), 4))

# One row of 8 units is not split exactly in half.
rows = rng.random((5, 8)) < r
print("units kept in five rows of 8:", rows.sum(axis=1).tolist())

# Part B: PyTorch. p is the DROP probability, so r = 1 - p.
torch.manual_seed(0)
drop = torch.nn.Dropout(p=0.5)
x = torch.full((2, 8), 2.0)
drop.train()
y1 = drop(x)
y2 = drop(x)
print("train mode, call 1:", y1[0].tolist())
print("train mode, call 2:", y2[0].tolist())
big = drop(torch.full((1000, 1000), 2.0))
print("train mode, mean over 10^6 entries:", round(big.mean().item(), 4), " share zero:", round((big == 0).float().mean().item(), 4))
drop.eval()
print("eval mode:         ", drop(x)[0].tolist())
print("eval mode returns the input unchanged:", torch.equal(drop(x), x))
```
<!-- out:NN10-13 -->
```text
share kept: 0.500194   values of S: [0.0, 2.0]
mean of S*h: 2.0008   mean of (S*h)^2: 8.0031
units kept in five rows of 8: [3, 2, 1, 5, 5]
train mode, call 1: [0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 4.0]
train mode, call 2: [4.0, 4.0, 0.0, 0.0, 4.0, 0.0, 4.0, 0.0]
train mode, mean over 10^6 entries: 2.0008  share zero: 0.4998
eval mode:          [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
eval mode returns the input unchanged: True
```

- `M = rng.random(n) < r` draws `n` uniform numbers in `[0,1)` and compares each with `r`; the result is `True` with probability `r`. `S = M / r` turns `True`/`False` into `2.0`/`0.0`.
- The share kept is 0.500194, and the averages of `S·h` and `(S·h)²` are 2.0008 and 8.0031, against the exact 2 and 8. A million draws give about three correct digits; the error shrinks like one over the square root of the number of draws (lesson 058).
- `units kept in five rows of 8: [3, 2, 1, 5, 5]`: "drop half the units" does not mean exactly 4 of 8 in each row. Translation practice item 4 says this in words.
- `torch.nn.Dropout(p=0.5)` has drop probability 0.5. In training mode (`drop.train()`) these two calls on the same input give different masks, and kept entries become `2·2=4`. Over a million entries the mean is 2.0008 and the share of zeros 0.4998.
- After `drop.eval()` the output is the input: `torch.equal(drop(x), x)` is `True`. The PyTorch 2.15 page for `Dropout` says that the outputs are "scaled by a factor of 1/(1-p) during training" and that "during evaluation the module simply computes an identity function".

**Common mistake.** Leaving out the division by `r`, or forgetting evaluation mode.

<!-- run:NN10-14 -->
```python
import numpy as np

rng = np.random.default_rng(0)
r, h = 0.8, np.full(100_000, 2.0)
M = rng.random(h.shape) < r

print("mean activation the next layer sees, r = 0.8, h = 2:")
print("  inverted dropout, train (M h / r):  ", round(float((M * h / r).mean()), 4), "   eval (h):    ", float(h.mean()))
print("  no rescaling, train (M h):          ", round(float((M * h).mean()), 4), "   eval (h):    ", float(h.mean()))
print("  paper's convention, train (M h):    ", round(float((M * h).mean()), 4), "   eval (r h):  ", float((r * h).mean()))

# Forgetting evaluation mode: the same input can give different predictions across calls.
w = np.array([0.5, -1.0, 2.0, 1.5])
x = np.array([1.0, 2.0, 3.0, 4.0])
for call in range(3):
    mask = rng.random(4) < r
    print(f"  prediction with a mask, call {call + 1}: {float(w @ (x * mask / r)):.3f}")
print(f"  prediction in evaluation mode:       {float(w @ x):.3f}")
```
<!-- out:NN10-14 -->
```text
mean activation the next layer sees, r = 0.8, h = 2:
  inverted dropout, train (M h / r):   2.0046    eval (h):     2.0
  no rescaling, train (M h):           1.6037    eval (h):     2.0
  paper's convention, train (M h):     1.6037    eval (r h):   1.6
  prediction with a mask, call 1: 13.125
  prediction with a mask, call 2: 15.000
  prediction with a mask, call 3: 13.125
  prediction in evaluation mode:       10.500
```

With inverted dropout the next layer sees a mean of 2.0046 in training and 2.0 in evaluation: they match. Without the rescaling it sees 1.6037 in training and 2.0 in evaluation: the exact training expectation is `r·h=0.8·2=1.6`, while evaluation uses 2, which is 25 percent larger than that expectation (`(2−1.6)/1.6=0.25`). A retained training activation is already 2; a dropped one is 0. The paper's convention (no rescaling in training, multiply by `r` at evaluation) also matches: 1.6037 against 1.6. The second part shows the other mistake: in training mode one input gives 13.125, 15.000 and 13.125 on three calls, while the evaluation-mode prediction is 10.500. How to notice: repeated predictions can reveal active randomness, but equal answers do not establish evaluation mode. Calls 1 and 3 here both give 13.125. Check the mode explicitly: after `model.eval()`, each relevant dropout module's `training` flag must be `False`. The repair: call `model.eval()` before measuring and `model.train()` before the next update.

**Picture.**

![Two panels. Left: a 6 by 10 grid of mask values for retention 0.8; most cells are blue and labelled 1.25, a few are white and labelled 0, and each row is annotated with how many units were kept, from 6 of 10 to 9 of 10. Right: the running average of S times h for h equal to 2 over up to 2000 draws on a log axis, for r equal to 0.5 and 0.8; both start far from 2 and settle near the dotted line at 2.](../../figures/NN10_dropout_masks.png)

**Moving picture.** [Dropout masks and the patience rule](../../viz/pages/NN10_dropout_mask_and_patience.html) It follows eight activations with h = 2 through a mask with retention r = 0.5 and rescaling by 1/r, then averages fixed seeded masks. It also steps through the designed validation history 0.50, 0.40, 0.40, 0.45, 0.35: patience 2 stops at epoch 4 and selects epoch 2. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for retention, mask count, epoch and patience, and a rescaling switch, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the two dropout outcomes and the bad-check count at each epoch by hand first.

Look at the left panel first. Each cell is one entry of a mask `S` for 6 rows and 10 units at `r=0.8`. A blue cell labelled 1.25 is kept and multiplied by `1/0.8=1.25`; a white cell labelled 0 is dropped. The numbers on the right count the kept units per row: 9, 9, 8, 9, 6 and 9 out of 10. The expected count is 8, and no row has to hit it. The right panel shows the average of `S·h` for `h=2` as more masks are drawn (logarithmic horizontal axis). The solid line (`r=0.5`) starts at 0, jumps to 3 and wanders before settling near 2; the dashed line (`r=0.8`) wanders less. Conclude: one draw is never `h`, but the average over draws tends to `h`, which is the statement `E[H̃ | h]=h`. The smaller `r`, the larger the variance `h²(1−r)/r` and the slower the average settles.

**The experiment with dropout switched on alone.** Inverted dropout on both hidden banks, three retention values.

<!-- run:NN10-15 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


(Xt, yt), (Xv, yv), _ = make_task()
print("inverted dropout on both hidden banks; train and validation measured in evaluation mode")
print("r      train(eval mode)  train(one masked pass)  validation   gap")
for r in (1.0, 0.9, 0.8, 0.5):
    params, history = train("dropout", r) if r < 1 else train("none")
    t, train_loss, val_loss = history[-1]
    masked, _ = loss_and_grads(params, Xt, yt, r, np.random.default_rng(7))
    print(f"{r:<6g} {train_loss:.4f}            {masked:.4f}                  {val_loss:.4f}       {val_loss - train_loss:.4f}")
```
<!-- out:NN10-15 -->
```text
inverted dropout on both hidden banks; train and validation measured in evaluation mode
r      train(eval mode)  train(one masked pass)  validation   gap
1      0.0000            0.0000                  0.2016       0.2015
0.9    0.0193            0.0433                  0.0832       0.0639
0.8    0.0374            0.0463                  0.0700       0.0326
0.5    0.0548            0.0896                  0.0921       0.0373
```

- `train("dropout", r)` passes a mask generator with seed 100 to every training step, so each step draws a fresh mask for every unit of every row.
- "train(eval mode)" is the training loss with no mask: the predictor that will be used. "train(one masked pass)" draws one mask with a separate generator (seed 7) and computes the training loss in training mode. The masked value is higher (0.0463 against 0.0374 at `r=0.8`): the training-mode objective is a different function from the evaluation-mode loss, as section 5 explains.
- Validation falls from 0.2016 to 0.0832 (`r=0.9`), 0.0700 (`r=0.8`) and 0.0921 (`r=0.5`). The gap falls to 0.0639, 0.0326 and 0.0373.

**On another machine.** Only the `r = 1` row, the baseline run of NN10-03, differed on an aarch64 machine with the same NumPy version on 2026-12-08: it printed `1      0.0004            0.0004                  0.2032       0.2029` where the recording machine (x86_64, torch 2.15.0) printed the row above. The three dropout rows were identical to every digit. The reason for the one difference is explained after NN10-03; the conclusion, that each dropout rate cuts the validation loss from about 0.20 to below 0.10, holds on both.

**Why a researcher cares.** Dropout is the regularizer of the original Transformer: section 5.4 of the paper applies it to the output of each sub-layer before the residual addition and to the sums of embeddings and positional encodings, with `P_drop=0.1`, so `r=0.9` and `S∈{0,10/9}`. In this project, [`code/transformer.py`](../../../code/transformer.py) sets `dropout: float = 0.1` (line 34) and uses `nn.Dropout` in four places: on the attention weights (lines 65 to 68, with the comment that the paper text does not state it), inside the feed-forward block after the ReLU (lines 120 and 123), in `SublayerConnection` before the residual addition (lines 137 to 143), and after adding the positional encoding (lines 231 and 243). Every one of them is PyTorch's inverted dropout, active only in training mode. `code/03_train_tiny_gpt.py` calls `model.eval()` inside `val_loss` (line 129) and `model.train()` at the start of every step (line 138). [Chapter 10, section 10.6](../../../tutorial/10_training_and_inference.md#106-regularization-and-averaging) lists the dropout placements; Chapter 44, part (g), measures what happens when `eval()` or `train()` is forgotten.

## 5. Joint masks, linear scores and nonlinear outputs

For fixed vector h and independent coordinate masks, the covariance of H̃ is diagonal with entries `h_j²(1−r)/r`; different coordinates have zero covariance. If H is random and the entire current mask vector is independent of H, off-diagonal covariance of H̃ equals that of H under independent coordinate masks. Shared masks change the joint law even when every marginal mean and variance matches.

**Worked example 6: enumerate all four outcomes.** Let h=(2,−1),r=1/2. Independent bits 00,01,10,11 each have probability 1/4 and give H̃=(0,0),(0,−2),(4,0),(4,−2). Mean is (2,−1). Deviations are (−2,1),(−2,−1),(2,1),(2,−1); averaging squared deviations gives variances 4 and 1 and cross products averagezero. With w=(1,2), score `wᵀH̃` is 0,−4,4,0, hence meanzero and variance 8.

With a single shared bit, only(0,0) and(4,−2) occur, equally weighted. Cross covariance is−2. That same score is identicallyzero. Independent marginals cannot be inferred merely because an array has different columns.

### A special expected-loss identity, derived locally

Let h,w and target y be fixed, the score be linear, and coordinate masks independent with the above retention. Put T=wᵀH̃, μ=wᵀh. Expand `(T−y)²=((T−μ)+(μ−y))²`. The cross term has expectation zero because E[T−μ]=0. Thus

`E[(T−y)²/2]=[(wᵀh−y)²+(1−r)Σ_j w_j²h_j²/r]/2`.

The extra term depends on feature coordinates and their squares. Summing over fixed data rows preserves that dependence; ordinary equal-weight L 2 is not generally the same penalty. This algebra uses a linear score and squared loss. It does not cover a deep network whose nonlinear activations depend on earlier masks.

For example 6 and y=1, the deterministic loss is 1/2. The expected dropout loss is (1+8)/2=9/2. The four losses are 1/2,25/2,9/2,1/2. A dropout-trained expected objective need not equal the evaluation objective even when the score mean matches.

Differentiating the finite four-mask sum where differentiable gives

`∇_w E[loss]=(wᵀh−y)h+(1−r)(h²⊙w)/r`.

At these values it is (−2,1)+(4,2)=(2,3). Averaging four realized gradients gives the same result; using only the mean score would drop the variance term.

**Worked example 7: nonlinear counterexample.** Let h=1,r=1/2 and f(u)=ReLU(u−1/2). Training H̃ is 0 or 2, so f(H̃) is 0 or 3/2 and its mean is 3/4. Evaluation without the mask gives f(1)=1/2. Thus `E[f(H̃)]≠f(E[H̃])`. Even squaring already breaks the interchange: E[H̃²]=2 while E[H̃]²=1. A conditional first-moment identity does not guarantee a mean prediction or mean loss identity through nonlinear composition.

<div data-nn10-panel="masks"></div>

### Step by step: joint masks, the expected loss of a linear score, and what a nonlinearity does to the mean

This part enumerates worked example 6 under both joint laws, slows down the derivation of the expected-loss identity and its gradient, redoes worked example 7, and then measures the same effect in the trained dropout network of the running experiment.

**A note on the original text.** Several words in this section run together in the original: "averagezero", "meanzero", "only(0,0) and(4,−2)", "identicallyzero", "is−2", and "L 2" for L2. They are typing faults, not mathematical ones; read them as "average zero", "mean zero", "only (0,0) and (4,−2)", "identically zero", "is −2" and "L2". Every number in the section is confirmed below.

**Say it aloud.**

- "Independent coordinate masks": each unit has its own coin, and knowing one coin tells you nothing about another. "A shared mask": one coin decides several units together.
- `Cov(H̃₁,H̃₂)=E[(H̃₁−E[H̃₁])(H̃₂−E[H̃₂])]`: "the covariance of H tilde one and H tilde two is the expected product of their deviations from their means". By meaning: "do the two move together (positive), oppositely (negative), or neither on average (zero)?"
- `T=wᵀH̃`: "T equals w transpose H tilde", the score `w₁H̃₁+w₂H̃₂`. `μ=wᵀh` is the score with no mask.
- `E[(T−y)²/2]=[(wᵀh−y)²+(1−r)Σ_jw_j²h_j²/r]/2`: "the expected half squared error equals one half of, the squared error of the unmasked score plus one minus r over r times the sum of w j squared h j squared". By meaning: "the dropout objective is the ordinary loss plus an extra charge that grows with each weight times its own feature value, squared".
- `E[f(H̃)]≠f(E[H̃])`: "the expected value of f of H tilde is not f of the expected value of H tilde".

**How to think about it.**

1. What object is being described? A finite law on vectors: a list of outcomes with probabilities. Means and variances of each coordinate are its **marginal** summaries; covariances describe the **joint** law.
2. What can two laws share and still differ? All marginal means and variances. Worked example 6 shows two laws with the same marginals and different covariances, and so different score variances.
3. Which hypotheses does the expected-loss identity use? A fixed `h`, `w` and `y`; a linear score; the squared loss; independent coordinate masks with retention `r`. The identity is a statement about a single linear layer. It does not describe a deep network, where later activations are nonlinear functions of earlier masks.
4. What is the smallest counterexample to "dropout leaves predictions unchanged on average"? One unit through `f(u)=ReLU(u−1/2)`: worked example 7.

**By hand, every step.** Worked example 6: `h=(2,−1)`, `r=1/2`, `w=(1,2)`.

1. Multipliers are 0 or 2. Independent bits `00, 01, 10, 11`, each with probability `1/2·1/2=1/4`, give `H̃=(0,0)`, `(0,−2)`, `(4,0)`, `(4,−2)`.
2. Mean: first coordinate `(0+0+4+4)/4=2`; second `(0−2+0−2)/4=−1`. So `(2,−1)=h`.
3. Deviations from the mean: `(−2,1)`, `(−2,−1)`, `(2,1)`, `(2,−1)`.
4. Variances: `(4+4+4+4)/4=4` and `(1+1+1+1)/4=1`. Check with `h_j²(1−r)/r`: `4·1=4` and `1·1=1`.
5. Covariance: the products of deviations are `−2`, `2`, `2`, `−2`; their average is 0.
6. Scores `w₁H̃₁+w₂H̃₂`: `0+0=0`; `0−4=−4`; `4+0=4`; `4−4=0`. Mean 0; variance `(0+16+16+0)/4=8`.
7. One shared bit: outcomes `(0,0)` and `(4,−2)`, each with probability 1/2. Mean `(2,−1)`, variances 4 and 1: the marginals are unchanged.
8. Deviations `(−2,1)` and `(2,−1)`; products `−2` and `−2`; covariance −2.
9. Scores `0` and `4−4=0`: the score is identically zero, variance 0 instead of 8.

The expected-loss identity, slowly. To show: for fixed `h,w,y`, a linear score and independent masks, `E[(T−y)²/2]` equals the displayed formula.

10. Write `T−y=(T−μ)+(μ−y)`. (Add and subtract `μ`.)
11. Square: `(T−y)²=(T−μ)²+2(T−μ)(μ−y)+(μ−y)²`. (`(p+q)²=p²+2pq+q²`.)
12. Take expectations term by term (expectation is linear). `μ−y` is a fixed number, so `E[2(T−μ)(μ−y)]=2(μ−y)E[T−μ]`.
13. `E[T]=Σ_jw_jE[H̃_j]=Σ_jw_jh_j=μ`, using `E[H̃_j]=h_j` from section 4. So `E[T−μ]=0` and the cross term vanishes.
14. `E[(T−μ)²]=Var(T)`. For independent coordinates, the variance of a weighted sum is the sum of the weighted variances: `Var(T)=Σ_jw_j²Var(H̃_j)=Σ_jw_j²h_j²(1−r)/r`. (Lesson 055; this is where independence is used. With the shared bit of step 9 the covariance term `2w₁w₂Cov` is not zero.)
15. So `E[(T−y)²]=Var(T)+(μ−y)²`, and halving gives the formula.
16. Numbers, `y=1`: `μ=2−2=0`. `(μ−y)²=1`. `Σ_jw_j²h_j²=1·4+4·1=8`, and `(1−r)/r=1`. So `E[loss]=(1+8)/2=9/2`.
17. Check by enumeration: the four losses are `(0−1)²/2=1/2`, `(−4−1)²/2=25/2`, `(4−1)²/2=9/2`, `(0−1)²/2=1/2`. Their average is `(1/2+25/2+9/2+1/2)/4=18/4=9/2`.
18. The deterministic loss (no mask) is `(0−1)²/2=1/2`. The training objective's mean is 9 times the evaluation loss here although the mean score is the same.

The gradient.

19. Differentiate the formula with respect to `w_j`: `∂/∂w_j[(μ−y)²/2]=(μ−y)h_j` (chain rule, `∂μ/∂w_j=h_j`); `∂/∂w_j[(1−r)w_j²h_j²/(2r)]=(1−r)w_jh_j²/r`.
20. At the numbers: `(μ−y)h=(−1)(2,−1)=(−2,1)`; `(1−r)/r·h²⊙w=(4·1, 1·2)=(4,2)`; sum `(2,3)`.
21. Check by averaging the four realized gradients `(T−y)H̃`: the snippet prints `(2,3)`.

**In Python, line by line.**

<!-- run:NN10-16 -->
```python
from fractions import Fraction as F
from itertools import product

h, w, r = (F(2), F(-1)), (F(1), F(2)), F(1, 2)


def summarize(outcomes, label):
    """outcomes: list of (probability, H~ vector)."""
    mean = [sum(p * x[j] for p, x in outcomes) for j in range(2)]
    var = [sum(p * (x[j] - mean[j]) ** 2 for p, x in outcomes) for j in range(2)]
    cov = sum(p * (x[0] - mean[0]) * (x[1] - mean[1]) for p, x in outcomes)
    scores = [(p, w[0] * x[0] + w[1] * x[1]) for p, x in outcomes]
    s_mean = sum(p * s for p, s in scores)
    s_var = sum(p * (s - s_mean) ** 2 for p, s in scores)
    print(label)
    for p, x in outcomes:
        print(f"   prob {p}: H~ = ({x[0]}, {x[1]}), score w.H~ = {w[0] * x[0] + w[1] * x[1]}")
    print(f"   mean ({mean[0]}, {mean[1]}), variances ({var[0]}, {var[1]}), covariance {cov}, "
          f"score mean {s_mean}, score variance {s_var}")


independent = [(F(1, 4), tuple(m * hj / r for m, hj in zip(bits, h))) for bits in product((0, 1), repeat=2)]
summarize(independent, "independent bits 00, 01, 10, 11")
shared = [(F(1, 2), tuple(m * hj / r for hj in h)) for m in (0, 1)]
summarize(shared, "one shared bit")
```
<!-- out:NN10-16 -->
```text
independent bits 00, 01, 10, 11
   prob 1/4: H~ = (0, 0), score w.H~ = 0
   prob 1/4: H~ = (0, -2), score w.H~ = -4
   prob 1/4: H~ = (4, 0), score w.H~ = 4
   prob 1/4: H~ = (4, -2), score w.H~ = 0
   mean (2, -1), variances (4, 1), covariance 0, score mean 0, score variance 8
one shared bit
   prob 1/2: H~ = (0, 0), score w.H~ = 0
   prob 1/2: H~ = (4, -2), score w.H~ = 0
   mean (2, -1), variances (4, 1), covariance -2, score mean 0, score variance 0
```

- `product((0, 1), repeat=2)` lists the four bit pairs `(0,0), (0,1), (1,0), (1,1)`. Each gives `H̃_j=m·h_j/r`.
- `summarize` computes the weighted mean, variances, covariance and the score's mean and variance from the list of `(probability, outcome)` pairs, exactly as steps 2 to 6.
- The independent law prints covariance 0 and score variance 8; the shared law prints covariance −2 and score variance 0, with the same means and variances.

<!-- run:NN10-17 -->
```python
from fractions import Fraction as F
from itertools import product

h, w, r, y = (F(2), F(-1)), (F(1), F(2)), F(1, 2), F(1)
masks = list(product((0, 1), repeat=2))                       # four outcomes, probability 1/4 each

losses, grads = [], []
for bits in masks:
    Ht = [m * hj / r for m, hj in zip(bits, h)]
    T = w[0] * Ht[0] + w[1] * Ht[1]
    losses.append((T - y) ** 2 / 2)
    grads.append([(T - y) * Ht[j] for j in range(2)])         # d/dw_j of (T - y)^2 / 2
print("four losses:", [str(x) for x in losses])
print("expected loss (average of four):", sum(losses) / 4)

mu = w[0] * h[0] + w[1] * h[1]
extra = (1 - r) / r * sum(w[j] ** 2 * h[j] ** 2 for j in range(2))
print("formula [(w.h - y)^2 + (1-r)/r * sum w_j^2 h_j^2] / 2 =", ((mu - y) ** 2 + extra) / 2)
print("deterministic loss with no mask (w.h - y)^2 / 2 =", (mu - y) ** 2 / 2)

avg_grad = [sum(g[j] for g in grads) / 4 for j in range(2)]
formula = [(mu - y) * h[j] + (1 - r) / r * h[j] ** 2 * w[j] for j in range(2)]
print("average of the four gradients:", [str(x) for x in avg_grad])
print("formula (w.h - y) h + (1-r)/r h^2 w:", [str(x) for x in formula])
print("mistake, gradient of the mean-score loss (w.h - y) h:", [str((mu - y) * h[j]) for j in range(2)])
```
<!-- out:NN10-17 -->
```text
four losses: ['1/2', '25/2', '9/2', '1/2']
expected loss (average of four): 9/2
formula [(w.h - y)^2 + (1-r)/r * sum w_j^2 h_j^2] / 2 = 9/2
deterministic loss with no mask (w.h - y)^2 / 2 = 1/2
average of the four gradients: ['2', '3']
formula (w.h - y) h + (1-r)/r h^2 w: ['2', '3']
mistake, gradient of the mean-score loss (w.h - y) h: ['-2', '1']
```

- `losses` and `grads` hold the four realized losses and gradients. `(T - y) * Ht[j]` is the derivative of `(T−y)²/2` with respect to `w_j`, because `∂T/∂w_j=H̃_j`.
- The average loss and the formula both print `9/2`; the average gradient and the formula both print `[2, 3]`.
- The last line is the mistake: differentiating the loss of the mean score gives `[-2, 1]` and leaves out the `(4,2)` that the mask's variance contributes.

**Common mistake.** Computing the training objective of dropout as the loss of the average score. The output above gives the wrong gradient `(−2,1)` against the correct `(2,3)`; its first coordinate even has the wrong sign. How to notice: average the realized losses or gradients over all masks (or many sampled masks) and compare. The repair: the expected loss is an average of losses, not a loss of an average.

Worked example 7 by hand: `h=1`, `r=1/2`, `f(u)=ReLU(u−1/2)=max(u−1/2, 0)`.

22. `H̃` is 0 or 2, each with probability 1/2.
23. `f(0)=max(−1/2,0)=0`; `f(2)=max(3/2,0)=3/2`.
24. `E[f(H̃)]=(0+3/2)/2=3/4`.
25. Evaluation uses `H̃=E[H̃]=1`: `f(1)=1/2`.
26. `3/4≠1/2`. The same with squaring: `E[H̃²]=(0+4)/2=2`, but `E[H̃]²=1`.

**In Python, line by line: the same effect in the trained network.** Part A repeats worked example 7. Part B takes the network trained with dropout `r=0.5` and compares, at three inputs, the evaluation-mode prediction with the average of 20000 masked predictions.

<!-- run:NN10-18 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


# Part A: worked example 7 by enumeration. h = 1, r = 1/2, f(u) = ReLU(u - 1/2).
f = lambda u: max(u - 0.5, 0.0)
values = [0.0, 2.0]                                  # H~ = S h, equally likely
print("E[f(H~)] =", sum(f(u) for u in values) / 2, "  f(E[H~]) =", f(sum(values) / 2))
print("E[H~^2] =", sum(u * u for u in values) / 2, "  E[H~]^2 =", (sum(values) / 2) ** 2)

# Part B: the trained network of this layer, dropout r = 0.5. Average many masked predictions
# at one input and compare with the single evaluation-mode prediction.
params, _ = train("dropout", 0.5)
rng = np.random.default_rng(1)
n = 20000
print("x       eval-mode   mean of", n, "masked   difference   standard error of the mean")
for x in (-0.9, 0.0, 0.5):
    X = np.full((n, 1), x)
    H = X
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        H = A * (rng.random(A.shape) < 0.5) / 0.5
    masked = H @ params[-2] + params[-1]
    H = np.array([[x]])
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        H = np.tanh(H @ W + b)
    evaluation = float((H @ params[-2] + params[-1])[0, 0])
    se = masked.std() / np.sqrt(n)
    print(f"{x:+.1f}    {evaluation:+.4f}     {masked.mean():+.4f}                {masked.mean() - evaluation:+.4f}      {se:.4f}")
```
<!-- out:NN10-18 -->
```text
E[f(H~)] = 0.75   f(E[H~]) = 0.5
E[H~^2] = 2.0   E[H~]^2 = 1.0
x       eval-mode   mean of 20000 masked   difference   standard error of the mean
-0.9    -0.5164     -0.5218                -0.0054      0.0016
+0.0    -0.0538     -0.0459                +0.0079      0.0011
+0.5    +0.7522     +0.7407                -0.0116      0.0013
```

- Part A prints `0.75` against `0.5`, and `2.0` against `1.0`.
- In Part B, `X = np.full((n, 1), x)` repeats one input 20000 times, so one forward pass draws 20000 independent masks per unit.
- The masked loop multiplies each bank's output by a fresh `(rng.random(A.shape) < 0.5) / 0.5`; the evaluation loop uses no mask.
- `se = masked.std() / np.sqrt(n)` is the **standard error** of the average: the typical size of its sampling error (lesson 058).
- The differences are −0.0054, +0.0079 and −0.0116, and the standard errors 0.0016, 0.0011 and 0.0013. From these rounded numbers the differences are about 3.4, 7.2 and 8.9 estimated standard errors. That is evidence that the mean predictions differ; finite sampling alone cannot rule out a chance fluctuation. The evaluation-mode network is not the average of the masked networks, although every single mask has mean 1. The differences are small compared with the predictions themselves here; on another network they need not be.

**Picture.**

![Two panels. Left: the plane of masked activations; four open circles at (0,0), (0,-2), (4,0) and (4,-2) for independent bits, crosses at (0,0) and (4,-2) for one shared bit, a star at the common mean (2,-1), and a dotted line through the points where the score is zero. Right: the graph of ReLU(u minus 1/2), the training outcomes at u equal to 0 and 2, their average 3/4 marked with a square above u equal to 1, and the evaluation value 1/2 marked with a diamond below it.](../../figures/NN10_masks_and_nonlinearity.png)

Look at the left panel first. Each point is one possible `H̃=(H̃₁,H̃₂)` for `h=(2,−1)`, `r=1/2`. The four open circles are the independent law; the two crosses are the shared law; both have the mean marked by the star. The dotted line holds the points where the score `H̃₁+2H̃₂` is zero. Both crosses lie on it, so under the shared law the score never varies; two of the four circles lie off it, with scores −4 and 4. The right panel shows `f(u)=ReLU(u−1/2)`. The two circles are the training outcomes `f(0)=0` and `f(2)=3/2`; the square halfway between them is their mean, 3/4; the diamond on the curve is the evaluation value `f(1)=1/2`. Because the graph bends, the midpoint of the chord lies above the curve. Conclude: equal means at the input of a nonlinearity do not give equal means at its output.

**Why a researcher cares.** The Transformer applies dropout before a residual addition and a layer normalization. For fixed `x` and `F(x)`, residual addition preserves the mean: `E[x+S⊙F(x)]=x+E[S]⊙F(x)=x+F(x)`. The following normalization is nonlinear and can break the output identity (Problem 7 enumerates a numerical LayerNorm example): `code/transformer.py` line 143 computes `self.norm(x + self.dropout(sublayer(x)))`. So the network used for evaluation is an approximation to the average of the masked networks, not the average itself; the dropout paper calls its test-time rule an "approximate averaging method". The expected-loss identity also explains a common statement, that dropout acts like a penalty: for a linear model with squared loss it is exactly a penalty, `(1−r)/(2r)·Σ_jw_j²h_j²`, which weighs each weight by its own feature's square, unlike equal-weight L2. [Chapter 10, section 10.6](../../../tutorial/10_training_and_inference.md#106-regularization-and-averaging) and section 5.4 of [the annotated paper](../../../tutorial/21_the_annotated_paper.md) list where the Transformer drops units.

## 6. Cache and reverse the same mask through every layer

For row-batched dense layers, H̃_0=X when inputs are not dropped. Layer l computes

`Z_l=H̃_(l−1)W_l+b_l`, `H_l=φ_l(Z_l)`, `H̃_l=H_l⊙S_l`.

For hidden layers l=1,…,D, W_l has shape (n_(l−1),n_l); bias b_l has shape (n_l), broadcast over samples. Masks S_l have shape (B,n_l). The output bank computes O=H̃_D W_out+b_out, with W_out shape (n_D,C) and b_out shape (C). Logits and biases are not dropped in this local proposed placement. Other placements define another model and must be declared.

Output reverse starts from stable categorical `dO=(P−Y)/B`: Y_ij=1 when sample i's observed class is j, and zero otherwise; P contains the row probabilities and B is the actual batch size. Compute dW_out=H̃_DᵀdO, db_out=Σ_i dO[i,:], and dH̃_D=dO W_outᵀ. Then for hidden layers l=D,…,1 in reverse order:

`dH_l=dH̃_l⊙S_l`,
`dZ_l=dH_l⊙φ′_l(Z_l)`,
`dW_l=H̃_(l−1)ᵀdZ_l`,
`db_l=Σ_i dZ_l[i,:]`,
`dH̃_(l−1)=dZ_l W_lᵀ`.

All weights are from the same old state. Add λa⊙θ once after flattening data gradients if the chosen objective includes the penalty. A dropped hidden coordinate has zero local reverse contribution for that realization; another sample can still use its shared incoming/outgoing parameters.

The realized mask is fixed in this pathwise derivative. Bernoulli sampling is not a differentiable function of a Boolean bit, and this reverse does not differentiate the retention probability. A finite sum over masks and derivatives may be interchanged on a domain where each term is differentiable; a ReLU kink still requires the locally chosen zero-slope convention rather than a fictitious classical derivative.

**Fixed array continuation of example 7.** Set H=[[2,−1],[1,3]], r=1/2, M=[[1,0],[0,1]]. S=[[2,0],[0,2]], so H̃=[[4,0],[0,6]]. For upstream dH̃=[[1,2],[3,4]], reverse dH=[[2,0],[0,8]]. The multiplier belongs in the cache; drawing a fresh one in reverse changes the derivative.

For an audit, hold one realized mask fixed across base/plus/minus losses. Inspect ReLU branch margins so perturbed paths do not cross a kink. In a designed scalar example ℓ(θ,M)=(Mθ/r)²/2 at θ=1,r=1/2, M=1 gives derivative 4. Using M=1 for the plus loss and M=0 for the minus loss yields secant `(1+h)²/h`, which is 10,002.0001 at h=10⁻⁴; it is not a derivative estimate of the fixed-mask function. Resetting a seed does not establish identical masks if stream-consumption order differs.

### Read the actual Transformer primitives

[Notebook 04](../../documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb) shows `dropout_forward` returning y and multiplier and `dropout_backward` multiplying by that stored multiplier. Its `rate` is drop probability d, so our retention is 1−rate. Evaluation and zero rate return a copy with identity multiplier; nonzero training mode needs an explicit Generator. [Notebook 08](../../documents/03_transformer/notebooks/08_adam_schedule_dropout_and_resume.ipynb) teaches optimizer and generator continuation. Its Transformer placements and residual/normalization interactions are specific to that notebook model.

Frozen NN09 forward/reverse (not included in public edition) has no mask/generator/mode arguments and cannot already run the proposed equations. A later extension needs owned cache/state validation and a repeated-hidden fixed fixture; there is no executable NN10 dropout-enabled dense-trainer API yet.

A future transaction would preview cloned sampler, optimizer and mask-generator states; retain its computed observations; commit the complete candidate; then replace live state once. A precommit failure must not secretly advance live RNG state. Full current generator states, mask placement/rates/mode, realized masks, layout/version and ordinary optimizer/sampler state all belong to exact continuation. Evaluation must consume zero training masks.

<div data-nn10-panel="reverse"></div>

### Step by step: one stored mask, used forward and backward, and a gradient check that holds it fixed

**Which loss is being differentiated?** Section 6's categorical formula returns to classification (NN09, section 2). For logits `O` of shape `(B,C)`, `P_ij=exp(O_ij)/Σ_k exp(O_ik)` is the row softmax; compute it with the stable centered form taught there. `Y` is the one-hot target array. The mean categorical cross-entropy is `L=−(1/B)Σ_iΣ_j Y_ij log P_ij`; differentiating it gives `dO=(P−Y)/B`. Read this as "probability minus target, divided by the actual row count". The running regression experiment and the check below instead use half-MSE and `dO=(O−y)/B`. The hidden-layer mask reversal is the same in either case.

This part reads the layer equations with the mask aloud, redoes the fixed-array example, builds a one-bank network with dropout whose reverse pass reads the cached mask, audits it with a centred difference that holds the mask fixed, and repeats the chapter's designed scalar where a changed mask produces a nonsense slope. It ends with PyTorch: autograd reuses the forward mask, and a seed fixes a mask only if the random stream is consumed in the same order.

**Say it aloud.**

- `H̃_l=H_l⊙S_l`: "H tilde l equals H l entrywise times S l". By meaning: "the values bank l passes on are its activations with the dropped entries set to zero and the kept entries scaled by one over r".
- `Z_l=H̃_(l−1)W_l+b_l`: the next bank reads the masked values, not `H_(l−1)`.
- `dH_l=dH̃_l⊙S_l`: "d H l equals d H tilde l entrywise times S l". By meaning: "the loss's sensitivity to an activation is the sensitivity to the masked value times the same multiplier used forward". Do not say "times a new mask": the multiplier is the cached one.
- `dZ_l=dH_l⊙φ′_l(Z_l)`: "d Z l equals d H l entrywise times phi prime l of Z l", the activation's slope at the cached preactivation.
- "Pathwise derivative": the derivative of the loss for one fixed realized mask. The mask is treated as a constant of that forward pass.

**How to think about it.**

1. What is fixed during one forward and reverse pass? The parameters and the realized masks. The function being differentiated is "the loss with these masks", a smooth function of the parameters where tanh is used.
2. Where is the multiplier needed? Forward, to compute `H̃`; reverse, to compute `dH`. Both must use the same array, so it belongs in the cache, beside `H` and `A`.
3. Does a dropped unit get a gradient? Its local reverse contribution for that row is zero (`S=0`). Its weights still get gradient from the other rows in which it was kept, because the weights are shared across rows.
4. What would break it? Drawing a fresh mask in the reverse pass; drawing different masks for the plus and minus losses of a centred difference; resetting a seed but consuming the random stream in a different order.
5. What does the chapter NOT claim? That this reverse pass learns `r`. It treats `r` as fixed and computes parameter and activation derivatives. If `r` varies while the sampled bit stays fixed, the factor `1/r` does have a derivative. Differentiating the expected loss also requires the changing probabilities of the mask outcomes, which this reverse pass does not include.

**By hand, every step.** Varying retention is a different derivative. Use the section's scalar loss, now written `ℓ(θ,M,r)=M²θ²/(2r²)` with `0<r<1`.

1. Hold `M` and `θ` fixed. The power rule gives `∂ℓ/∂r=−M²θ²/r³`, because the derivative of `r⁻²` is `−2r⁻³`.
2. Set `M=θ=1`, `r=1/2`: `−1/(1/2)³=−8`. For `M=0`, the derivative is zero.
3. Average those fixed-bit derivatives with probabilities `1/2,1/2`: `(0−8)/2=−4`.
4. Instead average the loss first: `E[ℓ]=(1−r)·0+r·θ²/(2r²)=θ²/(2r)`. Differentiate this function: `dE[ℓ]/dr=−θ²/(2r²)=−2` at the same values.
5. The product rule explains the gap. Differentiating `r·ℓ(1,r)+(1−r)·ℓ(0,r)` gives the mean fixed-bit derivative plus `ℓ(1,r)−ℓ(0,r)`. Here that extra term is `2−0=2`, and `−4+2=−2`.

**Say it aloud.** "A derivative with the bit fixed exists. To differentiate the average, I must also differentiate the probabilities."

**In Python, line by line.** Exact fractions check both routes.

<!-- run:NN10-28 -->
```python
from fractions import Fraction as F

r, theta = F(1, 2), F(1)
fixed_derivatives = [-F(M) ** 2 * theta ** 2 / r ** 3 for M in (0, 1)]
mean_fixed = (1 - r) * fixed_derivatives[0] + r * fixed_derivatives[1]
losses = [(F(M) * theta / r) ** 2 / 2 for M in (0, 1)]
probability_term = losses[1] - losses[0]  # d(r)/dr = 1; d(1-r)/dr = -1
expected_derivative = -theta ** 2 / (2 * r ** 2)
print("fixed-bit derivatives M=0, M=1:", [str(d) for d in fixed_derivatives])
print("mean fixed-bit derivative:", mean_fixed)
print("term from changing mask probabilities:", probability_term)
print("derivative of expected loss:", expected_derivative)
print("two terms agree with direct derivative:", mean_fixed + probability_term == expected_derivative)
```
<!-- out:NN10-28 -->
```text
fixed-bit derivatives M=0, M=1: ['0', '-8']
mean fixed-bit derivative: -4
term from changing mask probabilities: 2
derivative of expected loss: -2
two terms agree with direct derivative: True
```

- `fixed_derivatives` applies the power rule separately to bits 0 and 1; `mean_fixed` weights the results by their probabilities.
- `losses` stores the two realized losses. `probability_term` accounts for how their probabilities change with `r`.
- `expected_derivative` differentiates the averaged formula directly. The final comparison checks the product-rule sum by that separate route.

**By hand, every step.** The fixed-array continuation.

1. `M=[[1,0],[0,1]]`, `r=1/2`, so `S=M/r=[[2,0],[0,2]]`. (Divide each entry by 1/2.)
2. `H̃=H⊙S`: `2·2=4`, `−1·0=0`, `1·0=0`, `3·2=6`. So `H̃=[[4,0],[0,6]]`.
3. `dH=dH̃⊙S`: `1·2=2`, `2·0=0`, `3·0=0`, `4·2=8`. So `dH=[[2,0],[0,8]]`.
4. Check by the meaning of `dH`. Entry `(1,1)`: `H̃₁₁=2H₁₁`, so a change of `H₁₁` by `δ` changes `H̃₁₁` by `2δ` and the loss by `dH̃₁₁·2δ=2δ`. Entry `(1,2)` is dropped: changing `H₁₂` changes nothing downstream, so `dH₁₂=0`. Both match step 3.

The designed scalar `ℓ(θ,M)=(Mθ/r)²/2` at `θ=1`, `r=1/2`.

5. With `M=1`: `ℓ=(2θ)²/2=2θ²`, whose derivative is `4θ=4` at `θ=1`.
6. A centred difference with the same mask: `(2(1+h)²−2(1−h)²)/(2h)=(2·4h)/(2h)=4`. (Expand both squares; the `1` and `h²` terms cancel.)
7. With `M=1` for the plus loss and `M=0` for the minus loss: `(2(1+h)²−0)/(2h)=(1+h)²/h`.
8. At `h=10⁻⁴`: `(1.0001)²=1.00020001`, divided by `10⁻⁴` gives `10002.0001`. At `h=10⁻²`: `1.0201/0.01=102.01`. The "slope" grows as `h` shrinks: it estimates nothing.

**In Python, line by line.**

<!-- run:NN10-19 -->
```python
import numpy as np

# Part A: the chapter's fixed arrays.
H = np.array([[2.0, -1.0], [1.0, 3.0]])
M = np.array([[1, 0], [0, 1]])
r = 0.5
S = M / r
H_tilde = H * S
dH_tilde = np.array([[1.0, 2.0], [3.0, 4.0]])
dH = dH_tilde * S                                   # reverse uses the SAME stored multiplier
print("S =", S.tolist(), "  H~ =", H_tilde.tolist(), "  dH =", dH.tolist())

# Part B: one tanh bank with dropout, then a linear output; loss = half mean squared error.
rng = np.random.default_rng(0)
X, y = rng.standard_normal((4, 3)), rng.standard_normal((4, 1))
W1, W2 = rng.standard_normal((3, 5)), rng.standard_normal((5, 1))


def loss(W1, S):
    A = np.tanh(X @ W1)
    O = (A * S) @ W2
    return float(((O - y) ** 2).mean() / 2)


S_stored = (rng.random((4, 5)) < r) / r              # drawn once in the forward pass, kept in the cache
A = np.tanh(X @ W1)
dO = ((A * S_stored) @ W2 - y) / len(y)
dA = (dO @ W2.T) * S_stored                          # dH = dH~ * S
dW1 = X.T @ (dA * (1 - A ** 2))                      # tanh slope 1 - A^2

h = 1e-6
E = np.zeros_like(W1); E[0, 0] = 1.0
fixed = (loss(W1 + h * E, S_stored) - loss(W1 - h * E, S_stored)) / (2 * h)
fresh = (loss(W1 + h * E, (rng.random((4, 5)) < r) / r) - loss(W1 - h * E, (rng.random((4, 5)) < r) / r)) / (2 * h)
print(f"reverse dW1[0,0] = {dW1[0, 0]:+.8f}")
print(f"centred difference, same stored mask:   {fixed:+.8f}")
print(f"centred difference, a fresh mask each:  {fresh:+.8f}")

# Part C: the chapter's designed scalar, loss(theta, M) = (M theta / r)^2 / 2 at theta = 1.
loss_s = lambda theta, M: (M * theta / r) ** 2 / 2
for step in (1e-2, 1e-4):
    same = (loss_s(1 + step, 1) - loss_s(1 - step, 1)) / (2 * step)
    mixed = (loss_s(1 + step, 1) - loss_s(1 - step, 0)) / (2 * step)
    print(f"h = {step:g}: same mask {same:.6f}   M=1 plus, M=0 minus {mixed:.4f}   (1+h)^2/h = {(1 + step) ** 2 / step:.4f}")
```
<!-- out:NN10-19 -->
```text
S = [[2.0, 0.0], [0.0, 2.0]]   H~ = [[4.0, -0.0], [0.0, 6.0]]   dH = [[2.0, 0.0], [0.0, 8.0]]
reverse dW1[0,0] = -0.14072334
centred difference, same stored mask:   -0.14072334
centred difference, a fresh mask each:  -118369.39835965
h = 0.01: same mask 4.000000   M=1 plus, M=0 minus 102.0100   (1+h)^2/h = 102.0100
h = 0.0001: same mask 4.000000   M=1 plus, M=0 minus 10002.0001   (1+h)^2/h = 10002.0001
```

- Part A repeats steps 1 to 3. The printed `-0.0` in `H~` is `−1·0.0`: floating-point numbers carry a sign even at zero (IEEE 754). It compares equal to `0.0` and changes no later result here.
- Part B builds a one-bank network: `X` has shape `(4,3)`, `W1` `(3,5)`, `W2` `(5,1)`. `loss(W1, S)` computes the half mean squared error with a given multiplier `S`.
- `S_stored` is drawn once, as a forward pass would. The next three lines are the reverse pass: `dO`, then `dA = (dO @ W2.T) * S_stored` (the stored multiplier), then `dW1 = X.T @ (dA * (1 - A ** 2))`.
- The centred difference with `S_stored` in both losses prints `-0.14072334`, equal to the reverse value to eight decimals. With a fresh mask in each loss it prints `-118369.39835965`: two different functions were subtracted, and the difference was divided by `2·10⁻⁶`.
- Part C prints the designed scalar: 4.000000 with the same mask, and 102.0100 and 10002.0001 with mixed masks, equal to `(1+h)²/h`.

**Common mistake.** Auditing a dropout layer with a centred difference while the layer is in training mode, so that each loss evaluation draws its own mask. The output above is what that produces: a number of size `10⁵` against a true derivative of size `10⁻¹`. How to notice: run the same loss evaluation twice at the same parameters; if the values differ, a mask is being redrawn. The repair: draw the mask once, pass it explicitly to every loss evaluation of the audit (or put the layer in evaluation mode to audit the rest of the network), and keep every perturbed path away from activation kinks.

**In Python, line by line: PyTorch.**

<!-- run:NN10-20 -->
```python
import torch

drop = torch.nn.Dropout(p=0.5)             # drop probability 0.5, so r = 0.5 and kept entries x 2

# Part A: autograd reuses the forward mask.
torch.manual_seed(0)
x = torch.ones(8, requires_grad=True)
out = drop(x)
out.sum().backward()                        # d(sum)/dx_j = S_j, the stored multiplier
print("forward output:", out.tolist())
print("gradient:      ", x.grad.tolist())
print("gradient equals the forward multiplier:", torch.equal(x.grad, out.detach()))

# Part B: the same seed gives the same mask only if the random stream is consumed in the same order.
torch.manual_seed(0)
first = drop(torch.ones(8))
torch.manual_seed(0)
_ = torch.rand(1)                           # one extra draw, for example an evaluation batch
second = drop(torch.ones(8))
torch.manual_seed(0)
third = drop(torch.ones(8))
print("seed 0:              ", first.tolist())
print("seed 0 + extra draw: ", second.tolist())
print("seed 0 again:        ", third.tolist())
```
<!-- out:NN10-20 -->
```text
forward output: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
gradient:       [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
gradient equals the forward multiplier: True
seed 0:               [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
seed 0 + extra draw:  [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
seed 0 again:         [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
```

- `out = drop(x)` in training mode (a new `nn.Dropout` is in training mode) zeroes some entries and multiplies the rest by 2.
- `out.sum().backward()` computes the derivative of the sum with respect to `x`. The derivative of `x_j·S_j` with respect to `x_j` is `S_j`, so `x.grad` must equal the forward multiplier. The printed gradient equals the forward output (here `x` is all ones, so the output is the multiplier), and `torch.equal` confirms it. Autograd stored the mask in the forward pass and reused it.
- Part B resets the seed three times. Seed 0 alone gives the mask `[0, 0, 2, 0, 0, 0, 2, 2]`, and again the third time. One extra draw (`torch.rand(1)`) between the reset and the dropout call gives a different mask, `[2, 2, 2, 2, 2, 2, 2, 2]`. The seed fixes the start of the stream, not which call receives which numbers.

**Why a researcher cares.** The project's NumPy reconstruction of the Transformer does exactly what this part derives. In [`reference.py`](../../documents/03_transformer/notebooks/reference.py), `dropout_forward` (lines 308 to 317) returns both the output and the multiplier `(rng.random(x.shape)>=rate)/(1-rate)`, demands an explicit generator in training mode, and returns a copy with multiplier 1 in evaluation mode or at rate 0; `dropout_backward` (lines 320 to 322) is one line, `dy*multiplier`, with the docstring "Reuse the exact forward mask; drawing another one changes the derivative." Part B matters for continuation. In `code/03_train_tiny_gpt.py`, `batch` draws indices with `torch.randint` on CPU (line 112), then moves the assembled batch to the selected device (line 115). The model moves to that device on line 117. On CPU, dropout and both batch samplers share the default CPU generator. On CUDA, the batch samplers still use the CPU generator, while dropout uses the CUDA device’s generator. Validation advances the CPU batch stream in either case, so changing evaluation frequency changes later training batches. On CPU it also shifts subsequent dropout draws; on CUDA it does not directly advance the dropout generator. The official CPU and CUDA RNG-state pages document these separate states (Sources 11 and 12). The chapter's sentence "Evaluation must consume zero training masks" names this requirement; the script meets it for masks (`model.eval()` draws none) but not for batch sampling.

## 7. Early stopping is a prespecified online selection policy

Training updates use training rows. Validation measurements can choose a checkpoint or decide when to stop, so validation influences the fitted procedure even when no validation gradient is taken. Early stopping must define check schedule, scoring metric/mode, improvement/tie predicate, patience, maximum budget, minimum checks if any, failure policy, and the state returned. The source discussion motivates explicit stopping predicates; our patience rule below is a local teaching choice, not its published experimental policy. [Prechelt's primary manuscript, sections 1–2](https://page.mi.fu-berlin.de/prechelt/Biblio/stop_tricks1997.pdf).

Here the hand policy checks evaluation-mode validation mean data loss after each complete epoch, does not select epoch zero, and uses strict decrease. The first finite check initializes best; a strict improvement replaces best and resets bad count; an exact tie keeps the earlier checkpoint and increments bad count. Stop after two consecutive nonimproving checks or maximum epoch five. Nonfinite measurement means failed policy evaluation with retained observations; it is not silently skipped or counted as an ordinary loss.

**Worked example 8: constructed decision table.** The displayed sequence is a designed hand trajectory, not a sampled or NN09-observed one.

| Epoch | Designed validation value | Best epoch after check | Consecutive bad checks | Online action |
| --- | --- | --- | --- | --- |
| 1 | 1/2 | 1 | 0 | Continue |
| 2 | 2/5 | 2 | 0 | Continue |
| 3 | 2/5 | 2 | 1 | Keep earlier exact tie; continue |
| 4 | 9/20 | 2 | 2 | Stop; select epoch 2 |
| 5 | 7/20 | Not observed online | Not updated | Counterfactual suffix only |

The patience-one policy would stop at 3; patience-three would reach 5 and select it at the maximum. These are different predeclared procedures, not modifications justified after observing a preferred suffix. Positive minimum-improvement tolerances require a separate definition of whether checkpoint replacement and patience reset use the same predicate. This introductory policy uses threshold zero.

The best predictor at epoch 2 supplies inference parameters and evaluation convention. Terminal trainer state at 4 supplies the optimizer's moments/counter, sampler and mask RNGs, partial counters, controller state and stop status. Loading best theta and keeping terminal moments is neither recorded state. Continuing a stopped policy is an extension needing explicit authorization, not a routine consequence of possessing a checkpoint.

### Test custody and limits

**Definitions for the next paragraph.** A **reporting slot** is one planned entry in the final results table, such as "early stopping, seed 0". A **checkpoint digest** is a hash of the saved state, used to identify which predictor the slot refers to; an unavailable slot has no digest. A **test-data factory** is a function that loads or creates the test rows. A **one-use test gate** records that access has begun before the factory is called. For example, seal the early-stopping slot and its digest, mark the gate used, then call `load_test_rows()`. If loading fails, keep the failure and any partial results; do not silently reset the gate and try again. The arrays below illustrate the order of selection and scoring; they do not implement these custody objects.

Seal all intended reporting slots' predictor identities/availability and failure reasons before delayed test access. An unavailable slot has no predictor/checkpoint digest. With at least one valid slot, consume the single test gate before calling its factory; preserve partial test data/results on a later error. With all slots unavailable, call no factory and invent no test metrics. A finite list of reporting slots is not permission to choose the best test score.

Under the mathematical premise of fresh iid test draws independent of all training/validation/procedure information, condition on that information to fix the selected predictor before applying a one-predictor fixed-sample bound. Multiple reported predictors need an explicitly simultaneous statement if simultaneous coverage is claimed. A continuous parameter family is not a finite class just because a finite number of checkpoints happened to be examined. Reusing test outcomes to change patience, λ, r or seed breaks the untouched-test premise.

A failure during resumed forward computation must preserve its active verifier's partial arrays/state/progress separately from the uninterrupted completed result. Before that verifier exists, retain a setup error and avoid calling an old training observation a new resume observation. These are custody requirements for a later implementation, not new study observations in this chapter.

<div data-nn10-panel="stopping"></div>

### Step by step: the patience rule run by hand, run on the overfitting network, and why its choice is made on validation data

This part reads the stopping policy aloud, runs worked example 8 one check at a time, writes the rule as a function, applies it to the running experiment (with selected and terminal parameter snapshots kept apart and the test rows read once), and ends with the table and picture that put every remedy side by side.

**Say it aloud.**

- `v_e`: "v sub e, the validation loss after epoch e", measured in evaluation mode as a mean data loss. An **epoch** is one pass over all training rows. In the running experiment every step uses all 12 rows, so one step is one epoch, and the validation check runs every 20 steps.
- "Strict decrease": a check improves only if `v_e<v_best`. An exact tie does not improve.
- **Patience** `P`: "stop after P consecutive checks that do not improve". With `P=2`, two bad checks in a row stop the run.
- "Best checkpoint" is the saved parameter state at the best check; say "the selected predictor". "Terminal checkpoint" is the full trainer state where training stopped; say "where training ended". They are different objects.
- Do not say "early stopping finds the best epoch". Say "early stopping selects, by a fixed rule, the epoch with the lowest validation value it observed before stopping".

**How to think about it.**

1. What kind of object is the policy? A function from the sequence of validation values seen so far to an action (continue or stop) and a selection. It must be written down before training: check schedule, metric, improvement rule, tie rule, patience, maximum budget, and what is returned.
2. What does it read? Only values up to the current check. Worked example 8's epoch 5 is never observed online with patience 2; using it to judge the policy is reading the future.
3. Why is the validation set no longer untouched afterwards? The selected epoch has the lowest validation value among the checks the policy observed. Those values also decide when observation stops. This online selection can bias the selected value; its direction and size are not guaranteed. The finite counterexample below gives a positive bias, where validation overstates the selected predictor’s expected loss. The validation set has become part of the fitting procedure, even though no gradient was taken on it. An honest estimate of the selected predictor needs rows the procedure never read: the test set, read once, after the selection is sealed.
4. What would break it? Changing patience after seeing a curve; selecting by test loss; saving a reference to the live parameters instead of a copy (practice problem 4); restoring the best parameters but keeping the terminal optimizer moments and calling that either checkpoint.
5. What is the smallest example? Worked example 8: five designed values.

**By hand, every step.** Worked example 8, patience 2, maximum 5 epochs, values `1/2, 2/5, 2/5, 9/20, 7/20`.

1. Epoch 1: `v=1/2`. No best yet, so the first finite check initializes it: best epoch 1, best value `1/2`, bad count 0. Continue.
2. Epoch 2: `v=2/5`. Compare `2/5<1/2`: `0.4<0.5`, true. New best: epoch 2, bad count reset to 0. Continue.
3. Epoch 3: `v=2/5`. Compare `2/5<2/5`: false (equal is not less). Bad count `0+1=1`. Best stays epoch 2 (the tie keeps the earlier checkpoint). `1<2`, continue.
4. Epoch 4: `v=9/20=0.45`. Compare `0.45<0.4`: false. Bad count 2. `2≥2`: stop. Select epoch 2.
5. Epoch 5 is not read.
6. Patience 1: the stop happens at epoch 3 (bad count 1 reaches 1), selecting epoch 2.
7. Patience 3: epoch 4 makes the bad count 2 (`<3`), so epoch 5 is read: `7/20=0.35<0.4`, a new best. Epoch 5 is the maximum, so the run ends there and selects epoch 5.
8. Check by a different route: the snippet below runs the same rule as code and prints the same table.

**In Python, line by line.**

<!-- run:NN10-21 -->
```python
from fractions import Fraction as F
import math


def early_stopping(values, patience, max_epochs):
    """values[e - 1] is the validation loss after epoch e. Strict decrease; a tie counts as bad.
    Returns (stop epoch, best epoch, trace, status); reads no value after stopping or failure."""
    best_value, best_epoch, bad, trace = None, None, 0, []
    for epoch in range(1, max_epochs + 1):
        value = values[epoch - 1]                       # the check after this epoch
        if not math.isfinite(value):
            trace.append((epoch, value, best_epoch, bad, "nonfinite; policy failed"))
            return epoch, best_epoch, trace, "failed_policy"
        if best_value is None or value < best_value:
            best_value, best_epoch, bad = value, epoch, 0
            action = "new best"
        else:
            bad += 1
            action = "tie, keep earlier" if value == best_value else "worse"
        trace.append((epoch, value, best_epoch, bad, action))
        if bad >= patience:
            return epoch, best_epoch, trace, "patience"
    return max_epochs, best_epoch, trace, "budget"


values = [F(1, 2), F(2, 5), F(2, 5), F(9, 20), F(7, 20)]
stop, best, trace, status = early_stopping(values, patience=2, max_epochs=5)
print("patience 2:")
for epoch, value, best_epoch, bad, action in trace:
    print(f"   epoch {epoch}: value {value}, best epoch {best_epoch}, bad checks {bad}, {action}")
print(f"   stop after epoch {stop}; select epoch {best}; epochs read: {len(trace)}")
for patience in (1, 3):
    stop, best, trace, status = early_stopping(values, patience, max_epochs=5)
    print(f"patience {patience}: stop after epoch {stop}, select epoch {best}, epochs read: {len(trace)}")
for failed_values in ([float("nan"), 0.4, 0.3], [0.5, float("nan"), 0.3], [float("inf"), 0.4, 0.3]):
    stop, best, trace, status = early_stopping(failed_values, 2, 3)
    print(f"{status}: epoch {stop}, best {best}, bad {trace[-1][3]}, retained value {trace[-1][1]}")
```
<!-- out:NN10-21 -->
```text
patience 2:
   epoch 1: value 1/2, best epoch 1, bad checks 0, new best
   epoch 2: value 2/5, best epoch 2, bad checks 0, new best
   epoch 3: value 2/5, best epoch 2, bad checks 1, tie, keep earlier
   epoch 4: value 9/20, best epoch 2, bad checks 2, worse
   stop after epoch 4; select epoch 2; epochs read: 4
patience 1: stop after epoch 3, select epoch 2, epochs read: 3
patience 3: stop after epoch 5, select epoch 5, epochs read: 5
failed_policy: epoch 1, best None, bad 0, retained value nan
failed_policy: epoch 2, best 1, bad 0, retained value nan
failed_policy: epoch 1, best None, bad 0, retained value inf
```

- `early_stopping(values, patience, max_epochs)` holds four pieces of state: `best_value`, `best_epoch`, `bad` and the printed `trace`. The loop reads `values[epoch - 1]` only for the current epoch.
- `math.isfinite(value)` first rejects NaN and either infinity. A failed check is appended with the previous best epoch and bad count unchanged, and status `failed_policy` is returned immediately. The final examples exercise failure before and after a valid check.
- `if best_value is None or value < best_value:` is the strict-decrease rule; the first finite check initializes the best.
- `else: bad += 1` counts a tie or a worse value as bad; `action` records which one.
- `if bad >= patience: return ...` stops at once and reports how many epochs were read. With patience 2 it reads 4 epochs, as in the chapter's table.
- The patience 1 and 3 lines reproduce the paragraph under the table: stop at 3 selecting 2, and reach 5 selecting 5.

**A counterexample to a guaranteed direction of bias.** Fix five predictors before observing validation. Draw one independent validation input, A or B, each with probability `1/2`. The target is zero. Give each predictor the half-squared losses below; prediction `sqrt(2·loss)` realizes any entry. Its **population risk** is its mean loss on a fresh A/B draw.

| Input or risk | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| --- | --- | --- | --- | --- | --- |
| A loss | 49 | 50 | 50 | 0 | 5 |
| B loss | 51 | 50 | 49 | 4 | 5 |
| Population risk | 50 | 50 | 99/2 | 2 | 5 |

**By hand, every step.** Use the same strict-decrease rule, patience 2 and maximum epoch 5.

1. On A, epoch 1 initializes the best at 49. Values 50 and 50 give two bad checks. Stop at epoch 3 and select epoch 1: validation 49, population risk 50.
2. On B, the values 51, 50, 49 and 4 each improve. The final 5 gives one bad check. Reach the budget and select epoch 4: validation 4, population risk 2.
3. Average selected validation: `(49+4)/2=53/2`.
4. Average selected population risk: `(50+2)/2=26`.
5. Subtract: `53/2−26=1/2>0`. Validation is pessimistic on average here, not optimistic. The possible checkpoints were fixed in advance, but the inspected prefix depended on validation.

**In Python, line by line.** This repeats `early_stopping` from NN10-21 unchanged, so the snippet runs alone.

<!-- run:NN10-27 -->
```python
from fractions import Fraction as F
import math


def early_stopping(values, patience, max_epochs):
    """values[e - 1] is the validation loss after epoch e. Strict decrease; a tie counts as bad.
    Returns (stop epoch, best epoch, trace, status); reads no value after stopping or failure."""
    best_value, best_epoch, bad, trace = None, None, 0, []
    for epoch in range(1, max_epochs + 1):
        value = values[epoch - 1]                       # the check after this epoch
        if not math.isfinite(value):
            trace.append((epoch, value, best_epoch, bad, "nonfinite; policy failed"))
            return epoch, best_epoch, trace, "failed_policy"
        if best_value is None or value < best_value:
            best_value, best_epoch, bad = value, epoch, 0
            action = "new best"
        else:
            bad += 1
            action = "tie, keep earlier" if value == best_value else "worse"
        trace.append((epoch, value, best_epoch, bad, action))
        if bad >= patience:
            return epoch, best_epoch, trace, "patience"
    return max_epochs, best_epoch, trace, "budget"


# One independent validation row: A or B with probability one half each.
loss_A = [49, 50, 50, 0, 5]
loss_B = [51, 50, 49, 4, 5]
risks = [F(a + b, 2) for a, b in zip(loss_A, loss_B)]
print("population risks:", [str(value) for value in risks])
selected_values, selected_risks = [], []
for label, values in (("A", loss_A), ("B", loss_B)):
    stop, best, trace, status = early_stopping(values, patience=2, max_epochs=5)
    value, risk = F(values[best - 1]), risks[best - 1]
    selected_values.append(value)
    selected_risks.append(risk)
    print(f"{label}: stop {stop}, select {best}, validation {value}, population risk {risk}")
mean_value = sum(selected_values) / 2
mean_risk = sum(selected_risks) / 2
print("mean selected validation:", mean_value)
print("mean selected population risk:", mean_risk)
print("bias (validation minus risk):", mean_value - mean_risk)
```
<!-- out:NN10-27 -->
```text
population risks: ['50', '50', '99/2', '2', '5']
A: stop 3, select 1, validation 49, population risk 50
B: stop 5, select 4, validation 4, population risk 2
mean selected validation: 53/2
mean selected population risk: 26
bias (validation minus risk): 1/2
```

- `risks` averages the two possible losses for each fixed predictor using exact fractions.
- Each call supplies one possible validation row's trajectory to the same online rule; `best - 1` converts its epoch number to a list index.
- The two final means average over the equally likely validation inputs. Their difference checks the sign of the bias without sampling error.

**How to think about it.** The example disproves a universal sign claim. It does not dispute the measured optimism in NN10-24. Report validation as the quantity used for selection; estimate the selected predictor's performance on untouched test rows.

**The rule on the overfitting network.** Adam with no penalty, a validation check every 20 steps, patience 10 checks, a budget of 3000 steps. The best parameters are copied when they are found.

<!-- run:NN10-22 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


def train_with_stopping(patience=10, every=20, max_steps=3000, alpha=0.01, seed=0, task_seed=0, n_val=200):
    """Adam with no penalty; check validation every `every` steps; stop after `patience` bad checks."""
    (Xt, yt), (Xv, yv), _ = make_task(task_seed, n_val=n_val)
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best_val, best_step, best_params, bad, checks = np.inf, None, None, 0, []
    status = "budget"
    for t in range(1, max_steps + 1):
        _, grads = loss_and_grads(params, Xt, yt)
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if t % every == 0:
            val = half_mse(params, Xv, yv)
            if not np.isfinite(val):
                checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
                status = "failed_policy"
                break
            if val < best_val:                                  # strict decrease
                best_val, best_step, bad = val, t, 0
                best_params = [p.copy() for p in params]        # an owned copy, not a reference
            else:
                bad += 1
            checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
            if bad >= patience:
                status = "patience"
                break
    return {"best_params": best_params, "best_step": best_step, "best_val": best_val,
            "terminal_params": params, "terminal_step": t, "checks": checks,
            "bad": bad, "status": status}


run = train_with_stopping(patience=10)
if run["status"] == "failed_policy":
    raise RuntimeError("nonfinite validation; inspect the retained run dictionary")
print("step   train    validation   best step   bad checks")
for t, tr, va, best_step, bad in run["checks"]:
    if t <= 60 or 200 <= t <= 280 or t >= run["terminal_step"] - 40:
        print(f"{t:<6d} {tr:.4f}   {va:.4f}       {best_step:<11d} {bad}")
print("stopped after step", run["terminal_step"], "; selected step", run["best_step"])
(Xt, yt), (Xv, yv), (Xs, ys) = make_task()
for name in ("best_params", "terminal_params"):
    p = run[name]
    print(f"{name:16s} train {half_mse(p, Xt, yt):.4f}  validation {half_mse(p, Xv, yv):.4f}")
print("test loss of the selected predictor, read once:", round(half_mse(run["best_params"], Xs, ys), 4))
print("steps saved against the 3000-step budget:", 3000 - run["terminal_step"])
print("other patience values (a sensitivity check, not a new selection):")
for patience in (3, 5, 50):
    other = train_with_stopping(patience=patience)
    if other["status"] == "failed_policy":
        raise RuntimeError("nonfinite validation; inspect the retained run dictionary")
    print(f"   patience {patience:2d}: stop after step {other['terminal_step']}, select step {other['best_step']}, "
          f"validation at selection {other['best_val']:.4f}")
```
<!-- out:NN10-22 -->
```text
step   train    validation   best step   bad checks
20     0.0858   0.1547       20          0
40     0.0846   0.1670       20          1
60     0.0844   0.1642       20          2
200    0.0381   0.0612       200         0
220    0.0369   0.0603       220         0
240    0.0359   0.0593       240         0
260    0.0348   0.0602       240         1
280    0.0336   0.0646       240         2
400    0.0283   0.1210       240         8
420    0.0340   0.1421       240         9
440    0.0277   0.1374       240         10
stopped after step 440 ; selected step 240
best_params      train 0.0359  validation 0.0593
terminal_params  train 0.0277  validation 0.1374
test loss of the selected predictor, read once: 0.0533
steps saved against the 3000-step budget: 2560
other patience values (a sensitivity check, not a new selection):
   patience  3: stop after step 80, select step 20, validation at selection 0.1547
   patience  5: stop after step 340, select step 240, validation at selection 0.0593
   patience 50: stop after step 1240, select step 240, validation at selection 0.0593
```

- `train_with_stopping` is the training loop of snippet NN10-03 with the policy inside. A nonfinite validation value is retained in `checks`, leaves the previous best and bad count unchanged, and returns `status="failed_policy"`. Do not score or select from a failed run. The returned dictionary supports comparing predictions, not exact continuation: it omits Adam's `m` and `v`. The next update needs `m_next=0.9m+0.1g` and `v_next=0.999v+0.001g²`, so terminal parameters and a step counter alone are insufficient. A resumable checkpoint would also retain those moments, settings and complete controller state. `best_params = [p.copy() for p in params]` stores owned copies, so later updates do not change them.
- The trace shows a first plateau: steps 40 to 100 do not improve on step 20, and the bad count climbs to 4 before the validation loss starts to fall at step 120 (the full trace is in the notebook). Then improvements every check until step 240 (0.0593), and ten bad checks from 260 to 440. The run stops after step 440 and selects step 240.
- These are parameter snapshots, not complete trainer checkpoints: the selected one has training loss 0.0359 and validation 0.0593; the terminal one has 0.0277 and 0.1374.
- The test rows are read once, for the selected predictor: 0.0533. On this one draw the test loss happens to be lower than the validation value; the investigation at the end of the chapter measures what happens on average.
- The last three lines rerun the policy with other patience values as a sensitivity check, not a new selection. Patience 3 stops after step 80 and selects step 20, inside the first plateau, with validation 0.1547. Patience 5 and 50 select step 240. A short patience can stop before learning has started.

**Common mistake.** Reporting the selected validation value as the model's expected loss on new data, or choosing patience after looking at the curve. Both use the validation set twice: once to choose and once to score. In the run above, choosing patience after seeing that 3 fails and 10 works is a selection made on validation data. How to notice: ask which rows were read to make each decision. The repair: fix the policy (patience 10 here) before the run; read untouched test rows once for the selected predictor, and report the validation value as a selection measurement.

**Picture.**

![Training loss and validation loss over the first 700 steps on a log scale. The validation curve falls to its minimum at step 240, marked with a green dash-dot line labelled selected, then rises; a shaded band runs from step 240 to step 440, where a dotted line labelled stopped marks the end of training; a purple dotted line at step 80 is labelled patience 3 stops at 80 and selects step 20. The training curve trends down, with temporary increases.](../../figures/NN10_early_stopping.png)

Look at the dashed validation curve first. Each dot is one check (every 20 steps). It sits on a plateau near 0.16 until step 100, falls to its lowest value at step 240 (green dash-dot line), and rises. The shaded band covers the ten bad checks that patience 10 waits through; the dotted black line at step 440 is where training stopped. The purple dotted line at step 80 shows where patience 3 would have stopped, inside the plateau. The solid training curve trends downward overall but rises at some checks: from 0.0283 at step 400 to 0.0340 at step 420, for example. Conclude: the selected step is a property of this validation curve; another draw of 200 validation rows could put the minimum elsewhere, and the selected validation value is a selection measurement, whose bias need not have a fixed sign under this online rule.

**Every remedy alone, in one table.** Each remedy's strength is chosen on validation from its three values; then the five chosen predictors are fixed, and only then are the test rows read, once for each.

<!-- run:NN10-23 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


def train_with_stopping(patience=10, every=20, max_steps=3000, alpha=0.01, seed=0, task_seed=0, n_val=200):
    """Adam with no penalty; check validation every `every` steps; stop after `patience` bad checks."""
    (Xt, yt), (Xv, yv), _ = make_task(task_seed, n_val=n_val)
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best_val, best_step, best_params, bad, checks = np.inf, None, None, 0, []
    status = "budget"
    for t in range(1, max_steps + 1):
        _, grads = loss_and_grads(params, Xt, yt)
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if t % every == 0:
            val = half_mse(params, Xv, yv)
            if not np.isfinite(val):
                checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
                status = "failed_policy"
                break
            if val < best_val:                                  # strict decrease
                best_val, best_step, bad = val, t, 0
                best_params = [p.copy() for p in params]        # an owned copy, not a reference
            else:
                bad += 1
            checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
            if bad >= patience:
                status = "patience"
                break
    return {"best_params": best_params, "best_step": best_step, "best_val": best_val,
            "terminal_params": params, "terminal_step": t, "checks": checks,
            "bad": bad, "status": status}


(Xt, yt), (Xv, yv), (Xs, ys) = make_task()
grids = {"l2": (0.001, 0.01, 0.1), "adamw": (0.1, 1.0, 10.0), "dropout": (0.9, 0.8, 0.5)}
chosen = {"none": ("-", train("none")[0])}
print("step 1: choose each remedy's strength on VALIDATION (final state after 3000 steps)")
for remedy, grid in grids.items():
    results = []
    for s in grid:
        params, history = train(remedy, s)
        results.append((history[-1][2], s, params))
        print(f"   {remedy:8s} strength {s:<6g} validation {history[-1][2]:.4f}")
    val, s, params = min(results, key=lambda row: row[0])
    chosen[remedy] = (s, params)
run = train_with_stopping(patience=10)
if run["status"] == "failed_policy":
    raise RuntimeError("nonfinite validation; inspect the retained run dictionary")
chosen["early stop"] = (f"step {run['best_step']}", run["best_params"])

print("step 2: the five chosen predictors are fixed; now read the test rows once")
print("remedy       chosen      train    validation   gap      test")
for remedy, (s, params) in chosen.items():
    tr, va, te = half_mse(params, Xt, yt), half_mse(params, Xv, yv), half_mse(params, Xs, ys)
    print(f"{remedy:12s} {str(s):10s}  {tr:.4f}   {va:.4f}       {va - tr:.4f}   {te:.4f}")
print("test loss of the true curve sin(3x):", round(float(((np.sin(3 * Xs) - ys) ** 2).mean() / 2), 4))
```
<!-- out:NN10-23 -->
```text
step 1: choose each remedy's strength on VALIDATION (final state after 3000 steps)
   l2       strength 0.001  validation 0.0773
   l2       strength 0.01   validation 0.0815
   l2       strength 0.1    validation 0.1906
   adamw    strength 0.1    validation 0.1536
   adamw    strength 1      validation 0.0834
   adamw    strength 10     validation 0.1184
   dropout  strength 0.9    validation 0.0832
   dropout  strength 0.8    validation 0.0700
   dropout  strength 0.5    validation 0.0921
step 2: the five chosen predictors are fixed; now read the test rows once
remedy       chosen      train    validation   gap      test
none         -           0.0000   0.2016       0.2015   0.1730
l2           0.001       0.0310   0.0773       0.0462   0.0678
adamw        1.0         0.0188   0.0834       0.0646   0.0650
dropout      0.8         0.0374   0.0700       0.0326   0.0605
early stop   step 240    0.0359   0.0593       0.0234   0.0533
test loss of the true curve sin(3x): 0.0463
```

- Step 1 prints all nine validation values, so the choice is visible: `λ=0.001`, `λ_d=1` and `r=0.8`.
- Step 2 evaluates the five fixed predictors on all three sets. In the x86_64 recording above, every remedy cuts the validation loss from 0.2016 to between 0.0593 and 0.0834 and the test loss from 0.1730 to between 0.0533 and 0.0678. The aarch64 run below has validation 0.2032 without a remedy and 0.0593 to 0.0846 with one; its test losses are 0.1742 without a remedy and 0.0533 to 0.0680 with one. Both runs print the same smallest test loss, 0.0533, within 0.007 of the true curve's 0.0463 on these test rows.
- The test column is read once per predictor. Choosing the remedy with the lowest test value and reporting that value would turn the test set into a second validation set; the five rows are reported, not ranked.
- Every number is one seed, one data draw and three strengths per remedy. It shows that each mechanism, switched on alone, reduces overfitting on this task; it does not rank the mechanisms in general.

**On another machine.** The present program of NN10-23, including its nonfinite-check handling, ran on aarch64 on 2026-12-08. The record is spark_head_prereq_23_snippets_after_a71ed439.txt (local/historical artifact omitted), made from commit `a71ed439`. Eight lines differed from the x86_64 recording machine: five validation measurements in step 1 and three predictor rows in step 2. These are the exact aarch64 lines, in output order:

```text
   l2       strength 0.001  validation 0.0774
   l2       strength 0.01   validation 0.0816
   l2       strength 0.1    validation 0.1907
   adamw    strength 0.1    validation 0.1505
   adamw    strength 1      validation 0.0846
none         -           0.0004   0.2032       0.2029   0.1742
l2           0.001       0.0311   0.0774       0.0463   0.0680
adamw        1.0         0.0185   0.0846       0.0661   0.0656
```

Every unlisted line was identical, including the dropout and early-stopping rows, every dropout validation, `adamw strength 10` and the true curve's test loss. NN10-03 explains how rounding differences can grow through training; the cause of the first differing operation in these runs was not investigated. What is the same on both machines: the same three strengths are chosen (`λ = 0.001`, `λ_d = 1`, `r = 0.8`); every remedy cuts validation and test loss relative to no remedy; and early stopping selects step 240 and reports test loss 0.0533, within 0.007 of the true curve's 0.0463. It has the smallest reported test loss in both tables, but this observation does not select a remedy using test data. What does not carry over: the precise losses and gaps for no remedy, L2 and AdamW. The figure below was drawn on the recording machine, so the gaps printed above its bars are that machine's (the aarch64 values rounded to three decimal places would read 0.203, 0.046, 0.066, 0.033, 0.023).

**Picture.**

![Two panels. Left: the predictions of the five chosen predictors over x from -1 to 1, with the twelve training points and the true curve; the unregularized network swings through every point, while the four remedies give smooth curves near the true curve. Right: grouped bars of train, validation and test loss for no remedy, L2 in Adam, AdamW, dropout and early stopping, with the gap printed above each validation bar (0.202, 0.046, 0.065, 0.033, 0.023) and a dotted line at the true curve's test loss 0.0463.](../../figures/NN10_remedies.png)

Look at the right panel first. For each predictor there are three bars: training loss (plain), validation loss (hatched with lines) and test loss (dotted hatch). The number above each validation bar is the gap. The grey line on the left panel (no remedy) explains its tall validation and test bars: it passes through all twelve orange training points with large swings between them. The four remedies give smoother curves that stay near the dotted true curve between the training points. Conclude: each remedy trades a higher training loss for a lower loss on new rows; the dotted horizontal line at 0.0463 is the true curve's measured loss on this finite test sample. It is not a lower bound. With `Y=sin(3X)+ε`, independent zero-mean noise of variance `0.3²`, expansion gives `E[(f(X)−Y)²/2]=E[(f(X)−sin(3X))²]/2+0.3²/2`: the cross term has mean zero. Thus the minimum expected half-MSE on fresh rows is `0.09/2=0.045`, attained by `f(X)=sin(3X)`.

**Test custody, said aloud and thought through.** The subsection "Test custody and limits" is a procedure, not a calculation.

**Say it aloud.** "Seal the list of predictors and their identities before touching the test rows; read the test rows once; report every sealed slot, including the ones that failed; never use a test number to change patience, lambda, r or the seed."

**How to think about it.**

1. Why seal first? A test number is evidence about a predictor only if the predictor was fixed without it (NN07, section 7). Sealing writes that order down.
2. Why one read? Each additional read that can change a decision is another selection, and the test set then behaves like validation.
3. What does a one-predictor bound need? The selected predictor must be fixed by information independent of the test rows. Then, conditioning on that information, the test rows are fresh independent draws for a fixed predictor, and lesson 058's fixed-sample bounds apply. With several reported predictors, a statement about all of them at once needs a simultaneous version (lesson 074).
4. What does the snippet above do? It seals five predictors (step 1 and the stopping run), then reads the test rows once for each. It reports all five.

**Why a researcher cares.** The project's training scripts use this pattern. `code/03_train_tiny_gpt.py` checks the validation loss every 100 steps (line 146), keeps `copy.deepcopy(model.state_dict())` when it improves strictly (lines 149 and 150), and restores that copy at the end (line 154). It has no patience: it always runs the full budget and keeps the best, which is Prechelt's rule "the result of the training is then the set of weights that exhibited the lowest validation error". `code/lab_gpt/train_gpt.py` saves `best.pt` and `last.pt` as separate files (lines 227 to 230) and reloads `best.pt` for the final report (line 233): the selected predictor and the terminal state, kept apart, as the chapter requires. [Chapter 10, section 10.10](../../../tutorial/10_training_and_inference.md#1010-run-the-projects-training-scripts) shows a run of the tiny GPT whose best validation loss, 2.419, came at step 900 of 1000, and [Chapter 3, section 3.9](../../../tutorial/03_neural_networks_from_zero.md#39-training-concepts-youll-meet-in-the-paper) describes the gap opening. In research, the most common misuse of early stopping is quiet: a paper reports the best validation number of a run as its result. Selection can bias that number. The investigation below finds evidence of optimism on this task with 20 validation rows; the finite counterexample above shows why the sign is not guaranteed for every online policy and task.

## Translation practice

1. **Words → objective → gradient.** “Penalize weight coordinates but not biases” means fixed a with zeros in bias positions, `R=λΣa_jθ_j²/2`, and gradient λa⊙θ. It does not mean every flat coordinate is automatically a weight.
2. **Reduction → loop.** “Mean categorical loss plus penalty” means form row losses, add them and divide by actual B; assemble all data partials; add one penalty gradient. “Divide every gradient by nominal 32” changes short-batch behavior.
3. **Update → state.** “Decoupled decay” here means compute Adam moments from raw g, then subtract κa⊙θ_old separately. A function taking a gradient has not thereby acquired a decay option.
4. **Probability → realization.** “Drop half the units” means r=1/2, independent specified Bernoulli bits and retained multiplier 2. It does not guarantee exactly half the entries in each finite array are retained.
5. **Identity → domain.** “Expected activation unchanged” means `E[SH | H]=H` under current-mask independence. It says neither every realization equals H nor every nonlinear prediction/loss mean equals deterministic evaluation.
6. **Selection → custody.** “Restore the best model” means load the selected immutable predictor for inference. Exact training continuation loads a distinct full state, and stopping-policy continuation must respect its terminal status.

Read `∂J/∂W_l,uj` and each sample-axis sum aloud while inspecting existing NN09 reverse. Describe exactly where a future multiplier would enter before assuming it is implemented. Explain the flawed translation as well as the correct one.

## Exercises

Attempt [all 24 transfer problems](regularization_mechanisms/EXERCISES.md) without opening their worked answers. Each question declares its objective, random law or stopping policy. Algebra rows, finite probabilities and constructed validation traces are teaching fixtures, not a new dataset or performance experiment.

## Worked solutions

[The complete solutions](regularization_mechanisms/SOLUTIONS.md) derive each intermediate value, state each assumption and explain the relevant wrong interpretation. The preserved panel specifications (not included in public edition) describe the four designed mechanisms. Their isolated desktop preview (not included in public edition) and frozen UI handoff (not included in public edition) supply source-bound author checks and have independent staged UI acceptance (not included in public edition); canonical reader integration now has independent desktop acceptance (not included in public edition).

## Checkpoint

Explain how changing an objective, transition, random forward function and checkpoint-selection policy changes different state. Derive the plain-SGD equality with its exclusions and order; show Adam's two routes do not share moments; enumerate independent/shared masks; give a nonlinear expectation counterexample; reverse a stored multiplier; and trace a stopping rule without seeing its unobserved suffix or test results.

The complete theory and 24 solution pairs have independent static review, and the four designed panels have independent staged and canonical desktop acceptance. They illustrate objectives, finite mask laws, stored-mask reverse propagation and designed stopping policies. No optimizer engine calls, model training, task draws, principal records or new trainable dropout/AdamW API are supplied. The preserved plan's optional study remains outside the selected scope.

## Thinking like a researcher

### Questions to ask every time

When a model overfits, or when you read a regularized training recipe, ask these in order. Each has a short check.

1. **Is there overfitting at all?** Plot training and validation loss on the same axes. A falling training curve with a rising validation curve is overfitting; two high curves alone do not distinguish underfitting, irreducible noise or optimization failure, and do not establish whether regularization will help. For a constant predictor on targets `(2,2,−2)`, the unpenalized fit `w=2/3` has training half-MSE `16/9`. On fresh targets ±2 with equal probabilities, its expected loss is `20/9`. Adding `w²/2` gives `w=1/3`, training loss `11/6`, and lower expected fresh loss `37/18`. Both losses remain high because the irreducible loss is 2.
2. **What does the noise cost?** Estimate the loss of the best possible predictor, if you can (here the true curve: expected half-MSE 0.045, measured 0.0496 on validation and 0.0463 on test). A validation loss close to it leaves little to gain.
3. **Which object does each remedy change?** The objective (penalty), the transition (decay), the sampled forward function (dropout), or the stopping time and selection (early stopping). State it before reading any number.
4. **Which coordinates are penalized or decayed?** Write the mask: weights, biases, normalization gains, embeddings.
5. **What does the coefficient mean?** Penalty `λ` in an objective with or without the half and with a sum or a mean; decay `κ` per step; or PyTorch's `AdamW` coefficient, whose separate decay fraction is `lr * weight_decay`. Default coupled `Adam` instead adds `weight_decay * θ` to the gradient before updating the moments; it has no separate shrink factor. Name the optimizer and convention before writing a per-step fraction.
6. **Is the penalty inside an adaptive optimizer?** If it is, it is divided by `sqrt(v̂)`, and its strength is not what its coefficient suggests. Check whether the code uses default coupled `Adam(weight_decay=…)`, `AdamW`, or `Adam` with `decoupled_weight_decay=True` (the AdamW route).
7. **Is dropout's `p` the keep or the drop probability?** PyTorch drops with probability `p`; the dropout paper keeps with probability `p`.
8. **Is the model in the right mode?** Call `model.eval()` and check the relevant dropout modules' `training` flags. Repeated predictions can reveal randomness, but equality does not prove the mode: for one nonzero unit with retention `1/2`, two independent training calls agree with probability `(1/2)²+(1/2)²=1/2`.
9. **Does the reverse pass use the forward mask?** Audit with the mask held fixed.
10. **What is the stopping policy, and was it written before the run?** Check schedule, metric, tie rule, patience, budget, and which checkpoint is returned.
11. **Which rows chose, and which rows scored?** A number that was used to choose is not an unbiased score. Read test rows once, after sealing.

### Where this lives in real systems

- Dropout in the Transformer: `code/transformer.py` line 34 (`dropout: float = 0.1`), lines 65 to 68 (attention weights), 120 and 123 (feed-forward), 137 to 143 (`SublayerConnection`, before the residual addition), 231 and 243 (after the positional encoding). [The Transformer, line by line, part 4](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) reads these lines one at a time; [Chapter 10, section 10.6](../../../tutorial/10_training_and_inference.md#106-regularization-and-averaging) lists the placements; [Chapter 9, step 4](../../../tutorial/09_build_it_yourself.md) builds the residual connection with dropout.
- Decoupled weight decay: `code/03_train_tiny_gpt.py` lines 120 and 121 (AdamW, `weight_decay=0.1`, all parameters); `code/lab_gpt/train_gpt.py` lines 72 to 81 (AdamW with parameter groups that exclude one-dimensional tensors and the embedding). [Chapter 18, sections 18.3(e) and 18.7](../../../tutorial/18_optimization_deep_dive.md#187-weight-decay-and-regularization-block-f).
- Early stopping and checkpoint selection: `code/03_train_tiny_gpt.py` lines 136 to 155 (keep the best state by strict improvement, restore it at the end); `code/lab_gpt/train_gpt.py` lines 227 to 234 (`best.pt` and `last.pt` kept apart). [Chapter 10, section 10.10](../../../tutorial/10_training_and_inference.md#1010-run-the-projects-training-scripts) and [Chapter 19, step 9](../../../tutorial/19_build_a_modern_gpt.md).
- Training and evaluation modes: `code/03_train_tiny_gpt.py` lines 129 and 138; [Chapter 44](../../../tutorial/44_debugging_training_runs.md), part (g).
- The NumPy reconstruction with stored dropout multipliers: [`reference.py`](../../documents/03_transformer/notebooks/reference.py), lines 308 to 322, and [notebook 04](../../documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb).
- Label smoothing, the Transformer's third regularizer, is not part of this chapter; it is `label_smoothed_loss` in `code/transformer.py` (lines 336 to 349) and [Chapter 10, section 10.3](../../../tutorial/10_training_and_inference.md).

### A small investigation

**Question.** Early stopping selects the check with the lowest validation loss. Is that validation loss an optimistic estimate of the selected predictor's loss on new rows, and does the optimism depend on the size of the validation set?

**Prediction, written before running.** "I predict optimism on this task: the selected validation value should be lower on average than the test loss of the same predictor. This is a hypothesis, not a theorem about online stopping. With 20 validation rows the noise is larger, so the optimism should be clearly visible; with 200 rows it should be smaller, possibly too small to see with 20 repetitions."

**Method.** Twenty data draws (task seeds 0 to 19: new training, validation and test rows each time; the network's starting weights stay at seed 0). For each draw and for validation sizes 20 and 200, run the early-stopping policy of section 7 (check every 20 steps, patience 10), record the validation value at the selected check and the loss of the same predictor on the 1000 test rows, and compute test minus validation.

**Criterion, decided before running.** The result supports the prediction under this criterion if, with 20 validation rows, the mean of (test − validation) is positive and larger than two standard errors, and if it is smaller with 200 rows than with 20. Otherwise the criterion was not met; distinguish inconclusive evidence from evidence against the prediction. For example, a positive mean 0.003 with standard error 0.004 fails the threshold, but the rough interval `0.003±0.008=[−0.005,0.011]` includes both signs.

<!-- run:NN10-24 -->
```python
import numpy as np

WIDTHS = [1, 64, 64, 1]                     # one input, two tanh banks of 64 units, one output


def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task()
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0                         # the mask a: weights yes, biases no
            if remedy == "l2" and is_weight:
                g = g + strength * p                       # coupled: the penalty enters g
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u   # decoupled: kappa = alpha * lambda_d
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


def train_with_stopping(patience=10, every=20, max_steps=3000, alpha=0.01, seed=0, task_seed=0, n_val=200):
    """Adam with no penalty; check validation every `every` steps; stop after `patience` bad checks."""
    (Xt, yt), (Xv, yv), _ = make_task(task_seed, n_val=n_val)
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best_val, best_step, best_params, bad, checks = np.inf, None, None, 0, []
    status = "budget"
    for t in range(1, max_steps + 1):
        _, grads = loss_and_grads(params, Xt, yt)
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if t % every == 0:
            val = half_mse(params, Xv, yv)
            if not np.isfinite(val):
                checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
                status = "failed_policy"
                break
            if val < best_val:                                  # strict decrease
                best_val, best_step, bad = val, t, 0
                best_params = [p.copy() for p in params]        # an owned copy, not a reference
            else:
                bad += 1
            checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
            if bad >= patience:
                status = "patience"
                break
    return {"best_params": best_params, "best_step": best_step, "best_val": best_val,
            "terminal_params": params, "terminal_step": t, "checks": checks,
            "bad": bad, "status": status}


print("n_val  seeds  mean(validation at selection)  mean(test at selection)  mean(test - val)  seeds with test > val")
for n_val in (20, 200):
    gaps, vals, tests = [], [], []
    for task_seed in range(20):
        run = train_with_stopping(patience=10, task_seed=task_seed, n_val=n_val)
        if run["status"] == "failed_policy":
            raise RuntimeError("nonfinite validation; inspect the retained run dictionary")
        _, _, (Xs, ys) = make_task(task_seed, n_val=n_val)
        test = half_mse(run["best_params"], Xs, ys)
        vals.append(run["best_val"]); tests.append(test); gaps.append(test - run["best_val"])
    gaps = np.array(gaps)
    print(f"{n_val:<6d} {len(gaps):<6d} {np.mean(vals):.4f}                         {np.mean(tests):.4f}"
          f"                   {gaps.mean():+.4f}           {int((gaps > 0).sum())}")
    print(f"       standard error of mean(test - val): {gaps.std(ddof=1) / np.sqrt(len(gaps)):.4f}")
```
<!-- out:NN10-24 -->
```text
n_val  seeds  mean(validation at selection)  mean(test at selection)  mean(test - val)  seeds with test > val
20     20     0.0609                         0.0715                   +0.0106           15
       standard error of mean(test - val): 0.0040
200    20     0.0679                         0.0672                   -0.0007           8
       standard error of mean(test - val): 0.0017
```

**Result.** The criterion was met. With 20 validation rows the selected validation value is 0.0609 on average and the test loss of the same predictors 0.0715: the mean of test − validation is +0.0106 with standard error 0.0040, more than two standard errors, and the test loss is higher in 15 of 20 draws. With 200 validation rows the mean difference is −0.0007 with standard error 0.0017: no optimism can be seen at this size with 20 repetitions. Notice also that the predictors chosen with 200 validation rows are better on test (0.0672 against 0.0715): these averages favor the larger validation set in this experiment; they do not prove a general improvement from increasing its size.

**What would have changed my mind.** A negative mean difference large relative to its standard error with 20 validation rows would count against the prediction. A value near zero with substantial uncertainty would be inconclusive. The result is one network, one task and twenty draws; the bias depends on the loss trajectories, validation noise and stopping rule, so another setting can change both its size and its sign. It does establish, on this task, that "the best validation loss" of a run is not a test result.

### Say it in one minute

"A model that has more freedom than its data can fit the noise: the training loss goes to zero while the loss on new rows rises. There are four standard remedies and each changes a different object. A penalty adds lambda over two times the sum of squared weights to the objective; its gradient is one extra term, lambda times theta, added once and never divided by the batch size, and it pulls the minimizer toward zero until the data's pull balances it. Weight decay changes the update instead: shrink each selected weight by a fixed fraction every step. For plain SGD the two are the same when the fraction is the learning rate times lambda. Inside Adam they are not: Adam divides the penalty gradient by its own running scale, so its strength can depend very little on lambda when epsilon is negligible, which is why AdamW keeps the decay outside the moments. Dropout multiplies each activation by zero or one over r during training; the multiplier has mean one, so each activation keeps its mean, but a nonlinear network's mean prediction is not the evaluation-mode prediction, and the reverse pass must reuse the same stored mask. Early stopping checks a validation loss on a schedule and stops after a fixed number of checks without improvement, returning the best checkpoint. That checkpoint was chosen with the validation rows, so its validation loss is a selection measurement. Online selection can bias it in either direction. Estimate performance with test rows read once, after every choice is sealed."

## More practice, fully worked

### Problem 1 (routine, by hand: penalty, gradient and one SGD step)

`θ=(1,−2,1/2,4)`, mask `a=(1,1,1,0)`, `λ=1/5`, data gradient `g=(3,0,−1,2)`, `α=1/10`. Compute `R`, the penalty gradient, the total gradient, the coupled SGD step, the decoupled step, and the "data step, then shrink" vector.

**Solution.**

1. Selected squares: `1²+(−2)²+(1/2)²=1+4+1/4=21/4`. (Coordinate 4 is excluded.)
2. `R=(λ/2)·21/4=(1/10)·(21/4)=21/40`.
3. Penalty gradient `λa⊙θ=(1/5, −2/5, 1/10, 0)`.
4. Total gradient: `(3+1/5, 0−2/5, −1+1/10, 2+0)=(16/5, −2/5, −9/10, 2)`.
5. Coupled step `θ−α·(total)`: `1−16/50=34/50=17/25`; `−2+2/50=−98/50=−49/25`; `1/2+9/100=59/100`; `4−2/10=19/5`.
6. Decoupled: `κ=αλ=1/50`. `(1−1/50)·1−3/10=49/50−15/50=34/50=17/25`; `(49/50)(−2)−0=−49/25`; `(49/50)(1/2)+1/10=49/100+10/100=59/100`; `4−2/10=19/5`. The same.
7. Data step then shrink: `θ−αg=(7/10, −2, 6/10, 19/5)`; shrink the selected: `(49/50)(7/10)=343/500`; `(49/50)(−2)=−49/25`; `(49/50)(3/5)=147/250`; `19/5`.
8. Difference from step 5: `343/500−340/500=3/500` and `147/250−59/100=294/500−295/500=−1/500`. Check with `α²λa⊙g=(1/100)(1/5)(3,0,−1,0)=(3/500,0,−1/500,0)`. The same.

### Problem 2 (by hand: Adam's first step on a weight with no data gradient)

One weight `θ=1`, data gradient 0, `λ=0.1`, `α=0.01`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`, zero moments. Compute `θ` after one step with L2 inside Adam and with AdamW (`κ=αλ`).

**Solution.**

1. Coupled gradient `g=λθ=0.1`.
2. `m₁=0.1·0.1=0.01`, `m̂=0.01/(1−0.9)=0.1=g`. `v₁=0.001·0.01=10⁻⁵`, `v̂=10⁻⁵/0.001=0.01=g²`.
3. `u=α·m̂/(sqrt(v̂)+ε)=0.01·0.1/(0.1+10⁻⁸)=100000/10000001≈0.0099999990` (ten decimal places).
4. Coupled `θ=1−100000/10000001=9900001/10000001≈0.9900000010` (ten decimal places).
5. Decoupled: the moments see `g=0`, so `u=0`; the decay removes `κθ=0.01·0.1·1=0.001`. `θ=0.999`.
6. Reading: the coupled step is almost ten times the decoupled one here. It is also close to 0.01 for `λ=10⁻⁴` or `λ=1`, as snippet NN10-10 shows. This approximation requires `λ|θ|` much larger than `ε` and zero initial moments; it fails for tiny `λ`, and later steps depend on the accumulated moments.

### Problem 3 (by hand: a dropout law)

`r=3/4`. (a) For fixed `h=4`, give the law of `H̃=Sh`, its mean and variance. (b) Now `H` is 2 or 6 with probability 1/2 each, independent of the mask. Give the law of `H̃`, its mean and variance, and check with the total-variance formula.

**Solution.**

1. (a) `S=4/3` with probability 3/4, 0 with probability 1/4. `H̃=16/3` or 0.
2. Mean `(16/3)(3/4)=4=h`. Second moment `(256/9)(3/4)=64/3`. Variance `64/3−16=16/3`. Check: `h²(1−r)/r=16·(1/4)/(3/4)=16/3`.
3. (b) Outcomes: `H=2` kept: `8/3`, probability `1/2·3/4=3/8`. `H=6` kept: `8`, probability 3/8. Dropped: 0, probability `1/2·1/4+1/2·1/4=1/4`.
4. Mean `(8/3)(3/8)+8·(3/8)=1+3=4`. Second moment `(64/9)(3/8)+64·(3/8)=8/3+24=80/3`. Variance `80/3−16=32/3`.
5. Check: `E[H²]=(4+36)/2=20`, `Var(H)=20−16=4`. `(1−r)E[H²]/r+Var(H)=(1/4)(20)/(3/4)+4=20/3+4=32/3`. The same. The shortcut `Var(H)/r=16/3` would be wrong by a factor of 2.

### Problem 4 (find and repair the error)

A colleague's early-stopping loop records the best validation value correctly, but the restored model always scores like the last one. Find the error and repair it.

<!-- run:NN10-25 -->
```python
import numpy as np

# Minimize the validation-like curve of one parameter while "training" moves it past the best point.
# Training updates the parameter IN PLACE, as optimizers do.
target_val = 1.0                                   # validation loss (p - 1)^2 is lowest at p = 1
p = np.array([0.0])


def validation(q):
    return float((q[0] - target_val) ** 2)


for fix in (False, True):
    p[:] = 0.0
    best_val, best_p = np.inf, None
    for step in range(1, 6):
        p += 0.4                                   # in-place update: 0.4, 0.8, 1.2, 1.6, 2.0
        val = validation(p)
        if val < best_val:
            best_val = val
            best_p = p.copy() if fix else p        # the bug: a second name for the same array
    print("with copy()" if fix else "buggy     ", f"best validation recorded {best_val:.2f};",
          f"restored parameter {best_p[0]:.1f} has validation {validation(best_p):.2f};",
          f"same object as p: {best_p is p}")
```
<!-- out:NN10-25 -->
```text
buggy      best validation recorded 0.04; restored parameter 2.0 has validation 1.00; same object as p: True
with copy() best validation recorded 0.04; restored parameter 0.8 has validation 0.04; same object as p: False
```

**Solution.**

1. The loop moves one parameter `p` by `+0.4` per step: 0.4, 0.8, 1.2, 1.6, 2.0. The validation loss `(p−1)²` is 0.36, 0.04, 0.04, 0.36, 1.00.
2. In exact decimal arithmetic the losses at 0.8 and 1.2 tie. In this execution they are `0.03999999999999998` at `p=0.8` and `0.04000000000000007` at `p=1.2000000000000002`. Both print as 0.04, but the latter is slightly worse. The earlier snapshot stays best; this run does not demonstrate an exact tie. Snippet NN10-21 uses exact fractions to demonstrate that rule.
3. But `best_p = p` does not copy: it makes `best_p` a second name for the same array. The update `p += 0.4` changes that array in place, so at the end `best_p` holds 2.0 and its validation is 1.00. The output shows `same object as p: True`.
4. The repair is `best_p = p.copy()`: the restored parameter is 0.8 with validation 0.04, and `same object as p: False`.
5. The same bug in PyTorch: saving `model.state_dict()` without copying returns references to the live tensors. `code/03_train_tiny_gpt.py` line 150 uses `copy.deepcopy(model.state_dict())` for this reason.

### Problem 5 (explain aloud)

Explain to a colleague, in under a minute, why the validation loss at the early-stopping checkpoint should not be reported as the model's performance, and what to report instead.

**Model answer.** "Early stopping looks at the validation loss at every check and keeps the checkpoint where it was lowest. Each value measures loss on the particular validation rows. Those values also decide which later checks are reached. Online checkpoint selection can bias the selected validation value; its direction and size are not guaranteed. The validation rows were used to make a choice, so they are no longer an independent test of that choice. In our runs with 20 validation rows the selected value was about 0.011 below the same predictor's test loss on average. So I report the validation value as what it is, a selection measurement, and I report performance on test rows that no decision has read, evaluated once after the checkpoint and every hyperparameter are fixed. If I compare several sealed predictors on test, I report all of them, not the best one."

### Problem 6 (coding: AdamW with a mask, checked against PyTorch)

Write one decoupled step with a coordinate mask, run five steps on fixed gradients, and compare with `torch.optim.AdamW` using parameter groups.

<!-- run:NN10-26 -->
```python
import numpy as np
import torch


def adamw_step(theta, g, m, v, t, mask, lr, lam_d, b1=0.9, b2=0.999, eps=1e-8):
    """One decoupled step. Moments from the raw gradient; decay kappa = lr * lam_d on masked coordinates."""
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    u = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    theta = theta - u - lr * lam_d * mask * theta       # decay uses the OLD theta
    return theta, m, v


rng = np.random.default_rng(0)
theta = rng.standard_normal(4)
mask = np.array([1.0, 1.0, 1.0, 0.0])                   # last coordinate plays the bias
lr, lam_d = 0.05, 0.3
grads = rng.standard_normal((5, 4))                     # five fixed data gradients

m, v, ours = np.zeros(4), np.zeros(4), theta.copy()
for t in range(1, 6):
    ours, m, v = adamw_step(ours, grads[t - 1], m, v, t, mask, lr, lam_d)

w = torch.tensor(theta[:3], dtype=torch.float64, requires_grad=True)
b = torch.tensor(theta[3:], dtype=torch.float64, requires_grad=True)
opt = torch.optim.AdamW([{"params": [w], "weight_decay": lam_d}, {"params": [b], "weight_decay": 0.0}], lr=lr)
for t in range(1, 6):
    w.grad = torch.tensor(grads[t - 1, :3])
    b.grad = torch.tensor(grads[t - 1, 3:])
    opt.step()
theirs = np.concatenate([w.detach().numpy(), b.detach().numpy()])
print("ours:  ", np.round(ours, 10).tolist())
print("torch: ", np.round(theirs, 10).tolist())
print("largest difference below 1e-12:", float(np.abs(ours - theirs).max()) < 1e-12)
```
<!-- out:NN10-26 -->
```text
ours:   [0.3300968766, -0.0958739852, 0.5612234409, -0.0250238325]
torch:  [0.3300968766, -0.0958739852, 0.5612234409, -0.0250238325]
largest difference below 1e-12: True
```

**Solution, line by line.**

1. `adamw_step` updates the moments from the raw gradient `g` (the decay never enters `m` or `v`), computes `u` with bias correction, and subtracts `lr * lam_d * mask * theta` from the old `theta`. The mask makes the last coordinate a bias with no decay.
2. Five fixed gradients are drawn once with seed 0, so both implementations see the same inputs.
3. In PyTorch the mask becomes two parameter groups: the first three coordinates with `weight_decay=0.3`, the last with `0.0`. Writing `w.grad` and `b.grad` by hand and calling `opt.step()` applies one update with those gradients.
4. The two results agree to ten printed decimals and to within `10⁻¹²`. This confirms the convention: PyTorch's AdamW subtracts `lr·weight_decay·θ_old`, outside the moments.
5. A variation to try: apply the decay to the updated `theta` (after subtracting `u`) instead of the old one, rerun, and read how large the difference from PyTorch becomes. Predict its size first from section 2's expansion.

### Problem 7 (connects to machine learning: the Transformer's dropout)

The base Transformer uses `P_drop=0.1`. (a) Give `r`, the values of `S` and `Var(S)`. (b) In the post-norm sub-layer `LayerNorm(x+Dropout(F(x)))` with fixed `x` and `F(x)`, is the expected input to the layer normalization equal to its evaluation-mode input? Is the expected output equal to the evaluation-mode output?

**Solution.**

1. (a) `P_drop` is a drop probability (PyTorch convention, `nn.Dropout(dropout)` in `code/transformer.py`), so `r=1−0.1=9/10`.
2. `S=10/9` with probability 9/10 and 0 with probability 1/10. `E[S]=(10/9)(9/10)=1`. `E[S²]=(100/81)(9/10)=10/9`. `Var(S)=10/9−1=1/9`.
3. (b) Input to the normalization: `x+S⊙F(x)`. Its expectation, entry by entry, is `x+E[S]F(x)=x+F(x)`, the evaluation-mode input. Yes, by linearity of expectation (section 4).
4. Output: with unit gains and zero shifts, LayerNorm subtracts the row mean and divides by `sqrt(row variance + ε)`, where `ε>0`. This denominator depends on the masked row. Section 5’s ReLU example shows why a nonlinear operation needs its own check; the LayerNorm calculation below proves that this normalization can also break the mean identity.
5. Reading: deterministic evaluation need not equal the average over masks. Small masked variance `F(x)²(1−r)/r=F(x)²/9` suggests testing whether the approximation is close; it does not by itself give an error bound through LayerNorm. No Transformer approximation error is measured here.

**By hand, every step.** A numerical LayerNorm counterexample: set `x=(0,0)`, `F(x)=(1,0)`, independent coordinate masks with `r=9/10`, unit gains and zero shifts. Use `ε=1/4` to make the arithmetic readable; this is a teaching choice, not PyTorch's default. For a row `z=(z₁,z₂)`, define `μ=(z₁+z₂)/2`, `v=((z₁−μ)²+(z₂−μ)²)/2`, and `N(z)=(z−μ)/sqrt(v+ε)`. [NN11](11_normalization_and_state.md) derives this operation in full.

1. The second branch entry is zero, so its mask has no effect. The residual row is `(0,0)` with probability `1/10`, or `(10/9,0)` with probability `9/10`.
2. The mean residual row is `(9/10)(10/9,0)=(1,0)=x+F(x)`.
3. At `(0,0)`, `μ=v=0`; dividing the zero centered entries by `sqrt(1/4)=1/2` gives `N=(0,0)`.
4. At `(10/9,0)`, `μ=5/9`, centered entries are `(5/9,−5/9)`, and `v=25/81`.
5. Add epsilon: `25/81+1/4=181/324`. The denominator is `sqrt(181)/18`. Divide: `N=(10/sqrt(181),−10/sqrt(181))`.
6. Average: `E[N]=(9/sqrt(181),−9/sqrt(181))`.
7. Normalize the mean row `(1,0)` instead: `μ=1/2`, `v=1/4`, denominator `sqrt(1/2)`, hence `N(E[z])=(1/sqrt(2),−1/sqrt(2))`. The first coordinates differ: their squares are `81/181` and `1/2`, and `162≠181`.

**Say it aloud.** "The mean input is unchanged, but normalizing each possible row and then averaging gives a different answer from normalizing the mean row."

**In Python, line by line.** Enumerate both effective outcomes, with exact input arithmetic and square roots displayed to six decimal places.

<!-- run:NN10-29 -->
```python
from fractions import Fraction as F
import math

r, eps = F(9, 10), F(1, 4)
x, branch = (F(0), F(0)), (F(1), F(0))


def norm(row):
    mean = sum(row) / len(row)
    centered = [z - mean for z in row]
    variance = sum(z * z for z in centered) / len(row)
    return [float(z) / math.sqrt(float(variance + eps)) for z in centered]


mean_input, mean_output = [F(0), F(0)], [0.0, 0.0]
for bit, probability in ((0, 1 - r), (1, r)):
    # The second branch entry is zero; its independent mask has no effect.
    row = [x[j] + bit * branch[j] / r for j in range(2)]
    normalized = norm(row)
    mean_input = [old + probability * z for old, z in zip(mean_input, row)]
    mean_output = [old + float(probability) * z for old, z in zip(mean_output, normalized)]
    print(f"M1={bit}: probability {probability}, row {[str(z) for z in row]}, "
          f"LayerNorm {[round(z, 6) for z in normalized]}")
evaluation = [a + b for a, b in zip(x, branch)]
print("mean input equals evaluation input:", mean_input == evaluation)
print("mean LayerNorm:", [round(z, 6) for z in mean_output])
print("LayerNorm of mean:", [round(z, 6) for z in norm(mean_input)])
print("first coordinate from hand formulas:", round(9 / math.sqrt(181), 6), round(1 / math.sqrt(2), 6))
```
<!-- out:NN10-29 -->
```text
M1=0: probability 1/10, row ['0', '0'], LayerNorm [0.0, 0.0]
M1=1: probability 9/10, row ['10/9', '0'], LayerNorm [0.743294, -0.743294]
mean input equals evaluation input: True
mean LayerNorm: [0.668965, -0.668965]
LayerNorm of mean: [0.707107, -0.707107]
first coordinate from hand formulas: 0.668965 0.707107
```

- `norm` computes the row mean, centered entries and divisor-two variance, then adds positive `eps` inside the square root.
- The loop weights each input and normalized output by its probability. No random sampling is needed.
- `mean_input == evaluation` checks the residual mean identity exactly. The last three lines compare the two normalization routes and the hand formulas.

### Problem 8 (hard: the expected dropout loss with three coordinates)

`h=(1,2,−1)`, `w=(2,−1,1)`, `y=0`, `r=2/3`, independent masks. Compute the expected loss `E[(wᵀH̃−y)²/2]` and its gradient with respect to `w` from the formulas, and say how you would check both.

**Solution.**

1. `μ=wᵀh=2·1+(−1)·2+1·(−1)=2−2−1=−1`.
2. `(μ−y)²=1`.
3. `Σ_jw_j²h_j²=4·1+1·4+1·1=9`.
4. `(1−r)/r=(1/3)/(2/3)=1/2`.
5. `E[loss]=(1+(1/2)·9)/2=(1+9/2)/2=(11/2)/2=11/4`.
6. Gradient: `(μ−y)h=(−1)(1,2,−1)=(−1,−2,1)`; `(1−r)/r·h²⊙w=(1/2)(1·2, 4·(−1), 1·1)=(1,−2,1/2)`; sum `(0,−4,3/2)`.
7. Check: enumerate the 8 masks, with probability `(2/3)^k(1/3)^(3−k)` for `k` kept units, compute each loss and gradient and average with these probabilities. Done with `fractions.Fraction` while writing this problem, the enumeration gives `11/4` and `(0,−4,3/2)`. The first coordinate of the gradient is zero: the data term and the dropout term cancel exactly there.
8. Reading: the deterministic loss is `1/2`; dropout's expected loss is `11/4`. The extra `9/4` is the penalty `(1−r)/(2r)·Σw_j²h_j²` that dropout adds for this linear model.

## Notebook

The companion notebook is [pqNN10_regularization_dropout_and_stopping.ipynb](../../../notebooks/prereq_steps/pqNN10_regularization_dropout_and_stopping.ipynb) (source of truth: the `.py` file beside it). It follows this chapter's order: the penalty and its gradient, the SGD equivalence and its order effect, the first Adam step on both routes, the zero-gradient comparison, the dropout law by enumeration and by sampling, the joint masks and the nonlinear counterexample, the stored-mask gradient check, the patience rule, and the overfitting experiment with every remedy. Every code cell is preceded by what it does, a line to say aloud and a prediction to write down, and followed by what to notice. Values marked `# <- edit me` are yours to change: `λ`, `λ_d`, `r`, the patience, the number of training rows and the noise. It draws this chapter's figures live, adds a plot you can change, and ends with five exercises with worked answers that run. It uses only the standard library, NumPy and Matplotlib and takes well under a minute on a CPU.

## Sources

**Primary sources**

1. Ilya Loshchilov and Frank Hutter, "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101v3. <https://arxiv.org/abs/1711.05101>; full text <https://arxiv.org/pdf/1711.05101>. Accessed 2026-12-08. Section 2: equation (1), weight decay as `θ_(t+1)=(1−λ)θ_t−α∇f_t(θ_t)`; Proposition 1 (weight decay equals L2 for standard SGD with `λ′=λ/α`) and the remark that the best L2 coefficient is then tied to the learning rate; Algorithm 2 (Adam with L2 in line 6 and decoupled decay in line 12, multiplied by the schedule multiplier `η_t`); Proposition 2 (no L2 coefficient reproduces decoupled decay for an adaptive preconditioner that is not a multiple of the identity); the sentence that with L2 "weights x with large typical gradient magnitude s are regularized by a smaller relative amount". Used in the step-by-step parts of sections 2 and 3.
2. Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", Journal of Machine Learning Research 15 (2014) 1929-1958. <https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf>. Accessed 2026-12-08. Section 2 and Figure 2 (a unit "present with probability p" in training; weights multiplied by `p` at test time; "approximate averaging method"); section 10, printed page 1951 ("Another way to achieve the same effect is to scale up the retained activations by multiplying by 1/p at training time and not modifying the weights at test time"; "E[r_b]=1 and Var[r_b]=(1−p)/p"). In this paper `p` is the retention probability. Used in sections 4 and 5.
3. Lutz Prechelt, "Early Stopping — but when?", in *Neural Networks: Tricks of the Trade* (1998); author's manuscript <https://page.mi.fu-berlin.de/prechelt/Biblio/stop_tricks1997.pdf>. Accessed 2026-12-08. Section 1.2 (the basic recipe: train on the training set, evaluate the validation set periodically, use the weights of the best check); section 1.3 (real validation curves have many local minima; "the validation set is finite and thus not perfectly representative"); section 2 ("What we need is a predicate that tells us when to stop training. We call such a predicate a stopping criterion"; the result of training "is then the set of weights that exhibited the lowest validation error"; the test error "is not known to the training algorithm"). Used in section 7.
4. Ashish Vaswani and others, "Attention Is All You Need", arXiv:1706.03762, 2017. <https://arxiv.org/pdf/1706.03762>. Accessed 2026-12-08. Section 5.4, "Residual Dropout": dropout on each sub-layer's output before the residual addition and on the embedding plus positional-encoding sums, `P_drop=0.1` for the base model; label smoothing `ε_ls=0.1`. Used in sections 4 and 5 and in Problem 7.
5. PyTorch 2.15 documentation, `torch.optim.AdamW`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html>. Accessed 2026-12-08. The algorithm line `θ_t←θ_(t−1)−γλθ_(t−1)`; `weight_decay` "weight decay coefficient (default: 1e-2)". Used in sections 2 and 3 and Problem 6.
6. PyTorch 2.15 documentation, `torch.optim.Adam`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html>. Accessed 2026-12-08. `weight_decay` "weight decay (L2 penalty) (default: 0)"; the algorithm line "if λ≠0, g_t←g_t+λθ_(t−1)"; epsilon added outside the square root. Used in section 3.
7. PyTorch 2.15 documentation, `torch.nn.Dropout`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html>. Accessed 2026-12-08. "During training, randomly zeroes some of the elements of the input tensor with probability p"; the elements "are sampled from a Bernoulli distribution"; "the outputs are scaled by a factor of 1/(1-p) during training"; "during evaluation the module simply computes an identity function"; default `p` 0.5. Used in sections 4 and 6.
8. PyTorch 2.15 documentation, `torch.nn.Module` (methods `eval` and `train`). <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html>. Accessed 2026-12-08. `eval()`: "Set the module in evaluation mode. This has an effect only on certain modules", with Dropout and BatchNorm as examples. Used in section 4.
9. Python 3.13 documentation, `fractions`. <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. "The fractions module provides support for rational number arithmetic." Used in every exact check.

10. Python 3.13, [`math.isfinite`](https://docs.python.org/3.13/library/math.html#math.isfinite), and NumPy 2.5, [`numpy.isfinite`](https://numpy.org/doc/2.5/reference/generated/numpy.isfinite.html). Opened 2026-12-08. Python: "Check if x is neither an infinity nor a NaN"; NumPy: "Test element-wise for finiteness". Used for the stopping policy's failure guard.

11. PyTorch 2.15, [`torch.get_rng_state`](https://docs.pytorch.org/docs/2.15/generated/torch.get_rng_state.html). Opened 2026-12-08: "The returned state is for the default generator on CPU only." Used in section 6's device-specific stream explanation.
12. PyTorch 2.15, [`torch.cuda.get_rng_state`](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.get_rng_state.html). Opened 2026-12-08: "Return the random number generator state of the specified GPU as a ByteTensor." Used in section 6.
13. PyTorch 2.15, [`torch.nn.LayerNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html). Opened 2026-12-08. The formula adds epsilon inside the square root and applies gain and shift afterward; "The variance is calculated via the biased estimator". Used in Problem 7's divisor-two example.

**Secondary sources to expand with**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), chapter 7, "Regularization for Deep Learning". <https://www.deeplearningbook.org/>. The textbook treatment of parameter norm penalties, early stopping and dropout in one chapter. (The book's front page and table of contents were opened; the chapter text is cited by its title only.)
- Aston Zhang, Zachary Lipton, Mu Li and Alexander Smola, *Dive into Deep Learning*, section "Dropout". <https://d2l.ai/chapter_multilayer-perceptrons/dropout.html>. A from-scratch implementation with the `1/(1−p)` rescaling and the train and evaluation distinction, in runnable code.
- Andrej Karpathy and others, CS231n course notes, "Neural Networks Part 2: Setting up the Data and the Loss". <https://cs231n.github.io/neural-networks-2/>. Short practical notes on L2 regularization and inverted dropout, with the reason for scaling at training time.

**Unverified**

- Problem 7 supplies a finite LayerNorm counterexample, not a measured Transformer approximation error. Whether small dropout rates make that error small in a given Transformer remains unverified here.
- Prechelt's chapter is cited from the author's 1997 manuscript; the page numbers of the printed book chapter were not checked.
