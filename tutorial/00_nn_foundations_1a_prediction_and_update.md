# Neural Networks Foundations 1A: One prediction and one update

> **Level:** 101. Assumes signed multiplication, addition and comparison; links below supply those prerequisites.
> **Goal:** Explain each quantity in one binary prediction, calculate one perceptron mistake update, and state exactly what that step establishes.
> **Code:** [nn1a.py](../code/nn/nn1a.py) and [tests](../code/nn/test_nn_nn1a.py). · notebook: [notebooks/nb00n_1a_prediction_and_update.ipynb](../notebooks/nb00n_1a_prediction_and_update.ipynb)
> **Time:** Study one unit per sitting. Attempt the changed-input exercise before opening its solution. This is a study suggestion, not a measured completion time.

This companion expands the opening of [NN1](00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron). It also prepares the weighted-vote opening of [Chapter 3](03_neural_networks_from_zero.md#31-the-neuron-a-weighted-vote). Stay in that existing course route: learn one prediction here, then return for XOR, nonlinear features, activations and deeper networks. The protected [neurons and representations reference](../prereq/research/neural_networks/01_neurons_and_representations.md) remains an additional source of explanations. We borrow its separation of inputs, parameters and outputs without changing that source.

> **Mental model:** Inputs describe the example. Parameters describe the retained rule. Evaluation computes an answer; a mistake update changes that rule and requires a new evaluation.

You need no derivatives, matrices, downloads, paid services or GPU. For running the examples, first learn to launch Python from [the preserved terminal lesson](../prereq/lessons/01_foundations/001_learning_and_running_python.md). From the repository root use each unit's command. The script displays results and writes no files. The terminal reader executes labeled shell fences; each is followed directly by its observed text output. Author outputs are retained in examples.txt (local/historical artifact omitted).

The program uses Python tuples for ordered inputs and weights, `*` for multiplication, and `>=` for comparison including equality. Here `0.5` means one half and `0.25` means one quarter; review [decimal places](00_math_foundations_1a_arithmetic.md#decimal-place) if those spellings are unfamiliar. Small integers, halves and quarters keep these calculations exact in binary floating point. A **feature** is an input measurement supplied to the model. Physical units explain the first score; later update fixtures use fixed numerical feature scales. A learning rate depends on that scale convention. Changing units requires reconsidering the numerical parameters and update rule.

**Prediction: ____ (write it in your log before continuing).** Will fixing the input-one example in §A.11 necessarily lower the number of dataset mistakes? Give a reason before looking at its output. For paper study, record this on a fresh page. In the terminal reader record it in the lesson log; the reader gates later sections until the field is filled.

The reader's lesson ID is `day0/nn_foundations_1a_prediction_and_update`. It creates `work/day0/nn_foundations_1a_prediction_and_update/log.md`; runs go into `raw/<section>-<block>.txt` in that folder, with timestamped files for reruns. It saves navigation in `.progress.json` in the same folder. These are reader-created files; the validation here uses a synthetic temporary portfolio.

## Reading route

- [1. Measurements, parameters and results](#roles)
- [2. One contribution, including zero and negative values](#contribution)
- [3. Two contributions with compatible units](#sum)
- [4. Bias is baseline; weight is sensitivity](#bias)
- [5. Turn a score into a binary prediction](#threshold)
- [6. Target, mistake and loss are different quantities](#mistake)
- [7. Bridge category digits to signed labels](#encoding)
- [8. One update after a missed positive](#positive)
- [9. One update after a false positive](#negative)
- [10. No update, zero input and a step that is too small](#boundary)
- [11. One example is not a dataset or a capability proof](#limits)

<a id="roles"></a>
## A.1 Measurements, parameters and results

**Prerequisite.** You can multiply signed numbers; use [Arithmetic 1A](00_math_foundations_1a_arithmetic.md#signed-product) if you cannot explain a product's sign. **Goal.** Identify what comes from the example and what belongs to the model before calculating.

Imagine a toy sorting rule for a package. Its **input measurement** is the package's mass, written $x$. A **parameter** is a number the rule retains between packages. We choose a **weight**, $w$, that converts mass into score points. A **computed value** is produced by combining an input and a parameter. Nothing about these roles depends on which number is largest. The same number can occur in different roles.

Write $c=wx$. We say “the contribution c equals weight w times input x.” Here $x=3$ kilograms and $w=2$ points per kilogram. Therefore $c=2\times3=6$ points: each kilogram contributes two points, and there are three kilograms. The input describes this package. The weight describes the rule applied to every package. The contribution describes the result of applying that rule to this package.

Now use a package with mass four kilograms. Keep the rule fixed. Its contribution becomes eight points, while the weight stays two. Changing the input is **evaluation**: using an existing rule. Changing the weight is a parameter change. Later, a target and an update rule will justify a particular parameter change; merely seeing a new input does not do so.

**Boundary.** A stored input is still data even if its value never changes in a small experiment. A computed value is not a parameter simply because we give it a variable name.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit roles
```

```text
input=3 weight=2 contribution=6
changed input=4 same weight=2 contribution=8
```

**Independent changed-input exercise.** Use x=5 and w=3. Name each role, compute c, then evaluate x=2 without changing the model.

<details>
<summary>Explained solution — open after an attempt</summary>

The input is the measurement, the parameter is w=3, and c=15 is computed. With x=2, c=6. Evaluation changed the contribution, not the retained weight.

</details>

**✅ Readiness.** Explain why seeing a different contribution does not establish that learning occurred. If you can give only a number, revisit the distinction before going on.

<a id="contribution"></a>
## A.2 One contribution, including zero and negative values

**Prerequisite.** You can distinguish the three roles in §A.1. **Goal.** Explain the direction of a weighted contribution, rather than memorizing “more input means more output.”

Keep $c=wx$; we say “c equals w times x.” For $w=2$ and $x=3$, repeated addition gives $2+2+2=6$. A **positive weight** makes an increase in the input raise its contribution. A **negative weight** makes an increase lower its contribution. The weight describes sensitivity to that measurement, not whether the measurement is morally good or bad.

Our first package example used nonnegative mass. For signed examples, use a sensor's deviation from a reference instead: a negative input means below that reference. With $w=-2$ and $x=3$, $c=-6$, because three equal contributions of minus two add to minus six. With $x=-3$ and the same weight, $c=6$: a downward deviation times a downward sensitivity produces an upward score contribution. The arithmetic rule has not changed; the input's meaning has.

Two different causes can produce a zero contribution. If $x=0$ and $w=2$, the measurement supplies no amount to multiply. If $x=3$ and $w=0$, this model ignores that measurement. A zero contribution alone cannot tell you which cause occurred. Do not infer that a sensor was absent from a zero score term.

**Boundary.** Negative weights are permitted. They do not turn a signed sensor input into a probability. A contribution is a score term and can have either sign.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit contribution
```

```text
2 * 3 = 6
2 * 0 = 0
-2 * 3 = -6
-2 * -3 = 6
0 * 3 = 0
```

**Independent changed-input exercise.** Compute contributions for (x,w)=(4,-3), (0,-3), and (-4,-3). Which case has a zero measurement?

<details>
<summary>Explained solution — open after an attempt</summary>

The contributions are -12, 0, and 12. Only the middle case has x=0. In the last case both factors are negative, so the product is positive.

</details>

**✅ Readiness.** Explain both ways a contribution can vanish, and give a case where increasing x lowers c. If you can give only a number, revisit the distinction before going on.

<a id="sum"></a>
## A.3 Two contributions with compatible units

**Prerequisite.** You can explain each signed product and add signed numbers; see [signed addition](00_math_foundations_1a_arithmetic.md#signed-add). **Goal.** Combine two measurements without treating unlike units as interchangeable.

A toy sorting rule uses mass $x_1$ in kilograms and delay $x_2$ in hours. A **subscript** identifies the measurement: we say “x sub one” and “x sub two.” It is an identifier, not multiplication by one or two. Choose $w_1=2$ points per kilogram and $w_2=-1$ point per hour. Both products then have the same unit, points. We can add them even though the original measurements had different units.

Write $u=w_1x_1+w_2x_2$. We say “u equals w sub one times x sub one, plus w sub two times x sub two.” The **weighted sum** is the sum of separately weighted contributions. For $x_1=3$ kilograms and $x_2=2$ hours, first compute $2\times3=6$ points. Next compute $-1\times2=-2$ points. Finally add the compatible amounts: $u=6+(-2)=4$ points. Addition combines contributions; it does not erase the reason each term has its value.

For mass one kilogram and delay six hours, the same parameters produce contributions two and minus six, so the sum is minus four. We have evaluated another example, not retrained the rule. Larger mass and longer delay can push in opposite directions.

**Boundary.** Adding three kilograms directly to two hours is meaningless here. Weights must convert to compatible score units. Changing the measurement scale without changing its weight changes the model. This lesson fixes its scales; the update later uses numerical features measured on those fixed scales.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit sum
```

```text
contributions=6,-2 total=4
changed contributions=2,-6 total=-4
```

**Independent changed-input exercise.** Use x1=2 kg, x2=3 hours with the same weights. Then double only the delay. Calculate both sums.

<details>
<summary>Explained solution — open after an attempt</summary>

The first contributions are 4 and -3 points, giving 1 point. Doubling delay gives 4 and -6 points, hence -2 points. The mass contribution did not change.

</details>

**✅ Readiness.** Explain why kilograms and hours cannot be added directly but their weighted contributions can. If you can give only a number, revisit the distinction before going on.

<a id="bias"></a>
## A.4 Bias is baseline; weight is sensitivity

**Prerequisite.** You can compute a weighted sum. **Goal.** Explain how bias differs from a weight using two evaluations.

A **bias**, $b$, is a score contribution that does not multiply any input. It supplies the baseline score when all inputs are zero. Write $s=wx+b$. We say “score s equals weight w times input x, plus bias b.” The **score** is the total before we make a class decision. A negative baseline is allowed; it means the rule starts below the decision threshold we will define next.

Choose $w=2$ and $b=-3$, with fixed numerical input scale. At $x=0$, $s=2\times0-3=-3$. At $x=2$, $s=2\times2-3=1$. At $x=3$, $s=2\times3-3=3$. The increase from input two to input three is one input unit, and the score increase is two points. The bias appears in both evaluations, so it does not change that difference.

Keep $w=2$ but replace $b=-3$ with $b=-1$. At $x=2$, the score becomes $4-1=3$. Every input's score rises by two, since the baseline rose by two. In contrast, increasing the weight changes each score by an amount proportional to its input. The weight is **sensitivity**: the score change per input unit when other measurements stay fixed. Bias is **baseline**: an additive starting amount.

**Boundary.** An input equal to zero does not force a zero score. It removes that weighted contribution, leaving the bias and any other contributions. Bias does not mean statistical bias in an estimate here; we use the word only for this additive parameter.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit bias
```

```text
input=0 score=-3
input=2 score=1
input=3 score=3
changed bias=-1 input=2 score=3
```

**Independent changed-input exercise.** With w=-2 and b=1, compute scores at x=0 and x=3. Raise b to 4 and recompute both.

<details>
<summary>Explained solution — open after an attempt</summary>

The first scores are 1 and -5. The new scores are 4 and -2. Both rose by 3, but their difference remains -6 because the weight and input difference stayed fixed.

</details>

**✅ Readiness.** Explain which parameter changes the baseline and which changes the score difference between two inputs. If you can give only a number, revisit the distinction before going on.

<a id="threshold"></a>
## A.5 Turn a score into a binary prediction

**Prerequisite.** You can calculate the score and compare signed numbers to zero. **Goal.** State and apply a complete decision rule, including equality.

A **class** is one of the named categories a rule can choose. **Binary** means there are two categories. In this toy problem, class zero means reject and class one means accept. The digits name categories; class one is not “one point of score.” A **prediction**, $\hat y$, is the category chosen by the model. We say “y hat.” The hat distinguishes the chosen answer from an observed target, which comes next.

Use the **threshold** zero: the dividing score value. Define $\hat y=1$ if $s\ge0$, otherwise $\hat y=0$. We say “predict one if the score is greater than or equal to zero; otherwise predict zero.” At score minus two, the condition is false, so predict zero. At zero, equality satisfies the condition, so predict one. At two, it is also true, so predict one. Writing only “positive means one” leaves the zero case undefined.

The threshold discards information. Scores zero and two receive the same class despite having different values. The score is not a probability; a score of two cannot mean a probability of two. Nor does a score alone establish confidence. We have specified a decision rule, not a calibrated account of uncertainty.

**Boundary.** If another implementation assigns zero to class zero, it implements a different rule. Tiny numerical changes near zero may change the class. Our examples use exact small integers and halves to make the equality convention visible without rounding ambiguity.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit threshold
```

```text
score=-2 prediction=0
score=0 prediction=1
score=2 prediction=1
```

**Independent changed-input exercise.** Apply this rule to scores -1, 0, and 5. Then explain which prediction changes under a strict s>0 rule.

<details>
<summary>Explained solution — open after an attempt</summary>

The predictions are 0, 1, 1. Only score zero changes to prediction 0 under the strict rule. The other scores are on the same side in both rules.

</details>

**✅ Readiness.** Explain why a score and a prediction are different objects, and say what happens at equality. If you can give only a number, revisit the distinction before going on.

<a id="mistake"></a>
## A.6 Target, mistake and loss are different quantities

**Prerequisite.** You can obtain a prediction from a score. **Goal.** Detect an error without confusing the target with a measurement or score.

A **target**, $y$, is the supplied correct class for this example. It comes from the task's labeling process, not from the current model. We say “y is the target.” A **mistake** occurs when prediction and target disagree. Define $m=1$ on a mistake and $m=0$ otherwise. We say “mistake flag m is one if y hat differs from y.” This comparison uses category identity, not subtraction of score points.

A **loss** is a numerical penalty used to assess an answer. For this lesson use **zero-one loss**, $L=m$. We say “loss L equals the mistake flag.” A score of minus two predicts class zero. If the target is one, the loss is one. A score of two also gives loss one if its target is zero. The magnitude of the score does not measure this loss. A score of two with target one gives loss zero.

At score zero, our prediction is one. With target zero, the loss is one; with target one, it is zero. Thus even the boundary's mistake status needs both the prediction convention and the target. “Score zero means no error” is false.

**Boundary.** Zero-one loss cannot distinguish a slightly wrong score from a very wrong score. Other losses can serve other purposes. Do not differentiate this threshold to obtain the update in this companion. We will state a discrete mistake rule, not claim that it is a gradient of zero-one loss.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit mistake
```

```text
score=-2 prediction=0 target=1 loss=1
score=2 prediction=1 target=1 loss=0
score=0 prediction=1 target=0 loss=1
score=0 prediction=1 target=1 loss=0
```

**Independent changed-input exercise.** For score -3, calculate prediction and loss for target 0, then target 1. Which quantity changes?

<details>
<summary>Explained solution — open after an attempt</summary>

The prediction remains 0. Loss is 0 for target 0 and 1 for target 1. The target and loss change; the unchanged score keeps the model prediction unchanged.

</details>

**✅ Readiness.** Explain why neither a score nor a target alone lets you decide whether the model made a mistake. If you can give only a number, revisit the distinction before going on.

<a id="encoding"></a>
## A.7 Bridge category digits to signed labels

**Prerequisite.** You can compare a prediction to a target. **Goal.** Translate label representations explicitly before using an update formula.

The decision rule uses targets $y\in\{0,1\}$. We say “y belongs to the set containing zero and one.” Our update uses a **signed label**, $t\in\{-1,+1\}$, a numerical direction attached to the same category. Negative class becomes minus one. Positive class becomes plus one. This is a change of representation, not a new target and not a score computed by the model.

Use $t=2y-1$. We say “t equals two times y minus one.” For $y=0$, multiplication gives zero and subtraction gives $t=-1$. For $y=1$, multiplication gives two and subtraction gives $t=+1$. The conversion preserves which class is correct while making the two possible update directions opposite.

Why translate? Multiplying by $t$ lets one expression either add or subtract a change. Directly substituting a zero target into that expression would give a zero change for every negative example. That would fail precisely when a negative target needs the score lowered. Our code accepts zero-one targets and performs the translation inside `update`; it rejects a target of minus one so callers cannot silently mix representations.

**Boundary.** An input of minus one is perfectly valid for a signed measurement. A target of minus one is invalid for this function's interface. Validation depends on the quantity's role. The prediction remains zero or one even though the internal update label has a different encoding.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit encoding
```

```text
target=0 signed label=-1
target=1 signed label=+1
```

**Independent changed-input exercise.** Convert targets 1, 0, 0 to signed labels. Explain the change produced by using raw y=0 as an update multiplier.

<details>
<summary>Explained solution — open after an attempt</summary>

The labels are +1, -1, -1. A raw zero multiplier erases the proposed change. A signed -1 multiplier reverses its direction, which is needed to lower a falsely positive score.

</details>

**✅ Readiness.** Explain why signed labels do not imply that predictions or zero-one loss should also be minus one. If you can give only a number, revisit the distinction before going on.

<a id="positive"></a>
## A.8 One update after a missed positive

**Prerequisite.** You can calculate two contributions, bias, prediction, mistake and signed label. **Goal.** Change the parameters once, then re-evaluate the same input.

A **learning rate**, $\eta$, is a chosen positive step size. We say “eta.” Here features use fixed numerical scales; this rate belongs to that convention. A **missed positive** is a prediction of zero when the target is one. An **update** replaces parameters with new values. On a mistake, use $w_i'=w_i+\eta t x_i$ and $b'=b+\eta t$. We say “new weight i equals old weight i plus eta times signed label times input i; new bias equals old bias plus eta times signed label.” The index $i$ names an input position: first or second in this pair. The prime means new, not derivative. The rule acts only after comparing the prediction to the target.

Take $x=(2,1)$, $w=(0,0)$, $b=-2$, target $y=1$, and $\eta=0.5$. Parentheses hold an ordered pair: the first weight multiplies the first input. First compute $s=0\times2+0\times1-2=-2$. Predict zero, which differs from target one. Convert to $t=+1$.

The first weight change is $0.5\times1\times2=1$, so $w_1'=1$. The second is $0.5\times1\times1=0.5$, so $w_2'=0.5$. The bias change is $0.5\times1=0.5$, so $b'=-1.5$. The inputs and target stay fixed. Now compute a fresh score: $s'=1\times2+0.5\times1-1.5=1$. Its prediction is one, so this example's new loss is zero. That is a measured result for this fixture, not a promise about every step.

**Boundary.** Even for a positive target, a negative input causes a negative weight change. What matters is how the changed weight contributes when multiplied by that same input again. Do not replace the formula with “increase every weight.”

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit positive
```

```text
before score=-2 prediction=0 target=1 mistake=1
label=+1 weights=1,0.5 bias=-1.5
after score=1 prediction=1 mistake=0
```

**Independent changed-input exercise.** Use x=(1,2), w=(0,0), b=-1, y=1 and eta=0.25. Calculate all new parameters and the new prediction.

<details>
<summary>Explained solution — open after an attempt</summary>

The old score is -1 and the model makes a mistake. Changes are 0.25, 0.5 and 0.25. New weights are (0.25,0.5), bias is -0.75. New score is 0.25+1-0.75=0.5, hence prediction 1.

</details>

**✅ Readiness.** Explain which quantities remain fixed during an update and why the prediction must be recomputed. If you can give only a number, revisit the distinction before going on.

<a id="negative"></a>
## A.9 One update after a false positive

**Prerequisite.** You can carry out the positive mistake update. **Goal.** Use the same rule for the opposite error, including the threshold boundary.

A **false positive** means the model predicted one while the target is zero. A **missed positive** meant prediction zero with target one. These are directions of error, not different algorithms. Convert target zero to $t=-1$ before applying the same parameter rule.

Take $x=(2,1)$, $w=(1,0)$, $b=0$, $y=0$, and $\eta=0.5$. The old score is $1\times2+0\times1+0=2$, so the model predicts one and makes a mistake. With $t=-1$, the changes are $0.5\times(-1)\times2=-1$, $0.5\times(-1)\times1=-0.5$, and $0.5\times(-1)=-0.5$ for the bias. Thus $w'=(0,-0.5)$ and $b'=-0.5$. Re-evaluate: $s'=0\times2-0.5\times1-0.5=-1$. Predict zero. This time the step repaired this example by lowering its score.

The sign matters. Reversing the update sign would raise this score to five instead of lowering it to minus one. Using raw target zero would leave the score at two. Both wrong implementations can look reasonable if tested only on correctly classified positives. Tests must exercise both error directions.

**Boundary.** For a negative target, reaching score zero still predicts one and remains a mistake. A negative example needs a strictly negative score under our equality rule. Keep that distinction when interpreting a reported score increase or decrease.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit negative
```

```text
before score=2 prediction=1 target=0 mistake=1
label=-1 weights=0,-0.5 bias=-0.5
after score=-1 prediction=0 mistake=0
```

**Independent changed-input exercise.** Use x=(1,), w=(1,), b=0, y=0 and eta=0.5. Find new parameters, score and loss.

<details>
<summary>Explained solution — open after an attempt</summary>

The old score is 1. New weight is 0.5 and bias is -0.5. New score is 0, so prediction remains 1 and loss remains 1. Lowering a score does not necessarily cross the chosen decision boundary.

</details>

**✅ Readiness.** Explain why the two mistake directions require opposite score changes, and why zero still fails a negative target. If you can give only a number, revisit the distinction before going on.

<a id="boundary"></a>
## A.10 No update, zero input and a step that is too small

**Prerequisite.** You can apply both mistake directions. **Goal.** Separate the update condition from the update's effect.

**Study stop 1: the condition.** On a correctly classified example we retain every parameter. We can write the full rule $w_i'=w_i+m\eta t x_i$, $b'=b+m\eta t$. We say “multiply the proposed change by the mistake flag.” With $m=0$, each change is zero. This compact formula is arithmetic, not differentiation. In code we retain the old values via the same zero multiplier.

For $x=(2,1)$, $w=(1,0)$, $b=0$ and target one, the score is two and the prediction is correct. New weights remain $(1,0)$ and bias remains zero. The existence of a target does not by itself trigger an update.

**Study stop 2: absent contributions.** Pause until you can explain why the previous example did not update. Now use $x=(0,0)$, $w=(2,-1)$, $b=0$ and target zero. Score zero predicts one, so there is a mistake. Both weight changes vanish because both inputs are zero. The bias changes by minus one half, making the new score minus one half. Bias enables this correction despite absent weighted contributions. An individual zero component similarly freezes only its own weight change.

**Study stop 3: direction versus repair.** Pause until you can explain why only the bias changed. Finally, take $x=(1)$, $w=(0)$, $b=-5$, target one, and rate one half. The mistake raises the weight to one half and bias to minus four and one half. The new score is minus four. It rose by one but still predicts zero. “Moves the score in the required direction” is weaker than “repairs the mistake.”

**Boundary.** A **square** means multiplying a number by itself: $x_i^2=x_i\times x_i$. We say “x sub i squared.” Minus two squared here means $(-2)\times(-2)=4$; zero squared is zero. In exact arithmetic on a mistaken example, the score change is $\eta t(x_1^2+x_2^2+1)$ for two inputs. We say “eta times t times the sum of squared inputs plus one.” Each weight change contributes $\eta t x_i^2$ after multiplying by its input again; the bias contributes $\eta t$. Since squares are nonnegative and the final one is positive, its direction follows t. This calculation concerns this same example, not other examples.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit boundary
```

```text
before score=0 prediction=1 target=0 mistake=1
label=-1 weights=2,-1 bias=-0.5
after score=-0.5 prediction=0 mistake=0
before score=2 prediction=1 target=1 mistake=0
label=+1 weights=1,0 bias=0
after score=2 prediction=1 mistake=0
before score=-5 prediction=0 target=1 mistake=1
label=+1 weights=0.5 bias=-4.5
after score=-4 prediction=0 mistake=1
```

**Independent changed-input exercise.** Use x=(0,2), w=(4,0), b=-2, y=1 and eta=0.25. Which weight stays fixed? Does the mistake disappear?

<details>
<summary>Explained solution — open after an attempt</summary>

The old score is -2. New weights are (4,0.5), bias -1.75, and score -0.75. The first weight stays 4 because its input is zero. The score rises but the prediction remains 0, so the mistake persists.

</details>

**✅ Readiness.** Explain why zero input can freeze a weight without freezing the bias, and why a directional improvement can leave loss unchanged. If you can give only a number, revisit the distinction before going on.

<a id="limits"></a>
## A.11 One example is not a dataset or a capability proof

**Prerequisite.** You can re-evaluate after an update and distinguish score direction from mistake removal. **Goal.** Limit your conclusion to what the experiment actually tests.

A **dataset** is a collection of examples and their targets. A **training pass** evaluates examples and applies a chosen update procedure; this companion runs only one specified step. **Dataset success** means meeting a declared criterion across that collection, not merely fixing the example just used. **Generalization** means performance on new examples from the intended task. **Representability** asks whether any allowed parameters can realize the desired answers. These questions require different evidence.

Use weight zero and bias minus one half. The dataset has input one with target one and input zero with target zero. Before updating, both scores are minus one half, so both predictions are zero. Update on the input-one mistake with rate one half. Weight becomes one half and bias becomes zero. The updated example's score is one half, so it is fixed. The input-zero example now has score zero and prediction one, so a previously correct example becomes wrong. Dataset errors stayed at one. Reusing a shared bias can help one example and hurt another.

This does not prove that the dataset is impossible: weight one and bias minus one half classify these two examples correctly. A failed parameter choice differs from impossibility across all choices. Nor would perfect answers on these two training examples establish generalization. You would need a specified distribution or task, fresh examples, and a measurement procedure that does not tune on the reported test set.

**Boundary.** XOR uses the four binary pairs and target one exactly when the inputs differ. Its impossibility for one threshold rule requires a proof over all permitted weights and biases. Repeated failed updates alone are not that proof. Continue to [NN1 §1.1](00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron) for the contradiction and chosen nonlinear features. Read its geometric language after you can explain [coordinates and vectors](00_math_foundations_2_linear_algebra.md); this companion does not require geometry. Hand-built features show representation, not that a learner found them.

**CPU check.** Predict the displayed values on paper first. This small command evaluates only this unit; it does not train a dataset or edit your portfolio.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit limits
```

```text
input=1 target=1 before=0 after=1
input=0 target=0 before=0 after=1
```

**Independent changed-input exercise.** For inputs 0 and 2 with targets 0 and 1, test weight 1 and bias -1. What can two correct predictions establish, and what cannot they establish?

<details>
<summary>Explained solution — open after an attempt</summary>

The scores are -1 and 1, giving correct predictions 0 and 1. This establishes that these parameters fit these examples and that the class can represent these two answers. It says nothing about unseen examples or whether a chosen training procedure finds the parameters.

</details>

**✅ Readiness.** Explain the difference between one-example repair, dataset success, generalization and representability using separate evidence for each. If you can give only a number, revisit the distinction before going on.

### 🔬 Do: test the claim at its actual scope

Use the `limits` unit as a controlled counterexample. The research move is **falsification**: challenge the claim that repairing one example necessarily improves the dataset. Keep the dataset, threshold convention and initial parameters fixed. Change only whether the single update has occurred. The baseline is the initial rule. The treatment is its updated rule. The metric is the number of mistakes over both examples, not the final score on the updated example. Record the predictions before and after in a table with columns input, target, before, after and changed correctness.

The experiment is deterministic, so there is no random-seed variance in this fixture. Numerical boundary conventions are a source of implementation variation: declare equality before comparing implementations. Your pre-run prediction should be in the log. Record your table under `work/day0/nn_foundations_1a_prediction_and_update/`. The exact command is `OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1a.py --unit limits`. Run the `limits` command in §A.11, or revisit that unit with `r` in the reader. Count the mistakes yourself. The author run fixes one example and breaks the other, leaving one mistake. The test suite independently checks this result.

What would change your mind? If the full fixed dataset had fewer mistakes after the specified step, this fixture would not falsify the claim. If a different equality convention changed the boundary answer, you would be testing a different rule. A successful fixture still does not show generalization, a convergence theorem, or an XOR solution. To extend the experiment, choose your own two-example dataset on paper, predict both outcomes, then use `score`, `predict` and `update` from `code/nn/nn1a.py` in a scratch script. Keep program code unchanged. State the feature scales and learning rate. Compare the whole dataset rather than selecting the one example that improved.

### 📓 Act: retain an explanation, not just a score

In `work/day0/nn_foundations_1a_prediction_and_update/log.md`, record the question, your prediction, fixed parameters and equality convention, observed predictions, dataset mistake counts, surprise and next step. Score the prediction as hit, near or miss and explain that judgment. Add a short abstract: claim, calculation that supports it, and the limit of the evidence. In your notes, explain one false positive, one missed positive, a no-update case and a zero-input case from memory. Retain your changed-input attempts before the solutions. A copied output cannot demonstrate that you can justify a step.

Open questions: What can a threshold rule express? Continue with [NN1's XOR proof](00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron). How do smooth networks learn? First use [Math 3A: From a change to a gradient](00_math_foundations_3a_change_to_gradient.md) if derivatives are unfamiliar, then continue with [NN1 losses and gradients](00_nn_foundations_1_from_neuron_to_deep_mlp.md#losses) after its stated prerequisites. How can training success differ from unseen-example performance? Continue with [NN3 generalization](00_nn_foundations_3_generalization_and_generative_models.md).

**Submit for critique.** Use [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Submit your log, abstract and result table. Ask the reviewer to check your distinction between scores, categories and penalties, the encoding bridge, and the scope of the conclusion. Save the critique and your three-line response in the log: agree, disagree with evidence, next step.

## ✅ Check yourself

Explain, without the worked examples, which quantities belong to an example and which persist across examples. Reconstruct both mistake directions and justify each multiplication. Explain why a zero input does not freeze the bias. Give a calculation where one step improves the score but leaves a mistake. Finally explain why fixing one example can break another. If you cannot supply those reasons, choose the relevant earlier unit rather than moving to activation families.

**Sources.** All URLs were opened on 2026-12-08; the phrase found on each page is recorded in the evidence file (local/historical artifact omitted). Every number in this lesson is its own worked arithmetic, printed by `code/nn/nn1a.py`; only the items below rest on an outside source. This block has no heading of its own because a test pins this lesson's list of headings.

**Primary sources.**

1. S. Shalev-Shwartz and S. Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (Cambridge University Press, 2014), authors' free copy at <https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf>: §9.1.2, the perceptron: on a mislabeled example the weights change by $w^{(t+1)}=w^{(t)}+y_ix_i$ with labels $\pm1$, credited there to Rosenblatt (1958) (A.7 to A.10; this lesson adds a step size $\eta$ and keeps the bias separate). Accessed 2026-12-08.
2. F. Rosenblatt, “The perceptron: A probabilistic model for information storage and organization in the brain”, *Psychological Review* 65(6), 1958, pp. 386–408, scan at <https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf> (the origin of the word “perceptron” used in the Goal). Volume and pages from the [publisher's record](https://doi.org/10.1037/h0042519). Accessed 2026-12-08.
3. *Python documentation*, Python Software Foundation. [Built-in Types](https://docs.python.org/3/library/stdtypes.html): “Tuples are immutable sequences”; `>=` means “greater than or equal” (opening paragraphs, A.5). [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html): floats are stored as base 2 fractions, so halves and quarters are exact while 0.1 is not (opening paragraphs, A.5). Accessed 2026-12-08.

**Secondary sources to expand with.**

- M. Mohri, A. Rostamizadeh and A. Talwalkar, *Foundations of Machine Learning*, 2nd ed. (MIT Press, 2018), free at <https://cs.nyu.edu/~mohri/mlbook/>: the perceptron algorithm with its mistake bound, the convergence result this lesson does not claim.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning* (Cambridge University Press, 2023), free at <https://d2l.ai/>: chapter 4 moves from one linear unit to multilayer perceptrons with runnable code.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), free at <https://www.deeplearningbook.org/>: chapter 6 opens with the XOR example that NN1 §1.1 proves.

**Unverified claims.**

- None of this lesson's statements was left unconfirmed. The secondary sources were opened only far enough to confirm title, authors and year; the page of Mohri et al. that holds the perceptron mistake bound was not located.

Next: [Return to NN1 §1.1: perceptron limits and XOR →](00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron)
