# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook NN1A: one prediction, one error, one weight update
#
# Companion to [Neural Networks Foundations 1A: One prediction and one update](../tutorial/00_nn_foundations_1a_prediction_and_update.md).
# Every function comes from `code/nn/nn1a.py` (the lesson's script). This notebook imports that file, feeds it numbers you can change, and prints every intermediate value so that you can check each step by hand.
#
# **What you can tinker with**
# - the input `x`, the weights `w`, the bias `b` (every one is marked `# <- edit me`)
# - the target (`0` or `1`) and the learning rate `eta`
# - the two-example dataset of §A.11, to see one update fix one example and break another
# - a picture of the decision line before and after one update
#
# **How to use it.** Read the text cell. Write your prediction on paper or in your log. Then run the code cell (`Shift+Enter`). Then read "What to notice". Change one number marked `# <- edit me` and run the cell again.
#
# **Run time:** about 2 seconds on a laptop CPU. Standard library and matplotlib only; no GPU, no network, no files written.

# %% [markdown]
# ## Step 0: load the lesson's code
#
# The next cell imports `code/nn/nn1a.py` as a module called `nn1a`. After this cell, `nn1a.score`, `nn1a.predict`, `nn1a.signed_label` and `nn1a.update` are the lesson's own functions. Nothing is copied into the notebook.
#
# **Say it aloud:** "load the module nn1a from the file code/nn/nn1a.py."

# %%
import sys
sys.path.insert(0, ".")            # so that `nbhelpers` (next to this notebook) can be imported

import matplotlib.pyplot as plt
from nbhelpers import CODE, load_module

nn1a = load_module("nn/nn1a.py")   # the lesson's script, imported (not copied)
print("loaded:", (CODE / "nn" / "nn1a.py").relative_to(CODE.parent))
print("functions we use:", [n for n in ("score", "predict", "signed_label", "update") if hasattr(nn1a, n)])
# %matplotlib inline

# %% [markdown]
# **What to notice.** The printed path is the file the lesson runs with `python code/nn/nn1a.py`. If you edit that file, re-run this cell and the notebook uses your version.

# %% [markdown]
# ## Step 1 (§A.1): input, weight and contribution are different roles
#
# A package has a mass `x` (the **input**: it describes this one example). The rule keeps a **weight** `w` (a **parameter**: it stays the same for every package). Multiplying them gives the **contribution** `c` (a **computed value**).
#
# **Say it aloud:** "c equals w times x: the contribution equals the weight times the input."
#
# **Predict first:** with `x = 3` and `w = 2`, what is `c`? Then the package changes to `x = 4` and the rule stays the same. What is the new `c`, and did the weight change?

# %%
x = 3          # <- edit me: the input (mass in kilograms)
w = 2          # <- edit me: the weight (points per kilogram)

c = w * x
print(f"input x = {x}, weight w = {w}  ->  contribution c = w * x = {w} * {x} = {c}")

x_new = 4      # <- edit me: a new package, same rule
print(f"new input x = {x_new}, same weight w = {w}  ->  contribution c = {w} * {x_new} = {w * x_new}")
print(f"the weight is still {w}: a new input is evaluation, not learning")

# %% [markdown]
# **What to notice.** The contribution changed because the input changed. The weight did not change. Seeing a new number is **evaluation** (using the rule). Changing `w` would be a **parameter change**. Only a parameter change is learning.

# %% [markdown]
# ## Step 2 (§A.2): the sign of a contribution
#
# A weight can be positive, negative or zero. An input can be too. The product follows the sign rules of multiplication: same signs give a positive product, different signs give a negative product, and zero gives zero.
#
# **Say it aloud:** "a negative weight times a positive input gives a negative contribution."
#
# **Predict first:** write down the five products before you run the cell.

# %%
pairs = [(3, 2), (0, 2), (3, -2), (-3, -2), (3, 0)]   # <- edit me: (input, weight) pairs
for a, wt in pairs:
    print(f"weight {wt:>2} * input {a:>2} = {wt * a:>3}")

# %% [markdown]
# **What to notice.** A zero input gives a zero contribution whatever the weight is. A zero weight gives a zero contribution whatever the input is. A negative weight means "more of this input pushes the score down".

# %% [markdown]
# ## Step 3 (§A.3): add the contributions to get a score
#
# With two inputs `x = (x1, x2)` and two weights `w = (w1, w2)`, the **score** is the sum of the contributions plus a bias `b`. The lesson's function `nn1a.score(x, weights, bias)` computes exactly this sum.
#
# **Say it aloud:** "the score equals w1 times x1, plus w2 times x2, plus b."
#
# **Predict first:** with `x = (3, 2)`, `w = (2, -1)` and `b = 0`, what is each contribution, and what is the score?

# %%
x = (3, 2)       # <- edit me: inputs
w = (2, -1)      # <- edit me: weights (same length as x)
b = 0            # <- edit me: bias

contributions = [wi * xi for wi, xi in zip(w, x)]
by_hand = sum(contributions) + b
print("contributions w_i * x_i:", " , ".join(f"{wi}*{xi}={ci}" for wi, xi, ci in zip(w, x, contributions)))
print(f"by hand: {' + '.join(str(ci) for ci in contributions)} + {b} = {by_hand}")
print(f"nn1a.score(x, w, b) = {nn1a.score(x, w, b):g}")

# %% [markdown]
# **What to notice.** The by-hand line and the `nn1a.score` line print the same number. That is the check: you understand a function when you can predict its output by hand.

# %% [markdown]
# ## Step 4 (§A.4): bias is the baseline, the weight is the sensitivity
#
# The **bias** `b` is the score the rule gives when every input is zero. The **weight** says how much the score rises for each unit of input.
#
# **Say it aloud:** "with weight 2 and bias minus 3, the score equals 2 x minus 3."
#
# **Predict first:** with `w = 2` and `b = -3`, what are the scores for inputs 0, 2 and 3? At which input does the score cross zero?

# %%
w1 = 2           # <- edit me: weight (sensitivity)
b = -3           # <- edit me: bias (baseline)
for a in (0, 2, 3):   # <- edit me: inputs to evaluate
    print(f"input {a}: score = {w1}*{a} + ({b}) = {nn1a.score((a,), (w1,), b):g}")
print(f"the score is zero at input = -b / w = {-b / w1:g}")

# %% [markdown]
# **What to notice.** At input 0 the score equals the bias. Each extra unit of input adds `w` to the score. Changing `b` moves every score by the same amount; changing `w` changes how fast the score grows.

# %% [markdown]
# ## Step 5 (§A.5): turn the score into a prediction
#
# The rule predicts class `1` when the score is greater than or equal to zero, and class `0` otherwise. `nn1a.predict(score)` does this. A score of exactly zero belongs to class 1: that is a convention the code declares (`value >= 0`).
#
# **Say it aloud:** "predict one if the score is at least zero, else predict zero."
#
# **Predict first:** what are the predictions for scores -2, 0 and 2?

# %%
for s in (-2, 0, 2):        # <- edit me: scores to threshold
    print(f"score {s:>2} -> prediction {nn1a.predict(s)}")

# %% [markdown]
# **What to notice.** A score of 0 predicts 1. Another program could put equality in class 0; then the same weights would give a different prediction at the boundary. Always say which side equality goes to.

# %% [markdown]
# ## Step 6 (§A.6): target, mistake and loss are different things
#
# The **target** is the answer we want for this example (0 or 1). The **mistake flag** `m` is 1 when the prediction differs from the target and 0 when it matches. Here the **loss** of one example is just that flag (the 0-1 loss).
#
# **Say it aloud:** "m equals one if the prediction is not equal to the target."
#
# **Predict first:** fill in prediction and mistake for each (score, target) pair.

# %%
cases = [(-2, 1), (2, 1), (0, 0), (0, 1)]   # <- edit me: (score, target) pairs
for s, target in cases:
    p = nn1a.predict(s)
    print(f"score {s:>2}  prediction {p}  target {target}  mistake m = {int(p != target)}")

# %% [markdown]
# **What to notice.** The same score 0 is a mistake for target 0 and correct for target 1. The mistake depends on the target, not on the score alone.

# %% [markdown]
# ## Step 7 (§A.7): turn the target into a signed label
#
# The update rule needs a direction: push the score **up** for target 1 and **down** for target 0. The signed label `t = 2*target - 1` turns 1 into +1 and 0 into -1. `nn1a.signed_label(target)` computes it.
#
# **Say it aloud:** "t equals two times the target minus one."
#
# **Predict first:** what is `t` for target 0 and for target 1?

# %%
for target in (0, 1):
    print(f"target {target} -> t = 2*{target} - 1 = {nn1a.signed_label(target):+d}")

# %% [markdown]
# **What to notice.** `t` only carries a direction (+1 = "raise the score", -1 = "lower the score"). It does not say how far to move.

# %% [markdown]
# ## Step 8 (§A.8): one update after a missed positive, every step printed
#
# This is the heart of the lesson. The **perceptron update rule** is
#
# - new weight `w_i' = w_i + m * eta * t * x_i` for every input `i`,
# - new bias `b' = b + m * eta * t`,
#
# where `m` is the mistake flag, `t` the signed label and `eta` the **learning rate** (the step size).
#
# **Say it aloud:** "each new weight equals the old weight plus m times eta times t times its input; the new bias equals the old bias plus m times eta times t."
#
# **Predict first:** with `x = (2, 1)`, `w = (0, 0)`, `b = -2`, target 1 and `eta = 0.5`: what is the score before, is there a mistake, what are the new weights and bias, and what is the score after?
#
# The cell computes every step by hand first and then asks `nn1a.update` for the same step, so you can compare.

# %%
x = (2, 1)        # <- edit me: inputs
w = (0, 0)        # <- edit me: weights before the update
b = -2            # <- edit me: bias before the update
target = 1        # <- edit me: 0 or 1
eta = 0.5         # <- edit me: learning rate (positive)

# 1. evaluate
s_before = nn1a.score(x, w, b)
p_before = nn1a.predict(s_before)
m = int(p_before != target)
t = nn1a.signed_label(target)
print(f"1. score before = {s_before:g} -> prediction {p_before}; target {target} -> mistake m = {m}")
print(f"2. signed label t = {t:+d}; step size eta = {eta}")

# 2. update each parameter, showing the arithmetic
w_new = []
for i, (wi, xi) in enumerate(zip(w, x), start=1):
    change = m * eta * t * xi
    w_new.append(wi + change)
    print(f"3. w{i}' = {wi} + {m}*{eta}*({t:+d})*{xi} = {wi} + {change:g} = {wi + change:g}")
b_new = b + m * eta * t
print(f"4. b'  = {b} + {m}*{eta}*({t:+d}) = {b_new:g}")

# 3. re-evaluate with the new rule
s_after = nn1a.score(x, w_new, b_new)
print(f"5. score after = {s_after:g} -> prediction {nn1a.predict(s_after)}; mistake now {int(nn1a.predict(s_after) != target)}")

# the lesson's function, for comparison
step = nn1a.update(x, w, b, target, eta)
print("\nnn1a.update(...) returns:", step)
assert tuple(w_new) == step.weights and b_new == step.bias, "hand calculation disagrees with nn1a.update"
print("hand calculation == nn1a.update: True")

# %% [markdown]
# **What to notice.**
# - The update happens **only** because `m = 1`. Each weight moves by `eta * t * x_i`: a bigger input gets a bigger change.
# - The new weights and bias are a new rule. The old score is gone; we must **evaluate again** to know whether the mistake is fixed (line 5).
# - The `assert` line proves the hand calculation and the lesson's code agree.

# %% [markdown]
# ### The same update as a picture
#
# With two inputs, the rule's **decision line** is every point where `w1*x1 + w2*x2 + b = 0`. Points on one side get prediction 1, points on the other side get 0. The next cell draws the line before the update (dashed) and after (solid), and the example as a dot.
#
# **Say it aloud:** "the update moves the line so that the example ends up on the side of its target."
#
# **Predict first:** before the update the weights are `(0, 0)`. What does the "line" look like when both weights are zero?

# %%
import numpy as np


def draw_rule(ax, w, b, style, label):
    """Draw the line w1*x1 + w2*x2 + b = 0 if it exists (style is '--' or '-')."""
    xs = np.linspace(-1, 4, 50)
    if w[1] != 0:
        ax.plot(xs, -(w[0] * xs + b) / w[1], linestyle=style, label=label)
    elif w[0] != 0:
        ax.axvline(-b / w[0], linestyle=style, label=label)
    else:
        print(f"{label}: both weights are 0, so there is no line: every point gets score {b:g} "
              f"and prediction {nn1a.predict(b)}")


fig, ax = plt.subplots(figsize=(4.5, 4))
draw_rule(ax, w, b, "--", "before update")
draw_rule(ax, step.weights, step.bias, "-", "after update")
ax.scatter([x[0]], [x[1]], s=80, c="tab:green" if target == 1 else "tab:red", zorder=3,
           label=f"example x={x}, target {target}")
ax.set(xlim=(-1, 4), ylim=(-1, 4), xlabel="x1", ylabel="x2", title="decision line w1*x1 + w2*x2 + b = 0")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** When both weights are zero, the score is the bias everywhere, so the rule predicts the same class for every input. After the update the weights are no longer zero, so a line exists, and the example sits on the side whose score is at least zero.

# %% [markdown]
# ## Step 9 (§A.9): one update after a false positive
#
# Now the rule predicts 1 but the target is 0 (a **false positive**). The signed label is `t = -1`, so every change has the opposite sign: the weights move **against** the input and the bias goes **down**.
#
# **Say it aloud:** "for a false positive, subtract eta times the input from each weight and subtract eta from the bias."
#
# **Predict first:** with `x = (2, 1)`, `w = (1, 0)`, `b = 0`, target 0, `eta = 0.5`, what are the new weights, bias and score?

# %%
x, w, b, target, eta = (2, 1), (1, 0), 0, 0, 0.5    # <- edit me
step = nn1a.update(x, w, b, target, eta)
print(f"score before {step.before:g} -> prediction {step.prediction}, target {target}, mistake {step.mistake}, t = {step.label:+d}")
for i, (wi, xi, wn) in enumerate(zip(w, x, step.weights), start=1):
    print(f"w{i}' = {wi} + {step.mistake}*{eta}*({step.label:+d})*{xi} = {wn:g}")
print(f"b'  = {b} + {step.mistake}*{eta}*({step.label:+d}) = {step.bias:g}")
print(f"score after {step.after:g} -> prediction {step.after_prediction}")

# %% [markdown]
# **What to notice.** Same formula, opposite sign. `t` carries the direction; the formula never needs an `if target == 1` branch.

# %% [markdown]
# ## Step 10 (§A.10): no update, a zero input, and a step that is too small
#
# Three cases that separate the **condition** for an update from its **effect**:
#
# 1. a correct prediction (`m = 0`): nothing changes;
# 2. a mistake with both inputs zero: the weights cannot move (their change is `eta * t * 0`), only the bias moves;
# 3. a mistake where the step is too small: the score moves the right way but the prediction stays wrong.
#
# **Say it aloud:** "moving the score in the right direction is weaker than repairing the mistake."
#
# **Predict first:** for each case, which parameters change and is the mistake fixed?

# %%
cases = [
    ((2, 1), (1, 0), 0, 1, 0.5),    # correct already          <- edit me
    ((0, 0), (2, -1), 0, 0, 0.5),   # zero inputs, mistake      <- edit me
    ((1,), (0,), -5, 1, 0.5),       # mistake, step too small   <- edit me
]
for x, w, b, target, eta in cases:
    s = nn1a.update(x, w, b, target, eta)
    print(f"x={x} w={w} b={b} target={target}: score {s.before:g} -> m={s.mistake}; "
          f"new w={tuple(float(v) for v in s.weights)} b={s.bias:g}; score after {s.after:g}, "
          f"still wrong: {bool(s.after_prediction != target)}")

# %% [markdown]
# **What to notice.**
# - Case 1: `m = 0`, so every change is multiplied by zero.
# - Case 2: the weights stay put because their inputs are zero; the bias alone fixes the example.
# - Case 3: the score rises (it moves toward the target side) but stays below zero, so the prediction is still wrong. One update is a direction, not a guarantee.
#
# The lesson explains why the score always moves the right way on the updated example: the change is `eta * t * (x1^2 + x2^2 + ... + 1)`, and a sum of squares plus one is positive. The next cell checks that formula against the code.

# %%
x, w, b, target, eta = (1,), (0,), -5, 1, 0.5      # <- edit me
s = nn1a.update(x, w, b, target, eta)
predicted_change = s.mistake * eta * s.label * (sum(xi * xi for xi in x) + 1)
print(f"score change from the code      : {s.after - s.before:g}")
print(f"eta * t * (sum of x_i^2 + 1)    : {predicted_change:g}")

# %% [markdown]
# **What to notice.** The two numbers agree. The formula tells you how far one step moves the score, so you can compute in advance whether one step is enough.

# %% [markdown]
# ## Step 11 (§A.11): one example is not a dataset
#
# A **dataset** is several examples with their targets. Fixing the example you updated on does not mean the whole dataset got better: the parameters are shared, so a change that helps one example can hurt another.
#
# The lesson's dataset has two one-input examples: input 1 with target 1, and input 0 with target 0. The rule starts at `w = 0`, `b = -0.5`. We update once on the input-1 example and then re-check **both** examples.
#
# **Say it aloud:** "after an update, re-evaluate every example, not only the one you updated on."
#
# **Predict first** (this is the lesson's prediction question; write your answer in your log before you run the cell): will fixing the input-1 example necessarily lower the number of dataset mistakes?

# %%
dataset = [((1,), 1), ((0,), 0)]    # <- edit me: (input, target) pairs
w, b, eta = (0,), -0.5, 0.5          # <- edit me: starting rule and learning rate
update_on = 0                        # <- edit me: index of the example to update on


def mistakes(w, b):
    rows = []
    for x, target in dataset:
        p = nn1a.predict(nn1a.score(x, w, b))
        rows.append((x, target, p, int(p != target)))
    return rows


before = mistakes(w, b)
x_u, target_u = dataset[update_on]
step = nn1a.update(x_u, w, b, target_u, eta)
after = mistakes(step.weights, step.bias)
print(f"update on example {update_on} (input {x_u}, target {target_u}): "
      f"w {w} -> {tuple(float(v) for v in step.weights)}, b {b} -> {step.bias:g}\n")
print("input  target  prediction before  prediction after")
for (x, target, p0, _), (_, _, p1, _) in zip(before, after):
    print(f"{str(x):6} {target:^6}  {p0:^17}  {p1:^16}")
print(f"\ndataset mistakes: before = {sum(r[3] for r in before)}, after = {sum(r[3] for r in after)}")

# %% [markdown]
# **What to notice.** Compare the two mistake counts. The updated example is now correct, yet the other example changed its prediction, because both examples share the same bias. "I fixed the example I trained on" is a claim about one example, not about the dataset.
#
# This failure also does **not** prove the dataset is impossible. The next cell tests the rule `w = 1`, `b = -0.5` that the lesson names.

# %%
w_good, b_good = (1,), -0.5          # <- edit me: try your own rule
rows = mistakes(w_good, b_good)
for x, target, p, m in rows:
    print(f"input {x}  target {target}  prediction {p}  mistake {m}")
print("dataset mistakes:", sum(r[3] for r in rows))

# %% [markdown]
# **What to notice.** A different choice of parameters fits both examples. One failed update is evidence about one step, not about what the rule can represent. And fitting these two examples still says nothing about new, unseen examples (generalisation).

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change a number and predict before you run. The worked answer is in the code cell that follows it: cover it, predict, then run.
#
# **Try 1 (§A.1).** Use `x = 5` and `w = 3`. Compute `c`. Then evaluate the input `x = 2` without changing the rule. Which number changed and which did not?

# %%
w_rule = 3
for x_val in (5, 2):
    print(f"x = {x_val}, w = {w_rule} -> c = {w_rule * x_val}")
print("the weight stayed", w_rule, "- only the contribution changed")

# %% [markdown]
# **Try 2 (§A.10).** Use `x = (0, 2)`, `w = (4, 0)`, `b = -2`, target 1, `eta = 0.25`. Which weight stays fixed? Does the mistake disappear after one update?

# %%
s = nn1a.update((0, 2), (4, 0), -2, 1, 0.25)
print(f"score before {s.before:g}; new weights {tuple(float(v) for v in s.weights)}, bias {s.bias:g}; "
      f"score after {s.after:g}; prediction after {s.after_prediction}")
print("first weight fixed (its input is 0):", s.weights[0] == 4, "| mistake gone:", s.after_prediction == 1)

# %% [markdown]
# **Try 3 (§A.10, the step size).** Go back to case 3 (`x = (1,)`, `w = (0,)`, `b = -5`, target 1). What is the smallest learning rate from this list that repairs the mistake in **one** update: 0.5, 1, 2, 2.5, 3? Use the score-change formula `eta * (x^2 + 1)` to predict, then run.

# %%
for eta_try in (0.5, 1, 2, 2.5, 3):
    s = nn1a.update((1,), (0,), -5, 1, eta_try)
    print(f"eta = {eta_try:<4}: score after = {s.after:g}, prediction {s.after_prediction}, "
          f"{'repaired' if s.after_prediction == 1 else 'still wrong'}")

# %% [markdown]
# **Try 4 (§A.11).** For inputs 0 and 2 with targets 0 and 1, test the rule `w = 1`, `b = -1`. What do two correct predictions establish, and what can they not establish?

# %%
for x_val, target in ((0, 0), (2, 1)):
    sc = nn1a.score((x_val,), (1,), -1)
    print(f"input {x_val}: score {sc:g} -> prediction {nn1a.predict(sc)}, target {target}")
print("Established: this rule fits these two examples, so a threshold rule can represent them.")
print("Not established: anything about unseen inputs, or whether a training procedure would find this rule.")

# %% [markdown]
# **Try 5 (boundary convention).** Change only the convention: suppose equality went to class 0 (`score > 0` predicts 1). Which of the §A.6 cases would change their mistake flag? Predict, then run.

# %%
for sc, target in [(-2, 1), (2, 1), (0, 0), (0, 1)]:
    p_ge, p_gt = nn1a.predict(sc), int(sc > 0)
    print(f"score {sc:>2} target {target}: mistake with >= is {int(p_ge != target)}, with > is {int(p_gt != target)}")

# %% [markdown]
# **What to notice.** Only the cases with score exactly 0 change. That is why the lesson asks you to declare the equality convention before comparing two implementations.
#
# Next: [NN1 §1.1](../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron) runs the perceptron over a whole dataset and meets XOR, the dataset no single line can fit.
