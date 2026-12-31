# Historical perceptron: fixed representations and persistent alpha gains

<!-- steps-layer: 2026-12-08 -->

This tutorial has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic and each proof by hand with one operation per step, the same calculation in Python explained line by line, and a picture. For each idea the layer also shows the source's own words or equation, with its printed page or section: Rosenblatt (1958), "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 386–408, opened on 2026-12-08 as the Stanford-hosted scan this tutorial links (the quoted passages were read on the page images, printed pages 389 to 392, 394 and 402). Because "perceptron" also names a different, later algorithm, the layer builds that one too, marked as a contrast: the textbook mistake-driven perceptron, its update as a gradient step, its convergence bound (Novikoff) with the proof line by line, and its failure on XOR. Those parts rest on Shalev-Shwartz and Ben-David, *Understanding Machine Learning* (2014), sections 9.1.2 and 21.4, opened the same day; Novikoff's 1962 paper itself was not opened and is not quoted. Run every snippet yourself and predict its output first.

Learn the fixed-threshold representation and activity-contingent alpha rule before reading implementation. The exact arithmetic below is designed hand work. The [actual code guide](CODE_GUIDE.md) and all-outcome report (not included in public edition) separately describe the implemented local mechanism and one retained finite study. This is not a modern mistake-update perceptron or a reproduction of the original probabilistic learning curves.

## Prerequisites

Read [proofs and counterexamples](../../lessons/02_algebra/010_proofs_and_counterexamples.md) and [finite sums and recurrences](../../lessons/02_algebra/015_sequences_sums_and_recurrences.md). A recurrence tells us how old state becomes new state; an initial condition is part of its definition. Use [vectors and shapes](../../lessons/03_linear_algebra/021_vectors_and_shapes.md) and [dot products](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) to shorten explicit sums without hiding their entries.

For the implementation bridge, use [control flow and invariants](../../lessons/04_python/032_control_flow_and_invariants.md), [collections, mutation and copying](../../lessons/04_python/033_collections_mutation_and_copying.md), and [function contracts](../../lessons/04_python/034_functions_scope_and_contracts.md). [NN01](../../research/neural_networks/01_neurons_and_representations.md) already separates a hand-designed representation from evidence that a procedure learns it. [NN07](../../research/neural_networks/07_minibatches_and_held_out_evaluation.md) explains evaluation roles; its iid statistical claims do not apply merely because a fixed family is called held out.

You do not need derivatives, backpropagation or Adam for the alpha mechanism. We will introduce every local historical term before using it. [Finite sample spaces](../../lessons/06_probability/051_sample_spaces_events_and_probability.md) and [conditional probability](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md) are useful only when interpreting a separately declared random-map model. A stored pseudorandom seed is not proof of mathematical independence.

## Learning goals

Calculate fixed threshold activity from signed inputs. Draw response source sets with overlap and compute the correct complement. Separate a free response from externally forced dominance. Trace every old value, reinforced activity and new value in the eight-event example. Prove how one shared-cell increment changes two source totals without becoming two owned increments. Distinguish a source's total values from the values currently transmitting. Explain why a correct classification can still receive alpha gain, why an incorrect response need not be corrected by endogenous reinforcement, and why identical classification can conceal different states.

Finally, derive the fixed controls' behavior without using an observed outcome: structured representation already solves all 64 patterns; no-reinforcement and wrong-feedback controls also retain correct classification; the constant arm depends only on exposure imbalance. State what the retained random-origin comparison can establish, distinguishing its observed outcomes from these analytic deductions.

## Mental model

A representation is a collection of measurements of an input. Here each measurement is binary: a fixed signed sum reaches a fixed threshold or it does not. A response receives information from a selected set of those measurements. Activity during a reinforced interval increases the cell's persistent outgoing value. Feedback may suppress cells before that interval. The fixed sensory-origin map and the changing cell values are different pieces of the system.

Imagine two readers receiving reports from overlapping groups of sensors. One shared sensor owns one reporting strength, even though both readers receive its reports. Suppressing sensors outside one reader's group leaves the shared sensor available. Recording the strength of every sensor in a group differs from adding the reports that are active at this particular moment. The analogy clarifies membership and ownership; it is not a biological theory.

## Speaking the language

The selected primary source is Frank Rosenblatt's [1958 paper](https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf). Its fixed-threshold association activity, source sets, complementary inhibition and alpha active-cell gains motivate this reconstruction. Our discrete scores, phase durations and teacher forcing are explicitly local conventions, not a complete reconstruction of its physical or probabilistic model. The [source note](SOURCE.md) and actual reading receipt (not included in public edition) bound that distinction.

| Term | Meaning here |
| --- | --- |
| Sensory coordinate | One binary input measurement, such as `x_0` |
| Origin coefficient | A fixed signed contribution from a sensory coordinate to an association cell |
| Association unit/cell | A fixed threshold measurement of the sensory input |
| Raw activity | Association activity before response feedback |
| Source set | The association cells that transmit to a specified response |
| Dominant response | The response selected for the feedback phase |
| Complementary inhibition | Suppression of every cell outside that response's source set |
| Actual reinforced activity | Activity left during the declared reinforced interval |
| Cell value | One persistent outgoing strength owned by one association cell |
| Free response | A response computed from raw activity and old values, before teacher forcing |
| Teacher forcing | External selection of the response used during reinforcement |
| Endogenous dominance | A separately declared choice based on the model's own free response |
| Abstention | No unique strictly positive greatest free score under our rule |
| Alpha gain | One persistent value increment per actual active cell per reinforced time unit |
| Source total | Sum of all cell values in a source set, active or inactive now |
| Transmitted score | Sum of values of currently raw-active cells in a source set |

Let sensory index `k` run from 0 to `d−1`; association index `j` from 0 to `m−1`; response index `r` be 0 or 1. Event index `t` counts completed events. Shape `(m,d)` means m rows and d columns. Subscripts select entries; they are not multiplication. The local objects are:

| Symbol | Shape/domain | Fixed or changing? |
| --- | --- | --- |
| `x` | d binary entries | A presented input |
| `C` | `(m,d)` origin coefficients | Fixed |
| `theta` | m thresholds | Fixed |
| `M` | `(2,m)` binary memberships | Fixed |
| `z`, `a_raw`, `a` | m origin sums/raw bits/actual bits | Computed per event |
| `V` | m cell values | Persistent changing state |
| `I` | two free scores | Computed from old state |
| `y` | 0 or 1 | Declared teacher label/intervention |

Read `C[j,k]x_k` as “the fixed contribution of sensory coordinate k to association unit j.” Read `sum_{j in S_r}a_j` as “count the actually active cells belonging to response r's source set.” `S_r` is a set, while its binary row `M[r,:]` is a numerical way to encode membership.

## 1. A threshold is a complete inequality

An **indicator** `1{condition}` equals one when its condition is true and zero otherwise. Define

```text
z_j = sum_{k=0}^{d-1} C[j,k] x_k,
a_raw,j = 1{z_j >= theta_j}.
```

An origin coefficient +1 is excitatory in this local signed-sum calculation; −1 is inhibitory. An inhibitory contribution does not mean a cell's persistent value is negative. The input contributions decide whether the cell fires; its outgoing value concerns a later stage.

With two binary coordinates, a 00 detector has coefficients `(−1,−1)` and threshold zero. At the four inputs `(0,0),(0,1),(1,0),(1,1)`, origin sums are `0,−1,−1,−2`. Only zero meets `>=0`, so activities are `1,0,0,0`. Equality is essential. Changing the rule to `>` changes the represented function.

Three other detectors complete the prefix partition:

| Detector | Origin sum | Threshold | Unique active prefix |
| --- | --- | ---: | --- |
| 00 | `−x_0−x_1` | 0 | `(0,0)` |
| 11 | `x_0+x_1` | 2 | `(1,1)` |
| 01 | `−x_0+x_1` | 1 | `(0,1)` |
| 10 | `x_0−x_1` | 1 | `(1,0)` |

These are fixed measurements. A hand-chosen threshold is not an optimized bias just because `z>=theta` can be rewritten as `z−theta>=0`. Algebraic rewriting does not change which entries the update procedure owns.

Checkpoint: explain why the zero input activates the 00 detector but not the other three, and identify exactly which choice would invalidate that statement.

<!-- Designed hand mechanism specification: threshold and representation, after section 1; unimplemented. -->

### Step by step: a threshold cell, and the same inequality as a decision rule

This part slows down section 1 in two halves. First the fixed threshold cell of the tutorial: a signed sum compared with a threshold. Then the same inequality read as the decision rule of the later, textbook perceptron, computed by hand on four points of the plane. The two halves share one piece of arithmetic; they differ in who is allowed to change the numbers.

**The source's own words.** Rosenblatt (1958), printed page 389, rule 2 of "The organization of a perceptron": "If the algebraic sum of excitatory and inhibitory impulse intensities is equal to or greater than the threshold (θ) of the A-unit, then the A-unit fires". "A-unit" is his association unit, the tutorial's association cell; "equal to or greater than" is the tutorial's `>=`.

**Say it aloud.** Read `z_j = sum_{k=0}^{d-1} C[j,k] x_k` and `a_raw,j = 1{z_j >= theta_j}` in two ways.

- Symbol by symbol: "z sub j equals the sum, for k from zero to d minus one, of C j k times x sub k. a raw sub j equals the indicator that z sub j is greater than or equal to theta sub j."
- By meaning: "for cell j, add up the fixed signed contributions of the input bits; the cell fires, value one, when that total reaches its threshold, and is silent, value zero, otherwise."
- Each symbol: `x_k` is input bit k (0 or 1); `C[j,k]` is the fixed origin coefficient from bit k to cell j (+1 excitatory, −1 inhibitory, 0 no connection); `z_j` is cell j's origin sum, one integer; `theta_j` (the Greek letter "theta") is cell j's fixed threshold; `1{...}` is the indicator, 1 when the statement inside is true and 0 when it is false; `a_raw,j` is the cell's raw activity bit.
- Do not say "a raw j equals z j minus theta j". The indicator returns only 0 or 1; it throws away how far above or below the threshold the sum is.

**How to think about it.**

1. What kind of object is `a_raw,j`? One bit per cell and per input. For a bank of m cells it is a list of m bits.
2. What is fixed and what varies? `C` and `theta` are fixed for the whole study; `x` changes from event to event, so `z` and `a_raw` are recomputed for every input.
3. What are the units? `z_j` counts signed contributions; `theta_j` must be in the same count, or the comparison means nothing.
4. What would break it? Writing `>` where the source says "equal to or greater than". At an input where `z_j = theta_j` exactly the two rules disagree, so they are different functions (the common mistake below).
5. What is the smallest example? One cell, two bits: the 00 detector, coefficients `(−1, −1)`, threshold 0.
6. What is it NOT saying? A coefficient −1 does not make the cell's outgoing value negative. Coefficients act on the way in; the value V of section 4 acts on the way out.

**By hand, every step.** The 00 detector, `z = −x_0 − x_1`, `theta = 0`, at each of the four inputs.

1. Input `(0,0)`: `z = −1·0 + (−1)·0` (definition of z with `C = (−1, −1)`).
2. `= 0 + 0 = 0` (a number times zero is zero).
3. `0 >= 0` is true (equality is allowed), so `a_raw = 1`.
4. Input `(0,1)`: `z = −1·0 + (−1)·1 = 0 − 1 = −1`. `−1 >= 0` is false, so `a_raw = 0`.
5. Input `(1,0)`: `z = −1·1 + (−1)·0 = −1`. False, `a_raw = 0`.
6. Input `(1,1)`: `z = −1 − 1 = −2`. False, `a_raw = 0`.
7. Result: activities `1, 0, 0, 0`, as section 1 states.
8. The 01 detector, `z = −x_0 + x_1`, `theta = 1`: sums `0, 1, −1, 0` at the four inputs (same steps). Only `1 >= 1` holds, at `(0,1)`. Activities `0, 1, 0, 0`.
9. The 11 detector, `z = x_0 + x_1`, `theta = 2`: sums `0, 1, 1, 2`; only `(1,1)` reaches 2. The 10 detector, `z = x_0 − x_1`, `theta = 1`: sums `0, −1, 1, 0`; only `(1,0)` reaches 1.
10. Check by a different route: a partition means every input activates exactly one detector. Read down each input instead of across each detector: `(0,0)` fires only 00, `(0,1)` only 01, `(1,0)` only 10, `(1,1)` only 11. Four inputs, four ones, one per input.

**In Python, line by line.** Plain Python: a loop over detectors, a loop over inputs, the sum and the indicator written out.

<!-- run:DOC06-01 -->
```python
inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
detectors = {            # name: (origin coefficients C[j,:], threshold theta_j)
    "00": ((-1, -1), 0),
    "11": ((1, 1), 2),
    "01": ((-1, 1), 1),
    "10": ((1, -1), 1),
}
for name, (c, theta) in detectors.items():
    sums, bits = [], []
    for x in inputs:
        z = c[0] * x[0] + c[1] * x[1]          # z_j = sum_k C[j,k] x_k
        sums.append(z)
        bits.append(int(z >= theta))           # a_raw,j = 1{z_j >= theta_j}
    print(f"detector {name}: sums {sums}  theta {theta}  active {bits}")

print("for each input, the four bits in detector order 00, 11, 01, 10:")
for x in inputs:
    column = [int(c[0] * x[0] + c[1] * x[1] >= theta) for c, theta in detectors.values()]
    print(x, column, "sum", sum(column))
```

<!-- out:DOC06-01 -->
```text
detector 00: sums [0, -1, -1, -2]  theta 0  active [1, 0, 0, 0]
detector 11: sums [0, 1, 1, 2]  theta 2  active [0, 0, 0, 1]
detector 01: sums [0, 1, -1, 0]  theta 1  active [0, 1, 0, 0]
detector 10: sums [0, -1, 1, 0]  theta 1  active [0, 0, 1, 0]
for each input, the four bits in detector order 00, 11, 01, 10:
(0, 0) [1, 0, 0, 0] sum 1
(0, 1) [0, 0, 1, 0] sum 1
(1, 0) [0, 0, 0, 1] sum 1
(1, 1) [0, 1, 0, 0] sum 1
```

- `detectors = {...}` stores, for each name, the pair (coefficients, threshold). Say: "the 00 detector has coefficients minus one, minus one and threshold zero."
- `z = c[0] * x[0] + c[1] * x[1]` is the origin sum with both terms written out, no hidden array operation.
- `bits.append(int(z >= theta))`: `z >= theta` is a Python `bool`; `int(True)` is 1 and `int(False)` is 0, so this line is the indicator.
- The second loop reads the same table by input. Each printed `sum 1` is step 10's check: exactly one detector per input.

![Four panels, one per detector, each showing the four corners of the unit square in the x0-x1 plane. In each panel a straight line marks where the origin sum equals the threshold, the side where the sum is at least the threshold is shaded, and exactly one corner, the one the detector names, is filled and labelled fires; the other three are hollow and labelled off, with their sums z written beside them.](../../figures/DOC06_detectors.png)

**Picture.** Look first at the filled corner in each panel: a different corner every time, which is the partition. Then at the line: it is the set of points where `z` equals `theta`, and the shaded side is `z >= theta`. In the 00 panel the line passes exactly through the corner `(0,0)`: that corner is on the line, and only the "equal to" part of the rule switches it on. The axes are the two input bits; the numbers beside each corner are its origin sums.

**Common mistake.** Writing `>` because "firing means exceeding". Run it:

<!-- run:DOC06-02 -->
```python
# Common mistake: '>' instead of '>=' in the 00 detector.
inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
c, theta = (-1, -1), 0
right = [int(c[0] * x[0] + c[1] * x[1] >= theta) for x in inputs]
wrong = [int(c[0] * x[0] + c[1] * x[1] > theta) for x in inputs]
print("with >= :", right)
print("with >  :", wrong)
print("same function?", right == wrong)
```

<!-- out:DOC06-02 -->
```text
with >= : [1, 0, 0, 0]
with >  : [0, 0, 0, 0]
same function? False
```

With `>`, the 00 detector never fires at any of the four inputs, so input `(0,0)` activates no detector and the partition is gone. How to notice: check the column sums of step 10, or test every input whose sum lands exactly on a threshold. Repair: use the source's "equal to or greater than", `>=`.

**The same inequality as a decision rule.** The textbook perceptron (Shalev-Shwartz and Ben-David, section 9.1.2) classifies a point with the sign of a score, `sign(⟨w, x⟩)`, and calls an example "mislabeled by w" when `sign(⟨w, x_i⟩) ≠ y_i`; its algorithm tests `y_i⟨w, x_i⟩ ≤ 0`. Here `y_i` is the label written as −1 or +1.

**Say it aloud.** Read `s = w·x + b`, `ŷ = sign(s)`, and "mistake when `y·s <= 0`".

- Symbol by symbol: "s equals w dot x plus b; y hat equals the sign of s; a mistake when y times s is less than or equal to zero."
- By meaning: "the score is a weighted sum of the inputs plus a constant; the prediction is plus one on the positive side of the line where the score is zero and minus one on the other; the prediction is wrong when the score and the label have opposite signs, or the score is exactly zero."
- Each symbol: `w = (w_1, w_2)` are the weights; `x = (x_1, x_2)` is a point; `w·x = w_1x_1 + w_2x_2` is their dot product (lesson 022); `b` is the bias, the constant term; `ŷ` ("y hat") is the prediction; `y` is the given label, −1 or +1.
- Do not say "y times s is the error". `y·s` is the signed score: positive means the right side, and its size is a distance only after dividing by the length of `w`.

**How to think about it.**

1. How does this relate to the threshold cell? `z >= theta` is the same statement as `z − theta >= 0`. So a threshold cell is a decision rule with weights `C[j,:]` and bias `−theta_j`. Section 1 warns that this rewriting does not make the threshold a learned bias: in the tutorial nothing updates `C` or `theta`; in the textbook perceptron the algorithm updates `w` and `b`. The arithmetic is shared; the ownership is not.
2. What does the bias do? Fold it in as an extra input fixed at 1: `x̃ = (x_1, x_2, 1)`, `w̃ = (w_1, w_2, b)`. Then `w̃·x̃ = w_1x_1 + w_2x_2 + b·1 = s`. One dot product, no separate `b`. Every later perceptron calculation in this layer uses these augmented vectors.
3. What happens at `s = 0`? The textbook test `y·s <= 0` counts it as a mistake for either label. The tutorial's cells count `z = theta` as firing. The NN foundations chapter (section 1.1) counts `s = 0` as the positive class. Three conventions; always read which one a text uses.

**By hand, every step.** The rule `w = (−2, 1)`, `b = 0` (chosen by hand; it reappears in section 6 as the weights after the second mistake) on four points with labels: A = (0,1) label +1, B = (2,0) label −1, C = (0,2) label +1, D = (2,1) label −1.

1. A: `s = −2·0 + 1·1 + 0` (definition of s).
2. `= 0 + 1 + 0 = 1`. `s > 0`, so `ŷ = +1`. Label +1: `y·s = 1·1 = 1 > 0`, right.
3. B: `s = −2·2 + 1·0 + 0 = −4 + 0 = −4`. `ŷ = −1`. `y·s = (−1)(−4) = 4 > 0`, right.
4. C: `s = −2·0 + 1·2 + 0 = 2`. `ŷ = +1`. `y·s = 2 > 0`, right.
5. D: `s = −2·2 + 1·1 + 0 = −4 + 1 = −3`. `ŷ = −1`. `y·s = (−1)(−3) = 3 > 0`, right.
6. Augmented check for A: `w̃·x̃ = (−2)(0) + (1)(1) + (0)(1) = 1`, the same as step 2.
7. Check by a different route: the boundary is `−2x_1 + x_2 = 0`, that is `x_2 = 2x_1`. A point is on the positive side when its height `x_2` is above `2x_1`. A: `1 > 0` yes. B: `0 > 4` no. C: `2 > 0` yes. D: `1 > 4` no. The same four answers.

<!-- run:DOC06-03 -->
```python
# The decision rule of a linear threshold unit on four points of the plane,
# written two ways: with a separate bias b, and with b folded into an extra input 1.
points = {"A": (0, 1), "B": (2, 0), "C": (0, 2), "D": (2, 1)}
labels = {"A": +1, "B": -1, "C": +1, "D": -1}
w, b = (-2, 1), 0                      # chosen by hand

for name, x in points.items():
    s = w[0] * x[0] + w[1] * x[1] + b                 # score s = w . x + b
    x_aug = (x[0], x[1], 1)                            # augmented input (x1, x2, 1)
    w_aug = (w[0], w[1], b)                            # augmented weights (w1, w2, b)
    s_aug = sum(wi * xi for wi, xi in zip(w_aug, x_aug))
    y_hat = 1 if s > 0 else -1                         # sign rule; s = 0 would need a convention
    print(f"{name} x={x}: s = {w[0]}*{x[0]} + {w[1]}*{x[1]} + {b} = {s:>2}"
          f"  (augmented {s_aug:>2})  y_hat {y_hat:+d}  label {labels[name]:+d}"
          f"  y*s = {labels[name] * s:>2}  {'right' if labels[name] * s > 0 else 'MISTAKE'}")
```

<!-- out:DOC06-03 -->
```text
A x=(0, 1): s = -2*0 + 1*1 + 0 =  1  (augmented  1)  y_hat +1  label +1  y*s =  1  right
B x=(2, 0): s = -2*2 + 1*0 + 0 = -4  (augmented -4)  y_hat -1  label -1  y*s =  4  right
C x=(0, 2): s = -2*0 + 1*2 + 0 =  2  (augmented  2)  y_hat +1  label +1  y*s =  2  right
D x=(2, 1): s = -2*2 + 1*1 + 0 = -3  (augmented -3)  y_hat -1  label -1  y*s =  3  right
```

- `x_aug = (x[0], x[1], 1)` and `w_aug = (w[0], w[1], b)` build the augmented vectors; `s_aug` equals `s` on every line, which is the folding of the bias.
- `y_hat = 1 if s > 0 else -1` is the sign for nonzero scores. No score here is 0; section 6 meets scores of exactly 0, where the mistake test `y*s <= 0` decides.
- `labels[name] * s > 0` is the "right" test; all four `y*s` values are positive.

![The x1-x2 plane with the straight line minus 2 x1 plus x2 equals 0 through the origin; the side above the line is shaded and marked s greater than 0, predict plus 1. Points A at (0,1) and C at (0,2) are triangles labelled plus 1 on the shaded side with scores 1 and 2; points B at (2,0) and D at (2,1) are squares labelled minus 1 on the unshaded side with scores minus 4 and minus 3.](../../figures/DOC06_decision_rule.png)

**Picture.** Find the line first: it is where the score is zero. The shaded side has positive score. Triangles (label +1) are all on the shaded side and squares (label −1) all on the other, so this rule makes no mistake on these four points. The magnitude `|s|` of the score printed beside each point grows with its distance from the line: D, with score −3 and magnitude 3, is closer than B, with score −4 and magnitude 4. For this line, distance is `|s|/√5`.

**Why a researcher cares.** A threshold on a weighted sum gives a binary decision, as in a perceptron. A multiclass classifier can instead select the index of the greatest of several scores, an operation called `argmax`. With class indices 0, 1, 2, the score triples `(3,2,1)`, `(2,3,1)` and `(2,1,3)` select classes 0, 1 and 2. One indicator `1{s >= 0}` has only the two outputs 0 and 1, so it cannot return all three classes. The equality convention is a real source of disagreement between implementations; [NN foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) writes `ŷ = 1{s ≥ 0}` and states that "a score exactly zero belongs to the positive class here", while the textbook mistake test counts zero as wrong. The ReLU in `code/transformer.py` line 123 (`F.relu`) is the same kind of threshold at zero, passing the sum through instead of replacing it by 1. When a paper says "perceptron", first find out whether its weights are fixed measurements, as in this tutorial, or learned parameters, as in the textbook rule.

## 2. Sets, overlap and the universe of inhibition

A **set** contains members without ordering or duplicated membership. For a bank `U={0,1,2,3}`, choose `S_0={0,2}` and `S_1={1,2}`. Their **intersection** `S_0∩S_1={2}` contains members of both. Their **union** is `{0,1,2}`. Cell 3 belongs to neither. A complement is always relative to a universe: `U\S_0={1,3}`.

The source-set membership array is

```text
M = [[1,0,1,0],
     [0,1,1,0]].
```

Its rows describe responses; its columns describe association cells. Column 2 has two ones but still describes one cell. To retain only cells in the forced response y, multiply raw bits by that membership row:

```text
a_j = a_raw,j M[y,j].
```

For raw activity `(1,0,1,1)` and `y=0`, actual activity is `(1,0,1,0)`. Suppressing the other whole source set instead would yield `(1,0,0,1)`: it wrongly removes shared cell 2 and wrongly leaves cell 3. Overlap and cells outside the union make those mistakes visible. If the two sets happened to be disjoint and covered the bank, that particular input might conceal the error; a meaningful test must exercise the distinction.

Checkpoint: partition the universe into exclusive-to-0, exclusive-to-1, shared and neither categories, then reconstruct both membership rows from those categories.

<!-- Designed hand mechanism specification: source sets and complementary inhibition, after section 2; unimplemented. -->

### Step by step: sets, overlap and the complement inside the whole bank

This part slows down section 2: what a set is, how intersection, union and complement are computed, how a set becomes a row of 0s and 1s, and why "inhibit the complement of my source set" is not the same as "inhibit the other response's set".

**The source's own words.** Rosenblatt (1958), printed page 390: "The set of A-units transmitting impulses to a particular response will be called the source-set for that response." And the feedback rule the tutorial uses, rule (b) on the same page: "Each response has inhibitory feedback connections to the complement of its own source-set (i.e., it tends to prohibit activity in any association cells which do not transmit to it)."

**Say it aloud.** Read `S_0 ∩ S_1 = {2}`, `U \ S_0 = {1, 3}` and `a_j = a_raw,j M[y,j]`.

- Symbol by symbol: "S zero intersect S one equals the set containing 2. U minus S zero equals the set containing 1 and 3. a sub j equals a raw sub j times M y j."
- By meaning: "cell 2 is the only cell in both source sets; the cells of the bank outside response 0's source set are 1 and 3; a cell stays active in the reinforced interval exactly when it was raw-active and belongs to the forced response's source set."
- Each symbol: `U` is the universe, the whole association bank `{0,1,2,3}`; `S_r` is the source set of response r; `∩` ("intersect") keeps members of both; `∪` ("union") keeps members of either; `\` ("minus" or "set difference") removes members; `M[y,j]` is 1 when cell j is in `S_y` and 0 otherwise; `y` is the forced response.
- Do not say "the complement of S zero is S one". The complement is taken in U, and here `U \ S_0 = {1,3}` while `S_1 = {1,2}`.

**How to think about it.**

1. What kind of object is `S_0`? A set of cell indices: no order, no repeats. `M[0,:]` is a list of four bits that encodes the same information in a fixed order.
2. What is the universe? Always ask; a complement without a universe is undefined. Here it is the whole bank of four cells, including cell 3, which belongs to no source set.
3. What would break the rule? Any bank with a shared cell or a cell outside both sets. If the sets were disjoint and covered the bank, "the complement of `S_0`" and "`S_1`" would be the same set, and a wrong implementation would pass every test.
4. What is the smallest test that tells them apart? One input that activates a shared cell and an outside cell at once, such as raw `(1,0,1,1)`.

**By hand, every step.**

1. `S_0 = {0,2}`, `S_1 = {1,2}`, `U = {0,1,2,3}` (given).
2. Intersection: go through `S_0`. 0 is not in `S_1`; 2 is. So `S_0 ∩ S_1 = {2}`.
3. Union: collect every member of either: 0, 2 from `S_0`, then 1 (2 is already there). `S_0 ∪ S_1 = {0,1,2}`.
4. Neither: `U \ (S_0 ∪ S_1) = {3}`.
5. Complement of `S_0`: go through U and keep what is not in `S_0`: 1 and 3. `U \ S_0 = {1,3}`.
6. Membership rows: for each cell j in order 0,1,2,3 write 1 if j is in the set. `M[0,:] = (1,0,1,0)`, `M[1,:] = (0,1,1,0)`.
7. The four categories of the checkpoint: exclusive to 0 = `{0}` (column `(1,0)`), exclusive to 1 = `{1}` (column `(0,1)`), shared = `{2}` (column `(1,1)`), neither = `{3}` (column `(0,0)`). Reading the columns back gives both rows of step 6.
8. Actual activity for raw `(1,0,1,1)` and `y = 0`: multiply entry by entry, `(1·1, 0·0, 1·1, 1·0) = (1,0,1,0)`.
9. The wrong rule, "suppress the other whole set": keep a cell when it is not in `S_1`, that is multiply by `1 − M[1,j] = (1,0,0,1)`: `(1·1, 0·0, 1·0, 1·1) = (1,0,0,1)`.
10. Compare 8 and 9 cell by cell: they differ at cell 2 (shared, wrongly removed by 9) and cell 3 (outside, wrongly kept by 9). Cells 0 and 1 agree. Check by a different route: the rule of step 8 suppresses exactly `U \ S_0 = {1,3}` (step 5), and of those only cell 3 was raw-active, so only cell 3 is switched off: the same answer.

**In Python, line by line.** Python's `set` type has the set operations built in: `&` is intersection, `|` union, `-` difference.

<!-- run:DOC06-04 -->
```python
U = {0, 1, 2, 3}                       # the whole association bank (the universe)
S = {0: {0, 2}, 1: {1, 2}}             # source sets of responses 0 and 1
print("intersection S0 & S1:", S[0] & S[1])
print("union        S0 | S1:", S[0] | S[1])
print("neither      U - (S0|S1):", U - (S[0] | S[1]))
print("complement   U - S0:", U - S[0])

M = [[1 if j in S[r] else 0 for j in sorted(U)] for r in (0, 1)]   # membership rows
print("M =", M)

a_raw = [1, 0, 1, 1]
y = 0
actual = [a_raw[j] * M[y][j] for j in range(4)]                   # a_j = a_raw,j * M[y,j]
wrong = [a_raw[j] * (1 - M[1 - y][j]) for j in range(4)]          # suppress the other whole set
print("raw          :", a_raw)
print("actual (y=0) :", actual, " cells suppressed:", sorted(j for j in U if a_raw[j] and not actual[j]))
print("wrong mask   :", wrong, " cells suppressed:", sorted(j for j in U if a_raw[j] and not wrong[j]))
```

<!-- out:DOC06-04 -->
```text
intersection S0 & S1: {2}
union        S0 | S1: {0, 1, 2}
neither      U - (S0|S1): {3}
complement   U - S0: {1, 3}
M = [[1, 0, 1, 0], [0, 1, 1, 0]]
raw          : [1, 0, 1, 1]
actual (y=0) : [1, 0, 1, 0]  cells suppressed: [3]
wrong mask   : [1, 0, 0, 1]  cells suppressed: [2]
```

- `U - S[0]` is the complement inside the bank; Python requires the universe to be written, which is the point of question 2.
- `M = [[1 if j in S[r] else 0 for j in sorted(U)] for r in (0, 1)]` turns each set into its membership row. `sorted(U)` fixes the column order 0,1,2,3; a set by itself has no order.
- `actual = [a_raw[j] * M[y][j] ...]` is `a_j = a_raw,j M[y,j]`; `wrong = [a_raw[j] * (1 - M[1 - y][j]) ...]` is the mistaken rule of step 9.
- The two "cells suppressed" lists show the difference in one line each: the right rule switches off cell 3, the wrong one cell 2.

![A grid with four columns, cells 0 to 3 labelled exclusive to S0, exclusive to S1, shared, and in neither set, and five rows: membership in S0, membership in S1, stipulated raw activity (1,0,1,1), the actual activity after keeping row M[0,:], and the result of removing S1 instead. Each square shows 0 or 1, ones are grey. In the actual-activity row, cell 3 is yellow and cross-hatched; in the wrong row, cells 2 and 3 are purple and cross-hatched.](../../figures/DOC06_source_sets.png)

**Picture.** Read the column headers first: each of the four cells is a different kind of cell, and this is the smallest bank that has all four kinds. Then compare the last two rows: the right rule changes only cell 3 (marked, yellow); the wrong rule changes cell 2 and keeps cell 3 (both marked, purple). Grey squares are ones; the numbers are printed, so the colours only repeat what the digits say.

**Common mistake.** Writing the feedback as "inhibit the other response's source set", `a_raw[j] * (1 - M[1 - y][j])`. On the run above it gives `[1, 0, 0, 1]` instead of `[1, 0, 1, 0]`: the shared cell 2 is lost and cell 3, which transmits to no response, stays active and would gain value in section 4. How to notice: test an input that activates a shared cell and an outside cell together. Repair: multiply by the forced response's own row, `M[y][j]`.

**Why a researcher cares.** Masks built from sets are everywhere in Transformer code: the causal mask of attention keeps, for each query position, the set of key positions at or before it and removes its complement. In `code/transformer.py` the causal mask is built on line 256 with `torch.tril` (keep: True on and below the diagonal) and applied on line 63, `scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`: `~mask` is the complement of the kept set, taken over all key positions. Getting the universe wrong there (for example, building the complement inside the non-padding positions instead of all positions) is the same error as section 2's, and like section 2's it passes every test whose inputs do not exercise the difference.

## 3. Read the old state before forcing a response

Our local free score is an amplitude sum:

```text
I_r(x,V) = sum_j M[r,j] a_raw,j(x) V_j.
```

It is one number per response. Use values **before** this event's gain. Select the unique greatest score if it is strictly positive. If scores tie, including at zero, abstain. A larger score is not a probability; no calibration argument has been supplied.

For the four-cell example, association activities are `x_0`, `x_1`, `1{x_0+x_1>=1}`, and `x_2`. Initial values are `(1/2,1,1/4,2)`. At input `(1,0,1)`, raw activity is `(1,0,1,1)`. The score for response 0 is `1/2+1/4=3/4`; response 1 receives only shared cell 2, giving `1/4`. The old free response is 0.

Only after recording those scores do we teacher-force `y=0`, inhibit outside `S_0`, and determine actual activity. Teacher forcing is an external intervention in our local fixture; it is not an unforced prediction. Replacing the free response with the teacher would erase errors and abstentions from evaluation.

A presentation's complete order is raw evaluation → old free response → forced feedback → one reinforced interval → new state. The prefeedback observation phase contributes no gain under this chosen schedule. One time unit is stipulated; it is not a measured biological duration.

Checkpoint: for a tied `(0,0)` free score, explain why a known teacher label does not eliminate the abstention in the recorded free response.

### Step by step: the free score, the abstention rule and the order of phases

This part slows down section 3: one score per response from the old values, the rule that turns two scores into a free response or an abstention, and the fixed order in which an event is processed.

**The source's own words.** Rosenblatt (1958), printed page 392: "it is convenient to distinguish two phases in the response of the system to a stimulus". He names them the *predominant* phase (association cells respond, responses still inactive) and the *postdominant* phase (one response becomes active and inhibits the complement of its source set). The tutorial's "raw evaluation" is the first phase and its "forced feedback" the second; the discrete scores and the teacher are the tutorial's own conventions, as its section "Speaking the language" says.

**Say it aloud.** Read `I_r(x,V) = sum_j M[r,j] a_raw,j(x) V_j`.

- Symbol by symbol: "I sub r of x and V equals the sum over j of M r j times a raw sub j of x times V sub j."
- By meaning: "response r's free score is the total old value of the cells that both belong to its source set and are raw-active for this input."
- Each symbol: `r` is the response, 0 or 1; `M[r,j]` is 1 when cell j transmits to r; `a_raw,j(x)` is 1 when cell j fires for input x; `V_j` is cell j's value before this event; the product of the two bits is 1 only when both are 1, so it selects the cells that transmit now.
- Do not say "the score of response r is the total value of its source set". That is the source total of section 4; the score leaves out inactive cells.

**How to think about it.**

1. What kind of object? Two numbers, one per response, computed from old state. Nothing is updated.
2. What decides the free response? The rule "unique greatest score, and strictly positive". Two cases give an abstention: a tie (including `0 = 0`) and a greatest score that is not positive.
3. Why use old values? Because the free response is a record of what the model would do before this event's feedback. Computing it after the gain would report the effect of the teacher as if it were the model's own answer.
4. What is it NOT saying? A larger score is not a probability. `3/4` against `1/4` does not mean "75 percent sure".

**By hand, every step.** Values `V = (1/2, 1, 1/4, 2)`, input `(1,0,1)`.

1. Raw activities: cell 0 is `x_0 = 1`; cell 1 is `x_1 = 0`; cell 2 is `1{x_0 + x_1 >= 1} = 1{1 >= 1} = 1`; cell 3 is `x_2 = 1`. Raw `(1,0,1,1)`.
2. `I_0 = M[0,0]·1·(1/2) + M[0,1]·0·1 + M[0,2]·1·(1/4) + M[0,3]·1·2` (definition).
3. `= 1·1·(1/2) + 0 + 1·1·(1/4) + 0·1·2` (row `M[0,:] = (1,0,1,0)`).
4. `= 1/2 + 1/4 = 2/4 + 1/4 = 3/4` (common denominator 4).
5. `I_1 = 0·1·(1/2) + 1·0·1 + 1·1·(1/4) + 0·1·2 = 1/4` (row `M[1,:] = (0,1,1,0)`).
6. Greatest score `3/4`, reached by response 0 only, and `3/4 > 0`. Free response 0.
7. Event 4's input `(0,0,1)` (from the eight-event sequence in section 6): raw `(0,0,0,1)`. `I_0 = 0`, `I_1 = 0` (cell 3 is in neither row). Greatest score 0 is not positive and is tied: abstain.
8. Check by a different route: list the transmitting cells. For response 0 at `(1,0,1)`: cells in `{0,2}` that fire are 0 and 2, values `1/2` and `1/4`, total `3/4`. For response 1: cells in `{1,2}` that fire: only 2, total `1/4`. Same scores.

**In Python, line by line.** `fractions.Fraction` keeps every value exact, so `3/4` prints as `3/4`, not `0.75`.

<!-- run:DOC06-05 -->
```python
from fractions import Fraction as F

M = [[1, 0, 1, 0], [0, 1, 1, 0]]
V = [F(1, 2), F(1), F(1, 4), F(2)]                     # old values, before this event's gain


def raw_activity(x):
    # cells: x0, x1, 1{x0 + x1 >= 1}, x2   (origin rows (1,0,0),(0,1,0),(1,1,0),(0,0,1), thresholds 1)
    return [x[0], x[1], int(x[0] + x[1] >= 1), x[2]]


def free_scores(a_raw, V):
    return [sum(M[r][j] * a_raw[j] * V[j] for j in range(4)) for r in (0, 1)]


def free_response(scores):
    best = max(scores)
    if best > 0 and scores.count(best) == 1:          # unique and strictly positive
        return scores.index(best)
    return "abstain"


for x in [(1, 0, 1), (0, 0, 1)]:
    a = raw_activity(x)
    I = free_scores(a, V)
    print(f"x={x} raw={a} scores I0={I[0]}, I1={I[1]} -> free response {free_response(I)}")
print("a tie at a positive value:", free_response([F(3, 4), F(3, 4)]))
```

<!-- out:DOC06-05 -->
```text
x=(1, 0, 1) raw=[1, 0, 1, 1] scores I0=3/4, I1=1/4 -> free response 0
x=(0, 0, 1) raw=[0, 0, 0, 1] scores I0=0, I1=0 -> free response abstain
a tie at a positive value: abstain
```

- `raw_activity(x)` writes the four fixed cells of the walkthrough fixture directly: two copies of input bits, one threshold cell `x0 + x1 >= 1`, and `x2`.
- `free_scores` is the formula `I_r = sum_j M[r,j] a_raw,j V_j`, one entry per response.
- `free_response`: `scores.count(best) == 1` checks uniqueness and `best > 0` positivity; otherwise it returns the string `"abstain"`. The last line shows that a tie at a positive value also abstains.

**Common mistake.** Replacing the free response by the teacher's label "because we know it". Then event 4's abstention and event 3's wrong answer in section 6's sequence disappear from the record, and coverage and error (section 6) become 1 and 0 by construction. Keep the free response and the teacher in separate fields.

**Why a researcher cares.** This event's pre-update prediction must use scores computed before this event's feedback. Training loss can be measured before or after an update, provided the log names the state it measures. For point E in section 4, the hinge loss is 1 before the update and 0 afterward; both are valid measurements, but the latter cannot stand in for the former. Repeated training sweeps can revisit labels used by earlier updates. A held-out test has a different role: keep its labels out of fitting and model selection.

## 4. Derive the alpha transition and source-total identity

The selected alpha mechanism is activity-contingent gain. Our unit-time restatement is

```text
delta V_j = a_j,
V_j(t+1) = V_j(t) + a_j(t).
```

No error predicate, negative correction, loss derivative or learning-rate setting appears. In the first example the free response is already correct, yet actual bits `(1,0,1,0)` give new values `(3/2,1,5/4,2)`. Inactive cells retain their values.

Define the source total `T_r(V)=sum_{j in S_r}V_j`. By substituting the cell recurrence and regrouping a finite sum,

```text
T_r(V_new)-T_r(V_old)
  = sum_{j in S_r}(V_new,j-V_old,j)
  = sum_{j in S_r}a_j
  = N_ar.
```

`N_ar` counts active cells in that set during the reinforced interval. It is not the total set size `N_Ar=|S_r|`. For event 1, actual activity leaves two cells in `S_0` active and one shared cell in `S_1` active. Source totals rise by `(2,1)`, although only two owned cells increment. One shared increment appears in both sums.

Repeated events give `V_j(t)=V_j(0)+sum_{u=0}^{t-1}a_j(u)`. This is proved by induction: the t=0 empty sum is zero; one recurrence step appends `a_j(t)`. The formula counts actual reinforced activity, not raw activity, source memberships or classification errors.

Checkpoint: show why the number of increments summed over all owned cells differs from the sum of all response source-total gains when source sets overlap.

### Step by step: the alpha gain, the source-total identity, and the other rule

This part slows down section 4: the alpha recurrence, the proof that a source total gains exactly its active-cell count, and the induction that sums many events. Then, because the tutorial's whole point is that alpha is "not a modern mistake-update perceptron", it builds that other rule next to it: the textbook update `w ← w + y x`, and the exact sense in which it is a gradient step on a loss. Seeing both side by side is the fastest way to stop confusing them.

**The source's own words.** Rosenblatt (1958), printed page 392: "In the alpha system, an active cell ... gains an increment of value for every impulse, and holds this gain indefinitely." Table 1 on printed page 391, alpha column: "ΔV for A-units active for 1 unit of time" is `+1`, "ΔV for inactive A-units outside of dominant set" is `0`, and "Total value-gain of source set per reinforcement" is `N_ar`, with the note "N_ar = Number of active units in source-set" and "N_Ar = Total number of units in source-set".

**Say it aloud.** Read `V_j(t+1) = V_j(t) + a_j(t)`.

- Symbol by symbol: "V sub j of t plus one equals V sub j of t plus a sub j of t."
- By meaning: "after the event, a cell's value is its old value plus one if it was active during the reinforced interval, and unchanged otherwise."
- Each symbol: `t` counts completed events; `V_j(t)` is cell j's value before event `t+1`; `a_j(t)` is its actual (teacher-forced) activity bit in that event.
- Do not say "the cell gains when the answer was right" or "when it was wrong". No answer appears in the formula.

**How to think about it.**

1. What is updated? One number per cell, the cell's own value. Not one number per membership.
2. What is NOT in the formula? An error, a label comparison, a negative change, a step size. Alpha is a counter of reinforced activity.
3. What is the smallest example? Event 1: actual `(1,0,1,0)`, so cells 0 and 2 gain one each.
4. What would break the source-total identity? A model in which a shared cell received a separate increment for each set it belongs to. Rosenblatt's Table 1 note assigns that summing to the beta and gamma systems, not to alpha.

**By hand, every step.** Event 1, then the identity in general.

1. `V_old = (1/2, 1, 1/4, 2)`, `a = (1,0,1,0)` (section 3 and section 2).
2. Cell 0: `1/2 + 1 = 3/2`. Cell 1: `1 + 0 = 1`. Cell 2: `1/4 + 1 = 5/4`. Cell 3: `2 + 0 = 2`. `V_new = (3/2, 1, 5/4, 2)`.
3. Source totals before: `T_0 = V_0 + V_2 = 1/2 + 1/4 = 3/4`; `T_1 = V_1 + V_2 = 1 + 1/4 = 5/4`.
4. After: `T_0 = 3/2 + 5/4 = 6/4 + 5/4 = 11/4`; `T_1 = 1 + 5/4 = 9/4`.
5. Gains: `11/4 − 3/4 = 8/4 = 2` and `9/4 − 5/4 = 4/4 = 1`.
6. Active counts: in `S_0 = {0,2}` the active cells are 0 and 2, `N_a0 = 2`; in `S_1 = {1,2}` only cell 2, `N_a1 = 1`. The gains equal the counts.

The identity, for any source set and any event. What is to be shown: `T_r(V_new) − T_r(V_old) = N_ar`. What may be assumed: the recurrence `V_new,j = V_old,j + a_j` for every cell, and the definition `T_r(V) = sum_{j in S_r} V_j`.

7. `T_r(V_new) − T_r(V_old) = sum_{j in S_r} V_new,j − sum_{j in S_r} V_old,j` (definition of `T_r`, twice).
8. `= sum_{j in S_r} (V_new,j − V_old,j)` (two finite sums over the same index set can be combined term by term).
9. `= sum_{j in S_r} a_j` (the recurrence, used once for each j; this is the only place it is used).
10. `= N_ar` (definition: the number of cells of `S_r` with `a_j = 1`, since each `a_j` is 0 or 1).

The many-event formula `V_j(t) = V_j(0) + sum_{u=0}^{t-1} a_j(u)`, by induction on t.

11. Base case `t = 0`: the sum from `u = 0` to `−1` has no terms and equals 0, so the formula says `V_j(0) = V_j(0)`. True.
12. Step: assume the formula at t. Then `V_j(t+1) = V_j(t) + a_j(t)` (recurrence) `= V_j(0) + sum_{u=0}^{t-1} a_j(u) + a_j(t)` (assumption) `= V_j(0) + sum_{u=0}^{t} a_j(u)` (appending the term `u = t` to the sum). That is the formula at `t+1`.
13. Check by a different route: owned increments in event 1 are `1 + 0 + 1 + 0 = 2`; source-total gains add to `2 + 1 = 3`. They differ by 1, the one shared increment counted in both totals.

**In Python, line by line.**

<!-- run:DOC06-06 -->
```python
from fractions import Fraction as F

S = {0: [0, 2], 1: [1, 2]}
V_old = [F(1, 2), F(1), F(1, 4), F(2)]
actual = [1, 0, 1, 0]                                   # event 1, teacher-forced y = 0

V_new = [V_old[j] + actual[j] for j in range(4)]        # V_j(t+1) = V_j(t) + a_j(t)
print("V_new =", [str(v) for v in V_new])

for r in (0, 1):
    T_old = sum(V_old[j] for j in S[r])                 # T_r(V) = sum over j in S_r of V_j
    T_new = sum(V_new[j] for j in S[r])
    N_ar = sum(actual[j] for j in S[r])                 # active cells of S_r in the reinforced interval
    N_Ar = len(S[r])                                    # total cells of S_r
    print(f"r={r}: T_old={T_old}  T_new={T_new}  gain={T_new - T_old}  N_ar={N_ar}  N_Ar={N_Ar}")

print("owned increments:", sum(actual), "  sum of the two source-total gains:",
      sum(sum(actual[j] for j in S[r]) for r in (0, 1)))
```

<!-- out:DOC06-06 -->
```text
V_new = ['3/2', '1', '5/4', '2']
r=0: T_old=3/4  T_new=11/4  gain=2  N_ar=2  N_Ar=2
r=1: T_old=5/4  T_new=9/4  gain=1  N_ar=1  N_Ar=2
owned increments: 2   sum of the two source-total gains: 3
```

- `V_new = [V_old[j] + actual[j] for j in range(4)]` is the recurrence; the loop is over cells, never over memberships.
- `T_old = sum(V_old[j] for j in S[r])` is the definition of a source total; `N_ar = sum(actual[j] for j in S[r])` counts active cells of the set and `N_Ar = len(S[r])` counts all its cells.
- The printed `gain` equals `N_ar` on both lines (the identity). `N_ar` and `N_Ar` agree for `S_0` here only because both of its cells happened to be active; for `S_1` they differ, 1 against 2.
- The last line prints 2 owned increments against 3 total-gain units: step 13.

**Common mistake.** Updating with raw activity instead of actual activity:

<!-- run:DOC06-07 -->
```python
# Common mistake: updating with RAW activity instead of the actual (teacher-forced) activity.
from fractions import Fraction as F

V_old = [F(1, 2), F(1), F(1, 4), F(2)]
raw, actual = [1, 0, 1, 1], [1, 0, 1, 0]
print("right (actual):", [str(V_old[j] + actual[j]) for j in range(4)])
print("wrong (raw)   :", [str(V_old[j] + raw[j]) for j in range(4)])
```

<!-- out:DOC06-07 -->
```text
right (actual): ['3/2', '1', '5/4', '2']
wrong (raw)   : ['3/2', '1', '5/4', '3']
```

Cell 3 was raw-active but outside `S_0`, so feedback switched it off before the reinforced interval; the raw version gives it a gain (value 3) that alpha does not give. How to notice: cell 3 belongs to no source set and must keep its value 2 for the whole history (section 6). Repair: multiply by the forced membership row first.

**The other rule: the textbook mistake-driven perceptron.** Shalev-Shwartz and Ben-David, section 9.1.2, state it on augmented vectors (bias folded in, section 1's step): start at `w(1) = 0`; while some example has `y_i⟨w(t), x_i⟩ ≤ 0`, set "w(t+1) = w(t) + y_i x_i". They attribute the algorithm to Rosenblatt (1958). The quantitatively analysed systems of the 1958 paper itself are alpha, beta and gamma (Table 1), all with nonnegative gains for active cells; its "bivalent systems" (printed page 402), in which "an active unit may either gain or lose in value", are the closest it comes. The signed vector rule below is taken from the textbook, not from the 1958 paper.

**Say it aloud.** Read "if `y (w·x) <= 0` then `w ← w + y x`".

- Symbol by symbol: "if y times w dot x is less than or equal to zero, then w becomes w plus y times x."
- By meaning: "when the current weights put a point on the wrong side of the boundary, or on it, add the point to the weights if its label is plus one and subtract it if its label is minus one; otherwise change nothing."
- Each symbol: `w` is the weight vector including the bias; `x` the augmented point; `y` its label, −1 or +1; `←` means "is replaced by". The squared length is `‖x‖² = x·x`, the sum of squared entries (lesson 022). Double bars mark vector length; single bars around a set mark its size.
- Do not say "w plus y x moves the boundary through the point". It moves the signed score `y (w·x)` of that point up by `‖x‖²` (next steps), which may or may not be enough to fix it.

**How to think about it.** Put the two rules next to each other.

| | alpha (this tutorial) | mistake-driven perceptron (textbook) |
| --- | --- | --- |
| What changes | one value per association cell | the weight vector of the decision rule |
| When | every reinforced event, right or wrong | only when `y (w·x) <= 0` |
| Sign of change | never negative | negative entries whenever `y x` has them |
| Size | +1 per active cell | `y x`, the whole input |
| Fixed parts | origins `C`, thresholds `theta`, memberships `M` | nothing fixed except the inputs |

**By hand, every step.** One update: `w = (−2, 1, 0)` (the rule of section 1's step), point E = (1,2), augmented `x = (1, 2, 1)`, label `y = +1`.

1. `w·x = (−2)(1) + (1)(2) + (0)(1) = −2 + 2 + 0 = 0` (dot product).
2. `y (w·x) = 1·0 = 0`, and `0 <= 0`, so this is a mistake (the textbook counts a score on the boundary as wrong).
3. `w + y x = (−2 + 1, 1 + 2, 0 + 1) = (−1, 3, 1)` (add entry by entry, `y = 1`).
4. New signed score: `y (w_new·x) = (−1)(1) + (3)(2) + (1)(1) = −1 + 6 + 1 = 6`.
5. Check by a different route: `y (w + y x)·x = y (w·x) + y² (x·x)` (distributive law) `= 0 + 1·(1 + 4 + 1) = 6` (`y² = 1` for `y = ±1`). The update always raises the signed score of the point by `‖x‖²`, the same identity Shalev-Shwartz and Ben-David write in section 9.1.2.

**Which loss, which step.** The update is a gradient step, but only for a particular loss, and the details matter.

**The calculus words.** Hold the input `x` and label `y` fixed. A *partial derivative* in `w_k` is the slope of the loss when only weight `w_k` changes. The *gradient* `∇f(w)`, read "grad f of w", is the vector of these slopes. Where the loss is differentiable and this vector is nonzero, it points toward the fastest local increase. Subtracting a sufficiently small positive multiple moves downhill; an arbitrary large step need not. The *chain rule* follows a change through two calculations: `w_k` changes `m = y (w·x)` with slope `y x_k`, and `m` changes `f`. Multiply those slopes. For the sloped part of the hinge, this gives `(−1)(y x_k) = −y x_k`. At a corner the ordinary derivative need not exist; a program must choose a rule there.

6. The zero-one loss `1{y (w·x) <= 0}` counts mistakes. Away from signed score 0 its slope is 0; at 0 the loss jumps and has no derivative. A gradient step using the flat parts never moves. That is not the perceptron.
7. The hinge loss of one point, `f(w) = max(0, 1 − y (w·x))`. Where `1 − y (w·x) > 0`, `f(w) = 1 − y (w·x) = 1 − y (w_1x_1 + w_2x_2 + w_3x_3)`.
8. The partial derivative in `w_k`: the constant 1 has slope 0, and `−y w_k x_k` has slope `−y x_k` (each other term does not contain `w_k`). So the gradient is `∇f(w) = −y x`.
9. A gradient step with step size `η` (the Greek letter "eta"): `w − η ∇f(w) = w + η y x`. With `η = 1` this is the perceptron update.
10. On a mistake, `y (w·x) <= 0`, so `1 − y (w·x) >= 1 > 0`: the hinge is always in its sloped part, and step 8 applies, even at a score of exactly 0.
11. But on a correct point with `0 < y (w·x) < 1`, the hinge still has gradient `−y x`, while the perceptron does not move. So the perceptron is not gradient descent on the hinge of every point. Section 21.4 of the textbook makes it exact by defining the loss round by round: on a round where the algorithm errs, `f_t(w) = max{0, 1 − y_t⟨w, x_t⟩}`, and "On rounds on which the algorithm is correct, we shall define f_t(w) = 0." Then the update `w(t+1) = w(t) − η v_t`, with `v_t` the gradient of `f_t`, is the perceptron, and "the predictions of the Perceptron algorithm and the set M do not depend on the actual value of η as long as η > 0." (M is their name for the set of rounds on which the algorithm errs.)
12. A second loss gives the same step: the perceptron criterion `max(0, −y (w·x))`. For `y (w·x) < 0` its gradient is `−y x` (same steps as 7 and 8). At signed score `m = 0` it has a corner: its slopes in the scalar m are −1 and 0. In weight coordinate `w_k`, the two slopes are `−y x_k` and 0. The perceptron's choice, the full vector `−y x`, is one of the values allowed there (a subgradient: the slope of a plane that touches the function from below at the corner without crossing it).

<!-- run:DOC06-08 -->
```python
# The OTHER rule: the textbook mistake-driven perceptron, and the losses whose gradient gives its step.
x, y = (1, 2, 1), +1                     # point E = (1, 2) with its bias input 1; label +1


def dot(u, v):
    return sum(ui * vi for ui, vi in zip(u, v))


def criterion(w):                        # perceptron criterion: max(0, -y w.x)
    return max(0.0, -y * dot(w, x))


def hinge(w):                            # hinge: max(0, 1 - y w.x)
    return max(0.0, 1 - y * dot(w, x))


def num_grad(loss, w, h=1e-6):           # central difference in each coordinate
    g = []
    for k in range(3):
        up = list(w); up[k] += h
        dn = list(w); dn[k] -= h
        g.append(round((loss(up) - loss(dn)) / (2 * h), 4) + 0.0)
    return g


print("formula -y x =", [-y * xi for xi in x])
for w in [(-4, 1, 0), (-2, 1, 0), (-1.5, 1, 0), (-3, 4, 1)]:
    m = y * dot(w, x)
    step = [wi + y * xi for wi, xi in zip(w, x)] if m <= 0 else list(w)
    print(f"w={w}: m = y(w.x) = {m:>4}  perceptron gives {step}"
          f"  central difference criterion {num_grad(criterion, w)}  central difference hinge {num_grad(hinge, w)}")
```

<!-- out:DOC06-08 -->
```text
formula -y x = [-1, -2, -1]
w=(-4, 1, 0): m = y(w.x) =   -2  perceptron gives [-3, 3, 1]  central difference criterion [-1.0, -2.0, -1.0]  central difference hinge [-1.0, -2.0, -1.0]
w=(-2, 1, 0): m = y(w.x) =    0  perceptron gives [-1, 3, 1]  central difference criterion [-0.5, -1.0, -0.5]  central difference hinge [-1.0, -2.0, -1.0]
w=(-1.5, 1, 0): m = y(w.x) =  0.5  perceptron gives [-1.5, 1, 0]  central difference criterion [0.0, 0.0, 0.0]  central difference hinge [-1.0, -2.0, -1.0]
w=(-3, 4, 1): m = y(w.x) =    6  perceptron gives [-3, 4, 1]  central difference criterion [0.0, 0.0, 0.0]  central difference hinge [0.0, 0.0, 0.0]
```

- `num_grad` uses the central difference `(loss(w + h e_k) − loss(w − h e_k)) / (2h)`. Here `e_k` has 1 in entry k and 0 elsewhere. Thus the two vectors change only coordinate k, up by h or down by h. Their coordinate separation is `(w_k + h) − (w_k − h) = 2h`; divide the change in loss by that separation to get the slope between them. For a differentiable loss, a small h estimates the partial derivative. At a corner it need not give a derivative. The loop uses Python's positions 0, 1, 2 for the three weights; `+ 0.0` turns a printed `-0.0` into `0.0`.
- Row 1, `m = −2`: both losses have gradient `[-1, -2, -1] = −y x`, and the perceptron adds `y x`.
- Row 2, `m = 0`: the hinge gives `−y x`; the criterion gives half of it, `[-0.5, -1.0, -0.5]`, because each coordinate difference straddles the corner and averages `−y x_k` and 0. In the second coordinate the slopes are −2 and 0, so the average is −1. This is a numerical difference, not an ordinary gradient at the corner. The perceptron takes the full step: that is the subgradient choice of step 12.
- Row 3, `m = 0.5`: correct point, the perceptron does not move, yet the hinge gradient is not zero (step 11).
- Row 4, `m = 6`: everything is zero.

The step-size claim of step 11, checked exactly on the six points of section 6:

<!-- run:DOC06-09 -->
```python
# A fixed positive step size eta does not change the predictions when starting at w = 0.
from fractions import Fraction as F

X = [(0, 1, 1), (2, 0, 1), (0, 2, 1), (2, 1, 1), (1, 2, 1), (3, 1, 1)]
Y = [1, -1, 1, -1, 1, -1]


def run(eta, sweeps=3):
    w, mistakes = [F(0)] * 3, []
    for s in range(sweeps):
        for i, (x, y) in enumerate(zip(X, Y)):
            if y * sum(wi * xi for wi, xi in zip(w, x)) <= 0:
                w = [wi + eta * y * xi for wi, xi in zip(w, x)]
                mistakes.append((s + 1, "ABCDEF"[i]))
    return w, mistakes


for eta in (F(1), F(1, 10), F(7)):
    w, mistakes = run(eta)
    print(f"eta={str(eta):>4}: final w = {[str(v) for v in w]}  mistakes (sweep, point) = {mistakes}")
```

<!-- out:DOC06-09 -->
```text
eta=   1: final w = ['-3', '4', '1']  mistakes (sweep, point) = [(1, 'A'), (1, 'B'), (1, 'E'), (1, 'F'), (2, 'E')]
eta=1/10: final w = ['-3/10', '2/5', '1/10']  mistakes (sweep, point) = [(1, 'A'), (1, 'B'), (1, 'E'), (1, 'F'), (2, 'E')]
eta=   7: final w = ['-21', '28', '7']  mistakes (sweep, point) = [(1, 'A'), (1, 'B'), (1, 'E'), (1, 'F'), (2, 'E')]
```

Starting from `w = 0`, every fixed positive `η` gives the same mistakes in the same places, and the final weights are `η` times `(−3, 4, 1)`. Starting from 0, every weight vector is `η` times a sum of `y x` terms, and multiplying all scores by a positive number does not change any sign.

![Three losses of one point plotted against the signed score m equals y times w dot x, for m from minus 3 to 3: the zero-one loss is a step from 1 to 0 at m equals 0; the perceptron criterion max of 0 and minus m is a line of slope minus 1 reaching 0 at m equals 0; the hinge max of 0 and 1 minus m is a parallel line reaching 0 at m equals 1. A grey vertical line at m equals 0 separates mistakes on the left.](../../figures/DOC06_losses.png)

**Picture.** Look at the three curves left of the grey line, where the points are mistakes. The zero-one loss is flat there: no slope, no gradient step. The other two have slope −1 in m, and since `m = y (w·x)`, the chain rule turns that slope into the gradient `−y x` in w. Between 0 and 1 only the hinge is still sloped: that is row 3 of the run.

**Why a researcher cares.** Scores, a surrogate loss and a parameter update are common ingredients of gradient-based neural-network training. An error does not guarantee a nonzero parameter gradient: the chain rule also includes how the score changes with the parameters. For example, take input `x = 1`, label `y = +1`, weight `w = −1`, ReLU score `s(w) = max(0, wx)` and hinge loss `f(w) = max(0, 1 − y s(w))`. Then `wx = −1`, so `s = 0`, the signed score is 0 (a mistake under this lesson's convention), and `f = 1`. For every perturbation h with `|h| < 1`, `w + h < 0`; the score stays 0 and the loss stays 1. Thus `f′(−1) = 0` and a gradient step leaves w unchanged, although the hinge's derivative with respect to the score is −1. In `code/00_neural_net_torch.py` lines 30 to 38 the loop is `loss = loss_fn(logits, y)`, `loss.backward()`, `optimizer.step()` with `torch.optim.SGD`; Problem 6 below runs the perceptron step through exactly those calls. The alpha rule instead strengthens whatever was active, with no error signal, and can make a wrong answer more likely (section 6's endogenous contrast).

## 5. Source totals are not current transmitted scores

After event 1, source totals are `T_0=3/2+5/4=11/4` and `T_1=1+5/4=9/4`. On the same raw input, response 1's exclusive cell is inactive. Its transmitted score is only `5/4`, not `9/4`. Response 0's two source cells are both active, so its score happens to equal `11/4`. Equality on one response does not turn the two concepts into synonyms.

For any fixed future input `x*`, the event's score change is

```text
I_r(x*,V_new)-I_r(x*,V_old)
  = sum_j M[r,j] a_raw,j(x*) a_j(current event).
```

It counts cells that belong to response r, are raw-active for that evaluated input, and were actually reinforced now. For the current input, actual activity implies raw activity, so this becomes `N_ar`. For another input it need not. In event 1, a future `(0,1,0)` raw pattern `(0,1,1,0)` shares only reinforced cell 2 with the event; both response scores for that future input rise by one, while the source-total gains were two and one.

The free difference has a useful decomposition:

```text
I_0-I_1 = sum_j (M[0,j]-M[1,j]) a_raw,j V_j.
```

Shared cells have coefficient `1−1=0`. They can strongly change both scores and both source totals while contributing nothing to the difference. That cancellation holds because the same cell activity and value enter both local sums with equal coefficient. A model with different outgoing coefficients would require a different calculation.

Source **means** divide totals or scores by source-set sizes. They are another choice of statistic. With active cells `(1,1,1)`, values `(3,2,2)`, `S_0={0}` and `S_1={1,2}`, sums are `(3,4)` but means are `(3,2)`: their winners disagree. Freeze a readout before using it. The main local sets have equal size ten, but the unequal fixture is needed to detect silent normalization.

Checkpoint: explain why a shared cell's gain can increase total strength without increasing discrimination under this readout.

### Step by step: totals, scores, score changes and means

This part slows down section 5: the difference between a source total and a transmitted score, the formula for how one event changes the score of a future input, the cancellation of shared cells in the score difference, and why sums and means can pick different winners.

**The source's own words.** Rosenblatt (1958), printed page 391, Table 1, last row, alpha column: the "Difference between mean values of source-sets" is "Proportional to differences of reinforcement frequency". On printed page 394 the paper names two readouts, the "mean-discriminating system, or μ-system" and the "sum-discriminating system, or Σ-system". Means and sums are both in the source; section 5 says to freeze one before reading results.

**Say it aloud.** Read `I_r(x*,V_new) − I_r(x*,V_old) = sum_j M[r,j] a_raw,j(x*) a_j`.

- Symbol by symbol: "I sub r at x star and V new, minus I sub r at x star and V old, equals the sum over j of M r j times a raw sub j of x star times a sub j."
- By meaning: "how much response r's score for some future input x star went up equals the number of cells that belong to r, fire for x star, and were reinforced in this event."
- Each symbol: `x*` ("x star") is any input evaluated later; `a_raw,j(x*)` its raw bits; `a_j` the actual bits of the event that has completed.
- Do not assume "the score went up by the source-total gain". Equality holds exactly when every reinforced cell in that source set is raw-active for the evaluated input. The event's own input guarantees this; a different input can also satisfy it.

**How to think about it.**

1. What is the difference between `T_r` and `I_r`? `T_r` adds the values of all cells in the set; `I_r` adds only the cells that fire for the input in hand. `T_r` does not depend on the input; `I_r` does.
2. Why does the score change have that form? Each score is a sum with the coefficient `M[r,j] a_raw,j(x*)` in front of `V_j`; the coefficients do not change, and `V_j` changes by `a_j`.
3. Why do shared cells cancel in `I_0 − I_1`? Their coefficient is `M[0,j] − M[1,j] = 1 − 1 = 0`.
4. What would break the cancellation? Different outgoing coefficients for the two responses: then a shared cell enters the difference with a nonzero coefficient.

**By hand, every step.**

1. After event 1, `V = (3/2, 1, 5/4, 2)`. Totals: `T_0 = 3/2 + 5/4 = 11/4`; `T_1 = 1 + 5/4 = 9/4`.
2. Scores at input `(1,0,1)`, raw `(1,0,1,1)`: `I_0 = 3/2 + 5/4 = 11/4` (both cells of `S_0` fire); `I_1 = 0·1 + 1·(5/4) = 5/4` (cell 1 is silent).
3. So `I_1 = 5/4 ≠ 9/4 = T_1`, while `I_0 = T_0` by coincidence.
4. Future input `(0,1,0)`: raw `(0, 1, 1{0+1 >= 1}, 0) = (0,1,1,0)`.
5. Score change for response 0: `sum_j M[0,j] a_raw,j a_j = 1·0·1 + 0·1·0 + 1·1·1 + 0·0·0 = 1` (only cell 2 contributes).
6. For response 1: `0·0·1 + 1·1·0 + 1·1·1 + 0·0·0 = 1`.
7. Compare with the source-total gains of event 1, 2 and 1 (section 4): different numbers.
8. Difference coefficients `M[0,:] − M[1,:] = (1−0, 0−1, 1−1, 0−0) = (1, −1, 0, 0)`. Cell 2's coefficient is 0.
9. Sums versus means, values `(3,2,2)`, `S_0 = {0}`, `S_1 = {1,2}`, all active: sums `3` and `2 + 2 = 4`, winner 1; means `3/1 = 3` and `4/2 = 2`, winner 0.
10. Check step 5 by a different route: compute both scores. Old `V`: `I_0((0,1,0)) = V_2 = 1/4`; new: `5/4`; change `1`. The same.

**When the gains are equal.** Subtract the score-change formula from the source-total change: `ΔT_r − ΔI_r(x*) = sum_{j in S_r} a_j(1 − a_raw,j(x*))`. Every term is 0 or 1. Their sum is zero exactly when each reinforced cell in the set fires for `x*`. Event 1 reinforces cells 0 and 2 at `(1,0,1)`. The different input `(1,0,0)` also fires both cells. Its old scores are `(3/4,1/4)` and its new scores `(11/4,5/4)`, so its gains `(2,1)` equal the source-total gains. Only the outside cell's raw activity differs between these two inputs.

**In Python, line by line.** Exact fractions again; each quantity is computed by its definition and, where there is a formula, a second time by the formula.

<!-- run:DOC06-10 -->
```python
from fractions import Fraction as F

M = [[1, 0, 1, 0], [0, 1, 1, 0]]
V_old = [F(1, 2), F(1), F(1, 4), F(2)]
actual = [1, 0, 1, 0]                                     # event 1
V_new = [v + a for v, a in zip(V_old, actual)]


def raw(x):
    return [x[0], x[1], int(x[0] + x[1] >= 1), x[2]]


def score(r, x, V):                                       # transmitted score I_r(x, V)
    return sum(M[r][j] * raw(x)[j] * V[j] for j in range(4))


def total(r, V):                                          # source total T_r(V)
    return sum(M[r][j] * V[j] for j in range(4))


print("source totals T0, T1 :", total(0, V_new), total(1, V_new))
print("scores at (1,0,1)    :", score(0, (1, 0, 1), V_new), score(1, (1, 0, 1), V_new))
x_future = (0, 1, 0)
for r in (0, 1):
    change = score(r, x_future, V_new) - score(r, x_future, V_old)
    formula = sum(M[r][j] * raw(x_future)[j] * actual[j] for j in range(4))
    print(f"future (0,1,0): score change of response {r} = {change}  (formula {formula})")
x_other = (1, 0, 0)                                    # different input, all reinforced cells still fire
print("scores at (1,0,0), old/new:",
      [str(score(r, x_other, V_old)) for r in (0, 1)],
      [str(score(r, x_other, V_new)) for r in (0, 1)])
print("score gains / source-total gains:",
      [str(score(r, x_other, V_new) - score(r, x_other, V_old)) for r in (0, 1)],
      [str(total(r, V_new) - total(r, V_old)) for r in (0, 1)])
d = [M[0][j] - M[1][j] for j in range(4)]
print("difference coefficients M0 - M1:", d, "-> shared cell 2 has coefficient", d[2])

# sums versus means on the unequal fixture
vals, S0, S1 = [3, 2, 2], [0], [1, 2]
sums = [sum(vals[j] for j in S0), sum(vals[j] for j in S1)]
means = [F(sums[0], len(S0)), F(sums[1], len(S1))]
print("sums:", sums, "winner", sums.index(max(sums)), "| means:", [str(m) for m in means],
      "winner", means.index(max(means)))
```

<!-- out:DOC06-10 -->
```text
source totals T0, T1 : 11/4 9/4
scores at (1,0,1)    : 11/4 5/4
future (0,1,0): score change of response 0 = 1  (formula 1)
future (0,1,0): score change of response 1 = 1  (formula 1)
scores at (1,0,0), old/new: ['3/4', '1/4'] ['11/4', '5/4']
score gains / source-total gains: ['2', '1'] ['2', '1']
difference coefficients M0 - M1: [1, -1, 0, 0] -> shared cell 2 has coefficient 0
sums: [3, 4] winner 1 | means: ['3', '2'] winner 0
```

- `score(r, x, V)` and `total(r, V)` are the two definitions side by side; the only difference is the factor `raw(x)[j]`.
- The two "future" lines compute the change twice: as a difference of scores and by the formula. They agree.
- The `(1,0,0)` lines show that a different input can receive the full source-total gains too; equality depends on which reinforced cells fire.
- `d = [M[0][j] - M[1][j] ...]` prints the coefficients of the score difference; cell 2's is 0.
- The last line shows the sums and means picking different winners on the unequal fixture.

**Common mistake.** Reading a growing source total as growing discrimination. In the six-bit study (section 7) the wrong-feedback arm raises every nuisance cell from 1 to 101 and both source totals by 400, while the gap stays exactly 3. Repair: report the score difference and the totals as separate quantities.

**Why a researcher cares.** "A component got bigger" is not "the model discriminates better". The same confusion appears when someone reports that a weight norm or an attention head's total weight grew during training and concludes that it matters for a decision; only a quantity that enters the decision with different coefficients for the competing outputs (here `M[0,j] − M[1,j]`) can change the decision.

## 6. Work the complete eight-event history

The [worked walkthrough](WORKED_TRACE.md) calculates every event from its prior state. Its machine-readable expectations (not included in public edition) are handwritten rational fixture values, not executed model outputs. The trace uses three sensory bits and four association cells; it is separate from the local six-bit comparison. Its teacher uses class 1 only for prefix 01, unlike the six-bit task's inequality class for both 01 and 10. Do not silently transplant a label rule between these two designed fixtures.

Two events are especially revealing. Before event 3, `V=(3/2,2,9/4,2)` and input `(1,1,0)` activates both exclusive cells and the shared cell. Scores are `(15/4,17/4)`, so free response 1 is wrong for the stipulated teacher 0. Teacher forcing keeps `(1,0,1,0)`, giving `V_new=(5/2,2,13/4,2)`. It does not decrease cell 1. The same-input difference changes from `−1/2` to `1/2` by the declared intervention.

For a separately labeled endogenous contrast, force the old free winner 1 instead. Actual activity is `(0,1,1,0)` and new values become `(3/2,3,13/4,2)`. Its same-input difference is `−3/2`: reinforcing an existing response can strengthen the wrong response under a teacher criterion. The alpha law is not a universal supervised error correction.

Event 4 has input `(0,0,1)`. Only outside-union cell 3 is raw-active; free scores tie at zero. Teacher forcing inhibits that cell, so actual activity and gain are zero. A distinct endogenous tie convention leaves raw activity uninhibited during a declared reinforced interval, and would increment cell 3. Neither “abstain” nor “no response” automatically means no raw activity. The phase convention must be stated.

Across all eight teacher-forced events, cell gains are `(4,3,7,0)`. Final values are `(9/2,4,29/4,2)`. Fourteen owned increments generate source gains eleven and ten, totaling twenty-one because shared gain seven contributes twice. The designed free response record contains six correct, one wrong and one abstention: coverage `7/8`, covered error `1/7`, unsuccessful fraction including abstention `2/8`.

<!-- Designed hand mechanism specification: alpha history and ownership, after section 6; unimplemented. -->

### Step by step: two complete histories, alpha and mistake-driven

This part slows down section 6. First the tutorial's eight teacher-forced alpha events, every one recomputed exactly, with event 3 and its endogenous contrast worked by hand. Then, as the contrast this layer promised, a complete history of the textbook mistake-driven perceptron on six points of the plane: every mistake by hand, the weights after every update in a table, and a picture of the boundary after each update.

**The source's own words.** Rosenblatt (1958), printed page 392, on what reinforcement does in the alpha system: "if the A-units are reinforced (i.e., if the active units are allowed to gain in value), then when the same stimulus is presented again at a later time, the same response will have a stronger tendency to recur". Note "the same response": whichever response was reinforced, right or wrong. Event 3's endogenous contrast is this sentence in numbers.

**Say it aloud.** Read the event-3 difference change "from `−1/2` to `1/2`".

- By meaning: "before event 3 the model's free difference `I_0 − I_1` on input `(1,1,0)` was minus one half, so it preferred response 1, the wrong one; after the teacher forced response 0 and alpha reinforced cells 0 and 2, the same difference is plus one half."
- Do not say "the model corrected its error". The teacher chose which cells were active; alpha counted them. Under the endogenous contrast the same law makes the difference worse, `−3/2`.

**How to think about it.**

1. What is the state? Four exact values, plus the event cursor. Everything else (raw bits, scores, free response, deltas) is computed from the state and the event.
2. What is recorded per event? The input, the teacher, the raw bits, the old scores, the free response, the actual delta and the new values. Section 9 explains why each must be kept.
3. What is the smallest check? Event 4: raw activity exists (cell 3), but the gain is zero.

**By hand, every step.** Event 3, from `V = (3/2, 2, 9/4, 2)`, input `(1,1,0)`, teacher 0.

1. Raw: `x_0 = 1`, `x_1 = 1`, `1{1 + 1 >= 1} = 1`, `x_2 = 0`. Raw `(1,1,1,0)`.
2. `I_0 = V_0 + V_2 = 3/2 + 9/4 = 6/4 + 9/4 = 15/4` (cells 0 and 2 fire and are in `S_0`).
3. `I_1 = V_1 + V_2 = 2 + 9/4 = 8/4 + 9/4 = 17/4`.
4. `17/4 > 15/4`, unique and positive: free response 1. Teacher 0: a wrong free response.
5. Forced feedback keeps `S_0`: actual `(1·1, 1·0, 1·1, 0·0) = (1,0,1,0)`.
6. `V_new = (3/2 + 1, 2 + 0, 9/4 + 1, 2 + 0) = (5/2, 2, 13/4, 2)`.
7. Old difference: `15/4 − 17/4 = −2/4 = −1/2`. New: `I_0 = 5/2 + 13/4 = 23/4`, `I_1 = 2 + 13/4 = 21/4`, difference `2/4 = 1/2`.
8. Endogenous contrast, same old state, force the free winner 1: actual `(1·0, 1·1, 1·1, 0·0) = (0,1,1,0)`, `V = (3/2, 3, 13/4, 2)`, difference `(3/2 + 13/4) − (3 + 13/4) = 3/2 − 3 = −3/2`.
9. Check by a different route: the difference only depends on exclusive cells (section 5): old `V_0 − V_1 = 3/2 − 2 = −1/2`; teacher run `5/2 − 2 = 1/2`; contrast `3/2 − 3 = −3/2`. The same three numbers.

**In Python, line by line.** All eight events, exactly.

<!-- run:DOC06-11 -->
```python
from fractions import Fraction as F

M = [[1, 0, 1, 0], [0, 1, 1, 0]]
events = [((1, 0, 1), 0), ((0, 1, 0), 1), ((1, 1, 0), 0), ((0, 0, 1), 0),
          ((1, 0, 0), 0), ((0, 1, 1), 1), ((1, 1, 1), 0), ((0, 1, 0), 1)]
V = (F(1, 2), F(1), F(1, 4), F(2))


def fmt(seq):
    return "(" + ",".join(str(v) for v in seq) + ")"


gains, record = [0, 0, 0, 0], []
for t, (x, y) in enumerate(events, start=1):
    raw = [x[0], x[1], int(x[0] + x[1] >= 1), x[2]]
    I = [sum(M[r][j] * raw[j] * V[j] for j in range(4)) for r in (0, 1)]      # old state
    best = max(I)
    free = I.index(best) if best > 0 and I.count(best) == 1 else "abstain"
    actual = [raw[j] * M[y][j] for j in range(4)]                              # forced feedback
    V = tuple(V[j] + actual[j] for j in range(4))                              # alpha gain
    gains = [g + a for g, a in zip(gains, actual)]
    record.append(free)
    print(f"event {t}: x={x} y={y} raw={raw} I={fmt(I)} free={free} delta={actual} V_new={fmt(V)}")

correct = sum(f == y for f, (x, y) in zip(record, events))
wrong = sum(f not in (y, "abstain") for f, (x, y) in zip(record, events))
abstain = record.count("abstain")
print("cell gains", gains, " final", fmt(V), " correct/wrong/abstain", correct, wrong, abstain)
print("coverage", F(8 - abstain, 8), " covered error", F(wrong, 8 - abstain),
      " unsuccessful", F(wrong + abstain, 8))
```

<!-- out:DOC06-11 -->
```text
event 1: x=(1, 0, 1) y=0 raw=[1, 0, 1, 1] I=(3/4,1/4) free=0 delta=[1, 0, 1, 0] V_new=(3/2,1,5/4,2)
event 2: x=(0, 1, 0) y=1 raw=[0, 1, 1, 0] I=(5/4,9/4) free=1 delta=[0, 1, 1, 0] V_new=(3/2,2,9/4,2)
event 3: x=(1, 1, 0) y=0 raw=[1, 1, 1, 0] I=(15/4,17/4) free=1 delta=[1, 0, 1, 0] V_new=(5/2,2,13/4,2)
event 4: x=(0, 0, 1) y=0 raw=[0, 0, 0, 1] I=(0,0) free=abstain delta=[0, 0, 0, 0] V_new=(5/2,2,13/4,2)
event 5: x=(1, 0, 0) y=0 raw=[1, 0, 1, 0] I=(23/4,13/4) free=0 delta=[1, 0, 1, 0] V_new=(7/2,2,17/4,2)
event 6: x=(0, 1, 1) y=1 raw=[0, 1, 1, 1] I=(17/4,25/4) free=1 delta=[0, 1, 1, 0] V_new=(7/2,3,21/4,2)
event 7: x=(1, 1, 1) y=0 raw=[1, 1, 1, 1] I=(35/4,33/4) free=0 delta=[1, 0, 1, 0] V_new=(9/2,3,25/4,2)
event 8: x=(0, 1, 0) y=1 raw=[0, 1, 1, 0] I=(25/4,37/4) free=1 delta=[0, 1, 1, 0] V_new=(9/2,4,29/4,2)
cell gains [4, 3, 7, 0]  final (9/2,4,29/4,2)  correct/wrong/abstain 6 1 1
coverage 7/8  covered error 1/7  unsuccessful 1/4
```

- Inside the loop the order of the lines is the order of phases: `raw`, then `I` from the old `V`, then `free`, then `actual`, and only then the new `V`. Moving both `actual = ...` and `V = ...` above the scores would use feedback before recording the free response: event 3 would get scores `(23/4, 21/4)` and response 0, hiding its original error. Moving only `V = ...` instead raises `NameError` on event 1, because `actual` does not yet exist.
- `gains` adds up the deltas per cell: `[4, 3, 7, 0]`, as the tutorial states.
- The last two lines recompute the tutorial's summary: six correct, one wrong, one abstention; coverage `7/8`, covered error `1/7`, unsuccessful `1/4`. Every printed state matches the tutorial's walkthrough.

![Two panels. Left: the values of cells 0 to 3 after each of the eight events, drawn as steps with different markers and line styles; cell 2 climbs from 1/4 to 29/4, cell 0 from 1/2 to 9/2, cell 1 from 1 to 4, cell 3 stays at 2, and no line moves at event 4. Right: source totals T0 and T1 and the sum of all four values against the event; the totals gain 11 and 10, the sum of values gains 14.](../../figures/DOC06_eight_events.png)

**Picture.** In the left panel each step up is exactly one alpha increment; count them per cell to get `(4, 3, 7, 0)`. Find event 4 (between t = 3 and t = 4): no line moves. Find cell 3 (dotted): it never moves, although it was raw-active in four events. In the right panel the two totals gain 11 and 10, together 21, while the owned values gain 14: the shared cell's 7 increments are counted in both totals.

**Moving picture.** [Thresholds, updates and the limits of a line](../../viz/pages/DOC06_perceptron_updates.html) Replay the lesson’s 8 alpha events and its separate mistake-driven history, which makes 5 updates. Turn a line on the four raw XOR points to see why the representation matters. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an input selector, a rule choice, a presentation slider, and controls to turn and shift the XOR line, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the old scores and forced activity at alpha event 3 by hand first.

**The mistake-driven history.** Six points of the plane, three with label +1 and three with label −1, presented in the order A to F, again and again until a full sweep makes no mistake:

| point | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| `(x_1, x_2)` | (0,1) | (2,0) | (0,2) | (2,1) | (1,2) | (3,1) |
| label `y` | +1 | −1 | +1 | −1 | +1 | −1 |

All vectors are augmented, `x = (x_1, x_2, 1)`, and `w = (w_1, w_2, b)` starts at `(0, 0, 0)`. A step reads: score `s = w·x`; mistake if `y s <= 0`; then `w ← w + y x`.

**By hand, every step.** Sweep 1.

1. A, `x = (0,1,1)`, `y = +1`: `s = 0·0 + 0·1 + 0·1 = 0`. `y s = 0 <= 0`: mistake. `w = (0,0,0) + (0,1,1) = (0,1,1)`. Update 1.
2. B, `x = (2,0,1)`, `y = −1`: `s = 0·2 + 1·0 + 1·1 = 1`. `y s = −1 <= 0`: mistake. `w = (0,1,1) − (2,0,1) = (−2,1,0)`. Update 2.
3. C, `x = (0,2,1)`, `y = +1`: `s = −2·0 + 1·2 + 0·1 = 2`. `y s = 2 > 0`: correct, no change.
4. D, `x = (2,1,1)`, `y = −1`: `s = −4 + 1 + 0 = −3`. `y s = 3 > 0`: correct.
5. E, `x = (1,2,1)`, `y = +1`: `s = −2 + 2 + 0 = 0`. `y s = 0`: mistake (a point on the boundary). `w = (−2,1,0) + (1,2,1) = (−1,3,1)`. Update 3.
6. F, `x = (3,1,1)`, `y = −1`: `s = −3 + 3 + 1 = 1`. `y s = −1`: mistake. `w = (−1,3,1) − (3,1,1) = (−4,2,0)`. Update 4.

Sweep 2.

7. A: `s = 0 + 2 + 0 = 2`, correct. B: `s = −8 + 0 + 0 = −8`, `y s = 8`, correct. C: `s = 0 + 4 + 0 = 4`, correct. D: `s = −8 + 2 + 0 = −6`, `y s = 6`, correct.
8. E: `s = −4 + 4 + 0 = 0`: mistake again. `w = (−4,2,0) + (1,2,1) = (−3,4,1)`. Update 5.
9. F: `s = −9 + 4 + 1 = −4`, `y s = 4`, correct.

Sweep 3 with `w = (−3,4,1)`.

10. A: `0 + 4 + 1 = 5`. B: `−6 + 0 + 1 = −5`. C: `0 + 8 + 1 = 9`. D: `−6 + 4 + 1 = −1`. E: `−3 + 8 + 1 = 6`. F: `−9 + 4 + 1 = −4`. Multiply each by its label: `5, 5, 9, 1, 6, 4`, all positive. No mistake: the run stops after 5 updates.
11. Check by a different route: every weight vector is the sum of the `y x` added so far. Updates came from A, B, E, F, E: `(0,1,1) − (2,0,1) + (1,2,1) − (3,1,1) + (1,2,1) = (0−2+1−3+1, 1−0+2−1+2, 1−1+1−1+1) = (−3, 4, 1)`. The same final weights.

**The weights after every update.**

| update | sweep | caused by | score `s` | `y s` | weights after |
| ---: | ---: | --- | ---: | ---: | --- |
| 0 | – | start | – | – | (0, 0, 0) |
| 1 | 1 | A (+1) | 0 | 0 | (0, 1, 1) |
| 2 | 1 | B (−1) | 1 | −1 | (−2, 1, 0) |
| 3 | 1 | E (+1) | 0 | 0 | (−1, 3, 1) |
| 4 | 1 | F (−1) | 1 | −1 | (−4, 2, 0) |
| 5 | 2 | E (+1) | 0 | 0 | (−3, 4, 1) |

**In Python, line by line.** The same run, printed by the program; compare every row with the table.

<!-- run:DOC06-12 -->
```python
# The mistake-driven perceptron on six points, one mistake at a time.
names = "ABCDEF"
X = [(0, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 1)]
Y = [+1, -1, +1, -1, +1, -1]

w = [0, 0, 0]                                    # (w1, w2, b), start at zero
updates = 0
print(" upd  sweep pt   x      y   score  y*score  w after")
for sweep in range(1, 11):
    mistakes = 0
    for name, (x1, x2), y in zip(names, X, Y):
        xa = (x1, x2, 1)                         # augmented input
        s = sum(wi * xi for wi, xi in zip(w, xa))
        if y * s <= 0:                           # mistake (a score of exactly 0 counts as one)
            w = [wi + y * xi for wi, xi in zip(w, xa)]
            updates += 1
            mistakes += 1
            print(f"{updates:>4} {sweep:>5}  {name}  ({x1},{x2})  {y:+d}  {s:>5} {y * s:>7}   {w}")
    print(f"      end of sweep {sweep}: mistakes in this sweep = {mistakes}")
    if mistakes == 0:
        break
print("final w =", w, " total updates =", updates)
```

<!-- out:DOC06-12 -->
```text
 upd  sweep pt   x      y   score  y*score  w after
   1     1  A  (0,1)  +1      0       0   [0, 1, 1]
   2     1  B  (2,0)  -1      1      -1   [-2, 1, 0]
   3     1  E  (1,2)  +1      0       0   [-1, 3, 1]
   4     1  F  (3,1)  -1      1      -1   [-4, 2, 0]
      end of sweep 1: mistakes in this sweep = 4
   5     2  E  (1,2)  +1      0       0   [-3, 4, 1]
      end of sweep 2: mistakes in this sweep = 1
      end of sweep 3: mistakes in this sweep = 0
final w = [-3, 4, 1]  total updates = 5
```

- `xa = (x1, x2, 1)` augments the point; `s = sum(...)` is the score.
- `if y * s <= 0:` is the textbook mistake test, with the boundary counted as a mistake; three of the five updates (A, E, E) were triggered by a score of exactly 0.
- `w = [wi + y * xi ...]` is the update; the printed rows are the table above, produced by the program rather than typed.
- `if mistakes == 0: break` stops after the first clean sweep, sweep 3.

![Six small panels of the x1-x2 plane, one for the start and one after each of the five updates. Each shows the six points, triangles for label plus 1 and squares for label minus 1, the current boundary line with its positive side shaded, a circle around the point that caused the update, and a cross mark beside every point the current weights get wrong. The start panel has no line and all six points marked wrong; after update 1 the boundary lies below the frame; after update 5 the line separates the three triangles from the three squares with no cross marks.](../../figures/DOC06_mistake_updates.png)

**Picture.** Read the panels left to right, top to bottom. In each, find the circled point (the cause of the update) and the crosses (points the new weights still get wrong). After update 2 the line passes exactly through E, so E has score 0 and is marked wrong; update 3 fixes E but breaks D and F. After update 4 the line again passes through E. After update 5 no point is marked: the boundary `−3x_1 + 4x_2 + 1 = 0` separates the classes. A single update fixes the point that caused it only sometimes and can break others; what improves steadily is shown in section 8.

**Common mistake.** Thinking an update "fixes" its point. Update 2 was caused by B and leaves E exactly on the boundary; update 3 fixes E and makes D and F wrong. What the update guarantees is only step 5 of section 4's check: the signed score of the causing point rises by `‖x‖²`. Whether that is enough depends on how wrong it was.

**Why a researcher cares.** Every training run is a history like these two, and its log must let someone recompute any state from the previous one. Both tables here are complete in that sense: each row follows from the row above, the event's input and the rule. The contrast is also the history of the field: the tutorial's alpha rule reinforces whatever was active, and the mistake-driven rule changes weights only when the decision is wrong, by an amount set by the input. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md) and [NN foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) continue from the second.

## 7. Prove what the structured representation already does

The local task has six binary bits. Teacher class is 0 when the first two bits agree and 1 otherwise. For each prefix exactly one of the four fixed detectors fires. The local bank contains three copies of each detector. The 00/11 copies feed response 0; 01/10 copies feed response 1. Four nuisance one-bit detectors belong to both source sets. All sixteen initial values are one.

If q nuisance bits are active, correct-response score is `3+q` and other score q. Teacher-oriented gap is three on every one of the 64 patterns. Thus this fixed representation/readout already solves the class rule before reinforcement. A later gain record cannot be presented as learning to classify a previously unsolved structured task.

Let `n_p(t)` count previous presentations of the current two-bit prefix p. Correct teacher forcing reinforces all three active signal cells; their values become `1+n_p(t)`. Let `c_k(t)` count prior active occurrences of nuisance bit k. Its shared value is `1+c_k(t)`. Scores in teacher order are

```text
I_y = 3(1+n_p(t)) + sum_{k=2}^5 x_k(1+c_k(t)),
I_(1-y) = sum_{k=2}^5 x_k(1+c_k(t)),
G = I_y-I_(1-y) = 3(1+n_p(t)) >= 3.
```

This gap increase is a state/score consequence, not improved classification error. It is not a normalized geometric margin or calibrated probability. The fixed no-reinforcement arm remains at gap three. Wrong-source feedback inhibits all correct exclusive signal cells; the wrong response's signal cells were inactive. Only shared nuisance cells reinforce. Their contributions cancel from the difference, leaving gap three and the same perfect classifier. Classification error alone cannot diagnose that altered feedback. Activity and state witnesses can.

For the constant arm every association cell fires. Each response has six exclusive and four shared cells. After t teacher events, exclusive values for response r are `1+n_r(t)` and shared values `1+t`. Hence

```text
I_0-I_1 = 6(n_0(t)-n_1(t)).
```

The predictor is independent of the input. At equal exposure counts it abstains everywhere; otherwise it selects the same response everywhere. Both finite partitions are balanced, so a nontie constant predictor has error 1/2 with full coverage. A tie has zero coverage, undefined covered error and unsuccessful fraction one. The full analytic deduction (not included in public edition) gives all declared snapshot counts and final exact states. Those are proofs available before a study, not empirical discoveries.

### Step by step: a representation that already solves the task, and the task no line can solve

This part slows down section 7: the proof that the structured bank classifies all 64 patterns before any reinforcement, the gap formulas for each fixed arm, checked by running the alpha rule for all 200 events, and the reason the representation matters at all. The local teacher rule, "class 0 when the first two bits agree", is XOR of the first two bits (class 1 exactly when they differ). No single linear threshold on the raw bits computes XOR; the mistake-driven perceptron of section 6 shows that by never finishing a clean sweep. The fixed prefix detectors of section 1 make it separable.

**A correction to the text above.** The constant-arm formula uses `n_r(t)` without defining it. It counts teacher events with response label r among the first t completed events. Read it as "n sub r of t: the number of earlier teacher labels equal to r". It counts labels, whereas `n_p(t)` counts a particular two-bit prefix. Here `n_0(t) + n_1(t) = t`, because every completed event has exactly one of those labels. For example, the first eight events of the schedule below contain four 00 prefixes and four 01 prefixes. Thus the class counts are `n_0(8) = 4` and `n_1(8) = 4`, and the constant-arm difference is `6(4 − 4) = 0`.

**The source's own words.** Rosenblatt (1958), printed page 389, on what the association stage provides: "Similarity is not a necessary attribute of particular formal or geometrical classes of stimuli, but depends on the physical organization of the perceiving system". The fixed origins decide which inputs look alike to the response stage; section 7 is a case where they make the class rule trivial.

**Say it aloud.** Read `G = I_y − I_(1−y) = 3(1 + n_p(t)) >= 3`.

- Symbol by symbol: "G equals I sub y minus I sub one minus y, equals three times the quantity one plus n sub p of t, which is at least three."
- By meaning: "the teacher's response leads the other by three times one more than the number of earlier presentations of this prefix; it is never less than three."
- Each symbol: `y` is the teacher's class for the input; `1 − y` the other class; `p` the input's two-bit prefix; `n_p(t)` the number of earlier presentations of that prefix.
- Do not say "the gap growing means the classifier is learning". The sign of G is what classifies, and it was already positive at event 1.

**How to think about it.**

1. Which cells fire? For any input, exactly one prefix detector type fires (section 1's partition), so exactly its three copies, plus the nuisance cells of the active suffix bits.
2. Which cells enter the difference? Only exclusive cells: nuisance cells are in both sets and cancel (section 5).
3. What is fixed in each arm? Structured: teacher feedback. No reinforcement: delta forced to zero. Wrong feedback: the other response is forced. Constant: every cell fires for every input.
4. What would show that the formulas are wrong? A single event, among 200 and four arms, where the simulated gap differs from the formula. The run below checks every event.

**By hand, every step.** The initial gap, then the structured gap.

1. All 16 values start at 1. Take an input with prefix p and q active nuisance bits.
2. Teacher class y: the three active copies of the prefix detector are exactly the copies feeding y (00 and 11 feed response 0, which is class 0 "agree"; 01 and 10 feed response 1, class 1 "differ").
3. `I_y = 3·1 + q·1 = 3 + q` (three signal cells plus q shared nuisance cells).
4. `I_(1−y) = 0 + q·1 = q` (the other response's signal cells are silent; it receives the same q shared cells).
5. `G = (3 + q) − q = 3`, for every one of the 64 patterns.
6. Structured arm, later: each earlier presentation of prefix p reinforced the same three active signal cells once (teacher forcing keeps them, they are in `S_y`), so each has value `1 + n_p(t)`. Nuisance bit k has value `1 + c_k(t)`.
7. `G = 3(1 + n_p(t)) + sum_k x_k(1 + c_k(t)) − sum_k x_k(1 + c_k(t)) = 3(1 + n_p(t))`.
8. Wrong feedback: forcing `1 − y` keeps cells in `S_(1−y)`. The active signal cells are in `S_y` only, so they are inhibited; the other signal cells are silent. Only active nuisance cells gain. They cancel in G, so `G = 3` forever, and classification stays perfect.
9. Check by a different route: the run below simulates the alpha rule itself, event by event, and compares the computed G with the formulas.

**In Python, line by line.** First the 64 patterns before any reinforcement, then all 200 events of every arm.

<!-- run:DOC06-13 -->
```python
import itertools

# The local six-bit bank: 3 copies of each prefix detector, then 4 one-bit nuisance detectors.
prefix_rows = {"00": ((-1, -1), 0), "11": ((1, 1), 2), "01": ((-1, 1), 1), "10": ((1, -1), 1)}
cells = []                                    # (origin coefficients over 6 bits, threshold)
for name in ("00", "11", "01", "10"):
    (c0, c1), theta = prefix_rows[name]
    cells += [((c0, c1, 0, 0, 0, 0), theta)] * 3
for k in range(2, 6):
    cells.append((tuple(int(i == k) for i in range(6)), 1))
m = len(cells)
M = [[1] * 6 + [0] * 6 + [1] * 4,             # response 0: 00/11 copies + nuisance
     [0] * 6 + [1] * 6 + [1] * 4]             # response 1: 01/10 copies + nuisance


def raw(x):
    return [int(sum(c * xi for c, xi in zip(row, x)) >= th) for row, th in cells]


def teacher(x):
    return 0 if x[0] == x[1] else 1


V = [1] * m
gaps = []
for x in itertools.product((0, 1), repeat=6):            # all 64 patterns
    a, y = raw(x), teacher(x)
    I = [sum(M[r][j] * a[j] * V[j] for j in range(m)) for r in (0, 1)]
    gaps.append(I[y] - I[1 - y])
print("cells:", m, " patterns:", len(gaps), " gap in teacher order: min", min(gaps), "max", max(gaps))
for x in [(0, 1, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1)]:
    a, y = raw(x), teacher(x)
    I = [sum(M[r][j] * a[j] * V[j] for j in range(m)) for r in (0, 1)]
    print(f"x={x}: teacher {y}, active nuisance bits q={sum(x[2:])}, scores I0={I[0]}, I1={I[1]}")
```

<!-- out:DOC06-13 -->
```text
cells: 16  patterns: 64  gap in teacher order: min 3 max 3
x=(0, 1, 0, 0, 0, 0): teacher 1, active nuisance bits q=0, scores I0=0, I1=3
x=(1, 1, 1, 1, 1, 1): teacher 0, active nuisance bits q=4, scores I0=7, I1=4
```

- `cells` lists the 16 cells as (origin row over 6 bits, threshold): 3 copies each of the four prefix detectors of section 1, padded with zeros for bits 2 to 5, then the four one-bit detectors.
- `M` has six 1s for the 00/11 copies in row 0, six for the 01/10 copies in row 1, and four shared nuisance 1s in both.
- `gaps.append(I[y] - I[1 - y])` records the teacher-ordered gap; the minimum and maximum are both 3. The two example lines show `3 + q` against `q` for `q = 0` and `q = 4`.

**The constant arm, without skipping the cancellation.** Every cell fires. After t earlier events, each of response r's six exclusive cells has value `1 + n_r(t)`, and each of the four shared cells has value `1 + t`.

1. `I_0 = 6(1 + n_0(t)) + 4(1 + t)`.
2. `I_1 = 6(1 + n_1(t)) + 4(1 + t)`.
3. Subtract: `I_0 − I_1 = 6 + 6n_0(t) + 4 + 4t − 6 − 6n_1(t) − 4 − 4t`.
4. The two 6s and the shared terms cancel, leaving `6(n_0(t) − n_1(t))`. The difference uses only the earlier class counts; the input has disappeared.

**Read the tuple order before the schedule.** Lexicographic order compares entries from left to right; the first unequal pair decides. For example, `(0,0,1,1,1,1)` comes before `(0,1,0,0,0,0)` because the first entries tie and the second entries satisfy `0 < 1`. All rows with prefix 00 therefore precede all rows with prefix 01, then 10, then 11. Each prefix has four suffixes, so the first eight rows have prefixes 00 and 01. `family[:8]` takes those rows, and `family * 12 + family[:8]` appends them after twelve complete cycles. Say: "compare the first differing entry; repeat the whole list twelve times, then append its first eight entries."

<!-- run:DOC06-14 -->
```python
import itertools

# Same bank as before, compactly: raw activity of the 16 cells for a six-bit input x.
def raw(x):
    p = (x[0], x[1])
    det = [int(p == (0, 0)), int(p == (1, 1)), int(p == (0, 1)), int(p == (1, 0))]
    return [d for d in det for _ in range(3)] + list(x[2:])


M = [[1] * 6 + [0] * 6 + [1] * 4, [0] * 6 + [1] * 6 + [1] * 4]
family = [p + s for p in itertools.product((0, 1), repeat=2)
          for s in [(0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 0, 0), (1, 1, 1, 1)]]
family.sort()                                            # lexicographic order of the 16 rows
schedule = family * 12 + family[:8]                      # 200 events


def run(arm):
    V, seen, worst = [1] * 16, {}, None
    ok_formula = True
    class_counts = [0, 0]
    for x in schedule:
        a = raw(x) if arm != "constant" else [1] * 16
        y = 0 if x[0] == x[1] else 1
        I = [sum(M[r][j] * a[j] * V[j] for j in range(16)) for r in (0, 1)]
        G = I[y] - I[1 - y]
        n_p = seen.get(x[:2], 0)
        if arm == "structured" and G != 3 * (1 + n_p):
            ok_formula = False
        if arm in ("no reinforcement", "wrong feedback") and G != 3:
            ok_formula = False
        if arm == "constant" and I[0] - I[1] != 6 * (class_counts[0] - class_counts[1]):
            ok_formula = False
        worst = G if worst is None else min(worst, G)
        forced = 1 - y if arm == "wrong feedback" else y
        delta = [a[j] * M[forced][j] for j in range(16)]
        if arm == "no reinforcement":
            delta = [0] * 16
        V = [v + d for v, d in zip(V, delta)]
        seen[x[:2]] = n_p + 1
        class_counts[y] += 1
    return ok_formula, worst, V, I


for arm in ("structured", "no reinforcement", "wrong feedback"):
    ok, worst, V, I = run(arm)
    print(f"{arm:>16}: formula holds at all 200 events: {ok};  smallest gap {worst};  final V {V}")
ok, worst, V, I = run("constant")
print(f"{'constant':>16}: formula holds at all 200 events: {ok};  final V {V};  last scores {I};  difference {I[0] - I[1]}")
print("events:", len(schedule), " class counts in schedule:",
      sum(x[0] == x[1] for x in schedule), sum(x[0] != x[1] for x in schedule))
```

<!-- out:DOC06-14 -->
```text
      structured: formula holds at all 200 events: True;  smallest gap 3;  final V [53, 53, 53, 49, 49, 49, 53, 53, 53, 49, 49, 49, 101, 101, 101, 101]
no reinforcement: formula holds at all 200 events: True;  smallest gap 3;  final V [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  wrong feedback: formula holds at all 200 events: True;  smallest gap 3;  final V [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 101, 101, 101, 101]
        constant: formula holds at all 200 events: True;  final V [101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 201, 201, 201, 201];  last scores [1406, 1400];  difference 6
events: 200  class counts in schedule: 100 100
```

- `family.sort()` puts the 16 training rows in lexicographic order; `schedule = family * 12 + family[:8]` is section 8's 200 events.
- In `run`, the gap `G` is computed from the old values, then compared with `3 * (1 + n_p)` for the structured arm and with 3 for the two control arms, at every event. For the constant arm, the difference `I[0] − I[1]` is compared with `6 * (class_counts[0] − class_counts[1])` before incrementing the class count. All four print `True`.
- Final structured values: the 00 and 01 copies reach 53 (prefixes 00 and 01 occur 52 times, because the 8 extra rows are the first two prefixes), the 11 and 10 copies reach 49 (48 times), and each nuisance cell 101 (its bit is 1 in two of the four training suffixes, so in 100 of the 200 events).
- Wrong feedback leaves all 12 signal cells at 1 and raises the nuisance cells to 101: a very different state behind the same perfect classification.
- Constant arm: the last event's difference is `6 = 6(n_0 − n_1)` with `n_0 = 100`, `n_1 = 99` before that event.

![Two panels against the event number 1 to 200. Left: the teacher-ordered gap for three arms; the structured arm rises in a saw-tooth from 3 to about 156, while the no-reinforcement and wrong-feedback arms lie on the same flat line at 3. Right: the constant arm's difference I0 minus I1, which swings between minus 24 and plus 24 with period 16 and crosses zero repeatedly.](../../figures/DOC06_gap_arms.png)

**Picture.** In the left panel, check the bottom line first: two arms, one line, `G = 3` at every event. Every arm stays at or above 3, so every arm classifies every event correctly; the plot of classification error would be the same flat zero for all three. The structured saw-tooth rises because each prefix's own count grows; it drops back when the schedule moves to a prefix seen fewer times. In the right panel, the constant arm's difference depends only on how many class-0 and class-1 events came before, not on the input: at 0 it abstains on every input.

**XOR on raw inputs.** Now drop the detectors and give the mistake-driven perceptron the raw bits.

**Say it aloud.** "XOR of a and b is one exactly when a and b differ." In ±1 labels: `(0,0) → −1`, `(0,1) → +1`, `(1,0) → +1`, `(1,1) → −1`.

**By hand, every step.** Why no line works. Suppose `w_1x_1 + w_2x_2 + b` had the correct sign at all four corners (strictly, as the textbook test requires).

1. `(0,0)`, label −1: `b < 0`.
2. `(1,1)`, label −1: `w_1 + w_2 + b < 0`.
3. `(0,1)`, label +1: `w_2 + b > 0`.
4. `(1,0)`, label +1: `w_1 + b > 0`.
5. Add 3 and 4 (adding two inequalities of the same direction keeps the direction): `w_1 + w_2 + 2b > 0`.
6. Add 1 and 2: `w_1 + w_2 + 2b < 0`.
7. Steps 5 and 6 contradict each other. So no `(w_1, w_2, b)` exists. This is a proof about every line, including lines no algorithm has tried. ([Chapter 3, section 3.4](../../../tutorial/03_neural_networks_from_zero.md), paragraph "XOR: what one affine decision cannot do", gives the same argument with the `>= 0` convention.)

**By hand, every step.** What the perceptron does, sweep 1 from `w = (0,0,0)`.

8. `(0,0,1)`, `y = −1`: `s = 0`, mistake, `w = (0,0,−1)`.
9. `(0,1,1)`, `y = +1`: `s = −1`, mistake, `w = (0,1,0)`.
10. `(1,0,1)`, `y = +1`: `s = 0`, mistake, `w = (1,1,1)`.
11. `(1,1,1)`, `y = −1`: `s = 3`, mistake, `w = (0,0,0)`.
12. The weights are back at the start, so sweep 2 repeats sweep 1 exactly, and so does every later sweep: four mistakes per sweep, forever.

**In Python, line by line.** One loop, two representations of the same four corners.

<!-- run:DOC06-15 -->
```python
# XOR on the raw inputs: the mistake-driven perceptron never finishes a clean sweep.
X = [(0, 0), (0, 1), (1, 0), (1, 1)]
Y = [-1, +1, +1, -1]                         # +1 exactly when the two bits differ


def perceptron(features, Y, sweeps):
    w = [0] * len(features[0])
    per_sweep, seen = [], set()
    for s in range(sweeps):
        mistakes = 0
        for f, y in zip(features, Y):
            if y * sum(wi * fi for wi, fi in zip(w, f)) <= 0:
                w = [wi + y * fi for wi, fi in zip(w, f)]
                mistakes += 1
        per_sweep.append(mistakes)
        seen.add(tuple(w))
    return w, per_sweep, len(seen)


raw = [(x1, x2, 1) for x1, x2 in X]
w, per, distinct = perceptron(raw, Y, sweeps=1000)
print("XOR, raw inputs: mistakes in the first 12 sweeps:", per[:12])
print("  smallest number of mistakes in any of the 1000 sweeps:", min(per),
      "| distinct end-of-sweep weights:", distinct, "| last w:", w)

# The same four points through the four fixed prefix detectors (00, 11, 01, 10), plus a bias input.
det = [(int(p == (0, 0)), int(p == (1, 1)), int(p == (0, 1)), int(p == (1, 0)), 1) for p in X]
w, per, _ = perceptron(det, Y, sweeps=10)
print("XOR, detector features: mistakes per sweep:", per, "| final w:", w)
```

<!-- out:DOC06-15 -->
```text
XOR, raw inputs: mistakes in the first 12 sweeps: [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
  smallest number of mistakes in any of the 1000 sweeps: 4 | distinct end-of-sweep weights: 1 | last w: [0, 0, 0]
XOR, detector features: mistakes per sweep: [4, 0, 0, 0, 0, 0, 0, 0, 0, 0] | final w: [-1, -1, 1, 1, 0]
```

- `perceptron(features, Y, sweeps)` is section 6's loop, with the features passed in so that the same code runs on raw inputs and on detector features.
- On raw XOR: 4 mistakes in every one of 1000 sweeps; `distinct end-of-sweep weights: 1` confirms step 12 (the weights are `[0, 0, 0]` after every sweep).
- On the detector features `(1{00}, 1{11}, 1{01}, 1{10}, 1)`: one sweep of 4 mistakes, then none. The final weights `[-1, -1, 1, 1, 0]` say "−1 for the agree prefixes, +1 for the differ prefixes": the same readout as the tutorial's source sets, found by the mistake-driven rule.

![Left: the four corners of the unit square, triangles labelled plus 1 at (0,1) and (1,0), squares labelled minus 1 at (0,0) and (1,1). Right: mistakes per sweep for 20 sweeps; raw XOR stays at 4 in every sweep, XOR with the four detector features drops to 0 from sweep 2, and the six separable points of section 6 drop to 0 from sweep 3.](../../figures/DOC06_xor_sweeps.png)

**Picture.** On the left, both same-label pairs have midpoint `(1/2,1/2)`: average `(0,1)` with `(1,0)`, or `(0,0)` with `(1,1)`. An affine score at a midpoint is the average of its endpoint scores. Correct strict separation would make this one midpoint's score both positive (from the triangles) and negative (from the squares), which is impossible. A line can split both pairs: `s = x_1 − 1/2` gives scores `−1/2, −1/2, +1/2, +1/2` at `00, 01, 10, 11`. On the right, the flat line at 4 is raw XOR; the two lines that reach 0 are the same algorithm on separable data.

**Common mistake.** "Train longer" or "lower the learning rate" on raw XOR. Step 7 is a proof that no weights exist, so no number of sweeps and no step size can help (and, from zero, changing one fixed positive step size to another does not change any prediction; section 4). Repair: change the representation, as the detectors or a hidden layer do.

**Why a researcher cares.** Section 7's lesson, that a fixed representation can already solve a task so that later "learning" has nothing to learn, is a standard trap in reading results: before crediting a training procedure, run the untrained representation with a fixed readout. [Chapter 3, section 3.4](../../../tutorial/03_neural_networks_from_zero.md) builds two hand-designed ReLU features, `max(0, x_1 − x_2)` and `max(0, x_2 − x_1)`, that separate XOR. Their weight rows `(1,−1)` and `(−1,1)` and zero biases are chosen, not learned by that construction. This establishes representability: suitable weights exist. It does not show that training finds them.

## 8. Distinguish finite enumeration, random origins and observation

Six bits provide `2^6=64` patterns. Each of four first-two-bit prefixes has sixteen suffixes. Two prefixes belong to each class, so there are 32 patterns per class. The fixed training family chooses four suffixes, `0000,0011,1100,1111`, for every prefix: sixteen training patterns, eight per class. The other twelve suffixes per prefix give 48 held-family patterns, 24 per class.

The fixed schedule has twelve complete lexicographic training cycles plus the first eight rows, totaling 200 events. Every row appears twelve or thirteen times. All arms share this deterministic family and schedule. No iid dataset sample or validation selection exists here. Enumerating a held nuisance family measures that specific transport property; it is not a confidence interval for a population of real observations.

For a uniformly random six-bit input, a detector testing one prescribed pattern of two distinct bits fires with probability `1/4`; a one-bit detector fires with probability `1/2`. The random-origin arm proposes preserving those per-unit marginal laws and fan-in/sign/threshold templates while changing sensory origins. It does not match joint feature dependence, training-family activation or target alignment. Five reproducible random maps are not five independent dataset replications. Structured/control arms are intentionally identical across those groups; duplicating a reference does not provide five independent successes.

The report (not included in public edition) keeps all five observed random maps visible. The local five-arm comparison illustrates representation alignment and activity-dependent history; these hand deductions do not predict its random-map outcomes. It cannot establish the source's probabilistic curves, biological intelligence, hardware behavior, a modern perceptron convergence theorem, or improved structured classification. Keep unfavorable or uninteresting outcomes rather than tuning the task to force a contrast.

<!-- Designed hand mechanism specification: readout and claim boundary, after section 8; unimplemented. -->

### Step by step: exact counts, two probabilities, and the theorem this study cannot establish

This part slows down section 8 in two halves. First the finite counts and the two firing probabilities, each computed by counting. Then the "modern perceptron convergence theorem" that section 8 says the local study cannot establish: what it states, every symbol, its two-inequality proof line by line, and its numbers on the six points of section 6, compared with the 5 mistakes actually made.

**A correction to the text above.** "Fan-in" means the number of sensory coordinates with nonzero origin coefficients into one association cell: count the nonzero entries of its row `C[j,:]`. The row `(−1,1,0,0,0,0)` has fan-in 2; `(0,0,0,1,0,0)` has fan-in 1. These count connections, regardless of whether a particular input makes the cell fire. Preserving the fan-in/sign/threshold template can move `(−1,1,0,0,0,0)` to `(0,−1,0,0,1,0)` while keeping its threshold: both rows have two connections, one negative and one positive, but they inspect different sensory coordinates.

**The source's own words.** Rosenblatt (1958) studies "probabilistic" learning curves for large random systems; printed page 392 defines his two key quantities, "P_a = the expected proportion of A-units activated by a stimulus of a given size" and "P_c = the conditional probability that an A-unit which responds to a given stimulus, S_1, will also respond to another given stimulus, S_2". Section 8's `1/4` and `1/2` are the local, exact counterpart of `P_a` for one cell and a uniformly random six-bit input.

**Say it aloud.** Read `2^6 = 64` and `P(01 detector fires) = 16/64 = 1/4`.

- By meaning: "six bits, each 0 or 1, give two times itself six times, 64 patterns; the 01 detector fires exactly when the first bit is 0 and the second is 1, which fixes two bits and leaves four free, 16 patterns, a quarter of 64."
- Do not say "the 48 held-family patterns are a sample". They are all 48 patterns of a fixed rule, enumerated, not drawn.

**How to think about it.**

1. Count before dividing: every probability here is "favourable patterns over 64", with all 64 patterns equally likely by assumption.
2. Which counts are by construction? 4 prefixes × 16 suffixes = 64; 4 prefixes × 4 training suffixes = 16 training rows; 4 × 12 = 48 held-family rows.
3. What would break the per-class balance? A suffix rule that depended on the class; here the same four suffixes are used for every prefix.

**By hand, every step.**

1. Patterns: `2·2·2·2·2·2 = 64` (each bit doubles the count).
2. Per class: two prefixes (00, 11) are class 0 and two (01, 10) class 1; each prefix has `2^4 = 16` suffixes; `2·16 = 32` per class.
3. Training rows: 4 prefixes × 4 suffixes `= 16`, two class-0 prefixes × 4 `= 8` per class.
4. Held family: 4 prefixes × (16 − 4) suffixes `= 48`, 24 per class.
5. Schedule: `12·16 + 8 = 192 + 8 = 200` events; the first 8 rows appear 13 times, the other 8 rows 12 times.
6. Event 73: `73 − 1 = 72 = 4·16 + 8`, so event 73 is row `8 + 1 = 9` of cycle `4 + 1 = 5`; the next event is row 10; `200 − 73 = 127` events remain.
7. One-bit detector: it fires when one bit is 1; the other five bits are free: `2^5 = 32` patterns, `32/64 = 1/2`.

**In Python, line by line.** Every count by listing and counting, nothing by formula.

<!-- run:DOC06-16 -->
```python
import itertools
from fractions import Fraction as F

patterns = list(itertools.product((0, 1), repeat=6))
cls = [0 if x[0] == x[1] else 1 for x in patterns]
train_suffixes = {(0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 0, 0), (1, 1, 1, 1)}
train = sorted(x for x in patterns if x[2:] in train_suffixes)
held = [x for x in patterns if x[2:] not in train_suffixes]
print("patterns", len(patterns), "| per class", cls.count(0), cls.count(1))
print("training rows", len(train), "| per class", sum(x[0] == x[1] for x in train), sum(x[0] != x[1] for x in train))
print("held-family rows", len(held), "| per class", sum(x[0] == x[1] for x in held), sum(x[0] != x[1] for x in held))

schedule = train * 12 + train[:8]
counts = {x: schedule.count(x) for x in train}
print("events", len(schedule), "| times each row appears:", sorted(set(counts.values())))
t = 73                                                    # event 73, one-based
cycle, row = divmod(t - 1, len(train))
print(f"event {t} is row {row + 1} of cycle {cycle + 1}; the next event is row {row + 2}; events left {200 - t}")

# Probability that a detector fires on a uniformly random six-bit input: count, then divide by 64.
p_two_bit = F(sum(x[0] == 0 and x[1] == 1 for x in patterns), 64)     # the 01 detector
p_one_bit = F(sum(x[3] == 1 for x in patterns), 64)                   # the nuisance detector of bit 3
print("P(01 detector fires) =", p_two_bit, "| P(one-bit detector fires) =", p_one_bit)
```

<!-- out:DOC06-16 -->
```text
patterns 64 | per class 32 32
training rows 16 | per class 8 8
held-family rows 48 | per class 24 24
events 200 | times each row appears: [12, 13]
event 73 is row 9 of cycle 5; the next event is row 10; events left 127
P(01 detector fires) = 1/4 | P(one-bit detector fires) = 1/2
```

- `itertools.product((0, 1), repeat=6)` lists all 64 patterns in lexicographic order.
- `divmod(t - 1, len(train))` returns (full cycles completed, zero-based row), which is step 6 with the one-based conversion written out (`+ 1`).
- The two probabilities are `Fraction(count, 64)`, so they print exactly.

**The convergence theorem (for the textbook rule, not for alpha).** Shalev-Shwartz and Ben-David, Theorem 9.1 (section 9.1.2): for a separable training set, with "B = min{‖w‖ : ∀i ∈ [m], y_i⟨w, x_i⟩ ≥ 1}" and "R = max_i ‖x_i‖", "the Perceptron algorithm stops after at most (RB)^2 iterations". They credit the convergence proof to Agmon (1954) and Novikoff (1962); it is usually called Novikoff's theorem and written with a margin `γ`. The two forms are the same statement, as the paragraph "The textbook's form" after the proof shows.

In this quotation, `∀` means "for every", and `[m]` is the index set `{1, …, m}` for the training examples. This m counts examples, not association cells. The textbook's `⟨w, x_i⟩` is the dot product `w·x_i` from lesson 022.

**Say it aloud.** Read "number of updates `<= (R/γ)²`".

- Symbol by symbol: "the number of updates is at most R over gamma, squared."
- By meaning: "if some unit-length direction puts every training point on its correct side by at least gamma, and no point is longer than R, then the perceptron makes at most R squared over gamma squared updates, whatever the order of presentation."
- Every symbol:
  - `x_i` is training point i as an augmented vector `(x_1, x_2, 1)`; `y_i` its label, −1 or +1.
  - `‖x‖ = √(x·x)` is the length (lesson 022); `R = max_i ‖x_i‖` is the length of the longest training point.
  - `u` is any vector of length `‖u‖ = 1` that separates the data: `y_i (u·x_i) > 0` for every i.
  - `γ = min_i y_i (u·x_i)` ("gamma") is the margin of u: the smallest signed score of any training point under u. Because `‖u‖ = 1`, `u·x_i` is the signed distance of `x_i` from the plane `u·x = 0` in the augmented three-dimensional space.
  - `w_t` is the weight vector after t updates, `w_0 = 0`.
  - `B` in the textbook is the length of the shortest `w` with every `y_i (w·x_i) >= 1`.
- Do not say "the perceptron makes `(R/γ)²` mistakes". It is an upper bound, valid for every order; section 6's run makes 5 against a bound of 22.

**How to think about it.**

1. What kind of statement? An implication: if the data are separable with margin γ by some unit u, then the number of updates is finite and at most `(R/γ)²`. It says nothing for XOR: no u exists.
2. Is γ the distance in the picture? Only sometimes. γ is measured with augmented vectors and a unit u in three dimensions. For a u whose bias entry is 0 (a line through the origin, like `x_2 = x_1` below) it equals the distance in the plane; otherwise it differs.
3. Which u? Any separating unit u gives a valid bound. The best bound uses the u with the largest γ (the investigation below shows that for these six points `u = (−1, 1, 0)/√2` is the best).
4. Where are the hypotheses used? Separability with margin in inequality 1; the bounded length R in inequality 2; the start `w_0 = 0` in both; the mistake test `y (w·x) <= 0` in inequality 2.

**By hand, every step: the proof.** What is to be shown: after T updates, `T <= (R/γ)²`. What may be assumed: `‖u‖ = 1`; `y_i (u·x_i) >= γ > 0` for all i; `‖x_i‖ <= R` for all i; `w_0 = 0`; an update happens only when `y (w_t·x) <= 0`, and then `w_{t+1} = w_t + y x`.

Inequality 1: the alignment with u grows by at least γ per update.

1. `u·w_{t+1} = u·(w_t + y x)` (the update).
2. `= u·w_t + y (u·x)` (the dot product distributes over a sum and a scalar comes out).
3. `>= u·w_t + γ` (margin hypothesis: `y (u·x) >= γ` for every training point).
4. Starting from `u·w_0 = u·0 = 0` and applying step 3 T times: `u·w_T >= Tγ`.

Inequality 2: the squared length grows by at most `R²` per update.

5. `‖w_{t+1}‖² = (w_t + y x)·(w_t + y x)` (definition of the squared length).
6. `= ‖w_t‖² + 2y (w_t·x) + y² ‖x‖²` (expand the dot product; `w_t·x = x·w_t`).
7. `2y (w_t·x) <= 0` (an update happens only on a mistake, `y (w_t·x) <= 0`; this is the only place the mistake test is used).
8. `y² ‖x‖² = ‖x‖² <= R²` (`y² = 1`; bounded-length hypothesis).
9. So `‖w_{t+1}‖² <= ‖w_t‖² + R²`, and from `‖w_0‖² = 0`, after T updates: `‖w_T‖² <= T R²`, that is `‖w_T‖ <= R√T`.

Combine them.

10. `Tγ <= u·w_T` (inequality 1).
11. `u·w_T <= ‖u‖ ‖w_T‖ = ‖w_T‖` (Cauchy–Schwarz, lesson 022, and `‖u‖ = 1`).
12. `‖w_T‖ <= R√T` (inequality 2).
13. So `Tγ <= R√T`. If `T = 0` there is nothing to show; otherwise divide both sides by the positive number `√T γ`: `√T <= R/γ`.
14. Square both sides (both are nonnegative, so squaring keeps the order): `T <= (R/γ)²`.

The textbook's form. If u has margin γ, then `w* = u/γ` satisfies `y_i (w*·x_i) = y_i (u·x_i)/γ >= 1` and has length `1/γ`; so `B <= 1/γ` and `(RB)² <= (R/γ)²`. Conversely, from the shortest `w*` of length B, `u = w*/B` has margin at least `1/B`. The two bounds are the same number when the best u is used. The textbook says the same in Remark 15.1: the bound of Theorem 9.1 "is exactly (ρ/γ)^2, where ρ is the radius of examples and γ is the margin".

**By hand, every step: the numbers for the six points.**

15. Squared lengths `x·x = x_1² + x_2² + 1`: A `0 + 1 + 1 = 2`, B `4 + 0 + 1 = 5`, C `0 + 4 + 1 = 5`, D `4 + 1 + 1 = 6`, E `1 + 4 + 1 = 6`, F `9 + 1 + 1 = 11`. `R² = 11`, `R = √11 ≈ 3.317`.
16. Choose the separating line `x_2 = x_1`: `v = (−1, 1, 0)`, `v·x = x_2 − x_1`. Signed scores `y (x_2 − x_1)`: A `+1·(1 − 0) = 1`; B `−1·(0 − 2) = 2`; C `+1·(2 − 0) = 2`; D `−1·(1 − 2) = 1`; E `+1·(2 − 1) = 1`; F `−1·(1 − 3) = 2`. All positive: v separates. Smallest: 1.
17. Make it unit length: `‖v‖ = √(1 + 1 + 0) = √2`, `u = v/√2`, `γ = 1/√2 ≈ 0.707`.
18. Bound: `(R/γ)² = R²/γ² = 11/(1/2) = 22`.
19. The run of section 6 made 5 updates. `5 <= 22`.
20. Inequalities at each update, with `v` instead of u (multiply inequality 1 by `√2`: `v·w_t >= t·1`): the weights of section 6's table give `v·w_t = w_2 − w_1 = 1, 3, 4, 6, 7` against `t = 1, 2, 3, 4, 5`, and `‖w_t‖² = 2, 5, 11, 20, 26` against `11t = 11, 22, 33, 44, 55`. Every one holds.
21. Check the bound by a different route: combine the measured numbers at `t = 5` the same way: `7 <= ‖v‖ ‖w_5‖ = √2·√26 = √52 ≈ 7.21`. Cauchy–Schwarz holds with little room, and `7 >= 5` holds with room. The run stopped long before the two sides of step 13 could meet at 22.

**In Python, line by line.** Both inequalities at every update of section 6's run, in exact integer arithmetic.

<!-- run:DOC06-17 -->
```python
# Novikoff's two inequalities, checked exactly at every update on the six points.
from fractions import Fraction
X = [(0, 1, 1), (2, 0, 1), (0, 2, 1), (2, 1, 1), (1, 2, 1), (3, 1, 1)]     # augmented (x1, x2, 1)
Y = [+1, -1, +1, -1, +1, -1]
v = (-1, 1, 0)                     # a separating direction (not yet unit length): the line x2 = x1


def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))


R2 = max(dot(x, x) for x in X)                      # R^2 = largest squared length
g = min(y * dot(v, x) for x, y in zip(X, Y))        # sqrt(2) * gamma, since ||v|| = sqrt(2)
print("R^2 =", R2, "| min y (v.x) =", g, "| ||v||^2 =", dot(v, v),
      "| bound (R/gamma)^2 = R^2 ||v||^2 / g^2 =", Fraction(R2 * dot(v, v), g ** 2))

w, t = (0, 0, 0), 0
print(" t   v.w_t  >= t*g    ||w_t||^2 <= t*R^2")
for sweep in range(10):
    clean = True
    for x, y in zip(X, Y):
        if y * dot(w, x) <= 0:
            w = tuple(wi + y * xi for wi, xi in zip(w, x))
            t += 1
            clean = False
            print(f"{t:>2} {dot(v, w):>6} {t * g:>7} {dot(w, w):>9} {t * R2:>7}"
                  f"   {dot(v, w) >= t * g and dot(w, w) <= t * R2}")
    if clean:
        break
print("updates made:", t)
```

<!-- out:DOC06-17 -->
```text
R^2 = 11 | min y (v.x) = 1 | ||v||^2 = 2 | bound (R/gamma)^2 = R^2 ||v||^2 / g^2 = 22
 t   v.w_t  >= t*g    ||w_t||^2 <= t*R^2
 1      1       1         2      11   True
 2      3       2         5      22   True
 3      4       3        11      33   True
 4      6       4        20      44   True
 5      7       5        26      55   True
updates made: 5
```

- `v = (-1, 1, 0)` is the separating direction before normalization; working with v and integers keeps every comparison exact (no `√2` in the program).
- `g = min(y * dot(v, x) ...)` is `√2 γ`, and `Fraction(R2 * dot(v, v), g ** 2)` is `R² ‖v‖² / (√2γ)² = R²/γ² = 22`.
- Each row prints `v·w_t` against `t·g` (inequality 1) and `‖w_t‖²` against `t R²` (inequality 2), with `True` when both hold.

![Three panels against the number of updates. Left: the measured alignment v dot w_t, rising 0, 1, 3, 4, 6, 7, above the dashed lower bound t. Middle: the measured squared length, rising 0, 2, 5, 11, 20, 26, below the dashed upper bound 11 t. Right: the lower bound t and the upper bound square root of 22 t from t equals 0 to 30, crossing at t equals 22, with the six measured values of v dot w_t lying between them.](../../figures/DOC06_novikoff.png)

**Picture.** Left and middle: the two inequalities, each measured value on the correct side of its dashed bound at every update. Right: why they force a stop. The lower bound grows like t, a straight line; the upper bound grows like `√t`, a curve that flattens. Both bound the same quantity `v·w_t`, so a run can only continue while the line is below the curve, which ends at `t = 22`. The measured points sit between the two, far to the left of the crossing.

**Common mistake.** Plugging the margin from the picture into the bound when the separating line has a bias. For the line `x_2 = x_1 + 1/2`, the distance of a point in the plane divides by `√2`, but with augmented vectors `v = (−1, 1, −1/2)` has length `√(9/4) = 3/2`, so γ divides by `3/2`. Use the margin of the same vectors whose length is R.

**Why a researcher cares.** The proof has a pattern worth learning to recognise: one quantity that must grow at least linearly (progress toward a good solution), one that can grow at most like a square root (the size of the iterate), and Cauchy–Schwarz to connect them. The same textbook returns to it twice: Remark 15.1 in its chapter on support vector machines relates the perceptron's number of updates to the margin, and section 21.4 proves the perceptron's mistake bound from the analysis of online gradient descent. And section 8's warning applies in reverse: a convergence theorem for one algorithm says nothing about another one that shares its name.

## 9. Translate equations into a readable state machine

The actual scalar model (not included in public edition) exposes fixed-threshold evaluation, free readout and an owned reinforced transition. Follow the [code guide](CODE_GUIDE.md) after reconstructing this language-independent pseudocode. The original API plan (not included in public edition) remains historical provenance.

```text
INPUT: fixed origins C, thresholds theta, memberships M;
       old values V, input x, teacher y
for each association cell j:
    z[j] = sum over sensory k of C[j,k] * x[k]
    raw[j] = indicator(z[j] >= theta[j])
for each response r:
    old_score[r] = sum over j of M[r,j] * raw[j] * V[j]
free_prediction = unique positive greatest old_score, else abstain
for each association cell j:
    actual[j] = raw[j] * M[y,j]
    delta[j] = actual[j]
    new_values[j] = V[j] + delta[j]
RETURN complete observation and separately owned new_values
```

The input V remains unchanged. `new_values` owns a different state. Both membership rows read the same cell value; the gain loop visits a cell once, not once per response. The gain loop does not inspect correctness. A no-reinforcement intervention intentionally sets delta zero after computing its declared activity; it is labeled as a different arm.

The event cursor is separate state: cursor t selects event `t+1` in one-based prose. Diagnostics read a snapshot without advancing it or changing values. Source totals, score differences and free predictions are measurements, not updates. A continuation checkpoint needs values, the next event cursor and exact identities of fixed map, memberships, schedule and input family. At event 73, four full cycles account for 64 events and the next nine complete event 73; the next event is row ten of cycle five. There are 127 events left.

Recording follows the equations rather than changing them. A complete transition is retained before state commit. Failed partial raw/score observations are still observations and must not disappear. A failed resumed branch must retain its own active state separately from the already complete original. The retention contract (not included in public edition) states these custody requirements; implementation evidence is linked after the mathematics in the code guide. Separate ordinary learner practice uses the public core without agent approval and keeps personal outputs separate from the immutable study.

### Step by step: the pseudocode as a Python function that returns new state

This part slows down section 9: the pseudocode turned into one runnable Python function, line by line, then the ownership rule ("the input V remains unchanged") and what goes wrong when a function changes its caller's list.

**The source's own words.** Rosenblatt (1958), printed page 392, alpha system: an active cell "holds this gain indefinitely". In code that is a persistent state, carried from one event to the next and changed only by a committed transition. The source gives no code; the function below follows the tutorial's pseudocode.

**Say it aloud.** Read `new_values = tuple(V[j] + actual[j] for j in range(m))`.

- By meaning: "build a new tuple whose entry j is the old value plus this event's actual activity; the old tuple is not touched."
- Do not say "add actual to V". That suggests changing V in place, which is the common mistake below.

**How to think about it.**

1. What goes in? Fixed parts (`C`, `theta`, `M`), old values `V`, the input `x` and the teacher `y`.
2. What comes out? An observation (everything computed along the way) and a separate new state.
3. Which lines read old state? The score lines. Which line makes new state? Only the last. That order is the phase order of section 3.
4. What is the smallest test? Event 1: the observation must show raw `(1,0,1,1)`, scores `(3/4, 1/4)`, free response 0, actual `(1,0,1,0)`; the new values `(3/2, 1, 5/4, 2)`; the old values unchanged.

**By hand, every step.** The pseudocode for event 1, one line at a time.

1. `z[j] = sum over k of C[j,k] * x[k]` with `x = (1,0,1)`: rows `(1,0,0), (0,1,0), (1,1,0), (0,0,1)` give `1, 0, 1, 1`.
2. `raw[j] = indicator(z[j] >= theta[j])`, thresholds 1: `1, 0, 1, 1`.
3. `old_score[0] = 1·1·(1/2) + 0 + 1·1·(1/4) + 0 = 3/4`; `old_score[1] = 1/4` (section 3).
4. `free_prediction`: `3/4` is the unique greatest and positive: 0.
5. `actual[j] = raw[j] * M[y,j]` with `y = 0`: `(1,0,1,0)`.
6. `new_values[j] = V[j] + delta[j]`: `(3/2, 1, 5/4, 2)`.
7. Check by a different route: the same numbers appeared in sections 3 and 4, computed there without a function.

<!-- run:DOC06-18 -->
```python
from fractions import Fraction as F

C = ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1))      # fixed origins, one row per association cell
theta = (1, 1, 1, 1)                                  # fixed thresholds
M = ((1, 0, 1, 0), (0, 1, 1, 0))                      # fixed memberships, one row per response


def transition(V, x, y):
    """One event. Reads the old values V; returns an observation and a NEW tuple of values."""
    m = len(C)
    z = [sum(C[j][k] * x[k] for k in range(len(x))) for j in range(m)]
    raw = [int(z[j] >= theta[j]) for j in range(m)]
    old_score = [sum(M[r][j] * raw[j] * V[j] for j in range(m)) for r in (0, 1)]
    best = max(old_score)
    free = old_score.index(best) if best > 0 and old_score.count(best) == 1 else "abstain"
    actual = [raw[j] * M[y][j] for j in range(m)]       # complementary inhibition over the whole bank
    new_values = tuple(V[j] + actual[j] for j in range(m))   # one increment per owned cell
    return {"z": z, "raw": raw, "old_score": old_score, "free": free, "actual": actual}, new_values


V0 = (F(1, 2), F(1), F(1, 4), F(2))
obs, V1 = transition(V0, (1, 0, 1), 0)
for key, val in obs.items():
    print(f"{key:>9}:", [str(v) for v in val] if isinstance(val, list) else val)
print("V0 unchanged:", [str(v) for v in V0], "| V1:", [str(v) for v in V1], "| same object?", V0 is V1)
```

<!-- out:DOC06-18 -->
```text
        z: ['1', '0', '1', '1']
      raw: ['1', '0', '1', '1']
old_score: ['3/4', '1/4']
     free: 0
   actual: ['1', '0', '1', '0']
V0 unchanged: ['1/2', '1', '1/4', '2'] | V1: ['3/2', '1', '5/4', '2'] | same object? False
```

- `C`, `theta`, `M` are tuples: Python refuses to change a tuple in place, so the fixed parts cannot be modified by accident.
- `z = [...]` and `raw = [...]` are the pseudocode's first loop; `old_score` its second; `free` the abstention rule of section 3.
- `actual = [raw[j] * M[y][j] ...]` is complementary inhibition over the whole bank (section 2).
- `new_values = tuple(...)` builds a new object. The last printed line confirms that `V0` still holds the old values and that `V1` is a different object (`V0 is V1` is `False`).

**Common mistake.** A transition that overwrites a list still shared with an old-state record or another arm:

<!-- run:DOC06-19 -->
```python
# Common mistake: an "update" that changes the caller's list in place.
def bad_transition(V, actual):
    for j in range(len(V)):
        V[j] = V[j] + actual[j]                 # writes into the list the caller passed in
    return V


start = [1, 1, 1, 1]
arm_a = start                                   # a second NAME for the same list, not a copy
after = bad_transition(start, [1, 0, 1, 0])
print("after :", after)
print("start :", start, " <- the old state is gone")
print("arm_a :", arm_a, " <- the other arm moved too")
print("same object?", after is start is arm_a)
```

<!-- out:DOC06-19 -->
```text
after : [2, 1, 2, 1]
start : [2, 1, 2, 1]  <- the old state is gone
arm_a : [2, 1, 2, 1]  <- the other arm moved too
same object? True
```

`arm_a = start` does not copy the list; it gives the same list a second name ([lesson 033](../../lessons/04_python/033_collections_mutation_and_copying.md)). After the in-place update, the old state is gone (no record of what the values were before the event) and a second comparison arm that shared the list has moved too. How to notice: print `is` between old and new state, or compare the old state with a saved copy after the call. Repair: return a new tuple, as `transition` does.

**Why a researcher cares.** Checkpoints and comparisons between arms require saved states and other arms to be isolated from later mutations. Live state may change in place if retained snapshots and independent arms have their own storage. Returning a new tuple is this tutorial's chosen contract, not a requirement for every optimizer. In Problem 6, PyTorch SGD updates the live parameter tensor in place; `checkpoint = w.detach().clone()` keeps an independent copy of its values. Detaching alone shares storage; cloning makes the copy. A resumable checkpoint must also retain any optimizer state and other state needed to continue, such as the event cursor and fixed inputs described above.

## Translation practice

1. **“Suppress every cell that does not feed response 0.”** Set `a_j=a_raw,j M[0,j]` over the whole bank. At raw `(1,0,1,1)`, this gives `(1,0,1,0)`, not suppression of the whole other set.
2. **“The shared cell gains one.”** Update its one owned `V_2` once. Both source sums can increase by one because both contain it; ownership does not duplicate.
3. **“Response 0 is already correct.”** This describes the old free prediction relative to a stipulated teacher. It does not change alpha delta for actual activity.
4. **“The current response receives all its source values.”** Repair it: only currently active cells transmit under this local score; inactive values still belong to the source total.
5. **“Wrong feedback did not hurt accuracy, so it was implemented correctly.”** Repair it using the exact shared cancellation and the missing signal gains. Predictions do not identify the state transition uniquely.
6. **“The held-out family has 48 independent observations.”** Repair it: these are 48 enumerated fixed patterns, not iid draws. A descriptive finite count is valid; an iid interval needs different premises.

## Exercises

Work all [24 exercises](EXERCISES.md) before reading their solutions. Reconstruct the arithmetic and name every assumption. Problems include unknown-row calculations, a source-gain proof, a future-input score transfer, an endogenous contrast, exact finite counts and control-state deductions. None requires a training result or an executable P06 API.

## Worked solutions

[Complete solutions](SOLUTIONS.md) show derivations, intermediate values and checks for all 24 problems. The [eight-event walkthrough](WORKED_TRACE.md) separately follows the complete state history. Hand expectations remain distinct from later implementation outputs.

## Checkpoint

Given a new input, origin map, memberships, old values and declared teacher, calculate the free prediction, feedback mask and each new owned value in order. Derive both source-total gains and the change in score for a different input. Explain why alpha reinforces an already-correct response and why endogenous reinforcement may strengthen an incorrect one. Prove the fixed controls' classification/state expectations without invoking a run. Then inspect the [actual model/code guide](CODE_GUIDE.md) and retained report (not included in public edition). Distinguish designed calculations, implemented behavior and observed results without inferring a universal supervised correction or population claim.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a paper, a lecture or a piece of code says "perceptron".

1. **Which mechanism?** Fixed association cells with activity-contingent gains (Rosenblatt's alpha, beta and gamma systems), or a learned weight vector changed on mistakes (the textbook rule)? Write the update equation before discussing learning.
2. **What is fixed and what is learned?** Origins, thresholds, memberships, weights, bias: for each, who owns it and who may change it.
3. **What is the equality convention?** Does `z = theta` fire? Does a score of exactly 0 count as a mistake? Check the inputs where it matters.
4. **What is the order of phases?** Is this event's pre-update prediction computed before its feedback? Does each training measurement identify whether it uses the state before or after the update?
5. **What is counted?** Owned increments, source-total gains, transmitted scores, means or sums? Two of these can change while a third stays fixed.
6. **Is the data separable, and by what margin?** If yes, compute R and γ and the bound `(R/γ)²`, and compare with the updates made. If not (XOR), no theorem promises anything; look for a proof of impossibility instead of a longer run.
7. **Does the representation already solve it?** Run the fixed readout on the untrained representation before crediting the learning rule.
8. **What would a control show?** No reinforcement, wrong feedback, constant input: which of them can classification error tell apart, and which need the state?
9. **Who owns the state?** Are retained snapshots, checkpoints and other arms protected from later mutations of the live state? Does the checkpoint retain everything needed to resume?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- [NN foundations 1, section 1.1 "The perceptron and its limits"](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) defines the modern threshold perceptron with `ŷ = 1{s ≥ 0}`, proves the XOR impossibility, states the mistake update "adds ηtx to w and ηt to b when a sample is misclassified", and says explicitly not to confuse it "with Rosenblatt's historical alpha mechanism", pointing back to this tutorial.
- [NN foundations 1A, sections A.8 to A.10](../../../tutorial/00_nn_foundations_1a_prediction_and_update.md) compute single mistake updates by hand, including the boundary case where a score of zero still fails a negative target.
- [Chapter 3, section 3.4](../../../tutorial/03_neural_networks_from_zero.md), paragraph "XOR: what one affine decision cannot do", proves that no affine score with a fixed threshold computes XOR and builds two ReLU features that do.
- [Lesson 022](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md), section "Prove Cauchy–Schwarz by completing a square", proves the one inequality that joins the two halves of the convergence proof (step 11 of section 8's proof).
- `code/00_neural_net_torch.py` lines 30 to 38: `torch.optim.SGD`, `loss.backward()`, `optimizer.step()` — the training loop that Problem 6 uses to take the perceptron step.
- `code/transformer.py` line 123 applies `F.relu`, a threshold at zero; line 256 builds the causal keep-set with `torch.tril`, and line 63 removes its complement with `masked_fill(~mask, ...)`, the same set arithmetic as section 2.

### A small investigation

Section 8's bound holds "whatever the order of presentation". How much does the order matter, and how far below the bound do real runs stay?

**Count the orders.** A permutation uses each point exactly once. Choose the first point in 6 ways, the second from the 5 unused points, then from 4, 3, 2 and 1. Each choice extends every earlier partial order, so multiply: `6·5·4·3·2·1 = 720`, written `6!` and read "six factorial". The run below counts all of them.

- **Prediction, written before running.** Every one of the 720 orders of the six points needs at most 22 updates (the theorem). I predict the largest count over all orders is under 11, so the bound is loose by at least a factor of 2 for these points, and that the order A to F (5 updates) is near the middle. I also predict that no unit direction has a larger margin than `u = (−1, 1, 0)/√2`, because the two closest points of opposite labels, D = (2,1) and E = (1,2), are symmetric about the line `x_2 = x_1`.
- **Method.** Run the mistake-driven perceptron from zero on every permutation of the six points until a clean sweep; record the number of updates. Then evaluate the margin `min_i y_i (u·x_i)` on a grid of about 2.9 million unit directions u in three dimensions and keep the best.
- **Criterion, decided before running.** The theorem passes if the largest count is at most 22. My looseness prediction passes if the largest count is below 11. My margin prediction passes this numerical check if the best grid margin does not exceed `1/√2 ≈ 0.7071` by more than 0.01. The derivation below bounds the margin missed between grid points by less than 0.01; this finite search supports the prediction, while Problem 7 proves the exact optimum.

**Build a unit direction from two angles.** The coordinates are the three entries of the augmented weight direction, including its bias entry. Let `θ` (theta) be the angle down from the positive third axis, from 0 to π. Let `φ` (phi) be the angle around that axis, from the positive first axis toward the positive second axis, from 0 to 2π. On a sphere of radius 1, the third coordinate is `cos θ`; the radius in the first-two-coordinate plane is `sin θ`. Resolve that radius along the first and second axes to get

`u = (sin θ cos φ, sin θ sin φ, cos θ)`.

Its squared length is `sin²θ cos²φ + sin²θ sin²φ + cos²θ = sin²θ(cos²φ + sin²φ) + cos²θ = sin²θ + cos²θ = 1`. These equalities use the distributive law and `sin²a + cos²a = 1`. Thus every row is a unit direction. Say: "theta sets the height and horizontal radius; phi turns that radius in the horizontal plane." At the poles, different phi values name the same direction; 0 and 2π also coincide. Duplicate directions do not change a maximum.

**Why the grid spacing controls margin error.** Write `γ(u) = min_i y_i (u·x_i)`. Compare any two unit directions u and v.

1. For each example, the signed-score change has magnitude `|y_i x_i·(u−v)| ≤ ‖x_i‖ ‖u−v‖ ≤ R‖u−v‖` (the label has magnitude 1; then use Cauchy–Schwarz and the definition of R).
2. Put `δ = R‖u−v‖`. Every score at u is at least its score at v minus δ, hence at least `γ(v)−δ`. Taking the minimum gives `γ(u) ≥ γ(v)−δ`. Swap u and v to get `|γ(u)−γ(v)| ≤ δ`. The example attaining the minimum may change; the bound still holds.
3. If α is the angle between u and v in radians, `‖u−v‖² = 2−2cos α = 4sin²(α/2)`. Thus their straight-line distance, the chord, is `2sin(α/2) ≤ α`. The last inequality uses `sin z ≤ z` for nonnegative z: a chord is no longer than its circular arc.
4. The code has 1200 intervals in theta and 2400 in phi. Both spacings are `h = π/1200 ≈ 0.002618` radians (rounded to six decimal places). Adjacent grid entries in either angle are at spherical distance at most h. Any direction is also within h of a grid direction: round each angle to its nearest entry, move by at most `h/2` along a meridian, then at most `h/2` around a latitude circle of radius at most 1. The shortest spherical path is no longer than that two-part path.
5. Here `R = √11`, so the missed margin is at most `√11·π/1200 ≈ 0.008683 < 0.01` (rounded to six decimal places). The best grid margin is a lower bound on the best continuous margin; adding this error bound gives an upper bound in exact arithmetic. This geometric bound does not measure floating-point roundoff.

**Read the arrays before multiplying.** `th` and `ph` store theta and phi values. `meshgrid` makes `T` and `P`, each of shape `(2401,1201)`, listing every pair. Stacking the three coordinates and reshaping gives `N = 2401·1201 = 2,883,601` direction rows in `U`, shape `(N,3)`. `A` has shape `(6,3)`, with row i equal to `y_i x_i`; `A.T` has shape `(3,6)`. The product `U @ A.T` has shape `(N,6)`: entry `(j,i)` is the signed score of example i under direction j. `min(axis=1)` takes the smallest of the six entries in each row, leaving shape `(N,)`, one margin per direction. `argmax()` returns the index of the largest such margin (the first index on a tie); `U[best]` retrieves its direction. Say: "for each direction, take its worst signed score; then choose the direction with the best of those worst scores."

<!-- run:DOC06-20 -->
```python
import itertools
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction

import numpy as np

X = [(0, 1, 1), (2, 0, 1), (0, 2, 1), (2, 1, 1), (1, 2, 1), (3, 1, 1)]
Y = [+1, -1, +1, -1, +1, -1]


def updates(order):
    w, t = [0, 0, 0], 0
    while True:
        clean = True
        for i in order:
            x, y = X[i], Y[i]
            if y * sum(wi * xi for wi, xi in zip(w, x)) <= 0:
                w = [wi + y * xi for wi, xi in zip(w, x)]
                t += 1
                clean = False
        if clean:
            return t


counts = [updates(order) for order in itertools.permutations(range(6))]
print("orders:", len(counts), "| updates: min", min(counts), "max", max(counts),
      "float-rounded mean", round(sum(counts) / len(counts), 2))
print("how many orders give each count:", sorted(Counter(counts).items()))
mean_exact = Fraction(sum(counts), len(counts))
mean_decimal = Decimal(mean_exact.numerator) / Decimal(mean_exact.denominator)
print("total updates:", sum(counts), "| exact mean:", mean_exact, "=", mean_decimal,
      "| rounded to 2 places:", mean_decimal.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
print("stored float mean:", Decimal(sum(counts) / len(counts)))

# Search a finite grid of unit directions in R^3; Problem 7 proves the continuous optimum.
A = np.array([[y * c for c in x] for x, y in zip(X, Y)], dtype=float)
th = np.linspace(0, np.pi, 1201)
ph = np.linspace(0, 2 * np.pi, 2401)
T, P = np.meshgrid(th, ph)
U = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], axis=-1).reshape(-1, 3)
scores = U @ A.T
margins = scores.min(axis=1)
best = margins.argmax()
print("shapes U, A.T, scores, margins:", U.shape, A.T.shape, scores.shape, margins.shape)
print("angular spacing and margin-error bound:", round(np.pi / 1200, 6),
      round(np.sqrt(11) * np.pi / 1200, 6))
R2 = max(sum(c * c for c in x) for x in X)
print("best margin found:", round(margins[best], 4), "at u =", np.round(U[best], 3),
      "| bound with it:", round(R2 / margins[best] ** 2, 2))
print("margin of u = (-1, 1, 0)/sqrt(2):", round(1 / np.sqrt(2), 4), "| bound with it: 22")
```

<!-- out:DOC06-20 -->
```text
orders: 720 | updates: min 2 max 7 float-rounded mean 3.77
how many orders give each count: [(2, 160), (3, 118), (4, 200), (5, 225), (7, 17)]
total updates: 2718 | exact mean: 151/40 = 3.775 | rounded to 2 places: 3.78
stored float mean: 3.774999999999999911182158029987476766109466552734375
shapes U, A.T, scores, margins: (2883601, 3) (3, 6) (2883601, 6) (2883601,)
angular spacing and margin-error bound: 0.002618 0.008683
best margin found: 0.7071 at u = [-0.707  0.707  0.   ] | bound with it: 22.0
margin of u = (-1, 1, 0)/sqrt(2): 0.7071 | bound with it: 22
```

![A bar chart of the number of updates before the first clean sweep, over all 720 presentation orders of the six points: 160 orders need 2 updates, 118 need 3, 200 need 4, 225 need 5 and 17 need 7; no order needs 6 or more than 7. A dashed vertical line at 22 marks the Novikoff bound, far to the right of every bar.](../../figures/DOC06_orders_hist.png)

**Picture.** Read the bars first: the counts cluster at 2 to 5, with a small group at 7 and none at 6. Then the dashed line at 22: every bar is far to its left. The horizontal axis is the number of updates; the vertical axis is how many of the 720 orders needed that many.

- **Result.** The largest count is 7, the smallest 2, and the exact mean is `151/40 = 3.775` updates, or approximately 3.78 to two decimal places with ties rounded to even. The theorem's 22 holds for every order, and my looseness prediction passes (7 < 11). The order A to F, with 5 updates, is in the most common group. The best margin on the grid is 0.7071 at `u ≈ (−0.707, 0.707, 0)`, so the margin prediction also passes; Problem 7 proves it exactly, which means 22 is the best bound this theorem can give for these points.
- **What would have changed my mind.** A count above 22 would have meant an error in my program or in my statement of the theorem (for example, forgetting to augment the vectors, which changes R). A best grid margin well above 0.7071 would have meant that a line with a nonzero bias separates the points more widely, and that the bound could be lowered.
- **What this shows and does not show.** It shows that for these six points the bound is about three times the worst case over orders, and that the order changes the number of updates by more than a factor of three. It does not show how the gap behaves for other data (Problem 2 has a set where the run uses 18 of 51), and it says nothing about the alpha rule, which has no convergence theorem of this kind.

**Read the two mean calculations separately.** The histogram contains `160 + 118 + 200 + 225 + 17 = 720` orders. Weight each update count by its frequency: `2·160 + 3·118 + 4·200 + 5·225 + 7·17 = 2718` updates. Divide to get `2718/720 = 151/40 = 3.775`. The code's `Fraction` keeps this ratio exact; constructing the `Decimal` from its integer numerator and denominator gives the exact terminating decimal here. `quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)` rounds to hundredths, choosing the even hundredth at a tie: 3.78. The earlier division with `/` produces a binary float slightly below 3.775, whose stored value the last mean line displays. `round(..., 2)` therefore gives 3.77 for that approximation. The [Python 3.13 `round` documentation](https://docs.python.org/3.13/library/functions.html#round) explains this representation issue (opened 2026-12-09). Say: "the exact mean is 3.775; its two-place rounded value is 3.78; rounding the stored float gives 3.77."

### Say it in one minute

Practise this aloud until you can say it without reading.

"Rosenblatt's 1958 perceptron has three stages: sensory points, association cells and responses. An association cell fires when the signed sum of its fixed inputs reaches its threshold, equality included. Each response listens to a source set of cells, and the sets may overlap. When a response is forced, the cells outside its source set are inhibited, a complement taken in the whole bank. In the alpha system every cell still active during reinforcement gains one unit of value, whether the answer was right or wrong; so a source total gains its number of active cells, and a shared cell's single gain appears in both totals. That is not the perceptron of textbooks. The textbook rule keeps a weight vector, predicts with the sign of a dot product, and only on a mistake adds the label times the input; that step is a gradient step on the hinge loss of the mistaken point. If the data are separable with margin gamma and no point is longer than R, the number of updates is at most R squared over gamma squared: the alignment with a separator grows by at least gamma per update, the squared length by at most R squared, and Cauchy–Schwarz joins them. On my six points the bound is 22 and the run made 5. On XOR no line exists, and the perceptron cycles forever; a fixed representation of prefix detectors, or a hidden layer, makes it separable."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: one alpha event with a tie).** The four-cell bank of the tutorial, all values `(1, 1, 1, 1)`, input `(1, 1, 1)`, teacher 1. Compute the raw activity, both free scores, the free response, the actual activity, the new values, both source-total gains, and the free difference on the same input afterwards.

*Solution.*

1. Raw: `x_0 = 1`, `x_1 = 1`, `1{1 + 1 >= 1} = 1`, `x_2 = 1`. Raw `(1,1,1,1)`.
2. `I_0 = V_0 + V_2 = 1 + 1 = 2` (cells 0 and 2 are in `S_0` and fire); `I_1 = V_1 + V_2 = 2`.
3. Tie at 2: abstain. The teacher's label does not change this record.
4. Actual = raw × `M[1,:]` `= (1·0, 1·1, 1·1, 1·0) = (0,1,1,0)`. Cell 3 fires but is outside `S_1`, so it is inhibited.
5. New values: `(1 + 0, 1 + 1, 1 + 1, 1 + 0) = (1, 2, 2, 1)`.
6. Source totals: `T_0` from `1 + 1 = 2` to `1 + 2 = 3`, gain 1 = `N_a0` (only cell 2 of `S_0` was active); `T_1` from 2 to `2 + 2 = 4`, gain 2 = `N_a1`.
7. Afterwards, same input: `I_0 = 1 + 2 = 3`, `I_1 = 2 + 2 = 4`, difference `−1`, now preferring the teacher's response 1. Check: the difference only depends on exclusive cells, `V_0 − V_1 = 1 − 2 = −1`.

**Problem 2 (by hand, then checked: the bound for AND).** Labels −1, −1, −1, +1 for the inputs `(0,0), (0,1), (1,0), (1,1)` (AND), augmented with a 1. Use the separating direction `v = (2, 2, −3)`. Compute R, the margin γ of `u = v/‖v‖`, and the bound `(R/γ)²`. Then predict whether the perceptron from zero, presenting the points in this order, uses most of the bound.

*Solution.*

1. Squared lengths: `(0,0,1)`: 1; `(0,1,1)`: 2; `(1,0,1)`: 2; `(1,1,1)`: 3. `R² = 3`.
2. `v·x = 2x_1 + 2x_2 − 3`: −3, −1, −1, 1. Multiply by the labels: 3, 1, 1, 1. All positive (v separates); the smallest is 1.
3. `‖v‖² = 4 + 4 + 9 = 17`, so `γ = 1/√17`.
4. `(R/γ)² = R²/γ² = 3·17 = 51`.
5. Run it:

<!-- run:DOC06-21 -->
```python
# AND with labels -1/+1: the bound from u = (2, 2, -3)/sqrt(17), and the updates actually made.
from fractions import Fraction

X = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
Y = [-1, -1, -1, +1]
v = (2, 2, -3)


def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))


R2 = max(dot(x, x) for x in X)
g = min(y * dot(v, x) for x, y in zip(X, Y))
print("signed scores under v:", [y * dot(v, x) for x, y in zip(X, Y)], "| R^2 =", R2,
      "| ||v||^2 =", dot(v, v), "| bound =", Fraction(R2 * dot(v, v), g ** 2))

w, t = [0, 0, 0], 0
while True:
    clean = True
    for x, y in zip(X, Y):
        if y * dot(w, x) <= 0:
            w = [wi + y * xi for wi, xi in zip(w, x)]
            t += 1
            clean = False
    if clean:
        break
print("updates made:", t, "| final w:", w)
```

<!-- out:DOC06-21 -->
```text
signed scores under v: [3, 1, 1, 1] | R^2 = 3 | ||v||^2 = 17 | bound = 51
updates made: 18 | final w: [3, 2, -4]
```

6. 18 updates against a bound of 51: about a third, a much larger fraction than the six points' 5 of 22. The margin is small compared with R here (`1/√17 ≈ 0.24` against `√3 ≈ 1.73`), and three of the four points have a signed score of only 1 under v.

**Problem 3 (find and repair the error).** A student runs the mistake-driven perceptron on section 6's six points with the labels written as class digits, `Y = [1, 0, 1, 0, 1, 0]`, and the update `w ← w + y x`. Predict what happens, run it, and repair it.

*Solution.*

1. For a point with `y = 0`, the test `y (w·x) <= 0` is `0 <= 0`, always true: every class-0 point counts as a mistake in every sweep.
2. The update adds `0·x`: nothing changes. The negative points can never push the boundary.
3. The class-1 points push w toward them until they are correct, and then the run keeps counting the class-0 "mistakes" forever.

<!-- run:DOC06-22 -->
```python
# Find and repair: labels 0/1 used in the mistake-driven update.
X = [(0, 1, 1), (2, 0, 1), (0, 2, 1), (2, 1, 1), (1, 2, 1), (3, 1, 1)]


def perceptron(X, Y, sweeps):
    w, total = [0, 0, 0], 0
    for _ in range(sweeps):
        for x, y in zip(X, Y):
            if y * sum(wi * xi for wi, xi in zip(w, x)) <= 0:
                w = [wi + y * xi for wi, xi in zip(w, x)]
                total += 1
    return w, total


Y01 = [1, 0, 1, 0, 1, 0]                      # the bug: class digits instead of signed labels
print("labels 0/1 :", perceptron(X, Y01, sweeps=50))
Ypm = [2 * y - 1 for y in Y01]                # repair: t = 2y - 1 maps 0 -> -1 and 1 -> +1
print("labels -1/+1:", perceptron(X, Ypm, sweeps=50))
```

<!-- out:DOC06-22 -->
```text
labels 0/1 : ([0, 1, 1], 151)
labels -1/+1: ([-3, 4, 1], 5)
```

4. In 50 sweeps the buggy version counts 151 "updates" (150 of them, 3 per sweep, are the class-0 points adding nothing) and ends with `w = [0, 1, 1]`, which puts every point on the positive side. Repair: map the digits to signed labels `t = 2y − 1` (0 → −1, 1 → +1). Then the run is section 6's: 5 updates, `w = (−3, 4, 1)`. The Cornell lecture note listed in the Sources makes the same warning: the test "wouldn't work if, for example y_i ∈ {0, +1}".

**Problem 4 (explain aloud).** A colleague says: "Rosenblatt proved in 1958 that the perceptron converges on any separable problem, and his alpha rule is that perceptron." Explain aloud what is wrong.

*Model answer.* "Two things are mixed up. The 1958 paper analyses association cells with fixed thresholds and three reinforcement systems, alpha, beta and gamma; in the alpha system an active cell gains one unit of value per unit of reinforced time and keeps it, whether the response was right or wrong. Its results are probabilistic learning curves for large random systems, not a convergence theorem. The rule that converges on separable data is the mistake-driven rule: a weight vector, a sign decision, and an update of label times input only on mistakes. The textbook by Shalev-Shwartz and Ben-David attributes that algorithm to Rosenblatt's 1958 paper but credits the convergence proof to Agmon in 1954 and Novikoff in 1962; the bound is R squared over gamma squared. The alpha rule has no error test and no negative change, so the proof's first inequality has nothing to stand on: in this tutorial's event 3, reinforcing the model's own wrong answer makes the wrong preference stronger."

**Problem 5 (coding).** Write `perceptron(points, labels, max_sweeps)` that adds the bias itself, refuses labels other than −1 and +1, and returns the weights, the bias, the number of updates, the sweeps used and whether a clean sweep was reached. Test it on the six points and on XOR.

*Solution.*

<!-- run:DOC06-23 -->
```python
# A reusable perceptron that reports whether it finished, tested on the six points and on XOR.
def perceptron(points, labels, max_sweeps=100):
    """points: list of tuples (no bias entry); labels: -1 or +1.
    Returns (w, b, updates, sweeps_used, separated)."""
    if any(y not in (-1, 1) for y in labels):
        raise ValueError("labels must be -1 or +1")
    d = len(points[0])
    w, b, updates = [0] * d, 0, 0
    for sweep in range(1, max_sweeps + 1):
        mistakes = 0
        for x, y in zip(points, labels):
            if y * (sum(wi * xi for wi, xi in zip(w, x)) + b) <= 0:
                w = [wi + y * xi for wi, xi in zip(w, x)]
                b += y
                updates += 1
                mistakes += 1
        if mistakes == 0:
            return w, b, updates, sweep, True
    return w, b, updates, max_sweeps, False


six = [(0, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 1)]
print("six points:", perceptron(six, [1, -1, 1, -1, 1, -1]))
print("XOR       :", perceptron([(0, 0), (0, 1), (1, 0), (1, 1)], [-1, 1, 1, -1], max_sweeps=500))
try:
    perceptron(six, [1, 0, 1, 0, 1, 0])
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:DOC06-23 -->
```text
six points: ([-3, 4], 1, 5, 3, True)
XOR       : ([0, 0], 0, 2000, 500, False)
ValueError: labels must be -1 or +1
```

How it works. The bias is kept as a separate number `b` updated by `y` (the same as an augmented last coordinate fixed at 1). The function returns `True` only after a sweep with no mistake, so on XOR it reports `False` after 500 sweeps and 2000 updates (4 per sweep, as in section 7). The label check turns Problem 3's silent bug into an immediate error.

**Problem 6 (connects to machine learning).** Take the perceptron step of section 4 (`w = (−2, 1, 0)`, point E, `y = +1`) with PyTorch's own training-loop calls: a hinge loss, `loss.backward()`, and one `torch.optim.SGD` step with learning rate 1. Show that it reproduces `w + y x`, and that on a point with signed score greater than 1 the step is zero. Check separately what PyTorch chooses at the corner, signed score exactly 1.

*Solution.*

**What the training calls mean.** `requires_grad=True` asks PyTorch to track operations on w so it can compute the loss's derivatives in w. `optimizer.zero_grad()` clears old gradients before the next backward pass; with its default setting, it sets them to `None`. `loss.backward()` applies the chain rule and accumulates the resulting partial derivatives in `w.grad`. Without clearing, repeated passes add gradients together. `optimizer.step()` uses those stored derivatives; this SGD optimizer has no momentum or weight decay, so it subtracts `lr * w.grad` from w. Here SGD means stochastic gradient descent: we use one example for the step. `w.detach()` returns a tensor outside this gradient history; `.tolist()` then makes a Python list for display. Detaching shares storage with w, so it alone does not make an independent checkpoint (section 9).

**Say it aloud.** "Track the weights, compute the loss, clear old derivatives, compute new derivatives, then subtract the learning rate times those derivatives."

These meanings were checked in the [PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html), the [SGD reference](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html), and the [detach reference](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html), opened 2026-12-08.

<!-- run:DOC06-24 -->
```python
# The perceptron step as one torch.optim.SGD step on the hinge loss of the current point.
import torch

w = torch.tensor([-2.0, 1.0, 0.0], requires_grad=True)     # (w1, w2, b)
x = torch.tensor([1.0, 2.0, 1.0])                           # point E with its bias input
y = 1.0
optimizer = torch.optim.SGD([w], lr=1.0)
checkpoint = w.detach().clone()                         # independent snapshot, before the step
live = w                                                # another name for the live tensor

margin = y * torch.dot(w, x)
print("y (w.x) =", margin.item(), "-> mistake" if margin.item() <= 0 else "-> correct")
loss = torch.clamp(1 - margin, min=0)          # hinge loss max(0, 1 - y w.x)
optimizer.zero_grad()
loss.backward()
print("loss =", loss.item(), "| autograd gradient =", w.grad.tolist(), "| -y x =", (-y * x).tolist())
optimizer.step()
print("after one SGD step with lr = 1:", w.detach().tolist(), "| perceptron update w + y x: [-1.0, 3.0, 1.0]")
print("post-update hinge loss:", torch.clamp(1 - y * torch.dot(w, x), min=0).item())
print("same live tensor:", w is live, "| unchanged checkpoint:", checkpoint.tolist())
with torch.no_grad():                                   # restore values without tracking this copy
    w.copy_(checkpoint)
optimizer.zero_grad()
replay_loss = torch.clamp(1 - y * torch.dot(w, x), min=0)
replay_loss.backward()
optimizer.step()
print("after restoring and replaying:", w.detach().tolist(), "| checkpoint:", checkpoint.tolist())

# For margin > 1 the hinge is flat: loss and gradient are zero.
w2 = torch.tensor([-3.0, 4.0, 1.0], requires_grad=True)
loss2 = torch.clamp(1 - y * torch.dot(w2, x), min=0)
loss2.backward()
print("at w = (-3, 4, 1): y (w.x) =", (y * torch.dot(w2, x)).item(), "| loss =", loss2.item(),
      "| gradient =", w2.grad.tolist())

# At margin 1 the mathematical hinge has a corner: record this implementation's choice.
w3 = torch.tensor([-1.0, 1.0, 0.0], requires_grad=True)
loss3 = torch.clamp(1 - y * torch.dot(w3, x), min=0)
loss3.backward()
print("at the corner: y (w.x) =", (y * torch.dot(w3, x)).item(), "| loss =", loss3.item(),
      "| chosen gradient =", w3.grad.tolist())
```

<!-- out:DOC06-24 -->
```text
y (w.x) = 0.0 -> mistake
loss = 1.0 | autograd gradient = [-1.0, -2.0, -1.0] | -y x = [-1.0, -2.0, -1.0]
after one SGD step with lr = 1: [-1.0, 3.0, 1.0] | perceptron update w + y x: [-1.0, 3.0, 1.0]
post-update hinge loss: 0.0
same live tensor: True | unchanged checkpoint: [-2.0, 1.0, 0.0]
after restoring and replaying: [-1.0, 3.0, 1.0] | checkpoint: [-2.0, 1.0, 0.0]
at w = (-3, 4, 1): y (w.x) = 6.0 | loss = 0.0 | gradient = [-0.0, -0.0, -0.0]
at the corner: y (w.x) = 1.0 | loss = 0.0 | chosen gradient = [-0.0, -0.0, -0.0]
```

1. `torch.clamp(1 - margin, min=0)` is `max(0, 1 − y (w·x))`; autograd's gradient is `[-1, -2, -1] = −y x`, as step 8 of section 4 derived by hand.
2. `optimizer.step()` with `lr = 1` changes the live tensor's values to `w − 1·grad = (−1, 3, 1)`: the perceptron update. The hinge loss measured afterward is 0; the printed loss of 1 measured the pre-update state. `w is live` remains true, while the cloned checkpoint stays `(−2,1,0)`. Inside `torch.no_grad()`, `w.copy_(checkpoint)` restores those values without adding the copy to the derivative calculation. Clearing the gradient and repeating the step recovers the same result. This SGD has no momentum or other accumulated optimizer state; a more general resume must save and restore that state too.
3. At `w = (−3, 4, 1)` the signed score is 6, the hinge is in its flat part, and the gradient is zero (printed as `-0.0`, a floating-point zero with its sign bit set; it equals `0.0`). No step.
4. At signed score 1 the hinge is zero but has no ordinary derivative: its slopes in the signed score are −1 and 0. This run of `torch.clamp` chooses a zero gradient there. A different valid corner rule can choose `−y x` or a vector between it and zero. Do not infer a mathematical derivative from that software choice. The perceptron itself makes no update at signed score 1 because the point is correct.
5. The connection to training networks: `code/00_neural_net_torch.py` runs exactly these calls on a cross-entropy loss. The perceptron is the special case of one linear layer, one example per step, and a loss that is nonzero only on mistakes (section 4, step 11).

**Problem 7 (hard: a proof of the best margin).** Prove that no unit vector u separates the six points of section 6 with a margin larger than `1/√2`, so that 22 is the smallest bound Novikoff's theorem can give for them.

*Solution.*

- What is to be shown: for every u with `‖u‖ = 1`, `min_i y_i (u·x_i) <= 1/√2`.
- What may be assumed: Cauchy–Schwarz (lesson 022); the six augmented points of section 6.

1. Suppose u has margin γ: `y_i (u·x_i) >= γ` for all six points. Write `u = (a, b, c)`.
2. Point E = (1,2), label +1: `a + 2b + c >= γ`.
3. Point D = (2,1), label −1: `−(2a + b + c) >= γ`, that is `−2a − b − c >= γ`.
4. Add the two inequalities: `−a + b >= 2γ` (the `c` terms cancel).
5. `−a + b = (−1, 1, 0)·(a, b, c)`, and by Cauchy–Schwarz `(−1, 1, 0)·u <= ‖(−1, 1, 0)‖ ‖u‖ = √2·1 = √2`.
6. So `2γ <= √2`, that is `γ <= √2/2 = 1/√2`.
7. `u = (−1, 1, 0)/√2` reaches it: its margin is `1/√2` (section 8, steps 16 and 17). So the best margin is exactly `1/√2`.
8. Then the smallest bound is `R²/γ² = 11·2 = 22`. Check: the investigation's grid search found 0.7071, the same number to four digits.

## Notebook

The companion notebook is [pqDOC06_perceptron.ipynb](../../../notebooks/prereq_steps/pqDOC06_perceptron.ipynb) (source of truth: `pqDOC06_perceptron.py` in the same folder, in Jupytext percent format). It follows this tutorial's order: the four threshold detectors and the equality convention, the decision rule on four points, source sets and complementary inhibition, the free score and abstention, the alpha gain and the source-total identity, all eight events, the mistake-driven run on six points with its table, the gradient link, the six-bit arms, XOR, the counts, and the convergence bound with both inequalities. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Values you can change are marked `# <- edit me`: the input, the teacher, the initial values, the points and labels, the presentation order and the separating direction. The notebook draws this tutorial's ten figures live from `code/prereq_steps/figures/fDOC06.py`, adds a boundary-after-every-update plot that redraws for your own points, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqDOC06_perceptron.ipynb` from the repository root.

## Sources

The historical source checks dated 2026-12-08 are recorded in `runs/prereq_steps_20261208/DOC06_sources_checked.md`. Additional documentation checks for the second review are recorded in `runs/prereq_steps_20261208/second_pass/DOC06_disposition.md`; entries 3–5 below give their supporting phrases and access date. These later checks do not reverify every historical source.

**Primary sources**

1. F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 1958, pages 386–408. Scan hosted by Stanford: <https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf>. Accessed 2026-12-08 (the PDF was downloaded; its text layer was searched and the quoted passages were read on the rendered page images). Printed page 389: origin points "excitatory or inhibitory", the firing rule "equal to or greater than the threshold (θ)", and "Similarity is not a necessary attribute ...". Page 390: the definition of the source-set and feedback rule (b), inhibition of "the complement of its own source-set". Page 391: Table 1 (alpha column: `N_ar`, `+1`, `0`; the definitions of `N_ar` and `N_Ar`; the note that summing over source sets applies to the β and γ systems). Page 392: the alpha system ("gains an increment of value for every impulse, and holds this gain indefinitely"), the two phases, the effect of reinforcement on "the same response", and the definitions of `P_a` and `P_c`. Page 394: the μ-system and Σ-system readouts. Page 402: "Bivalent systems", where "an active unit may either gain or lose in value". Used in: the steps of sections 1 to 9 and Problem 4.
2. S. Shalev-Shwartz and S. Ben-David, *Understanding Machine Learning: From Theory to Algorithms*, Cambridge University Press, 2014; authors' copy <https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf>. Accessed 2026-12-08 (PDF downloaded, text extracted with `pdftotext`). Section 9.1.2 "Perceptron for Halfspaces": the Batch Perceptron (start at zero; "if (∃ i s.t. y_i⟨w(t), x_i⟩ ≤ 0)" then "w(t+1) = w(t) + y_i x_i"), the identity `y_i⟨w(t+1), x_i⟩ = y_i⟨w(t), x_i⟩ + ‖x_i‖²`, Theorem 9.1 with `B`, `R` and "at most (RB)^2 iterations", and its proof (equations 9.2 to 9.5, Cauchy–Schwarz). Section 9.5: "The Perceptron algorithm dates back to Rosenblatt (1958). The proof of its convergence rate is due to (Agmon 1954, Novikoff 1962)." Remark 15.1: the bound "is exactly (ρ/γ)^2". Section 21.4 "The Online Perceptron Algorithm": the hinge surrogate on mistake rounds, `f_t(w) = 0` on correct rounds, the update `w(t+1) = w(t) − η v_t` with `v_t = −y_t x_t`, and the independence of the predictions from `η > 0`. Used in: the steps of sections 1, 4, 6, 8, the investigation, Problems 2, 4, 6, 7.
3. Python Software Foundation, [Python 3.13 tutorial, §5.8](https://docs.python.org/3.13/tutorial/datastructures.html#comparing-sequences-and-other-types), opened 2026-12-08 for section 7's tuple ordering: "first the first two items are compared"; equal entries lead to the next pair.
4. NumPy Developers, NumPy 2.5 [min](https://numpy.org/doc/2.5/reference/generated/numpy.min.html) and [argmax](https://numpy.org/doc/2.5/reference/generated/numpy.argmax.html), opened 2026-12-08 for the investigation's reductions. The `axis=1` example takes "Minima along the second axis"; `argmax` returns indices, and on ties selects "the first occurrence".
5. PyTorch, [clone](https://docs.pytorch.org/docs/2.15/generated/torch.clone.html) and [detach](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html), opened 2026-12-08 for section 9 and Problem 6. Clone "Returns a copy of input"; detach "shares the same storage with the original one". The live-update and replay behavior is also checked in `DOC06-24`.
6. Python Software Foundation, [Python 3.13 `round`](https://docs.python.org/3.13/library/functions.html#round) and [`decimal`](https://docs.python.org/3.13/library/decimal.html), opened 2026-12-09 for the investigation's exact and floating-point means. The former explains that "most decimal fractions can't be represented exactly as a float"; the latter defines `ROUND_HALF_EVEN`: "Round to nearest with ties going to nearest even integer." `DOC06-20` prints both routes.

**Secondary sources to expand with**

- Cornell University, CS4780 (Fall 2018), "Lecture 3: The Perceptron" (lecture note; the page names no author). <https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote03.html>. Accessed 2026-12-08. A short, clear account of the bias trick, the update, the margin, the theorem "makes at most 1/γ²" mistakes (with `‖w*‖ = 1` and `‖x_i‖ ≤ 1`, the same bound after rescaling by R) and the two "grows by at least γ" and "grows by at most 1" steps, and XOR as "a simple non-linearly separable data set".
- This repository's [NN foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) and [NN foundations 1A](../../../tutorial/00_nn_foundations_1a_prediction_and_update.md), for the modern perceptron with the `≥ 0` convention, one update at a time.

**Unverified**

- A. B. J. Novikoff, "On convergence proofs on perceptrons" (1962), and S. Agmon (1954) were not opened. The theorem is stated and proved here from Shalev-Shwartz and Ben-David's Theorem 9.1; the attribution to Agmon and Novikoff is theirs.
- That the signed mistake-driven update first appears in Rosenblatt's later work (for example his 1962 book *Principles of Neurodynamics*) was not checked; this layer says only that the 1958 paper's quantitatively analysed systems are alpha, beta and gamma and that the vector rule here comes from the textbook.
- The OCR text layer of the Rosenblatt scan misreads some symbols (θ appears as "6"); every passage quoted above was compared with the page image, but passages not quoted were read only in the OCR text.
