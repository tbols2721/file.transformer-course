# Learning representations by back-propagating errors: a six-bit symmetry study

<!-- steps-layer: 2026-12-08 -->

This tutorial has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down: the paper's own equation (with its number), how to say it, what each symbol is, the arithmetic by hand with one operation per step, the same calculation in Python (plain Python, then NumPy, then PyTorch's automatic differentiation where it checks the hand work), and a picture. Run every snippet yourself, and write your prediction down before you run it.

**How to use this layer to read the paper.** The source is D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536 (9 October 1986). The author-hosted scan linked in section 1 was opened for this layer on 2026-12-08 (its SHA-256 matches the one recorded in [SOURCE.md](SOURCE.md)), and every quotation below was read on it; the page numbers are the printed ones. The letter has nine numbered equations. Keep it open beside this file and, for each equation: find it, read it aloud symbol by symbol and by meaning, name each symbol and its shape, compute it by hand on the small network below, run it, and say what the letter claims and does not claim.

**The paper's notation is not the tutorial's notation.** This is the first trap in reading the letter. The letter writes `x_j` for the **total input** of unit j (the tutorial's preactivation `a_j` or `z`), `y_j` for the **output** of unit j (the tutorial's `h_j` or `p`, and also the input bits, which are outputs of input units), `d_j` for the **desired** output (the tutorial's target `y`), and `w_ji` for the weight **from unit i to unit j** (the tutorial's `W₁ᵢⱼ` has the opposite index order). So "x" means an input bit in the tutorial and a total input in the paper, and "y" means a target in the tutorial and an output in the paper. Translate before you compute.

| Letter | Equation | What it says | This file |
| --- | --- | --- | --- |
| (1) | `x_j = Σ_i y_i w_ji` | total input is a weighted sum of the outputs below | section 3 |
| (2) | `y_j = 1/(1 + e^(−x_j))` | output is the sigmoid of the total input | sections 3 and 4 |
| (3) | `E = ½ Σ_c Σ_j (y_j,c − d_j,c)²` | total error over cases c and output units j | section 5 |
| (4) | `∂E/∂y_j = y_j − d_j` | error derivative at an output | section 5 |
| (5) | `∂E/∂x_j = ∂E/∂y_j · y_j(1 − y_j)` | through the sigmoid | sections 5 and 6 |
| (6) | `∂E/∂w_ji = ∂E/∂x_j · y_i` | derivative for a weight | section 6 |
| (7) | `∂E/∂y_i = Σ_j ∂E/∂x_j · w_ji` | derivative passed down to a lower unit | section 6 |
| (8) | `Δw = −ε ∂E/∂w` | plain gradient descent on the accumulated derivative | section 7 |
| (9) | `Δw(t) = −ε ∂E/∂w(t) + α Δw(t−1)` | the momentum ("acceleration") version | section 8 |

**Terms used below.** `tanh`, pronounced “tanch”, is the hyperbolic tangent: `tanh(u) = (e^u − e^(−u))/(e^u + e^(−u))`, as defined in neural-network chapter 01. A reverse-mode **tape** records elementary operations and their inputs during the forward calculation, then applies their derivative rules in reverse order. Section 4 derives the sigmoid identity used by that route. A **backward-pass seed** here means the error derivative at the output preactivation, from which derivatives propagate into earlier layers. A **random seed** instead selects a repeatable random-number sequence for initialization.

**Rounding in the hand calculations.** Keep symbolic expressions or unrounded calculator values between steps. Decimal results are displayed to six places unless stated otherwise; `≈` marks rounding, including substitution of a displayed intermediate. The runnable code keeps full float64 precision. Sections 3, 6, 9 and 11 show where rounding an intermediate early changes the last displayed digit.

**The small network of this layer.** The tutorial's network is 6-2-1. To do every number by hand, this layer uses a 2-2-1 network with the same kind of units: two input units (numbered 1 and 2), two hidden sigmoid units (3 and 4), one output sigmoid unit (5), and a bias on each non-input unit, which the letter treats as "an extra input to each unit which always has a value of 1" (page 533). The weights, chosen once and used throughout:

```text
hidden unit 3:  w31 =  0.5   w32 = -0.4   bias b3 = 0.1
hidden unit 4:  w41 = -0.3   w42 =  0.8   bias b4 = 0.2
output unit 5:  w53 =  0.7   w54 = -0.6   bias b5 = 0.05
```

That is 9 parameters (4 + 2 hidden, 2 + 1 output). The training case for the hand calculation is the input `(y1, y2) = (1, 0)` with desired output `d = 1`, one of the four cases of XOR ("exclusive or": the output is 1 when exactly one input is 1). Section 8 plots training on all four XOR cases with the letter's rules; section 10 shows the learned hidden outputs. This 2-2-1 XOR network is a practice network for reading the equations; it does not replace the tutorial's six-bit study, which stays as specified.

Further treatments in this repository: the main [chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) does backpropagation by hand on a tiny network; [chapter 15](../../../tutorial/15_backprop_by_hand.md) derives the backward pass of every Transformer layer and proves it against PyTorch; prereq lessons [045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) (partial derivatives and Jacobians) and [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) (the chain rule and reverse mode) supply the calculus; the neural-network chapters [01](../../research/neural_networks/01_neurons_and_representations.md) (neurons and representations) and [02](../../research/neural_networks/02_gradients_and_backpropagation.md) (gradients and backpropagation, with a binary cross-entropy (BCE) output) are the course's first pass over the same ideas.

## Prerequisites

Read the delivered [neural-network chapters 01–03](../../research/neural_networks/README.md) for affine maps, activations and a training loop. Use algebra [014](../../lessons/02_algebra/014_exponentials_and_logarithms.md) for exponentials, [015](../../lessons/02_algebra/015_sequences_sums_and_recurrences.md) for finite sums and recurrences, linear algebra [021–023](../../lessons/03_linear_algebra/021_vectors_and_shapes.md) for vectors and matrices, and calculus [045–046](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) for multivariable differentiation and reverse mode. [Lesson 047](../../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) explains stationary points; [048](../../lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md) explains what descent assumptions do and do not promise. Review [063–064](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) before interpreting finite-difference agreement.

This chapter supplies the particular sigmoid, squared-loss and momentum bridge locally. It does not require you to know Adam, convolution, a GPU framework or statistical hypothesis testing. Distinguish this full finite-domain experiment from the independent train/validation/test workflow in [research chapter 07](../../research/neural_networks/07_minibatches_and_held_out_evaluation.md).

## Learning goals

Rebuild a six-input, two-hidden-unit, one-output sigmoid network. Derive every one of its 17 parameter derivatives for half **summed** squared error. Explain why the output seed differs from binary cross-entropy, and why averaging a gradient without rescaling the learning rate changes a historical algorithm. Execute momentum with explicit owned velocity, resume from complete state, and interpret the learned hidden representation as a function rather than a matching weight picture. Account for all 64 inputs and both class recalls. Separate reproducing a supplied published snapshot, running the specified learning procedure with local conventions, and recovering an undocumented historical random run.

## Mental model

A representation is an intermediate description of an input that makes a later decision possible. Here the input is six bits, each either zero or one. The hidden layer transforms those six values into two real activations. The output combines those two activations to judge mirror symmetry. Training changes the description itself, as well as the final decision rule: hidden weights receive derivatives through the output layer.

Keep three jobs separate. The **forward calculation** computes the prediction at fixed parameters. The **reverse calculation** computes how a scalar error changes under small parameter changes at those same parameters. The **optimizer** uses that derivative and saved velocity to construct the next state. None is interchangeable with the others. A correct derivative need not make a large step beneficial, and a low error on the complete training domain does not establish transfer to a different task.

## 1. Which primary experiment are we reconstructing?

Rumelhart, Hinton and Williams's 1986 Nature letter reports a six-bit symmetry experiment in Figure 1, using two hidden units and 1,425 sweeps. The letter specifies sigmoid units, half summed squared error, accumulated sweep gradients, a learning rate of .1, momentum .9, and initial weights uniform in [-.3,.3]. Its authors emphasize learned internal features. Read the [author-hosted letter](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) alongside the local [source/deviation record](SOURCE.md).

Our implementation reproduces that finite task, architecture and update mechanism under the [fixed local protocol](PROTOCOL.md). The original random seed, exact unrounded final coordinates and stopping criterion are unavailable. We therefore declare five local seeds, bias initialization and a fixed budget explicitly. We do not rename the best local run “the original run,” reproduce its convergence time, or replace the task with the course's tanh/BCE XOR lab. The similarly named companion chapter in *Parallel Distributed Processing* is a distinct source with a different reported symmetry run; its numbers are not mixed into this study.

Two observations answer different questions. A forward replay of Figure 1's **rounded supplied parameters** asks whether that displayed network implements symmetry. New learning runs ask what the declared algorithm does from the declared local initial states. The interactive snapshot panel performs the first calculation. Only the Python experiment performs the second. See the observed report (not included in public edition) after reading the protocol; do not infer a run's outcome from the presence of this tutorial.

### Step by step: reading the letter and its Figure 1

This part reads the letter the way a researcher does on a first pass: what does it claim, which experiment carries the claim, and which numbers does it give? Then it counts what a "sweep" costs and checks one sentence of the Figure 1 caption against the figure's own numbers.

**The paper's words.** The abstract (page 533): "We describe a new learning procedure, back-propagation, for networks of neurone-like units." Its central claim: "internal 'hidden' units which are not part of the input or output come to represent important features of the task domain". The Figure 1 caption (page 534): "The learning required 1,425 sweeps through the set of 64 possible input vectors, with the weights being adjusted on the basis of the accumulated gradient after each sweep." The caption also says: "Note that the weights on each side of the midpoint are in the ratio 1:2:4."

**Say it aloud.**

- "Back-propagation": "a procedure that computes how the total error changes with every weight by passing derivatives backwards from the output units, then changes the weights to reduce the error."
- "1,425 sweeps through the set of 64 possible input vectors": "the network saw all 64 inputs 1,425 times, and the weights changed once after each complete pass, 1,425 changes in all."
- "Accumulated gradient": "the derivatives from all 64 cases added together before one change of the weights."
- Do not say "the network was trained for 1,425 examples". A sweep is all 64 cases; one sweep is one update.

**How to think about it.** These are the questions to ask of any experimental figure in a paper, answered for Figure 1.

1. What is the claim? That hidden units learn useful features (a representation), here for mirror symmetry.
2. What is the evidence? One trained network, shown with rounded weights, and the number of sweeps it needed.
3. What is specified? The task (64 vectors), the architecture (6 inputs, 2 hidden units, 1 output), the update rule (equation (9) with ε = 0.1, α = 0.9), the initial range (−0.3 to 0.3).
4. What is not specified? The random seed, the exact unrounded weights, the stopping rule, how many other runs were tried. The tutorial's section 1 lists the same gaps.
5. What would a reproduction claim? That the same procedure learns the same task, not that it retraces the same run.

**By hand, every step.**

Task A: what one sweep and the whole run cost.

1. Cases per sweep: 64.
2. Forward and backward passes over the run: `64 × 1,425 = 91,200`. (`64 × 1,000 = 64,000`; `64 × 425 = 27,200`; sum `91,200`.)
3. Weight updates over the run: one per sweep, `1,425`.
4. Parameters per update: `6·2 + 2 + 2·1 + 1 = 17` (tutorial section 3).

Task B: check the caption's "ratio 1:2:4" against the figure's weights. The left hidden unit's weights on the first three inputs, read from Figure 1, are 14.2, −3.6 and 7.2. Ignore the signs and sort by size: 3.6, 7.2, 14.2.

1. `7.2 / 3.6 = 2`.
2. `14.2 / 3.6 ≈ 3.944`.
3. The displayed ratio is `1 : 2 : 3.94`, close to the caption's `1 : 2 : 4` but not equal. The figure shows rounded values, and the caption describes the pattern, not the exact numbers.
4. Why the ratio matters (the caption's reason): with weights in the ratio 1:2:4, each of the eight patterns of the first three bits gives a different weighted sum, like a binary number, so only the mirror image can cancel it. Section 9 of the tutorial checks the same property on the rounded values ("the smallest absolute value ... is 3.4").

**In Python, line by line.**

<!-- run:DOC04-01 -->
```python
cases, sweeps = 64, 1425
print("passes over cases:", cases * sweeps, "  updates:", sweeps, "  parameters:", 6 * 2 + 2 + 2 * 1 + 1)

weights = sorted(abs(w) for w in (14.2, -3.6, 7.2))
print("sorted magnitudes:", weights, "  ratios to the smallest:", [round(w / weights[0], 3) for w in weights])

from itertools import product
sums = sorted(4 * a + 2 * b + 1 * c for a, b, c in product((0, 1), repeat=3))
print("exact 1:2:4 weights give eight different sums:", sums)
```

<!-- out:DOC04-01 -->
```text
passes over cases: 91200   updates: 1425   parameters: 17
sorted magnitudes: [3.6, 7.2, 14.2]   ratios to the smallest: [1.0, 2.0, 3.944]
exact 1:2:4 weights give eight different sums: [0, 1, 2, 3, 4, 5, 6, 7]
```

- Lines 1 and 2: Task A.
- Lines 4 and 5: Task B. `sorted(abs(w) for w in ...)` drops the signs and sorts; the ratios print as 1.0, 2.0 and 3.944.
- Lines 7 to 9: why 1:2:4. The eight bit patterns `(a, b, c)` weighted by 4, 2, 1 give the sums 0 to 7, all different: the same reason binary numbers are unique.

**Common mistake.** Treating the paper's figure as the result to reproduce exactly. The figure shows one run, rounded to one decimal, from an unreported random start; a reproduction that ends with other weights (for example, the two hidden units swapped, or a different scale) can be equally correct. The tutorial's section 10 shows why: swapping the hidden units gives a different weight picture with the identical function. How to notice it: ask what the figure is evidence for (that a solution with two hidden units exists and was found), and compare functions, not weights. The repair is the tutorial's split between replaying the supplied snapshot and running the procedure.

**Why a researcher cares.** Reproducing a published result starts with this list of specified and unspecified details; the tutorial's [SOURCE.md](SOURCE.md) and [PROTOCOL.md](PROTOCOL.md) are a worked example of writing it down before running anything. The REPORT.md (not included in public edition) of this folder shows the consequence: under the letter's constants and five declared seeds, one run learned the whole function and four did not. A paper's single figure is an existence proof under its own conditions, not a success rate.

## 2. Define the domain and labels before writing a network

A bit is an element of {0,1}. An input is the ordered vector

`x = (x₁,x₂,x₃,x₄,x₅,x₆) ∈ {0,1}⁶`.

The superscript 6 denotes six coordinates, not an exponent applied to one bit. Its reverse is `(x₆,x₅,x₄,x₃,x₂,x₁)`. The target `y(x)` is 1 exactly when corresponding mirrored positions agree: `x₁=x₆`, `x₂=x₅` and `x₃=x₄`. Otherwise it is 0. Thus `001100` is symmetric, while `001000` is not. Mirror symmetry is about positions; it is not “having three ones,” “being sorted,” or “having an even number of ones.”

There are `2⁶=64` inputs. In a symmetric input the first three bits determine the last three, so there are `2³=8` positives and 56 negatives. Enumerate lexicographically: `000000`, `000001`, …, `111111`. “Lexicographic” means comparing earlier coordinates first, with 0 before 1. Each vector appears once. We train on every vector; there is no withheld portion of this finite domain and no test partition disguised by a metric name.

A compact exact enumeration is a useful first independent check:

```python
from itertools import product
rows = list(product((0, 1), repeat=6))
labels = [int(row == row[::-1]) for row in rows]
print(len(rows), sum(labels), len(rows) - sum(labels))
print(f"{(len(rows) - sum(labels)) / len(rows):.6f}")
```

Expected output is `64 8 56` followed by `0.875000`. The second line is the accuracy of always predicting zero. It solves no positive case. This is why a single accuracy number is insufficient.

Define a **false negative** as a symmetric vector predicted negative; a **false positive** as a nonsymmetric vector predicted positive. True positives and true negatives are correct predictions of those respective classes. Positive recall is `TP/(TP+FN)=TP/8`; negative recall is `TN/(TN+FP)=TN/56`. Overall accuracy is `(TP+TN)/64`. “Recall” here means the fraction of a class recognized, not a memory-retrieval operation. Fix the prediction convention `p≥.5` before inspecting results. Since sigmoid is increasing, that threshold is equivalent to an output preactivation at least zero.

Exhaustive enumeration proves a computed classification table on this finite input set, subject to faithful computation. It does not establish performance on seven bits, corrupted inputs, arbitrary real-valued vectors, another label rule, natural language, or a population distribution not specified here. Statistical concentration bounds are unnecessary for counting errors on all 64 defined vectors. They would answer a different question for a separately declared sampling experiment.

### Step by step: the domain, the labels and the class counts

This part counts the domain and its positives by hand, writes the label rule as the three mirrored differences, and computes the confusion counts of the two constant predictors, so that every accuracy number later can be compared with them.

**The paper's words.** Page 535: "One simple task that cannot be done by just connecting the input units to the output units is the detection of symmetry." The letter's task: decide whether "the binary activity levels of a one-dimensional array of input units are symmetrical about the centre point".

**Say it aloud.**

- `x ∈ {0,1}⁶`: "x is an element of the set of six-tuples of zeros and ones": "x is a list of six bits."
- `y(x) = 1` exactly when `x₁ = x₆`, `x₂ = x₅`, `x₃ = x₄`: "the label is one when the first bit equals the sixth, the second the fifth, and the third the fourth."
- `TP/(TP + FN)`: "true positives over true positives plus false negatives": "the fraction of the symmetric vectors that the network calls symmetric."
- Do not say "positive recall is the accuracy on positives and negatives". Recall is per class.

**How to think about it.**

1. What kind of object is the domain? A finite set with 64 elements. Every claim about it can be checked by enumeration, with no sampling.
2. What determines a label? Three equalities between positions. Each input bit alone says nothing: flipping any one bit of a symmetric vector makes it nonsymmetric, and flipping its mirror partner too makes it symmetric again. This is the letter's reason why "simply adding up the evidence from the individual input units is insufficient".
3. What is the class balance? 8 positives, 56 negatives. A predictor that ignores the input can score 56/64.
4. What is the smallest analogue? XOR on two bits: label 1 when the bits differ. Two bits, four cases, two positives. Its complement, "the bits are equal", is mirror symmetry for a string of length 2.

**By hand, every step.**

1. Number of inputs: each of 6 positions has 2 choices, `2·2·2·2·2·2 = 2⁶ = 64`. (Multiplication principle.)
2. Number of symmetric inputs: choose `x₁, x₂, x₃` freely (`2³ = 8` ways); then `x₆ = x₁`, `x₅ = x₂`, `x₄ = x₃` are forced. So 8.
3. Nonsymmetric: `64 − 8 = 56`.
4. Always predict 0: TP = 0, FN = 8, TN = 56, FP = 0. Accuracy `56/64 = 0.875`; positive recall `0/8 = 0`; negative recall `56/56 = 1`.
5. Always predict 1: TP = 8, FN = 0, TN = 0, FP = 56. Accuracy `8/64 = 0.125`; positive recall 1; negative recall 0.
6. Check by a different route: in both cases `TP + FN = 8` and `TN + FP = 56`, the class counts, and `TP + TN + FP + FN = 64`.
7. Define the mirrored bit differences `d₁ = x₁ − x₆`, `d₂ = x₂ − x₅`, `d₃ = x₃ − x₄`, with the left bit minus its mirror partner. These three symbols differ from the letter's desired output `d`. The mirrored differences for `001100`: `d₁ = 0 − 0 = 0`, `d₂ = 0 − 0 = 0`, `d₃ = 1 − 1 = 0`: symmetric. For `001000`: `d₃ = 1 − 0 = 1 ≠ 0`: not symmetric.

**In Python, line by line.**

<!-- run:DOC04-02 -->
```python
from itertools import product

rows = list(product((0, 1), repeat=6))
labels = [int(r == r[::-1]) for r in rows]
diffs = [(r[0] - r[5], r[1] - r[4], r[2] - r[3]) for r in rows]
assert all((d == (0, 0, 0)) == bool(lab) for d, lab in zip(diffs, labels))
print("inputs:", len(rows), " symmetric:", sum(labels), " nonsymmetric:", len(rows) - sum(labels))


def confusion(predictions, labels):
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))
    return tp, tn, fp, fn


for name, constant in (("always 0", 0), ("always 1", 1)):
    tp, tn, fp, fn = confusion([constant] * 64, labels)
    print(f"{name}: TP={tp} TN={tn} FP={fp} FN={fn}  accuracy={(tp + tn) / 64:.3f}"
          f"  positive recall={tp / 8:.3f}  negative recall={tn / 56:.3f}")
print("XOR on two bits:", {(a, b): a ^ b for a, b in product((0, 1), repeat=2)})
```

<!-- out:DOC04-02 -->
```text
inputs: 64  symmetric: 8  nonsymmetric: 56
always 0: TP=0 TN=56 FP=0 FN=8  accuracy=0.875  positive recall=0.000  negative recall=1.000
always 1: TP=8 TN=0 FP=56 FN=0  accuracy=0.125  positive recall=1.000  negative recall=0.000
XOR on two bits: {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
```

- Line 3: all 64 tuples in lexicographic order. Line 4: `r == r[::-1]` compares the tuple with its reverse, element by element (the tutorial's enumeration).
- Lines 5 and 6: the mirrored differences, and a check that "all three differences are zero" is the same rule as "equal to its reverse" for every one of the 64 inputs.
- Lines 10 to 15: the four confusion counts. `p == 1 and y == 1` is `True` or `False`, and `sum` counts the `True` values.
- Lines 18 to 21: steps 4 and 5.
- Line 22: the XOR labels for the practice network; `^` is Python's exclusive-or on integers.

**Common mistake.** Testing symmetry on a NumPy array with `==` and using the result as one truth value.

<!-- run:DOC04-03 -->
```python
import numpy as np

r = np.array([0, 0, 1, 1, 0, 0])
print("r == r[::-1] gives", r == r[::-1])
try:
    if r == r[::-1]:
        print("symmetric")
except ValueError as e:
    print(type(e).__name__ + ":", e)
print("with an explicit reduction:", bool(np.all(r == r[::-1])))
```

<!-- out:DOC04-03 -->
```text
r == r[::-1] gives [ True  True  True  True  True  True]
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
with an explicit reduction: True
```

For arrays, `==` compares element by element and returns an array of six truth values; `if` cannot turn six values into one and raises `ValueError`. How to notice it: the error message names the ambiguity. The repair is an explicit reduction, `np.all(...)` (the tutorial's Translation practice asks for exactly this distinction).

**Why a researcher cares.** Every classification result must be read against the constant baselines of step 4 and 5: on this task 87.5 % accuracy is what a network that learned nothing achieves, and REPORT.md (not included in public edition) shows four of five runs ending exactly there. Class imbalance is the normal case in real data (rare diseases, rare tokens, rare failures), and per-class recall is the first number to check.

## 3. Forward equations, axes and parameter ownership

Let `W₁` have shape (6,2), hidden bias `b₁` shape (2,), output weight `W₂` shape (2,1), and output bias `b₂` shape (1,). A **bias** is a learned additive offset. Equivalently it is a weight on an input fixed at 1; that constant input is not another sigmoid unit. There are `6·2+2+2·1+1=17` owned scalar parameters.

For one input, define

`aⱼ = Σᵢ₌₁⁶ xᵢ W₁ᵢⱼ + b₁ⱼ`, for hidden index `j∈{1,2}`;

`hⱼ = σ(aⱼ)`;

`z = Σⱼ₌₁² hⱼ W₂ⱼ₁ + b₂₁`;

`p = σ(z)`, with `σ(t)=1/(1+exp(-t))`.

A **preactivation** is the affine value before applying an activation function: `a` or `z`. An **activation** is its transformed value: `h` or `p`. The word **hidden** means that these two intermediate units have no direct prescribed label; their values are still fully inspectable in this implementation. A sigmoid produces a number between zero and one. Calling that number a probability does not by itself establish calibration or a generative statistical model.

For all inputs together, `X` has shape (64,6), targets `Y` (64,1), hidden preactivations and activations `A,H` (64,2), and output preactivations/predictions `Z,P` (64,1). The batched equations are `A=XW₁+b₁`, `H=σ(A)`, `Z=HW₂+b₂`, `P=σ(Z)`. Each bias is broadcast across rows. Matrix multiplication contracts feature axes; it does not average across examples. State the axes before tracing the Python `@` operators.

The flat parameter order is row-major `W₁` (12 entries), then `b₁` (2), `W₂` (2), and `b₂` (1). Row-major means the two entries of input row 1 come first, then the two entries of row 2. Thus coordinates 0–11 belong to `W₁`, 12–13 to `b₁`, 14–15 to `W₂`, and 16 to `b₂`. A checkpoint must use the same order on restoration. A matching vector length alone cannot detect a differently ordered interpretation.

**Worked forward example.** With every weight and bias zero, both hidden activations are `.5`, the output preactivation is zero, and the output is `.5` for every vector. Every class prediction is then 1 under our threshold convention. There are 8 true positives and 56 false positives: accuracy .125, positive recall 1, negative recall 0. This is the opposite threshold result from always-negative prediction, despite neither representation using any input information.

### Step by step: the forward pass, equations (1) and (2), on the 2-2-1 network

This part computes the forward pass of the small network by hand for one case, one operation per step, and then for all four XOR cases at once with matrices, so that the tutorial's batched equations `A = XW₁ + b₁` and the letter's per-unit equations are seen to be the same arithmetic.

**The paper's words.** Page 533: "The total input, x_j, to unit j is a linear function of the outputs, y_i, of the units that are connected to j and of the weights, w_ji, on these connections"

```text
x_j = Σ_i y_i w_ji        (1)
```

and "A unit has a real-valued output, y_j, which is a non-linear function of its total input"

```text
y_j = 1 / (1 + e^(−x_j))   (2)
```

The letter adds that the forward pass goes layer by layer: "starting at the bottom and working upwards until the states of the output units are determined."

**Say it aloud.**

- Equation (1): "x sub j equals the sum over i of y sub i times w sub j i": "the total input of unit j is each lower unit's output times the weight of its connection to j, added up."
- `w_ji`: "w sub j i": "the weight on the connection **to** j **from** i". The receiving unit comes first.
- Equation (2): "y sub j equals one over one plus e to the minus x sub j": "the output of unit j is the sigmoid of its total input."
- The bias: "a weight from an extra unit whose output is always one."
- Tutorial form, `aⱼ = Σᵢ xᵢ W₁ᵢⱼ + b₁ⱼ`: "a sub j equals the sum over i of x sub i times W one i j, plus b one j": "the same sentence, with the input index first in the weight's name."

**How to think about it.**

1. Which symbols are which? Paper `x_j` = tutorial `a_j` or `z` (a total input). Paper `y_j` = tutorial `h_j` or `p` (an output); for input units `y_i` is the input bit itself. Paper `w_ji` = tutorial `W₁ᵢⱼ` (indices swapped).
2. What are the shapes? For the 2-2-1 network: input vector length 2, `W₁` shape (2,2) with row = input unit and column = hidden unit, `b₁` length 2, `W₂` length 2 (written (2,1) in the tutorial), `b₂` a scalar.
3. What is the order of work? Units 3 and 4 first (they need only the inputs), then unit 5 (it needs `y3` and `y4`). The order is fixed by the arrows, which is why the letter says "different layers have their states set sequentially."
4. What is stored? Every total input and every output. The backward pass in section 6 needs `y3`, `y4`, `y5` again.

**By hand, every step.** Case `(y1, y2) = (1, 0)`, desired `d = 1`, weights from the top of this layer. Each exponential is the one operation that needs a table or a calculator; it is written out so that it can be checked.

Hidden unit 3:

1. `y1·w31 = 1 × 0.5 = 0.5`.
2. `y2·w32 = 0 × (−0.4) = 0`.
3. Add the bias: `x3 = 0.5 + 0 + 0.1 = 0.6`.
4. `e^(−0.6) ≈ 0.548812`.
5. `1 + 0.548812 = 1.548812`.
6. `y3 ≈ 1 / 1.548812 ≈ 0.645656`.

Hidden unit 4:

7. `y1·w41 = 1 × (−0.3) = −0.3`.
8. `y2·w42 = 0 × 0.8 = 0`.
9. `x4 = −0.3 + 0 + 0.2 = −0.1`.
10. `e^(−(−0.1)) = e^(0.1) ≈ 1.105171`.
11. `y4 ≈ 1 / 2.105171 ≈ 0.475021`.

Output unit 5:

12. `y3·w53 ≈ 0.645656 × 0.7 ≈ 0.451959`.
13. `y4·w54 = −0.6/(1 + e^(0.1)) ≈ −0.285012488 ≈ −0.285012`. The first display keeps nine decimal places; the second keeps six. Multiplying the six-place display instead gives `0.475021 × (−0.6) = −0.2850126`, which rounds to `−0.285013`. Keep the unrounded `y4` for the next step.
14. `x5 = 0.7y3 − 0.6y4 + 0.05 ≈ 0.216947`. Use `y3 = σ(0.6)` and `y4 = σ(−0.1)`, not their printed six-place values.
15. `e^(−x5) ≈ 0.804973`.
16. `y5 = 1/(1 + e^(−x5)) ≈ 0.554025`.

Check by a different route: unit 4's total input is negative, so its output must be below 0.5 (0.475 is); unit 3's is positive, so above 0.5 (0.646 is). The output 0.554 is above 0.5, so under the threshold `p ≥ 0.5` this case is predicted 1, which is correct, but only barely: the network has not learned anything yet.

| unit | total input `x` | output `y` |
| --- | --- | --- |
| 1 (input) | — | 1 |
| 2 (input) | — | 0 |
| 3 (hidden) | 0.6 | 0.645656 |
| 4 (hidden) | −0.1 | 0.475021 |
| 5 (output) | 0.216947 | 0.554025 |

**In Python, line by line.** First with one name per number, in the letter's notation.

<!-- run:DOC04-04 -->
```python
import math


def sigmoid(t):
    return 1.0 / (1.0 + math.exp(-t))


y1, y2 = 1.0, 0.0
w31, w32, b3 = 0.5, -0.4, 0.1
w41, w42, b4 = -0.3, 0.8, 0.2
w53, w54, b5 = 0.7, -0.6, 0.05

x3 = y1 * w31 + y2 * w32 + b3
x4 = y1 * w41 + y2 * w42 + b4
y3, y4 = sigmoid(x3), sigmoid(x4)
x5 = y3 * w53 + y4 * w54 + b5
y5 = sigmoid(x5)
for name, x, y in (("unit 3", x3, y3), ("unit 4", x4, y4), ("unit 5", x5, y5)):
    print(f"{name}: total input x = {x:+.6f}   output y = {y:.6f}")
print(f"exp(-0.6) = {math.exp(-0.6):.6f}   exp(0.1) = {math.exp(0.1):.6f}   exp(-x5) = {math.exp(-x5):.6f}")
```

<!-- out:DOC04-04 -->
```text
unit 3: total input x = +0.600000   output y = 0.645656
unit 4: total input x = -0.100000   output y = 0.475021
unit 5: total input x = +0.216947   output y = 0.554025
exp(-0.6) = 0.548812   exp(0.1) = 1.105171   exp(-x5) = 0.804973
```

- Lines 4 and 5: equation (2) as a function. Lines 13 to 17: equation (1) for each unit, then equation (2), in the order of the arrows.
- Line 13 computes `x3`, which prints as `+0.600000`; the stored float is `0.6` to about 16 digits. Line 14 computes `x4`, which prints as `-0.100000`; the stored value is `-0.09999999999999998`, because `-0.3 + 0.2` is not exact in binary. The rounding is far below the printed digits.
- Line 20 prints the three exponentials used in steps 4, 10 and 15.

Now all four XOR cases at once, in the tutorial's matrix form. Predict first: which row of `H` repeats the hand result?

<!-- run:DOC04-05 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # 4 cases, 2 inputs
W1 = np.array([[0.5, -0.3],      # row 1: weights from input 1 to hidden 3 and 4
               [-0.4, 0.8]])     # row 2: weights from input 2 to hidden 3 and 4
b1 = np.array([0.1, 0.2])
W2 = np.array([[0.7], [-0.6]])   # column: weights from hidden 3 and 4 to output 5
b2 = np.array([0.05])

A = X @ W1 + b1                  # (4,2) @ (2,2) + (2,) -> (4,2)
H = 1 / (1 + np.exp(-A))
Z = H @ W2 + b2                  # (4,2) @ (2,1) + (1,) -> (4,1)
P = 1 / (1 + np.exp(-Z))
print("shapes:", X.shape, A.shape, H.shape, Z.shape, P.shape)
np.set_printoptions(precision=6, suppress=True)
print("A =\n", A)
print("H =\n", H)
print("P =", P.ravel())
theta = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])
print("flat parameters (row-major W1, b1, W2, b2):", theta, " count:", theta.size)
```

<!-- out:DOC04-05 -->
```text
shapes: (4, 2) (4, 2) (4, 2) (4, 1) (4, 1)
A =
 [[ 0.1  0.2]
 [-0.3  1. ]
 [ 0.6 -0.1]
 [ 0.2  0.7]]
H =
 [[0.524979 0.549834]
 [0.425557 0.731059]
 [0.645656 0.475021]
 [0.549834 0.668188]]
P = [0.521882 0.477329 0.554025 0.508492]
flat parameters (row-major W1, b1, W2, b2): [ 0.5  -0.3  -0.4   0.8   0.1   0.2   0.7  -0.6   0.05]  count: 9
```

- Line 3: one row per case. Row 3 is the hand case `(1, 0)`.
- Lines 4 and 5: `W1[i, j]` is the weight from input `i` to hidden unit `j`; in the letter's naming, `W1[0, 0]` is `w31` and `W1[0, 1]` is `w41`.
- Line 10: `X @ W1` multiplies each row of `X` by `W1`, a sum over the 2 inputs for each hidden unit. `+ b1` broadcasts the length-2 bias to all four rows.
- Line 12: the same for the output layer; `W2` has shape (2,1), so `Z` has shape (4,1).
- Line 19: the flat order of the tutorial's section 3, here with 4 + 2 + 2 + 1 = 9 coordinates instead of 17.
- Row 3 of `A`, `H` and `P` repeats the hand table.

**Picture.** The network with its weights, and the forward values (total input `x`, output `y`) of the hand case written beside each unit:

![The 2-2-1 network: inputs 1 and 2 at the bottom, hidden units 3 and 4, output unit 5 at the top. Each arrow is labelled with its weight. Beside each unit are its total input x and output y for the input (1, 0), and the error derivatives that section 6 computes.](../../figures/DOC04_network_221.png)

Information flows upwards in the forward pass (equations (1) and (2)). Each unit's box sits beside it, on the left for units 1 and 3 and on the right for units 2, 4 and 5. Its top lines give forward values; its bottom lines give `dE/dy` and, for non-input units, `dE/dx`. Each arrow label gives the weight and its backward derivative `dE/dw`. Sections 5 and 6 compute these derivatives.

**Common mistake.** Reading `w_ji` as "from j to i" and building the weight matrix transposed. With square matrices the shapes still match, so no error is raised.

<!-- run:DOC04-06 -->
```python
import numpy as np

x = np.array([1.0, 0.0])
W1 = np.array([[0.5, -0.3], [-0.4, 0.8]])  # W1[i, j]: from input i to hidden j
b1 = np.array([0.1, 0.2])
print("correct  x @ W1 + b1   =", x @ W1 + b1)
print("wrong    x @ W1.T + b1 =", x @ W1.T + b1, "  (no error raised)")
```

<!-- out:DOC04-06 -->
```text
correct  x @ W1 + b1   = [ 0.6 -0.1]
wrong    x @ W1.T + b1 = [ 0.6 -0.2]   (no error raised)
```

The transposed version uses `W1[j, i]` where `W1[i, j]` belongs. For unit 3 it computes `1×0.5 + 0×(−0.3) + 0.1 = 0.6`, which agrees by chance because the second input is 0. For unit 4 it computes `1×(−0.4) + 0×0.8 + 0.2 = −0.2` instead of `−0.1`. How to notice it: compute one unit by hand from the drawn network and compare. The repair is to write down, before coding, which axis of each array is the sending unit and which is the receiving unit. In the letter, the first index of `w` is the receiver; in the tutorial's `W₁ᵢⱼ`, the first index is the sender.

**Why a researcher cares.** Every framework stores weights in some fixed orientation (PyTorch's `nn.Linear` stores `(out_features, in_features)`, the letter's `w_ji` order; the tutorial and this NumPy code use `(in, out)`). Copying weights between codebases, or from a paper's figure into code, fails silently when the orientation is wrong and the matrix is square. Section 9's replay of Figure 1 depends on getting this right for a (6,2) matrix.

## 4. Sigmoid differentiation and stable evaluation

Differentiate `σ(t)=(1+exp(-t))⁻¹` using the chain rule:

`σ′(t)=exp(-t)/(1+exp(-t))²=σ(t)[1-σ(t)]`.

The exponential derivative is positive; differentiating `-t` introduces a minus sign that cancels the inverse power's minus sign. At zero, `σ(0)=.5` and `σ′(0)=.25`. For any real `t`, the derivative is nonnegative and at most .25, because `u(1-u)=.25-(u-.5)²` for `u=σ(t)`. Near very large positive or negative preactivations the derivative becomes small: the unit is **saturated**. Saturation refers to local sensitivity, not to a guarantee that its prediction is correct.

For nonnegative `t`, evaluate `1/(1+exp(-t))`; its exponential does not overflow. For negative `t`, evaluate `exp(t)/(1+exp(t))`. These branches are algebraically equal over real numbers and avoid computing `exp(-t)` for a large negative input. Float64 can still round an extreme result to exactly zero or one; the mathematical sigmoid is strictly interior. Our finite fixtures and finite-value checks separate intended formulas from their floating-point execution.

An independently implemented tape route can use `σ(t)=(tanh(t/2)+1)/2`. The identity follows from the exponential definition of tanh. The tape differentiates tanh and basic operations while the manual route uses the explicit sigmoid derivative. Their agreement is stronger evidence than comparing two wrappers around the same manual function, but they still share data and arithmetic assumptions. Centered finite differences provide another bounded check; they are not an exact real-analysis proof.

### Step by step: the slope of the sigmoid, y(1 − y)

This part derives the sigmoid's slope three ways (by the chain rule, by SymPy, and by a finite difference), evaluates it at the three units of the hand network, and shows why the stable two-branch formula matters for large negative inputs.

**The paper's words.** Page 534, after equation (4): "Differentiating equation (2) to get the value of dy_j/dx_j and substituting gives"

```text
∂E/∂x_j = ∂E/∂y_j · y_j(1 − y_j)      (5)
```

The factor `y_j(1 − y_j)` is the sigmoid's slope `dy_j/dx_j`. The letter also says (page 534): "It is not necessary to use exactly the functions given in equations (1) and (2). Any input-output function which has a bounded derivative will do."

**Say it aloud.**

- `dy_j/dx_j = y_j(1 − y_j)`: "d y sub j by d x sub j equals y sub j times one minus y sub j": "the slope of a sigmoid unit at its current total input is its output times one minus its output."
- `σ′(t) = σ(t)[1 − σ(t)]`: "sigma prime of t equals sigma of t times one minus sigma of t." The same statement in the tutorial's notation.
- "Saturated": "the output is close to 0 or 1, so the slope is close to 0 and the unit passes back almost no derivative."
- Do not say "the derivative is y times one minus y of x". The slope is written in terms of the **output** y, which is already stored from the forward pass; that is why the formula is cheap.

**How to think about it.**

1. What is being differentiated? The output `y` as a function of the total input `x`, for one unit, with everything else fixed. It is a one-variable derivative.
2. Why is the answer written in `y` and not in `x`? Because `y` is already computed in the forward pass. The backward pass then needs one subtraction and one multiplication per unit, no new exponential.
3. What range can it take? `y(1 − y) = 0.25 − (y − 0.5)²`, which is largest (0.25) at `y = 0.5` and approaches 0 as `y` approaches 0 or 1. So each sigmoid layer multiplies the passing derivative by at most 0.25.
4. What does "bounded derivative" buy? The letter needs a slope that exists and does not blow up, so that equation (5) gives a finite number at every unit.

**By hand, every step.**

The derivation, one rule per step. Write `σ(t) = (1 + e^(−t))^(−1)`.

1. Outer function `u^(−1)` with `u = 1 + e^(−t)`; its derivative is `−u^(−2)`.
2. Inner function `u = 1 + e^(−t)`; its derivative is `−e^(−t)` (the derivative of `e^(−t)` is `e^(−t)` times the derivative of `−t`, which is −1).
3. Chain rule: `σ′(t) = −u^(−2) · (−e^(−t)) = e^(−t) / (1 + e^(−t))²`. The two minus signs cancel.
4. Split the fraction: `e^(−t)/(1 + e^(−t))² = [1/(1 + e^(−t))] · [e^(−t)/(1 + e^(−t))]`.
5. The first factor is `σ(t)`. The second is `(1 + e^(−t) − 1)/(1 + e^(−t)) = 1 − σ(t)`.
6. So `σ′(t) = σ(t)(1 − σ(t))`.

The tape identity uses the same sigmoid by a different expression. Put `u = t/2` in the definition of tanh above:

1. `(tanh(t/2) + 1)/2 = [(e^(t/2) − e^(−t/2))/(e^(t/2) + e^(−t/2)) + 1]/2`.
2. Put the 1 over the same denominator. The numerator becomes `2e^(t/2)`, so the expression is `e^(t/2)/(e^(t/2) + e^(−t/2))`.
3. Divide numerator and denominator by `e^(t/2)`: the result is `1/(1 + e^(−t)) = σ(t)`.
4. Say it aloud: “half of one plus tanch of half t equals sigmoid of t.” This is an exact real-number identity; floating-point evaluations can differ by rounding.

Now the three units of the hand network (values from section 3):

7. Unit 3: `y3(1 − y3) ≈ 0.645656 × 0.354344 ≈ 0.228784`.
8. Unit 4: `y4(1 − y4) ≈ 0.475021 × 0.524979 ≈ 0.249376`.
9. Unit 5: `y5(1 − y5) ≈ 0.554025 × 0.445975 ≈ 0.247081`.
10. Check step 7 by the other form of step 3: `e^(−0.6)/(1 + e^(−0.6))² ≈ 0.548812 / 1.548812² ≈ 0.548812 / 2.398819 ≈ 0.228784`. The same.
11. All three are close to the maximum 0.25, because all three outputs are near 0.5: these units are far from saturation.

**In Python, line by line.**

<!-- run:DOC04-07 -->
```python
import math
import sympy as sp

t = sp.symbols("t", real=True)
sigma = 1 / (1 + sp.exp(-t))
slope = sp.diff(sigma, t)
print("SymPy derivative:", slope)
print("minus sigma*(1-sigma), simplified:", sp.simplify(slope - sigma * (1 - sigma)))


def sigmoid(v):
    return 1.0 / (1.0 + math.exp(-v))


h = 1e-5
for name, x in (("unit 3", 0.6), ("unit 4", -0.1), ("unit 5", 0.216947)):
    y = sigmoid(x)
    formula = y * (1 - y)
    centred = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h)
    print(f"{name}: y(1-y) = {formula:.6f}   centred difference = {centred:.6f}   gap = {abs(formula - centred):.1e}")
```

<!-- out:DOC04-07 -->
```text
SymPy derivative: exp(-t)/(1 + exp(-t))**2
minus sigma*(1-sigma), simplified: 0
unit 3: y(1-y) = 0.228784   centred difference = 0.228784   gap = 6.9e-12
unit 4: y(1-y) = 0.249376   centred difference = 0.249376   gap = 2.7e-12
unit 5: y(1-y) = 0.247081   centred difference = 0.247081   gap = 9.4e-13
```

- Lines 4 to 6: SymPy differentiates the exact expression; line 7 prints its form `exp(-t)/(1 + exp(-t))**2`, which is step 3.
- Line 8: subtract `σ(1 − σ)` and simplify; the result `0` proves steps 4 to 6 symbolically.
- Lines 15 to 20: for each unit, the formula `y(1 − y)` and a centred finite difference `(σ(x + h) − σ(x − h))/(2h)`. They agree to about 1e-11: the formula is right at these points. (The value 0.216947 for unit 5 is the rounded total input from section 3.)

**Stable evaluation.** The formula `1/(1 + e^(−t))` computes `e^(−t)` first. For a large negative `t`, that number is huge.

<!-- run:DOC04-08 -->
```python
import math


def sigmoid_naive(t):
    return 1.0 / (1.0 + math.exp(-t))


def sigmoid_stable(t):
    if t >= 0:
        return 1.0 / (1.0 + math.exp(-t))
    e = math.exp(t)
    return e / (1.0 + e)


for t in (-1000.0, -30.0, 0.0, 30.0, 1000.0):
    try:
        naive = f"{sigmoid_naive(t):.6e}"
    except OverflowError as err:
        naive = "OverflowError: " + str(err)
    stable = sigmoid_stable(t)
    print(f"t = {t:7.1f}   naive: {naive:28s} stable: {stable:.6e}   stable == 1.0: {stable == 1.0}")
print("tanh identity at 0.6:", (math.tanh(0.3) + 1) / 2, sigmoid_stable(0.6))
```

<!-- out:DOC04-08 -->
```text
t = -1000.0   naive: OverflowError: math range error stable: 0.000000e+00   stable == 1.0: False
t =   -30.0   naive: 9.357623e-14                 stable: 9.357623e-14   stable == 1.0: False
t =     0.0   naive: 5.000000e-01                 stable: 5.000000e-01   stable == 1.0: False
t =    30.0   naive: 1.000000e+00                 stable: 1.000000e+00   stable == 1.0: False
t =  1000.0   naive: 1.000000e+00                 stable: 1.000000e+00   stable == 1.0: True
tanh identity at 0.6: 0.6456563062257954 0.6456563062257954
```

- Lines 8 to 12: the tutorial's two branches. For `t < 0` the function computes `e^t`, which is small, and `e^t/(1 + e^t)`, which is the same number in exact arithmetic.
- Line 17: at `t = −1000` the naive form asks for `math.exp(1000)`, and plain Python raises `OverflowError` (caught on line 18); it does not return infinity. The stable form returns `e^(−1000)/(1 + e^(−1000))`, which underflows to exactly `0.0`: no error, and the right value to float64 precision.
- Lines 20 and 21 print both the rounded display and the equality test. At `t = 30` and `t = 1000`, `:.6e` prints the same `1.000000e+00`. But `stable == 1.0` is `False` at 30 and `True` at 1000. Formatting alone cannot distinguish these cases. The mathematical sigmoid never reaches 1; at 1000 its stored float rounds to 1.
- Line 22: the tutorial's tape identity `σ(t) = (tanh(t/2) + 1)/2` at `t = 0.6`; here the two agree in every printed digit.

**Picture.** The sigmoid and its slope, with the three units of the hand network marked:

![Two panels. Left: the sigmoid curve from 0 to 1 against total input from −8 to 8, with three marked points for units 3, 4 and 5. Right: its slope y(1 − y), a bell shape peaking at 0.25 at total input 0, with the same three points marked near the peak and two shaded saturation zones at the ends.](../../figures/DOC04_sigmoid.png)

The right panel is the factor that equation (5) multiplies into every backward derivative. Outside about ±5, the slope is below 0.007: a unit there passes back less than 3 % of what it would pass at 0.

**Common mistake.** Applying the sigmoid twice: computing the slope as `σ(y)(1 − σ(y))` from the stored output `y`, or as `y(1 − y)` from the stored total input `x`.

<!-- run:DOC04-09 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
x3 = 0.6
y3 = sig(x3)
print(f"right: y3*(1-y3)           = {y3 * (1 - y3):.6f}")
print(f"wrong: sig(y3)*(1-sig(y3)) = {sig(y3) * (1 - sig(y3)):.6f}")
print(f"wrong: x3*(1-x3)           = {x3 * (1 - x3):.6f}")
```

<!-- out:DOC04-09 -->
```text
right: y3*(1-y3)           = 0.228784
wrong: sig(y3)*(1-sig(y3)) = 0.225654
wrong: x3*(1-x3)           = 0.240000
```

Both wrong forms give plausible numbers near 0.2 to 0.24, so nothing crashes. How to notice it: check the slope at one point with a centred difference, as in DOC04-07. The repair is to name the variables `x` (total input) and `y` (output) and write the slope only in terms of `y`.

**Why a researcher cares.** The bound `σ′ ≤ 0.25` is the start of the vanishing-gradient story: in a deep stack of sigmoid layers, the backward derivative is multiplied by at most 0.25 per layer (times the weights). This is one reason later networks moved to ReLU and to residual connections (prereq [neural-network chapter 08](../../research/neural_networks/08_initialization_and_signal_propagation.md) and [chapter 12](../../research/neural_networks/12_residual_connections_and_path_sums.md) treat this). The stable two-branch form is the same trick that libraries use inside `log_sigmoid` and the logistic loss.

## 5. Choose the historical objective before deriving its seed

For example `n`, the half squared error is

`eₙ = (1/2)(pₙ-yₙ)²`.

The scalar objective used in this study is the **sum**

`E(θ)=Σₙ₌₁⁶⁴ eₙ`,

where `θ` denotes all 17 parameters. The factor one-half cancels the exponent's factor two during differentiation. Its prediction-space derivative is `∂eₙ/∂pₙ=pₙ-yₙ`; through the output sigmoid, the preactivation derivative is

`δₙ = ∂eₙ/∂zₙ = (pₙ-yₙ)pₙ(1-pₙ)`.

We use `δ` for this signed derivative, not the negative of it. For a target 1 with `p=.2`, `δ=-.128`; subtracting the gradient tends to increase the appropriate output preactivation locally. For a target 0 at the same prediction, `δ=.032`. Those signs follow from the objective and the chain rule, not from a memorized weight-update slogan.

Binary cross-entropy instead uses `-[y ln(p)+(1-y)ln(1-p)]`. Differentiate with respect to `p`, then multiply by `p(1-p)`: its preactivation derivative is `p-y`. That cancellation is particular to BCE paired with sigmoid. Copying `p-y` into our squared-loss backprop drops a real derivative factor and changes the objective's gradient. In the example `p=.2,y=1`, BCE's seed is `-.8`, 6.25 times the squared-loss seed. Reusing the course's BCE implementation would therefore change this recreation.

The contrast can be seen without importing any training code:

```python
p, y = 0.2, 1.0
squared_seed = (p - y) * p * (1 - p)
bce_seed = p - y
print(f"{squared_seed:.6f}")
print(f"{bce_seed:.6f}")
```

Expected output is `-0.128000` and `-0.800000`. Near an incorrect saturated output, squared loss has a small preactivation derivative even if the prediction-space error is large. At `p=.999,y=0`, its seed is `.000998001`, while BCE's is `.999`. This diagnoses local sensitivity; it does not prove that one objective is universally better or justify changing the frozen historical objective after seeing a weak run.

The report may also present mean squared error for interpretation: `MSE=(1/64)Σ(p-y)²=2E/64`. MSE is a different scale of the same residual calculation. It is not the update objective merely because it appears in a reporting table. At the all-zero network, every residual has magnitude .5: `E=64·.5·.25=8` and `MSE=.25`.

### Step by step: the total error, equation (3), and the output seed, equations (4) and (5)

This part computes the error of the hand case, then its derivative with respect to the output and with respect to the output's total input (the "seed" of the backward pass), and checks the seed against a finite difference and against the binary cross-entropy seed that the tutorial warns about.

**The paper's words.** Page 534: "The total error, E, is defined as"

```text
E = ½ Σ_c Σ_j (y_j,c − d_j,c)²      (3)
```

"where c is an index over cases (input-output pairs), j is an index over output units, y is the actual state of an output unit and d is its desired state." Then: "The backward pass starts by computing ∂E/∂y for each of the output units. Differentiating equation (3) for a particular case, c, and suppressing the index c gives"

```text
∂E/∂y_j = y_j − d_j                (4)
```

and, by the chain rule and equation (2), equation (5) of the previous part: `∂E/∂x_j = ∂E/∂y_j · y_j(1 − y_j)`.

**Say it aloud.**

- Equation (3): "E equals one half times the sum over cases c and over output units j of y j c minus d j c, squared": "the total error is half the sum of the squared output mistakes, over every case and every output unit."
- Equation (4): "partial E by partial y sub j equals y sub j minus d sub j": "for one case, the error's slope with respect to an output is the output minus the desired value."
- Equation (5) at the output: "partial E by partial x sub j equals the quantity y sub j minus d sub j, times y sub j, times the quantity one minus y sub j": "the error's slope with respect to the output unit's total input."
- Tutorial names: `eₙ = ½(pₙ − yₙ)²` is "the half squared error of example n", and `δₙ = (pₙ − yₙ)pₙ(1 − pₙ)` is "delta n, the output preactivation derivative".
- Do not say "the gradient is y minus d" without saying "with respect to the output". With respect to the total input, there is the extra factor `y(1 − y)`.

**How to think about it.**

1. What is the scalar being minimised? `E`, one number for the whole training set at the current weights. For the six-bit task it sums 64 cases with one output unit each; for XOR it sums 4 cases.
2. Why the ½? Differentiating `(y − d)²` gives `2(y − d)`; the ½ cancels the 2, so equation (4) has no constant.
3. What is "suppressing the index c"? The derivative of a sum is the sum of the derivatives, so each case can be differentiated alone and the results added later (section 7). The letter: the derivative for the whole set "is simply the sum of the partial derivatives for each of the input-output cases."
4. Where does the backward pass start? At `∂E/∂x` of the output unit, the "seed" `δ`. Every other derivative in section 6 is this number multiplied by local factors.
5. Which loss is it? Half summed squared error. Binary cross-entropy (BCE) would give the seed `y − d` with no factor `y(1 − y)`. The two differ, and the letter used squared error.

**The BCE cancellation, one step at a time.** Use the tutorial's target `y` and probability `p = σ(z)`, with `0 < p < 1`.

1. `L = −y ln(p) − (1 − y) ln(1 − p)`.
2. `d ln(1 − p)/dp = −1/(1 − p)`: the inner derivative contributes a minus sign.
3. `∂L/∂p = −y/p + (1 − y)/(1 − p)`.
4. Combine fractions: `∂L/∂p = [−y(1 − p) + (1 − y)p]/[p(1 − p)] = (p − y)/[p(1 − p)]`.
5. Chain rule: `∂L/∂z = (∂L/∂p)(dp/dz) = [(p − y)/(p(1 − p))]p(1 − p) = p − y`.
6. Say it aloud: “the probability derivative's denominator cancels the sigmoid slope.” In the letter's names this seed is `y_j − d_j`; squared error retains the sigmoid factor.

**By hand, every step.** Hand case `(1, 0)`, `d = 1`, output `y5 ≈ 0.554025` from section 3.

1. The mistake: `y5 − d ≈ 0.554025 − 1 ≈ −0.445975`.
2. Square it: `(−0.445975)² ≈ 0.198894`.
3. Half: `E ≈ 0.198894 / 2 ≈ 0.099447`. This is this case's contribution to equation (3).
4. Equation (4): `∂E/∂y5 = y5 − d ≈ −0.445975`. Negative: increasing the output would decrease the error, which is right, because the output is below its target 1.
5. Slope of unit 5 (section 4): `y5(1 − y5) ≈ 0.247081`.
6. Equation (5): `∂E/∂x5 ≈ −0.445975 × 0.247081 ≈ −0.110192`. This is the seed `δ` for this case.
7. The BCE seed for comparison: `y5 − d ≈ −0.445975`, which is `1/0.247081 ≈ 4.05` times larger in size.
8. The tutorial's checks with the same formulas: `p = 0.2, y = 1` gives `δ = (−0.8)(0.2)(0.8) = −0.128`; `p = 0.2, y = 0` gives `(0.2)(0.2)(0.8) = 0.032`.

**In Python, line by line.** Predict first: the centred finite difference of `E` with respect to `x5` should match which of the two seeds?

<!-- run:DOC04-10 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
d = 1.0
x5 = 0.6456563062257954 * 0.7 + 0.47502081252106 * (-0.6) + 0.05   # from section 3


def error_of(x5_value):
    y5_value = sig(x5_value)
    return 0.5 * (y5_value - d) ** 2


y5 = sig(x5)
dE_dy5 = y5 - d                              # equation (4)
dE_dx5 = dE_dy5 * y5 * (1 - y5)              # equation (5)
h = 1e-6
centred = (error_of(x5 + h) - error_of(x5 - h)) / (2 * h)
print(f"E = {error_of(x5):.6f}")
print(f"dE/dy5 = {dE_dy5:.6f}   y5(1-y5) = {y5 * (1 - y5):.6f}   dE/dx5 = {dE_dx5:.6f}")
print(f"centred difference of E in x5 = {centred:.6f}")
print(f"BCE seed y5 - d = {y5 - d:.6f}   (does not match the squared-error slope)")
for p, y in ((0.2, 1.0), (0.2, 0.0), (0.999, 0.0)):
    print(f"p={p}, target={y}: squared-error seed {(p - y) * p * (1 - p):+.9f}   BCE seed {p - y:+.6f}")
```

<!-- out:DOC04-10 -->
```text
E = 0.099447
dE/dy5 = -0.445975   y5(1-y5) = 0.247081   dE/dx5 = -0.110192
centred difference of E in x5 = -0.110192
BCE seed y5 - d = -0.445975   (does not match the squared-error slope)
p=0.2, target=1.0: squared-error seed -0.128000000   BCE seed -0.800000
p=0.2, target=0.0: squared-error seed +0.032000000   BCE seed +0.200000
p=0.999, target=0.0: squared-error seed +0.000998001   BCE seed +0.999000
```

- Line 5: the total input of unit 5 from the unrounded hidden outputs of section 3.
- Lines 8 to 10: the error of this case as a function of `x5` alone, used for the finite difference.
- Lines 14 and 15: equations (4) and (5).
- Line 17: the centred difference `(E(x5 + h) − E(x5 − h))/(2h)`; it matches equation (5), not the BCE seed.
- Lines 22 and 23: the tutorial's three comparison points, including the saturated wrong output `p = 0.999, y = 0`, where the squared-error seed is 0.000998001 and BCE's is 0.999.

Now the whole XOR training set at the starting weights, as equation (3) sums it:

<!-- run:DOC04-11 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
W1 = np.array([[0.5, -0.3], [-0.4, 0.8]]); b1 = np.array([0.1, 0.2])
W2 = np.array([0.7, -0.6]); b2 = 0.05
y5 = 1 / (1 + np.exp(-((1 / (1 + np.exp(-(X @ W1 + b1)))) @ W2 + b2)))
per_case = 0.5 * (y5 - d) ** 2
seed = (y5 - d) * y5 * (1 - y5)
np.set_printoptions(precision=6, suppress=True)
print("outputs y5:      ", y5)
print("per-case errors: ", per_case)
print(f"E (sum, eq. 3) = {per_case.sum():.6f}   mean squared error 2E/4 = {2 * per_case.sum() / 4:.6f}")
print("seeds dE/dx5:    ", seed)
```

<!-- out:DOC04-11 -->
```text
outputs y5:       [0.521882 0.477329 0.554025 0.508492]
per-case errors:  [0.136181 0.136592 0.099447 0.129282]
E (sum, eq. 3) = 0.501502   mean squared error 2E/4 = 0.250751
seeds dE/dx5:     [ 0.130221 -0.130399 -0.110192  0.127086]
```

- Line 7: the whole forward pass of section 3 in one line (inner sigmoid = hidden outputs, outer sigmoid = output).
- Line 8: one half squared error per case. Line 13: `E` is their sum (0.5015), and the mean squared error is a different scale of the same residuals (the tutorial's `MSE = 2E/64`, here `2E/4`).
- Line 9: four seeds, one per case. The third is the hand value −0.110192. Two are positive (cases with target 0 and output above 0) and two negative.

**Picture.** The seed `δ` of both losses as a function of the output, for target 1:

![Seed of the backward pass against the output p from 0 to 1, for target 1. The squared-error seed (p − 1)p(1 − p), solid line, is near 0 at both ends and most negative, about −0.15, near p = 0.33. The cross-entropy seed p − 1, dashed line, rises straight from −1 at p = 0 to 0 at p = 1. The hand case p = 0.554 is marked on both.](../../figures/DOC04_seeds.png)

The same values as numbers:

<!-- run:DOC04-12 -->
```python
outputs = (0.001, 0.25, 0.5, 0.75, 0.999)
print("output p        " + "".join(f"{p:>11}" for p in outputs))
print("SSE seed, y = 1 " + "".join(f"{(p - 1) * p * (1 - p):>11.6f}" for p in outputs))
print("BCE seed, y = 1 " + "".join(f"{p - 1:>11.6f}" for p in outputs))
```

<!-- out:DOC04-12 -->
```text
output p              0.001       0.25        0.5       0.75      0.999
SSE seed, y = 1   -0.000998  -0.140625  -0.125000  -0.046875  -0.000001
BCE seed, y = 1   -0.999000  -0.750000  -0.500000  -0.250000  -0.001000
```

At `p = 0.001` with target 1 (a confidently wrong output), the squared-error seed is almost 0 and BCE's is almost −1. Squared error passes back very little from a saturated wrong output. Section 8's initial XOR plateau has a different explanation: DOC04-05 starts with outputs between 0.477 and 0.555, near the sigmoid's steep middle. The four per-case pulls partly cancel (DOC04-18), so their sum makes a small update. A flat training curve alone does not diagnose saturation.

**Common mistake.** Using the BCE seed `y − d` in a squared-error backward pass. The program runs and the error may even fall, because the BCE seed has the same sign. But it is the gradient of a different objective. How to notice it: the finite-difference check (DOC04-10 line 17) disagrees by the factor `y(1 − y)`. The repair: derive the seed from the declared loss, and keep the finite-difference check in the test suite.

A second mistake: dropping the ½ in equation (3) but keeping equation (4). Then every gradient is half of the true one, which is the same as halving `ε`. The finite-difference check catches it too.

**Why a researcher cares.** The choice of loss decides the seed, which affects the update from a confidently wrong prediction. With sigmoid and binary cross-entropy, the scalar sigmoid factor cancels as derived above and in [neural-network chapter 02](../../research/neural_networks/02_gradients_and_backpropagation.md). Softmax with multiclass cross-entropy also gives prediction minus target, but through a different derivative calculation: changing one class score changes every class probability.

**The softmax distinction, one step at a time.** For one example, let `zᵢ` be the real score for class `i`, `pᵢ = exp(zᵢ)/S`, and `S = Σⱼ exp(zⱼ)`. Let the fixed target entries satisfy `dⱼ ≥ 0` and `Σⱼ dⱼ = 1`. The unweighted loss is `L = −Σⱼ dⱼ ln(pⱼ)`. Finite scores give `pⱼ > 0`, so the divisions below are defined.

1. Define `I[j=i]` to be 1 when the indices agree and 0 otherwise. Differentiating the numerator of `pⱼ` with respect to `zᵢ` gives `I[j=i] exp(zⱼ)`; differentiating its denominator gives `exp(zᵢ)`.
2. The quotient rule gives `∂pⱼ/∂zᵢ = [I[j=i] exp(zⱼ) S − exp(zⱼ) exp(zᵢ)]/S² = pⱼ(I[j=i] − pᵢ)`. These derivatives form the **Jacobian**, a table with output probability `j` as its row and input score `i` as its column. Its diagonal entries are `pᵢ(1 − pᵢ)`; its off-diagonal entries are `−pⱼpᵢ`.
3. `∂L/∂pⱼ = −dⱼ/pⱼ`. Sum every path in the chain rule: `∂L/∂zᵢ = Σⱼ (−dⱼ/pⱼ)pⱼ(I[j=i] − pᵢ)`.
4. Cancel `pⱼ` within each term and distribute the sum: `∂L/∂zᵢ = −dᵢ + pᵢΣⱼ dⱼ = pᵢ − dᵢ`. The last equality uses the target sum of one. A mean over examples would also divide by the number of examples.
5. For `p = (1/4, 3/4)` and `d = (1, 0)`, the first probability's derivatives are `(3/16, −3/16)` and its loss derivative is `−4`. The second probability's loss derivative is zero. Thus the two score derivatives are `−4 × 3/16 = −3/4` and `−4 × (−3/16) = 3/4`. Keeping only diagonal entries would incorrectly give `(−3/4, 0)`.

**Say it aloud.** “Each score affects all probabilities; sum those paths before simplifying to prediction minus target.” Do not apply the scalar sigmoid cancellation separately to each softmax coordinate. [Document 03, section 5](../03_transformer/TUTORIAL.md#5-stable-softmax-from-a-normalization-problem) derives the same Jacobian.

**In Python, line by line.** Check the two-class example with exact fractions.

<!-- run:DOC04-35 -->
```python
from fractions import Fraction

p = (Fraction(1, 4), Fraction(3, 4))
d = (1, 0)
J = [[p[j] * (int(j == i) - p[i]) for i in range(2)] for j in range(2)]
loss_slopes = [-d[j] / p[j] for j in range(2)]
full = [sum(loss_slopes[j] * J[j][i] for j in range(2)) for i in range(2)]
diagonal_only = [loss_slopes[i] * J[i][i] for i in range(2)]
print("full softmax gradient:", [str(v) for v in full])
print("wrong, diagonal only:", [str(v) for v in diagonal_only])
```

<!-- out:DOC04-35 -->
```text
full softmax gradient: ['-3/4', '3/4']
wrong, diagonal only: ['-3/4', '0']
```

Lines 3–4 hold the probabilities and targets. Line 5 builds every Jacobian entry. Line 6 differentiates the loss in probability space. Line 7 sums every probability path for each score; line 8 deliberately drops the off-diagonal paths. Lines 9–10 print the exact fractions for comparison. A reproduction of the 1986 letter must keep squared error, because changing the loss changes the experiment.

## 6. Derive the complete reverse graph

Reverse mode starts with one scalar error and carries its derivative back through the exact forward dependencies. At fixed current parameters, store forward values `X,A,H,Z,P`. Do not update output weights before using them to calculate hidden derivatives.

For each row, the output derivative is the `δₙ` above. The output-weight and output-bias gradients are

`∂E/∂W₂ⱼ₁ = Σₙ hₙⱼ δₙ`,

`∂E/∂b₂₁ = Σₙ δₙ`.

The hidden activation receives the output's sensitivity multiplied by the corresponding current output weight: `∂eₙ/∂hₙⱼ=δₙ W₂ⱼ₁`. Passing through the hidden sigmoid gives

`Dₙⱼ = ∂eₙ/∂aₙⱼ = δₙ W₂ⱼ₁ hₙⱼ(1-hₙⱼ)`.

Finally,

`∂E/∂W₁ᵢⱼ = Σₙ xₙᵢ Dₙⱼ`,

`∂E/∂b₁ⱼ = Σₙ Dₙⱼ`.

These four gradient blocks contain all 17 derivatives. Each parameter is shared across the 64 cases, so contributions must be **added**. Replacing a running sum with the last contribution loses 63 routes. A bias is broadcast in the forward pass; its reverse is a sum over the example axis. There is no second averaging after those sums.

In batched notation, `δ` has shape (64,1), `D=(δW₂ᵀ)⊙H⊙(1-H)` has shape (64,2), `gW₂=Hᵀδ` shape (2,1), `gb₂=sum_rows(δ)` shape (1,), `gW₁=XᵀD` shape (6,2), and `gb₁=sum_rows(D)` shape (2,). The symbol `⊙` means elementwise multiplication between matching coordinates; `@` or juxtaposed matrices denotes a contraction. Broadcasting `δ` into both hidden columns accounts for two distinct downstream routes, not two independent losses.

**Worked reverse example at zero parameters.** For a positive target, `δ=-.125`; for a negative target, `δ=.125`. Their sum is `8(-.125)+56(.125)=6`. Each hidden value is .5, so the two output-weight gradients are 3. All hidden derivatives are zero because both output weights are zero. Thus the flat gradient has 14 leading zeros, then `3,3,6`. With zero initial velocity, learning rate .1 gives the first output weights `-.3,-.3` and output bias `-.6`. This exact calculation is a useful control for flattening, sums, signs and optimizer order.

Why does a zero hidden gradient on this first step not prove that the hidden units never learn? After the update, output weights are nonzero, so later hidden routes can carry derivatives. Conversely, if the two hidden columns, biases and output weights are initialized identically, deterministic identical updates preserve that equality. The model cannot spontaneously invent asymmetry absent a symmetry-breaking source. Random initialization can break this equality, but does not guarantee a good basin or global convergence.

### Step by step: the backward pass, equations (6) and (7), every unit by hand

This part runs the backward pass of the hand network for its one case: every unit's error derivative, every weight's derivative, then three independent checks (a finite difference of every weight, PyTorch's automatic differentiation digit by digit, and the tutorial's zero-parameter control on the six-bit network).

**The paper's words.** Page 534: "For a weight w_ji, from i to j the derivative is"

```text
∂E/∂w_ji = ∂E/∂x_j · ∂x_j/∂w_ji
         = ∂E/∂x_j · y_i                  (6)
```

"and for the output of the iᵗʰ unit the contribution to ∂E/∂y_i resulting from the effect of i on j is simply ∂E/∂x_j · ∂x_j/∂y_i = ∂E/∂x_j · w_ji so taking into account all the connections emanating from unit i we have" (page 535)

```text
∂E/∂y_i = Σ_j ∂E/∂x_j · w_ji              (7)
```

Then: "We can therefore repeat this procedure to compute this term for successively earlier layers, computing ∂E/∂w for the weights as we go."

**Say it aloud.**

- Equation (6): "partial E by partial w j i equals partial E by partial x sub j times y sub i": "a weight's derivative is the derivative at the unit it feeds into, times the output of the unit it comes from."
- Equation (7): "partial E by partial y sub i equals the sum over j of partial E by partial x sub j times w j i": "a lower unit's output derivative is the sum, over every unit it feeds, of that unit's total-input derivative times the connecting weight."
- Equation (5) again, one layer down: "partial E by partial x sub i equals partial E by partial y sub i times y i times one minus y i."
- Tutorial form: `Dₙⱼ = δₙ W₂ⱼ₁ hₙⱼ(1 − hₙⱼ)`: "D n j equals delta n times W two j one times h n j times one minus h n j": equations (7) and (5) together for a hidden unit with one output unit above it.
- Do not say "the error is propagated backwards". Derivatives are propagated; the error `E` itself is one number computed once.

**How to think about it.**

1. Equations (4) to (7) are one chain rule, applied in a fixed order: output `y` → output `x` → weights into the output and outputs `y` of the layer below → their `x` → their weights, and so on down.
2. Every quantity needed is either stored from the forward pass (`y_i`, and the current weights) or was computed one step earlier in the backward pass (`∂E/∂x_j`). Nothing is recomputed: that is the whole saving of back-propagation.
3. Equation (6) explains why an input of 0 gives a zero weight derivative: `y_i = 0` multiplies everything. In the hand case `y2 = 0`, so `w32` and `w42` get derivative 0 from this case.
4. Equation (7) uses the **current** weights `w_ji`, the ones used in the forward pass, not updated ones. The tutorial: "Do not update output weights before using them to calculate hidden derivatives."
5. The sum in equation (7) is over the units **above** `i`. In the 2-2-1 network each hidden unit feeds one output unit, so the sum has one term; each input unit feeds two hidden units, so its sum has two terms.

**By hand, every step.** Hand case `(1, 0)`, `d = 1`, forward values from section 3, seed from section 5.

Output unit 5:

1. `∂E/∂y5 = y5 − d ≈ 0.554025 − 1 ≈ −0.445975` (equation (4)).
2. `∂E/∂x5 ≈ −0.445975 × 0.247081 ≈ −0.110192` (equation (5)).

Weights into unit 5, equation (6), `∂E/∂w5i = ∂E/∂x5 · y_i`:

3. `∂E/∂w53 ≈ −0.110192 × y3 ≈ −0.110192 × 0.645656 ≈ −0.071146`.
4. `∂E/∂w54 ≈ −0.110192 × y4 ≈ −0.110192 × 0.475021 ≈ −0.0523435`, which rounds to `−0.052344`.
5. `∂E/∂b5 ≈ −0.110192 × 1 ≈ −0.110192` (the bias unit's output is always 1).

Hidden outputs, equation (7), one term each because only unit 5 is above them:

6. `∂E/∂y3 ≈ ∂E/∂x5 · w53 ≈ −0.110192 × 0.7 ≈ −0.077134`.
7. `∂E/∂y4 ≈ ∂E/∂x5 · w54 ≈ −0.110192 × (−0.6) ≈ +0.066115`. The sign flips because `w54` is negative: raising `y4` lowers `x5`, which lowers `y5`, which raises the error.

Hidden total inputs, equation (5):

8. `∂E/∂x3 ≈ −0.077134 × y3(1 − y3) ≈ −0.077134 × 0.228784 ≈ −0.017647`.
9. `∂E/∂x4 = (∂E/∂y4)y4(1 − y4) ≈ +0.016487559 ≈ +0.016488`. The unrounded factors are about `0.066115248994` and `0.249376040193`. Multiplying their six-place displays instead gives `0.066115 × 0.249376 = 0.016487494240`, which rounds to `0.016487`. Carry the original factors to obtain the table's last digit.

Weights into the hidden units, equation (6):

10. `∂E/∂w31 ≈ ∂E/∂x3 · y1 ≈ −0.017647 × 1 ≈ −0.017647`.
11. `∂E/∂w32 ≈ ∂E/∂x3 · y2 ≈ −0.017647 × 0 ≈ 0`.
12. `∂E/∂b3 ≈ −0.017647 × 1 ≈ −0.017647`.
13. `∂E/∂w41 ≈ +0.016488 × 1 ≈ +0.016488`.
14. `∂E/∂w42 ≈ +0.016488 × 0 ≈ 0`.
15. `∂E/∂b4 ≈ +0.016488`.

Equation (7) once more, down to the inputs (not needed for learning here, because inputs have no incoming weights, but the letter's procedure computes it the same way, and a deeper network would need it):

16. `∂E/∂y1 = (∂E/∂x3)w31 + (∂E/∂x4)w41 ≈ −0.013770`. Use the unrounded derivatives from steps 8 and 9.
17. `∂E/∂y2 = (∂E/∂x3)w32 + (∂E/∂x4)w42 ≈ 0.020249`, again from the unrounded derivatives.

The complete table for this one training case:

| unit | total input `x` | output `y` | `∂E/∂y` | `∂E/∂x` |
| --- | --- | --- | --- | --- |
| 1 (input) | — | 1 | −0.013770 | — |
| 2 (input) | — | 0 | +0.020249 | — |
| 3 (hidden) | 0.6 | 0.645656 | −0.077134 | −0.017647 |
| 4 (hidden) | −0.1 | 0.475021 | +0.066115 | +0.016488 |
| 5 (output) | 0.216947 | 0.554025 | −0.445975 | −0.110192 |

| weight | `w31` | `w32` | `b3` | `w41` | `w42` | `b4` | `w53` | `w54` | `b5` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `∂E/∂w` | −0.017647 | 0 | −0.017647 | +0.016488 | 0 | +0.016488 | −0.071146 | −0.052344 | −0.110192 |

Check the signs by reasoning: the output is too low (0.554 against 1). A negative derivative means "increase this weight to lower the error". `w53` multiplies the positive hidden output `y3`, so increasing it raises `x5` and then `y5`, regardless of the weight's own sign: negative derivative, correct. In symbols, `∂y5/∂w53 = y5(1 − y5)y3 > 0`. Increasing the negative weight `w54` also raises the output, since its multiplier `y4` is positive. Raising `w41` makes unit 4 more active, and unit 4 pushes the output down through `w54 = −0.6`: positive derivative, correct.

**From scalar sums to matrix products.** A transpose swaps row and column indices: `(Xᵀ)ᵢₙ = Xₙᵢ`. For `N` cases, `I` inputs and `J` hidden units, `X` has shape `(N,I)`, `H` and `D` have shape `(N,J)`, `δ` has shape `(N,1)` and `W₂` has shape `(J,1)`.

1. `(XᵀD)ᵢⱼ = Σₙ (Xᵀ)ᵢₙ Dₙⱼ = Σₙ Xₙᵢ Dₙⱼ = ∂E/∂W₁ᵢⱼ`. The shared axis is the case index; the result has shape `(I,J)`.
2. `(Hᵀδ)ⱼ₁ = Σₙ Hₙⱼ δₙ₁ = ∂E/∂W₂ⱼ₁`. Again sum over cases, leaving shape `(J,1)`.
3. `(δW₂ᵀ)ₙⱼ = Σₖ δₙₖ W₂ⱼₖ = δₙ₁ W₂ⱼ₁`: there is only one output, so the sum over `k` has one term. The result has shape `(N,J)`. Multiply each entry by `Hₙⱼ(1 − Hₙⱼ)` to obtain `D`.
4. Say it aloud: “transpose the activations to sum over cases for weight gradients; transpose the output weights to send each case's derivative back to each hidden unit.” For the six-bit task `(N,I,J) = (64,6,2)`; for XOR it is `(4,2,2)`.

**In Python, line by line.** The same seventeen steps, in the letter's names.

<!-- run:DOC04-13 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
y1, y2, d = 1.0, 0.0, 1.0
w = dict(w31=0.5, w32=-0.4, b3=0.1, w41=-0.3, w42=0.8, b4=0.2, w53=0.7, w54=-0.6, b5=0.05)

# forward pass, equations (1) and (2)
x3 = y1 * w["w31"] + y2 * w["w32"] + w["b3"]; y3 = sig(x3)
x4 = y1 * w["w41"] + y2 * w["w42"] + w["b4"]; y4 = sig(x4)
x5 = y3 * w["w53"] + y4 * w["w54"] + w["b5"]; y5 = sig(x5)

# backward pass
dy5 = y5 - d                                  # (4)
dx5 = dy5 * y5 * (1 - y5)                     # (5)
dy3, dy4 = dx5 * w["w53"], dx5 * w["w54"]     # (7), one unit above each
dx3, dx4 = dy3 * y3 * (1 - y3), dy4 * y4 * (1 - y4)   # (5)
dy1 = dx3 * w["w31"] + dx4 * w["w41"]         # (7), two units above
dy2 = dx3 * w["w32"] + dx4 * w["w42"]
grad = dict(w31=dx3 * y1, w32=dx3 * y2, b3=dx3,     # (6)
            w41=dx4 * y1, w42=dx4 * y2, b4=dx4,
            w53=dx5 * y3, w54=dx5 * y4, b5=dx5)

print("unit   total input    output     dE/dy      dE/dx")
print(f"1      {'-':>10}  {y1:9.6f}  {dy1:+.6f}")
print(f"2      {'-':>10}  {y2:9.6f}  {dy2:+.6f}")
for name, x, y, dy, dx in (("3", x3, y3, dy3, dx3), ("4", x4, y4, dy4, dx4), ("5", x5, y5, dy5, dx5)):
    print(f"{name}      {x:+10.6f}  {y:9.6f}  {dy:+.6f}  {dx:+.6f}")
print("weight derivatives:", {k: round(v, 6) for k, v in grad.items()})
```

<!-- out:DOC04-13 -->
```text
unit   total input    output     dE/dy      dE/dx
1               -   1.000000  -0.013770
2               -   0.000000  +0.020249
3       +0.600000   0.645656  -0.077134  -0.017647
4       -0.100000   0.475021  +0.066115  +0.016488
5       +0.216947   0.554025  -0.445975  -0.110192
weight derivatives: {'w31': -0.017647, 'w32': -0.0, 'b3': -0.017647, 'w41': 0.016488, 'w42': 0.0, 'b4': 0.016488, 'w53': -0.071146, 'w54': -0.052344, 'b5': -0.110192}
```

- Lines 8 to 10: the forward pass, storing every `x` and `y`.
- Lines 13 and 14: the seed, equations (4) and (5).
- Line 15: equation (7) for the hidden units, with the **current** `w53` and `w54`.
- Line 16: equation (5) for the hidden units.
- Lines 17 and 18: equation (7) down to the inputs, two terms each.
- Lines 19 to 21: equation (6) for all nine parameters; a bias's "`y_i`" is 1.
- `w32` prints as `-0.0`: its negative `dx3` times `0.0` gives a negative signed zero. `w42` prints as `0.0`: its positive `dx4` times `0.0` gives a positive signed zero. Both compare equal to `0.0`.

**Check 1: a finite difference of every weight.** Change one weight by `±h`, recompute the error with the forward pass only, and divide the change by `2h`. This uses no derivative formula at all.

<!-- run:DOC04-14 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
NAMES = ("w31", "w32", "b3", "w41", "w42", "b4", "w53", "w54", "b5")
start = dict(w31=0.5, w32=-0.4, b3=0.1, w41=-0.3, w42=0.8, b4=0.2, w53=0.7, w54=-0.6, b5=0.05)


def error(w, y1=1.0, y2=0.0, d=1.0):
    y3 = sig(y1 * w["w31"] + y2 * w["w32"] + w["b3"])
    y4 = sig(y1 * w["w41"] + y2 * w["w42"] + w["b4"])
    y5 = sig(y3 * w["w53"] + y4 * w["w54"] + w["b5"])
    return 0.5 * (y5 - d) ** 2


backprop = dict(w31=-0.01764714819437797, w32=0.0, b3=-0.01764714819437797,
                w41=0.016487558990553458, w42=0.0, b4=0.016487558990553458,
                w53=-0.07114621241804499, w54=-0.0523435321621357, b5=-0.1101920816570854)
h = 1e-6
worst = 0.0
for name in NAMES:
    up, down = dict(start), dict(start)
    up[name] += h
    down[name] -= h
    centred = (error(up) - error(down)) / (2 * h)
    worst = max(worst, abs(centred - backprop[name]))
    print(f"{name}: centred {centred:+.9f}   backprop {backprop[name]:+.9f}")
print(f"largest gap over all 9 parameters: {worst:.1e}")
```

<!-- out:DOC04-14 -->
```text
w31: centred -0.017647148   backprop -0.017647148
w32: centred +0.000000000   backprop +0.000000000
b3: centred -0.017647148   backprop -0.017647148
w41: centred +0.016487559   backprop +0.016487559
w42: centred +0.000000000   backprop +0.000000000
b4: centred +0.016487559   backprop +0.016487559
w53: centred -0.071146212   backprop -0.071146212
w54: centred -0.052343532   backprop -0.052343532
b5: centred -0.110192082   backprop -0.110192082
largest gap over all 9 parameters: 1.7e-11
```

- Lines 8 to 12: the error as a function of the nine parameters; forward pass only.
- Lines 15 to 17: the backward-pass values from DOC04-13, at full precision (copied, so this snippet stands alone).
- Lines 21 to 24: two copies of the weights, one nudged up and one down, and the centred difference.
- The largest gap is 1.7e-11: the size expected from a centred difference with `h = 1e-6` (truncation error about `h²` times a third derivative, plus rounding about `1e-16/h`). Agreement to 9 printed digits is strong evidence; it is not a proof (prereq [lesson 063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md)).

**Check 2: PyTorch's automatic differentiation, digit by digit.** `torch.autograd` records the forward operations and runs reverse mode automatically. In float64 it should agree with the hand formulas to about 16 significant digits.

<!-- run:DOC04-15 -->
```python
import torch

torch.set_default_dtype(torch.float64)
w = {k: torch.tensor(v, requires_grad=True) for k, v in
     dict(w31=0.5, w32=-0.4, b3=0.1, w41=-0.3, w42=0.8, b4=0.2, w53=0.7, w54=-0.6, b5=0.05).items()}
y1, y2, d = torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)

y3 = torch.sigmoid(y1 * w["w31"] + y2 * w["w32"] + w["b3"])
y4 = torch.sigmoid(y1 * w["w41"] + y2 * w["w42"] + w["b4"])
y5 = torch.sigmoid(y3 * w["w53"] + y4 * w["w54"] + w["b5"])
E = 0.5 * (y5 - d) ** 2
E.backward()

manual = dict(w31=-0.01764714819437797, w32=0.0, b3=-0.01764714819437797,
              w41=0.016487558990553458, w42=0.0, b4=0.016487558990553458,
              w53=-0.07114621241804499, w54=-0.0523435321621357, b5=-0.1101920816570854)
print(f"E = {E.item():.17g}")
for k in w:
    auto = w[k].grad.item()
    print(f"{k}: autograd {auto:+.17f}   hand formula {manual[k]:+.17f}   difference {auto - manual[k]:+.1e}")
```

<!-- out:DOC04-15 -->
```text
E = 0.09944684905632778
w31: autograd -0.01764714819437797   hand formula -0.01764714819437797   difference +0.0e+00
w32: autograd -0.00000000000000000   hand formula +0.00000000000000000   difference -0.0e+00
b3: autograd -0.01764714819437797   hand formula -0.01764714819437797   difference +0.0e+00
w41: autograd +0.01648755899055346   hand formula +0.01648755899055346   difference +0.0e+00
w42: autograd +0.00000000000000000   hand formula +0.00000000000000000   difference +0.0e+00
b4: autograd +0.01648755899055346   hand formula +0.01648755899055346   difference +0.0e+00
w53: autograd -0.07114621241804499   hand formula -0.07114621241804499   difference +0.0e+00
w54: autograd -0.05234353216213570   hand formula -0.05234353216213570   difference +0.0e+00
b5: autograd -0.11019208165708540   hand formula -0.11019208165708540   difference +0.0e+00
```

- Line 3: float64, the same precision as Python floats, so a digit-by-digit comparison is meaningful.
- Lines 4 and 5: each parameter is a 0-dimensional tensor with `requires_grad=True`, so PyTorch records every operation that uses it.
- Lines 8 to 11: the same forward pass with `torch.sigmoid`. Line 12: `E.backward()` runs reverse mode and fills `w[k].grad` with `∂E/∂w`.
- Lines 14 to 16: the hand-formula values from DOC04-13.
- Every difference is exactly 0: all 17 printed digits agree. (`-0.0` against `+0.0` for `w32` is a signed zero; the two compare equal.) PyTorch computes the sigmoid's slope as `y(1 − y)` from the stored output too, so here the two routes do the same floating-point operations in the same order. Exact agreement is therefore expected for this tiny graph; on larger graphs, a different order of additions can change the last bit.

**Check 3: the tutorial's zero-parameter control, on the six-bit network.** With every parameter 0, the tutorial predicts the flat gradient "14 leading zeros, then `3,3,6`". Predict first, then run.

<!-- run:DOC04-16 -->
```python
import numpy as np
from itertools import product

X = np.array(list(product((0, 1), repeat=6)), dtype=float)      # (64, 6)
Y = np.array([[float(np.all(r == r[::-1]))] for r in X])          # (64, 1)
W1, b1, W2, b2 = np.zeros((6, 2)), np.zeros(2), np.zeros((2, 1)), np.zeros(1)

H = 1 / (1 + np.exp(-(X @ W1 + b1)))           # (64, 2), all 0.5
P = 1 / (1 + np.exp(-(H @ W2 + b2)))           # (64, 1), all 0.5
delta = (P - Y) * P * (1 - P)                  # (64, 1): -0.125 or +0.125
D = (delta @ W2.T) * H * (1 - H)               # (64, 2): all 0 because W2 = 0
g = np.concatenate([(X.T @ D).ravel(), D.sum(0), (H.T @ delta).ravel(), delta.sum(0)])
print("E =", 0.5 * ((P - Y) ** 2).sum(), "  delta values:", sorted(set(delta.ravel().tolist())))
print("flat gradient:", g)
v = -0.1 * g
print("first update (zero velocity), last three coordinates:", (np.zeros(17) + v)[-3:])
```

<!-- out:DOC04-16 -->
```text
E = 8.0   delta values: [-0.125, 0.125]
flat gradient: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 3. 3. 6.]
first update (zero velocity), last three coordinates: [-0.3 -0.3 -0.6]
```

- Lines 4 and 5: the 64 inputs and their labels, as in DOC04-02.
- Lines 8 and 9: every total input is 0, so every output is 0.5.
- Line 10: `δ = (0.5 − 1)(0.25) = −0.125` for the 8 symmetric cases and `+0.125` for the 56 others.
- Line 11: the tutorial's `D = (δW₂ᵀ) ⊙ H ⊙ (1 − H)`; every entry is 0 because `W₂ = 0` (equation (7) multiplies by the weight above).
- Line 12: the four blocks in the tutorial's flat order. `H.T @ delta` sums `0.5 · δ` over 64 cases: `0.5 × (8 × (−0.125) + 56 × 0.125) = 0.5 × 6 = 3` for each output weight. `delta.sum(0) = 6` for the output bias.
- Line 15: `v = −0.1 g`, so the output weights become `−0.3, −0.3` and the output bias `−0.6`, as the tutorial states.

**Picture.** The same network as in section 3: the boxed numbers beside each unit are its `∂E/∂y` and `∂E/∂x`, and they are read from top to bottom.

![The 2-2-1 network with the hand case's forward values (x, y) and backward values (dE/dy, dE/dx) beside each unit, and each weight's derivative on its arrow.](../../figures/DOC04_network_221.png)

Follow one path: start at unit 5's `∂E/∂x ≈ −0.110192`; multiply by `w53 = 0.7` to reach unit 3's `∂E/∂y ≈ −0.077134`; multiply by unit 3's slope 0.228784 to reach its `∂E/∂x ≈ −0.017647`; multiply by `y1 = 1` to get `∂E/∂w31`.

**Common mistake.** Updating the output weights before computing the hidden derivatives. Then equation (7) uses the new `w53`, not the one that produced the error.

<!-- run:DOC04-17 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
y3 = sig(0.6)
dx5 = -0.1101920816570854
w53 = 0.7
right = dx5 * w53 * y3 * (1 - y3)
w53_updated = w53 - 0.1 * dx5 * y3               # update applied too early
wrong = dx5 * w53_updated * y3 * (1 - y3)
print(f"dE/dx3 with the current w53: {right:+.9f}")
print(f"dE/dx3 with the updated w53: {wrong:+.9f}   (relative error {abs(wrong - right) / abs(right):.2%})")
```

<!-- out:DOC04-17 -->
```text
dE/dx3 with the current w53: -0.017647148
dE/dx3 with the updated w53: -0.017826509   (relative error 1.02%)
```

The error is about 1 % here and is invisible in a training curve. How to notice it: the finite-difference check of DOC04-14 compares against `E` at fixed weights and fails. The repair: compute every derivative first, at one fixed set of weights, and only then change any weight (the tutorial's "compute a full candidate next state ... then commit it").

**Why a researcher cares.** Equations (6) and (7) are the whole of back-propagation; every framework (PyTorch's autograd, JAX, TensorFlow) is a general machine for applying them to any graph of operations. Writing them out once by hand for a small network, and checking them with finite differences and an automatic tool, is the way to trust both: the main tutorial's [chapter 15](../../../tutorial/15_backprop_by_hand.md) does exactly this for every layer of a Transformer, and prereq [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) explains why reverse order costs only a small multiple of the forward pass.

## 7. A sweep, a sum and a learning rate are different objects

A **sweep** means evaluating all 64 cases at one current parameter vector, summing their gradients, then committing one update. It is not 64 sequential parameter updates. If parameters change after each example, later gradients are evaluated elsewhere and the trajectory generally differs. Vectorizing the 64-row calculation changes its execution form, not this semantic rule.

Let `g_sum=∇E` and `g_mean=g_sum/64` for mean half squared error. Plain gradient descent using `-.1 g_sum` has the same parameter change as `-6.4 g_mean`. Keeping .1 while replacing the sum with a mean makes the gradient contribution 64 times smaller. This conversion also preserves our momentum recurrence when velocities start equal and the only change is that exact objective scaling; prove it by induction over updates. Do not transfer it to an optimizer with additional nonlinear transformations without rechecking its recurrence.

The interactive momentum panel keeps this denominator visible. A simple fixture with 64 cases and mean gradient 2 has sum gradient 128. Starting at `θ=10,v=0`, sum/.1 gives `v_next=-12.8, θ_next=-2.8`; mean/.1 gives `v_next=-.2, θ_next=9.8`; mean/6.4 reproduces the sum/.1 update. The fixture illustrates units and scaling, not the six-bit model's actual gradient at those coordinates.

The course's fixed-parameter weighted-batch identity still applies. If a 64-case sum is partitioned into batches, add their sum gradients at the same current parameters. If using batch means, multiply each mean gradient by its actual batch size before adding. Updating between batches generally loses equality with the one-sweep trajectory. A short batch is not entitled to the nominal batch-capacity denominator.

### Step by step: one sweep, the accumulated gradient and equation (8)

This part accumulates the derivative of one weight over the four XOR cases by hand, applies the letter's plain update (equation (8)) once, and then shows in Python that updating after every case, or using a mean with the same `ε`, gives different numbers.

**The paper's words.** Page 535: "One way of using ∂E/∂w is to change the weights after every input-output case. This has the advantage that no separate memory is required for the derivatives. An alternative scheme, which we used in the research reported here, is to accumulate ∂E/∂w over all the input-output cases before changing the weights. The simplest version of gradient descent is to change each weight by an amount proportional to the accumulated ∂E/∂w"

```text
Δw = −ε ∂E/∂w          (8)
```

**Say it aloud.**

- Equation (8): "delta w equals minus epsilon times partial E by partial w": "change each weight by a small multiple of its accumulated derivative, in the downhill direction."
- `ε` ("epsilon"): "the learning rate", 0.1 in Figure 1. The tutorial calls it `η` ("eta").
- "Accumulate": "add up the per-case derivatives at the same weights, for all cases, before any weight changes."
- "Sweep": "one pass through all cases, then one update."

**How to think about it.**

1. Equation (3) sums over cases, so its derivative is the sum of per-case derivatives (the derivative of a sum is the sum of the derivatives). Accumulating is not an approximation; it is exactly `∂E/∂w` for the whole set.
2. All four per-case derivatives must be computed at the same weights. If the weights change after case 1, the derivative of case 2 is the derivative of a different function at a different point.
3. The minus sign: a positive derivative means "increasing w increases E", so w must decrease.
4. Sum or mean is a choice of units. `ε` with the sum gives the same step as `nε` with the mean, where `n` is the number of cases (4 for XOR, 64 for the six-bit task). Changing one without the other changes the algorithm.

**By hand, every step.** The derivative of `w53` from each XOR case at the starting weights (each by equation (6), `∂E/∂x5 · y3`; the third row is the hand case of section 6):

| case `(y1, y2)` | `d` | `y3` | `y5` | `∂E/∂x5` | `∂E/∂w53` |
| --- | --- | --- | --- | --- | --- |
| (0, 0) | 0 | 0.524979 | 0.521882 | +0.130221 | +0.068363 |
| (0, 1) | 1 | 0.425557 | 0.477329 | −0.130399 | −0.055492 |
| (1, 0) | 1 | 0.645656 | 0.554025 | −0.110192 | −0.071146 |
| (1, 1) | 0 | 0.549834 | 0.508492 | +0.127086 | +0.069876 |

1. Running sum after case 1: `+0.068363`.
2. After case 2: `0.068363 − 0.055492 ≈ 0.012871`.
3. After case 3: `0.012871 − 0.071146 ≈ −0.058275`.
4. After case 4: `−0.058275 + 0.069876 ≈ 0.011601`. This is `∂E/∂w53` for the whole set.
5. Equation (8) with `ε = 0.1`: `Δw53 ≈ −0.1 × 0.011601 ≈ −0.0011601`.
6. New weight: `0.7 − 0.0011601 ≈ 0.6988399`, printed `0.698840`.
7. Note the cancellation: the four contributions are each about 0.06 to 0.07 in size, but their sum is only 0.0116. Cases pull in opposite directions; the update follows their net pull. The XOR task is hard for exactly this reason: at the start, every weight is pulled both ways.
8. With the mean instead of the sum: `0.011601 / 4 ≈ 0.0029003`; with the same `ε = 0.1`, the step is `−0.00029`, four times smaller. To match, use `ε = 0.4` with the mean.

**In Python, line by line.**

<!-- run:DOC04-18 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
W1 = np.array([[0.5, -0.3], [-0.4, 0.8]]); b1 = np.array([0.1, 0.2])
W2 = np.array([0.7, -0.6]); b2 = 0.05


def sweep_gradient(W1, b1, W2, b2):
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))          # (4,2) hidden outputs
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))          # (4,)  outputs
    dx5 = (y - d) * y * (1 - y)                   # (4,)  equations (4), (5)
    dxh = np.outer(dx5, W2) * H * (1 - H)         # (4,2) equations (7), (5)
    return X.T @ dxh, dxh.sum(0), H.T @ dx5, dx5.sum(), H, dx5, 0.5 * ((y - d) ** 2).sum()


gW1, gb1, gW2, gb2, H, dx5, E = sweep_gradient(W1, b1, W2, b2)
np.set_printoptions(precision=6, suppress=True)
print("per-case contributions to dE/dw53:", dx5 * H[:, 0])
print(f"accumulated dE/dw53 = {gW2[0]:.6f}   E before = {E:.6f}")
eps = 0.1
W1n, b1n, W2n, b2n = W1 - eps * gW1, b1 - eps * gb1, W2 - eps * gW2, b2 - eps * gb2   # equation (8)
print("accumulated gradient (W1, b1, W2, b2):", gW1.ravel(), gb1, gW2, round(gb2, 6))
print(f"w53: {W2[0]} -> {W2n[0]:.6f}")
print(f"E after one sweep = {sweep_gradient(W1n, b1n, W2n, b2n)[-1]:.6f}")
```

<!-- out:DOC04-18 -->
```text
per-case contributions to dE/dw53: [ 0.068363 -0.055492 -0.071146  0.069876]
accumulated dE/dw53 = 0.011601   E before = 0.501502
accumulated gradient (W1, b1, W2, b2): [ 0.004372 -0.000418 -0.000295 -0.001523] [ 0.00479  -0.004375] [0.011601 0.008844] 0.016716
w53: 0.7 -> 0.698840
E after one sweep = 0.501447
```

- Line 13: this snippet stores `dx5` with shape `(4,)` and `W2` with shape `(2,)`, whereas DOC04-16 used columns of shapes `(4,1)` and `(2,1)`. `np.outer(dx5, W2)` builds a `(4,2)` table with entry `dx5[n] * W2[j]`. It equals `dx5[:, None] @ W2[None, :]`: add a column axis to the first vector and a row axis to the second. Say it aloud: “pair every case's output derivative with every outgoing hidden weight.” The following `* H * (1 - H)` applies the sigmoid slope entry by entry.


- Lines 9 to 14: one sweep at fixed weights. `X.T @ dxh` sums `y_i · ∂E/∂x_j` over the four cases, which is equation (6) accumulated; `.sum(0)` accumulates the bias derivatives.
- Line 19: the four per-case contributions of the table, `∂E/∂x5 · y3` for each case.
- Line 22: equation (8) for all nine parameters at once, using the derivatives computed at the old weights.
- Line 25: the error at the new weights is lower, by about 0.00005: a correct but tiny first step.

Now the two variants that the tutorial warns about. Predict first: after one pass through the four cases, which variant gives the same `w53` as the sweep?

<!-- run:DOC04-19 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
start = (np.array([[0.5, -0.3], [-0.4, 0.8]]), np.array([0.1, 0.2]), np.array([0.7, -0.6]), 0.05)


def grads(params, rows):
    W1, b1, W2, b2 = params
    H = 1 / (1 + np.exp(-(X[rows] @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d[rows]) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return X[rows].T @ dxh, dxh.sum(0), H.T @ dx5, dx5.sum()


def step(params, g, eps):
    return tuple(p - eps * gi for p, gi in zip(params, g))


all_rows = [0, 1, 2, 3]
sweep = step(start, grads(start, all_rows), 0.1)
per_case = start
for r in all_rows:
    per_case = step(per_case, grads(per_case, [r]), 0.1)
mean_g = tuple(gi / 4 for gi in grads(start, all_rows))
mean_same_eps = step(start, mean_g, 0.1)
mean_scaled = step(start, mean_g, 0.4)
for name, p in (("sweep, sum, eps 0.1", sweep), ("per case, eps 0.1", per_case),
                ("sweep, mean, eps 0.1", mean_same_eps), ("sweep, mean, eps 0.4", mean_scaled)):
    print(f"{name:22s} w53 = {p[2][0]:.9f}   w31 = {p[0][0, 0]:.9f}")
```

<!-- out:DOC04-19 -->
```text
sweep, sum, eps 0.1    w53 = 0.698839897   w31 = 0.499562797
per case, eps 0.1      w53 = 0.698794529   w31 = 0.499520012
sweep, mean, eps 0.1   w53 = 0.699709974   w31 = 0.499890699
sweep, mean, eps 0.4   w53 = 0.698839897   w31 = 0.499562797
```

- Lines 8 to 14: the gradient over a chosen list of rows (cases), at given parameters.
- Line 22: one sweep with the sum (the letter's scheme).
- Lines 23 to 25: four updates, one after each case; each gradient is computed at the parameters left by the previous case.
- Lines 26 to 28: the mean gradient with `ε = 0.1` and with `ε = 0.4 = 4 × 0.1`.
- Only the scaled mean reproduces the sweep exactly (to the printed digits; the last bit can differ by rounding). Per-case updating is close after one pass but not equal, and the gap grows over many passes.

**Picture.** The four per-case pulls on `w53` and their sum, as numbers on one line (from the table):

```text
case (0,0)  +0.068363  |=======>
case (0,1)  -0.055492  <=====|
case (1,0)  -0.071146  <=======|
case (1,1)  +0.069876  |=======>
sum         +0.011601  |=>          step Δw53 = -0.1 × 0.011601 = -0.001160
```

Each arrow is one case's derivative; the update follows only their small net sum, in the opposite direction.

**Common mistake.** Overwriting the accumulator instead of adding to it, so that only the last case counts.

<!-- run:DOC04-20 -->
```python
contributions = [0.068363, -0.055492, -0.071146, 0.069876]   # dE/dw53 per case
total = 0.0
for c in contributions:
    total += c
last_only = 0.0
for c in contributions:
    last_only = c                                                # bug: = instead of +=
print(f"accumulated {total:+.6f}   overwritten {last_only:+.6f}")
```

<!-- out:DOC04-20 -->
```text
accumulated +0.011601   overwritten +0.069876
```

The overwritten value is six times too large here and computed from one case. How to notice it: compare the accumulated gradient against a finite difference of the **total** error `E` (the tutorial's "replacing a running sum with the last contribution loses 63 routes"). The repair: start the accumulator at 0 and use `+=`, or use a matrix product such as `H.T @ dx5`, which sums over cases by construction.

**Why a researcher cares.** Modern training sits between the letter's two schemes: a minibatch is a small sweep over a subset, and its gradient is usually a mean, so the learning rate is tied to the batch size. Papers that change the batch size and not the learning rate (or the reverse) have changed the algorithm. The tutorial's section 7 states the exact conversion; prereq [neural-network chapter 07](../../research/neural_networks/07_minibatches_and_held_out_evaluation.md) treats minibatches.

## 8. Momentum is an explicit recurrence with owned state

Our update is

`v_s = α v_(s-1) - η g_sum(θ_(s-1))`,

`θ_s = θ_(s-1) + v_s`,

with `α=.9`, `η=.1`, and `v_0=0`. Here `s` counts committed sweeps, `v` is a 17-coordinate **velocity** (the stored parameter increment), and `g_sum` is the current gradient. The notation “previous” refers to saved state, not to recomputing an old gradient from new parameters.

A velocity accumulates geometrically weighted past gradient contributions. Expanding the recurrence at zero initial velocity gives `v_s=-ηΣ_{k=1}^s α^(s-k)g_k`, where each `g_k` is evaluated at that step's prior parameters. When `α=0`, the update is ordinary gradient descent. When a current gradient is zero but velocity is nonzero, the next velocity is `αv`, so parameters still move. Momentum is not Adam: there is no squared-gradient accumulator or bias-corrected moment estimate here.

**Worked two-step scalar fixture.** Start at `θ=1,v=0`, let gradients be 2 and -1, and keep `.1/.9`. First velocity is `-.2` and first parameter `.8`. Second velocity is `.9(-.2)-.1(-1)=-.08`; second parameter is `.72`. Substituting the previous gradient into the momentum term instead of the previous velocity would give `.9·2+.1=1.9` at the second step, a completely different recurrence.

```python
position, velocity = 1.0, 0.0
for gradient in (2.0, -1.0):
    velocity = 0.9 * velocity - 0.1 * gradient
    position = position + velocity
    print(f"{position:.6f} {velocity:.6f}")
```

Expected lines are `0.800000 -0.200000` and `0.720000 -0.080000`. Read the state transition before reading the decimal output. This fixture does not claim the gradients came from a fixed scalar objective; it isolates the declared recurrence.

Compute a full candidate next state from current owned arrays, check finite values and shapes, then commit it. Mutating a caller's parameter array through an alias obscures what was the “previous” state. A JSON checkpoint must include parameters, velocity, committed sweep count, objective/algorithm configuration and a binding to the enumerated data/order. This experiment has no random minibatch sampler after initialization, so continuing it does not need a shuffle-generator state. The initialization seed is provenance; reconstructing only that seed does not recover an arbitrary interior parameter/velocity state.

A restored checkpoint must use the same flat interpretation and fixed future budget. Resetting velocity while preserving parameters changes the next increment by `αv_old`. Exact suffix equality tests state continuity in the recorded runtime; it is not a filesystem crash-durability guarantee or proof of bitwise reproducibility on every platform.

### Step by step: the momentum update, equation (9), with and without α

This part applies the letter's momentum update to one weight for two sweeps by hand, with `α = 0.9` and with `α = 0`, and then trains the 2-2-1 network on XOR both ways to see what the extra term buys over many sweeps.

**The paper's words.** Page 535: "It can be significantly improved, without sacrificing the simplicity and locality, by using an acceleration method in which the current gradient is used to modify the velocity of the point in weight space instead of its position"

```text
Δw(t) = −ε ∂E/∂w(t) + α Δw(t−1)      (9)
```

"where t is incremented by 1 for each sweep through the whole set of input-output cases, and α is an exponential decay factor between 0 and 1 that determines the relative contribution of the current gradient and earlier gradients to the weight change."

**Say it aloud.**

- Equation (9): "delta w of t equals minus epsilon times partial E by partial w at t, plus alpha times delta w of t minus one": "this sweep's weight change is the downhill step for the current gradient, plus a fraction alpha of the previous sweep's weight change."
- `α` ("alpha"): "the momentum factor", 0.9 in Figure 1. With `α = 0`, equation (9) is equation (8).
- "Velocity": the tutorial's `v`, which is the letter's `Δw`: "the most recent weight change, kept between sweeps."
- Tutorial form: `v_s = α v_(s−1) − η g_sum(θ_(s−1))`, `θ_s = θ_(s−1) + v_s`: "v s equals alpha times v of s minus one, minus eta times the summed gradient at the previous parameters; then theta s equals theta of s minus one plus v s."

**How to think about it.**

1. What is new compared with equation (8)? One stored number per weight, the previous change `Δw(t−1)`. The update now has memory.
2. Why does it help? When successive gradients point the same way, the changes add up: with constant gradient `g`, the change approaches `−εg/(1 − α) = −10εg` for `α = 0.9`, ten times the plain step. When gradients alternate in sign, the stored change partly cancels them, which damps oscillation.
3. What does the first sweep look like? `Δw(0) = 0`, so the first change equals the plain step. The two methods first differ at sweep 2.
4. What is the state that must be saved to resume? The weights **and** the previous changes. Losing the velocity changes the next step by `α Δw(t−1)` (tutorial section 8).
5. What does momentum not do? It does not compute second derivatives, and it is not Adam. The letter says plain gradient descent "does not converge as rapidly as methods which make use of the second derivatives, but it is much simpler".

The constant-gradient limit follows from a geometric sum. Starting with `v₀ = 0`, the recurrence gives `v₁ = −εg`, `v₂ = −εg(1 + α)`, and `v₃ = −εg(1 + α + α²)`. After `s` sweeps,

`v_s = −εg Σ_(k=0)^(s−1) α^k = −εg(1 − α^s)/(1 − α)`.

To get the fraction, multiply the sum by `1 − α`; adjacent powers cancel, leaving `1 − α^s`. If `|α| < 1`, then `α^s → 0`, so `v_s → −εg/(1 − α)`. At `α = 0.9`, `1 − α = 0.1`, giving `−10εg`. This limit assumes a constant gradient; training changes it.

**By hand, every step.** Weight `w53` on the XOR set, starting weights, `ε = 0.1`. The accumulated gradients are 0.011601 at sweep 1 (section 7) and 0.011189 at sweep 2 (computed at the weights after sweep 1, which are the same for both methods, because the first changes are equal).

Sweep 1, both methods:

1. `Δw53(1) ≈ −0.1 × 0.011601 + α × 0 ≈ −0.0011601`.
2. `w53 ≈ 0.7 − 0.0011601 ≈ 0.698840`.

Sweep 2 without momentum (`α = 0`):

3. `Δw53(2) ≈ −0.1 × 0.011189 ≈ −0.0011189`.
4. `w53 ≈ 0.698840 − 0.0011189 ≈ 0.697721`.

Sweep 2 with momentum (`α = 0.9`):

5. Current-gradient part: `−0.1 × 0.011189 ≈ −0.0011189`.
6. Momentum part: `0.9 × (−0.0011601) ≈ −0.0010441`.
7. `Δw53(2) ≈ −0.0011189 − 0.0010441 ≈ −0.0021630`.
8. `w53 ≈ 0.698840 − 0.0021630 ≈ 0.696677`.
9. The momentum step is almost twice the plain one, because both gradients had the same sign.

**In Python, line by line.**

<!-- run:DOC04-21 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])


def gradient(theta):
    W1, b1, W2, b2 = theta[:4].reshape(2, 2), theta[4:6], theta[6:8], theta[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])


start = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])
for alpha in (0.0, 0.9):
    theta, velocity = start.copy(), np.zeros(9)
    for t in (1, 2, 3):
        g = gradient(theta)                         # at the current weights
        velocity = -0.1 * g + alpha * velocity      # equation (9)
        theta = theta + velocity
        print(f"alpha={alpha}  sweep {t}: dE/dw53={g[6]:.6f}  dw53={velocity[6]:+.7f}  w53={theta[6]:.6f}")
```

<!-- out:DOC04-21 -->
```text
alpha=0.0  sweep 1: dE/dw53=0.011601  dw53=-0.0011601  w53=0.698840
alpha=0.0  sweep 2: dE/dw53=0.011189  dw53=-0.0011189  w53=0.697721
alpha=0.0  sweep 3: dE/dw53=0.010795  dw53=-0.0010795  w53=0.696641
alpha=0.9  sweep 1: dE/dw53=0.011601  dw53=-0.0011601  w53=0.698840
alpha=0.9  sweep 2: dE/dw53=0.011189  dw53=-0.0021630  w53=0.696677
alpha=0.9  sweep 3: dE/dw53=0.010425  dw53=-0.0029892  w53=0.693688
```

- Line 8: the flat vector of section 3 cut back into `W1`, `b1`, `W2`, `b2`. Index 6 is `w53`.
- Line 20: the gradient at the current weights, before any change in this sweep.
- Line 21: equation (9). With `alpha = 0.0` the second term is 0 and this is equation (8).
- Line 22: the tutorial's `θ_s = θ_(s−1) + v_s`.
- Sweeps 1 and 2 repeat the hand steps. At sweep 3 the gradients differ as well (0.010795 against 0.010425), because the weights now differ.

**Many sweeps.** The same network and constants (`ε = 0.1`, the letter's value), trained on XOR for 6,000 sweeps with `α = 0.9` and with `α = 0`. Predict first: how many times faster, roughly, should momentum reach a low error if the gradient keeps one direction for long stretches?

<!-- run:DOC04-22 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])


def error_and_gradient(theta):
    W1, b1, W2, b2 = theta[:4].reshape(2, 2), theta[4:6], theta[6:8], theta[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    g = np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])
    return 0.5 * ((y - d) ** 2).sum(), g, y


start = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])
for alpha in (0.9, 0.0):
    theta, velocity, errors = start.copy(), np.zeros(9), []
    for t in range(6000):
        E, g, _ = error_and_gradient(theta)
        errors.append(E)
        velocity = -0.1 * g + alpha * velocity
        theta = theta + velocity
    E, _, y = error_and_gradient(theta)
    first = next(t for t, e in enumerate(errors) if e < 0.05) if min(errors) < 0.05 else None
    print(f"alpha={alpha}: E after 0/500/1000/3000/6000 updates = "
          + " ".join(f"{e:.4f}" for e in (errors[0], errors[500], errors[1000], errors[3000], E))
          + f"   first completed-update count with E<0.05: {first}   outputs: {np.round(y, 3)}")
```

<!-- out:DOC04-22 -->
```text
alpha=0.9: E after 0/500/1000/3000/6000 updates = 0.5015 0.1628 0.0062 0.0011 0.0005   first completed-update count with E<0.05: 565   outputs: [0.015 0.985 0.982 0.014]
alpha=0.0: E after 0/500/1000/3000/6000 updates = 0.5015 0.4999 0.4991 0.4607 0.0252   first completed-update count with E<0.05: 5248   outputs: [0.115 0.885 0.883 0.1  ]
```

- Lines 18 to 24: the training loop. Each iteration is one sweep: one accumulated gradient at fixed weights, one update by equation (9).
- Line 26: the first completed-update count `k` with `E(θ_k) < 0.05`, or `None`. The loop stores `E(θ_0)` through `E(θ_5999)`; the final forward pass separately reports `E(θ_6000)`. A trace row numbered `k + 1` would call `E(θ_k)` its `loss_before`.
- With momentum, the error falls below 0.05 after 565 updates, and the outputs are near 0, 1, 1, 0. Without momentum, the error stays above 0.46 for 3,000 sweeps and first falls below 0.05 after 5,248 updates, about nine times as many (`5248/565 ≈ 9.3`); its outputs at sweep 6,000 are still only 0.1 and 0.9. That ratio is close to the `1/(1 − α) = 10` of point 2 above.
- Both runs spend their first few hundred sweeps on a plateau near `E = 0.5`, where all four outputs are near 0.5 and the per-case pulls cancel (section 7, step 7).

**Picture.** The error over sweeps for both runs:

![Error E(theta_k) against completed-update count k, with samples from 0 through 5999 and axis ticks up to 6000, for the 2-2-1 network on XOR. Solid line: with momentum alpha 0.9, a plateau near 0.5 then a fast drop below 0.05 after 565 updates. Dashed line: without momentum, a much longer plateau and a slower drop. A dotted horizontal line marks E = 0.05.](../../figures/DOC04_xor_loss.png)

Read the horizontal axis as "number of weight updates", because each sweep is one update. The two curves are the same algorithm except for the stored velocity.

**Common mistake.** Putting the previous **gradient** where equation (9) has the previous **change**. The tutorial's scalar fixture shows the difference in one step.

<!-- run:DOC04-23 -->
```python
right_theta, right_v = 1.0, 0.0
wrong_theta, prev_g = 1.0, 0.0
for g in (2.0, -1.0):
    right_v = -0.1 * g + 0.9 * right_v            # equation (9): previous change
    right_theta += right_v
    wrong_step = -0.1 * g + 0.9 * prev_g          # bug: previous gradient
    wrong_theta += wrong_step
    prev_g = g
    print(f"g={g:+.1f}  right: step {right_v:+.3f} theta {right_theta:.3f}   wrong: step {wrong_step:+.3f} theta {wrong_theta:.3f}")
```

<!-- out:DOC04-23 -->
```text
g=+2.0  right: step -0.200 theta 0.800   wrong: step -0.200 theta 0.800
g=-1.0  right: step -0.080 theta 0.720   wrong: step +1.900 theta 2.700
```

At the second step the right change is `−0.08` and the wrong one is `+1.9` (the tutorial's numbers), in the opposite direction and about 24 times larger. How to notice it: check a two-step scalar fixture by hand, as the tutorial does. The repair: store the change `Δw` (the velocity), not the gradient, and name the variable `velocity`.

**Why a researcher cares.** Equation (9) is the "heavy ball" form of momentum that is still the default for stochastic gradient descent in most libraries (PyTorch's `torch.optim.SGD(momentum=0.9)` with its default `dampening=0` stores `b_t = μ b_(t−1) + g_t` and steps by `−γ b_t`, so the learning rate multiplies the stored buffer rather than the gradient alone; with a constant learning rate `γ` the parameters are the same as equation (9) with `ε = γ`, `α = μ`). Knowing which form a codebase uses, and that its velocity is part of the training state, is needed to resume a run exactly or to compare optimizers fairly.

## 9. A supplied representation can be explained algebraically

Define mirrored differences `d₁=x₁-x₆`, `d₂=x₂-x₅`, `d₃=x₃-x₄`. Each belongs to {-1,0,1}; all three are zero exactly for symmetry. The rounded Figure 1 transcription used here has

`a₁=-1.1+14.2d₁-3.6d₂+7.2d₃`,

`a₂=-1.1-14.2d₁+3.6d₂-7.1d₃`,

`z=6.4-8.8h₁-8.8h₂`.

For a symmetric vector, both hidden preactivations are -1.1. Their activations are about .249740, giving output preactivation about 2.004578 and prediction about .881277. For a nonzero mirrored difference, the weighted signed combination tends to strongly activate one hidden route; the negative output weights then suppress the symmetry prediction. The two routes detect opposite directions of mismatch, rather than separately predicting a class.

The decimal transcription is rounded. In particular the third-pair magnitudes 7.2 and 7.1 differ: `a₁+a₂=-2.2+.1d₃`, not exactly -2.2. Do not simplify that discrepancy away when replaying the displayed network. “Complementary” is an interpretation of its two directions, not an assertion that the hidden activations always sum to one.

Reversing the six input bits negates all three differences and preserves the
required label. The rounded network's classifications also agree on reversed
pairs, but its output probabilities need not agree exactly: the unequal 7.2/7.1
coefficients prevent an exact swap of the two preactivations. Measure the values
rather than inferring probability symmetry from label symmetry. The interactive
panel prints both probabilities to expose that distinction.

Why use unequal pair weights? A signed sum can cancel even when individual differences are nonzero. Equal weights would give `d₁+d₂+d₃=0` for `(1,-1,0)`, a nonsymmetric input. The published rounded values separate this finite set of differences: among the 26 nonzero difference vectors, the smallest absolute value of `14.2d₁-3.6d₂+7.2d₃` is 3.4. This finite enumeration motivates the explanation; it is not a claim that the signed projection represents arbitrary longer strings without collisions.

An **intervention** changes a selected input or parameter while keeping the rest fixed. Starting from `000000`, flip only `x₁`: one mirrored pair differs. Flip `x₆` too: that pair agrees again, restoring symmetry while other pairs remain equal. Inspect preactivations, hidden values and output along that path. A change in output under this controlled supplied network supports that pathway's causal contribution to this computed function. It does not prove that each newly trained network must adopt the same coordinates or that every component is indispensable for every task.

### Step by step: replaying Figure 1 and reading its hidden units

This part puts the rounded Figure 1 weights into the six-bit network, computes a symmetric and a nonsymmetric case by hand, replays all 64 cases, and follows the tutorial's intervention path. It explains why the published weights work and why equal magnitudes fail. Other weight ratios can also work if they prevent cancellation and give enough separation to cross the output threshold.

**The paper's words.** Figure 1 caption (page 534): "The key property of this solution is that for a given hidden unit, weights that are symmetric about the middle of the input vector are equal in magnitude and opposite in sign. So if a symmetrical pattern is presented, both hidden units will receive a net input of 0 from the input units, and, because the hidden units have a negative bias, both will be off. In this case the output unit, having a positive bias, will be on." And: "The two hidden units have identical patterns of weights but with opposite signs, so for every non-symmetric pattern one hidden unit will come on and suppress the output unit."

**Say it aloud.**

- `d₁ = x₁ − x₆`: "d one equals x one minus x six": "the first mirrored difference: zero when the outer pair agrees, plus or minus one when it does not."
- `a₁ = −1.1 + 14.2d₁ − 3.6d₂ + 7.2d₃`: "the left hidden unit's total input is minus one point one plus a weighted sum of the three mirrored differences."
- "Both hidden units will be off": "both hidden outputs are small (about 0.25 here, not 0)."
- "One hidden unit will come on and suppress the output unit": "for a nonsymmetric input, one hidden output is near 1, and its weight −8.8 pushes the output's total input below 0."

**How to think about it.**

1. Why can the weights be written with `d`? Because the left unit's weight on `x₆` is minus its weight on `x₁` (−14.2 against 14.2), and likewise for each pair: `14.2x₁ − 14.2x₆ = 14.2d₁`. The tutorial's section 9 rewrites all six weights this way.
2. What does a hidden unit compute then? A signed weighted sum of the three differences, plus a negative bias. Symmetric input: all `d = 0`, so total input = bias = −1.1. Nonsymmetric input: the weighted sum is at least 3.4 in size (tutorial section 9), so one of the two units, the one with the matching sign, gets a large positive total input.
3. Why two units? A sum of signed differences can be positive or negative. One unit detects "positive mismatch", the other, with opposite signs, "negative mismatch". The output fires only when neither does.
4. Which figure numbers are used? The rounded values printed on Figure 1, including the right unit's 7.1 on the third pair, which is not exactly the negative of the left unit's 7.2. The tutorial keeps that difference.

**Counting the difference vectors.** Each mirrored difference has three possible values, `−1`, `0` and `1`. The three choices are independent, so there are `3 × 3 × 3 = 27` triples. Removing `(0,0,0)` leaves `27 − 1 = 26`. Every triple can occur: choose a mirrored bit pair `(0,1)` for difference `−1`, `(0,0)` for difference `0`, and `(1,0)` for difference `1`, separately for each pair. Difference `0` also allows `(1,1)`, so several inputs can produce the same triple. DOC04-24 enumerates the triples; they are not 26 distinct nonsymmetric inputs.

**By hand, every step.**

Symmetric input `001100` (`d₁ = d₂ = d₃ = 0`):

1. `a₁ = −1.1 + 0 = −1.1`; `a₂ = −1.1`.
2. `e^(1.1) ≈ 3.004166`; set `h = h₁ = h₂ = 1/(1 + e^(1.1)) ≈ 0.249739894405`. Keep `h` unrounded in the next steps; this display keeps twelve decimal places.
3. Each product is `8.8h ≈ 2.197711071`; `z = 6.4 − 17.6h ≈ 2.004577858 ≈ 2.004578`. These displays keep nine then six decimal places. In contrast, `8.8 × 0.249740 = 2.197712` and `6.4 − 2 × 2.197712 = 2.004576`: rounding `h` first changes the last digits.
4. From the unrounded `z`, `e^(−z) ≈ 0.134717153`; `p = 1/(1 + e^(−z)) ≈ 0.881276886 ≈ 0.881277`. Above 0.5: predicted symmetric. Correct.

Nonsymmetric input `100000` (`d₁ = 1`, `d₂ = d₃ = 0`):

5. `a₁ = −1.1 + 14.2 = 13.1`; `a₂ = −1.1 − 14.2 = −15.3`.
6. `h₁ = 1/(1 + e^(−13.1)) ≈ 1/(1 + 0.0000020) ≈ 0.999998`; `h₂ = 1/(1 + e^(15.3)) ≈ 2.3 × 10⁻⁷`.
7. `z ≈ 6.4 − 8.8 × 0.999998 − 8.8 × 0.00000023 ≈ 6.4 − 8.799982 − 0.000002 ≈ −2.399984`.
8. `p ≈ 1/(1 + e^(2.399984)) ≈ 1/(1 + 11.0230) ≈ 1/12.0230 ≈ 0.083174`. Below 0.5: predicted nonsymmetric. Correct. (The tutorial's smallest nonsymmetric probability, 0.083173, belongs to another input; DOC04-24 prints both.)

Intervention: flip `x₆` too, giving `100001`. Now `d₁ = 1 − 1 = 0`, all differences are 0 again, and the computation is steps 1 to 4: `p ≈ 0.881277`. Flipping one bit turned a hidden unit on; flipping its mirror partner turned it off again.

**In Python, line by line.**

<!-- run:DOC04-24 -->
```python
import numpy as np
from itertools import product

X = np.array(list(product((0, 1), repeat=6)), dtype=float)
Y = np.array([float(np.all(r == r[::-1])) for r in X])
W1 = np.array([[14.2, -14.2], [-3.6, 3.6], [7.2, -7.1],      # rows: inputs 1..6
               [-7.2, 7.1], [3.6, -3.6], [-14.2, 14.2]])     # columns: left, right hidden unit
b1, W2, b2 = np.array([-1.1, -1.1]), np.array([-8.8, -8.8]), 6.4
np.set_printoptions(precision=6, suppress=True)
A = X @ W1 + b1
H = 1 / (1 + np.exp(-A))
P = 1 / (1 + np.exp(-(H @ W2 + b2)))
pred = (P >= 0.5).astype(float)
tp, tn = int(((pred == 1) & (Y == 1)).sum()), int(((pred == 0) & (Y == 0)).sum())
print(f"half SSE = {0.5 * ((P - Y) ** 2).sum():.9f}   TP={tp}/8  TN={tn}/56")
print(f"symmetric p: {sorted(set(np.round(P[Y == 1], 6).tolist()))}   nonsymmetric p in [{P[Y == 0].min():.6f}, {P[Y == 0].max():.6f}]")
for bits in ("000000", "100000", "100001", "001100", "001000"):
    i = int(bits, 2)
    print(f"{bits}: a = {A[i].round(4)}  h = {H[i].round(6)}  p = {P[i]:.6f}")
diffs = [v for v in product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
smallest = min(abs(14.2 * a - 3.6 * b + 7.2 * c) for a, b, c in diffs)
print(f"{len(diffs)} nonzero difference vectors; smallest |14.2 d1 - 3.6 d2 + 7.2 d3| = {smallest:.1f}")
```

<!-- out:DOC04-24 -->
```text
half SSE = 0.346404868   TP=8/8  TN=56/56
symmetric p: [0.881277]   nonsymmetric p in [0.083173, 0.156343]
000000: a = [-1.1 -1.1]  h = [0.24974 0.24974]  p = 0.881277
100000: a = [ 13.1 -15.3]  h = [0.999998 0.      ]  p = 0.083174
100001: a = [-1.1 -1.1]  h = [0.24974 0.24974]  p = 0.881277
001100: a = [-1.1 -1.1]  h = [0.24974 0.24974]  p = 0.881277
001000: a = [ 6.1 -8.2]  h = [0.997762 0.000275]  p = 0.084500
26 nonzero difference vectors; smallest |14.2 d1 - 3.6 d2 + 7.2 d3| = 3.4
```

- Lines 6 and 7: Figure 1's weights in the tutorial's `(in, out)` orientation: row `i` is input `i`, column 0 the left hidden unit, column 1 the right. Row 3 holds 7.2 and −7.1, the rounded asymmetry.
- Lines 10 to 12: the forward pass for all 64 cases. No training happens anywhere in this snippet.
- Line 14: the confusion counts at the threshold 0.5: all 8 positives and all 56 negatives correct.
- Line 15: the tutorial's half SSE, 0.346404868.
- Line 18: lexicographic order means that the bit string, read as a binary number, is the row index: `int("100000", 2) = 32`.
- Lines 20 to 22: the tutorial's 26 difference vectors and the smallest separation 3.4.

**Picture.** The 64 inputs placed by their two hidden outputs, `h₁` across and `h₂` up:

![Scatter of the 64 six-bit inputs by the two hidden outputs of the rounded Figure 1 network. All 8 symmetric inputs sit at one point near (0.25, 0.25), drawn as large circles. The 56 nonsymmetric inputs sit near (1, 0) or (0, 1), drawn as crosses, along the two edges of the square. A dashed line marks where the output crosses 0.5.](../../figures/DOC04_figure1_hidden.png)

This is the "learned representation" the letter's title refers to, for the supplied network: in the space of the two hidden outputs, the classes are separated by a line, which the output unit implements. In the space of the six raw bits they are not (tutorial section 10's XNOR slice).

To draw the dashed line, start from the output equations, keeping the threshold convention `p ≥ 0.5`:

1. `p = 0.5` exactly when `z = 0`, since sigmoid is strictly increasing and `σ(0) = 0.5`.
2. Substitute `z = 6.4 − 8.8(h₁ + h₂)`: the boundary satisfies `8.8(h₁ + h₂) = 6.4`.
3. Divide by the positive number `8.8`: `h₁ + h₂ = 6.4/8.8 = 8/11`. Hence `h₂ = 8/11 − h₁`, the line between `(0,8/11)` and `(8/11,0)` in the plotted square.
4. The predicted symmetric side has `z ≥ 0`, so `h₁ + h₂ ≤ 8/11`. It is the side toward the origin, including the line. Above the line the prediction is nonsymmetric. Say it aloud: “a smaller hidden sum leaves enough positive output bias to predict symmetry.”

**Common mistake.** Thinking any antisymmetric weights will do. With equal magnitudes on all three pairs, two nonzero differences can cancel. Even without cancellation, small weights can leave the output above 0.5 for a nonsymmetric input.

The next comparison uses exactly opposite hidden weight columns. Its first row replaces Figure 1's right-unit third-pair weights `−7.1,+7.1` by `−7.2,+7.2`; it is an antisymmetric variant, not the rounded replay in DOC04-24. The two networks can agree on every label while giving different probabilities.

<!-- run:DOC04-25 -->
```python
import numpy as np
from itertools import product

X = np.array(list(product((0, 1), repeat=6)), dtype=float)
Y = np.array([float(np.all(r == r[::-1])) for r in X])
b1, W2, b2 = np.array([-1.1, -1.1]), np.array([-8.8, -8.8]), 6.4
differences = X[:, :3] - X[:, :2:-1]
cases = (("antisymmetric variant (7.2 on both sides)", (14.2, -3.6, 7.2)),
         ("equal 1:1:1", (5.0, -5.0, 5.0)),
         ("tiny 1:2:4", (0.04, -0.02, 0.01)),
         ("alternative 1:3:9", (27.0, -9.0, 3.0)))
for name, (u, v, w) in cases:
    W1 = np.array([[u, -u], [v, -v], [w, -w], [-w, w], [-v, v], [-u, u]])
    A = X @ W1 + b1
    H = 1 / (1 + np.exp(-A))
    Z = H @ W2 + b2
    P = 1 / (1 + np.exp(-Z))
    q = differences @ np.array([u, v, w])
    wrong = np.flatnonzero((P >= 0.5) != (Y == 1))
    examples = ["".join(str(int(b)) for b in X[i]) for i in wrong[:3]]
    print(f"{name}: {len(wrong)} wrong   first examples: {examples}")
    print(f"  smallest nonsymmetric |q| = {np.abs(q[Y == 0]).min():.2f}; largest nonsymmetric p = {P[Y == 0].max():.9f}")
    if name == "tiny 1:2:4":
        i = int("001000", 2)
        print(f"  001000: q={q[i]:.2f} h1={H[i, 0]:.9f} h2={H[i, 1]:.9f} z={Z[i]:.9f} p={P[i]:.9f}")
    if name.startswith("antisymmetric variant"):
        variant_p = P[int("001011", 2)]
W1_figure = np.array([[14.2, -14.2], [-3.6, 3.6], [7.2, -7.1],
                      [-7.2, 7.1], [3.6, -3.6], [-14.2, 14.2]])
i = int("001011", 2)
A_figure = X[i] @ W1_figure + b1
H_figure = 1 / (1 + np.exp(-A_figure))
figure_p = 1 / (1 + np.exp(-(H_figure @ W2 + b2)))
print(f"001011: rounded Figure 1 p={figure_p:.9f}; antisymmetric variant p={variant_p:.9f}")
```

<!-- out:DOC04-25 -->
```text
antisymmetric variant (7.2 on both sides): 0 wrong   first examples: []
  smallest nonsymmetric |q| = 3.40; largest nonsymmetric p = 0.155145238
equal 1:1:1: 12 wrong   first examples: ['000011', '000110', '001001']
  smallest nonsymmetric |q| = 0.00; largest nonsymmetric p = 0.881276886
tiny 1:2:4: 56 wrong   first examples: ['000001', '000010', '000011']
  smallest nonsymmetric |q| = 0.01; largest nonsymmetric p = 0.881268252
  001000: q=0.01 h1=0.251618278 h2=0.247870889 z=2.004495331 p=0.881268252
alternative 1:3:9: 0 wrong   first examples: []
  smallest nonsymmetric |q| = 3.00; largest nonsymmetric p = 0.198053068
001011: rounded Figure 1 p=0.146194515; antisymmetric variant p=0.155145238
```

The `differences` line subtracts each row's reversed last three bits from its first three. The loop forms the opposite weight columns, computes the forward values, and counts wrong labels. The next print checks both the smallest absolute projection on nonsymmetric inputs and the largest nonsymmetric probability. The two `if` blocks retain the counterexample and comparison values. The final block replays `001011` with Figure 1's actual rounded matrix.

With equal magnitudes, input `000011` has `d = (−1, −1, 0)`, and `5(−1) − 5(−1) + 0 = 0`: both hidden units see only their bias, and the network calls it symmetric. Avoiding cancellation is necessary here, but it is not sufficient. For these exactly opposite columns, put `q = u d₁ + v d₂ + w d₃`. Then `h₁ = σ(q − 1.1)` and `h₂ = σ(−q − 1.1)`. The boundary calculation above gives the full requirement for every nonsymmetric input:

`p < 0.5 ⇔ z < 0 ⇔ σ(q − 1.1) + σ(−q − 1.1) > 8/11`.

The tiny weights `(0.04, −0.02, 0.01)` have exact sorted ratio `1:2:4`, and no nonzero difference triple cancels: `0.04 > 0.02 + 0.01` and `0.02 > 0.01`. But on `001000`, `q = 0.01`, the hidden outputs are approximately `0.251618278` and `0.247870889`, and the output is approximately `0.881268252` (nine-place displays). It predicts symmetric and makes 56 errors in the enumeration.

The alternative `(27, −9, 3)` has sorted ratio `1:3:9`. Its largest magnitude exceeds the sum of the other two (`27 > 9 + 3`), and `9 > 3`, so the largest nonzero term in any signed combination cannot be cancelled by the smaller terms. Enumeration gives minimum nonzero `|q| = 3` and largest nonsymmetric output approximately `0.198053068`; all 64 labels are correct. Thus the ratio 1:2:4 is one choice, and its scale still matters with the biases and output weights fixed.

Finally, `001011` has `d = (−1, −1, 1)`. Figure 1 gives `a₁ = −1.1 − 14.2 + 3.6 + 7.2 = −4.5` and `a₂ = −1.1 + 14.2 − 3.6 − 7.1 = 2.4`. The variant instead gives `a₂ = 2.3`. Their probabilities, approximately `0.146194515` and `0.155145238`, differ even though both labels are negative. Keep the supplied matrix for snapshot claims; use explicitly named variants to test what makes it work.

**Why a researcher cares.** This is the standard method of explaining a small network: write each hidden unit as a function of interpretable input features, predict its value on chosen inputs, and confirm with interventions. Modern interpretability work on large networks uses the same steps at scale (probing hidden activations, and patching or ablating one component while holding the rest fixed). The tutorial's caution applies there too: an explanation of one supplied network is not a claim about every trained network.

## 10. Representations are not unique parameter pictures

A hidden-unit **permutation** merely changes the order of the hidden units. Swap the two columns of `W₁`, the two hidden biases, and the corresponding two rows of `W₂`. Then hidden columns swap, and the output sum is unchanged. The function and loss remain identical. A weight-comparison metric that demands literal equality would reject this mathematically equivalent network.

Learned runs can also use a different internal description, different magnitudes, or a threshold arrangement that implements the same finite labels. Check full activations and all 64 outputs before assigning an explanation. Signed pair differences in a rounded figure are a hypothesis to inspect in learned snapshots, not a conclusion guaranteed by using the same architecture.

Identical hidden units are a different situation: if their parameters and output coefficients remain equal, the network's output depends on one repeated scalar feature. The composition of a single sigmoid feature with one sigmoid output is monotone in an affine input score (or constant when its output weight is zero). At a fixed threshold this is an affine half-space decision. On the slice varying only `x₁,x₆` with the other four bits zero, symmetry is the equality/XNOR pattern: opposite corners positive, other corners negative. A single affine half-space cannot separate those corners. Therefore an identical-unit restriction cannot classify the whole symmetry domain correctly. This is a representational argument, not a prediction of every random training run.

Nonconvexity also constrains optimization claims. At `W₁=0,b₁=0,W₂=0`, choose `b₂=ln(1/7)` so `p=1/8` for every vector. The summed output-bias derivative is `p(1-p)(64p-8)=0`; output-weight derivatives are half of that; hidden derivatives are zero through `W₂`. Thus this constant predictor is stationary for the objective even though its half-SSE is 3.5 and its positive recall is zero. A zero gradient alone does not prove correct labels or a globally optimal representation. Class imbalance makes an apparently respectable accuracy especially uninformative here.

Lesson 047 distinguishes stationary points, local extrema and saddle behavior through local curvature. Lesson 048's smooth convex descent results have stated assumptions; they do not automatically apply to this sigmoid network as a jointly convex parameter problem, or guarantee that momentum .9 and sum step .1 converge globally. We test the stated computations, preserve observed failures, and avoid repairing seeds or budgets after inspecting outcomes.

### Step by step: a learned representation, a permutation and a flat point

This part trains the 2-2-1 network on XOR with the letter's rule and reads what its hidden units learned (the "learned representation"), checks by hand that swapping the two hidden units changes no output, shows that identical hidden units stay identical, and verifies the tutorial's stationary constant predictor `b₂ = ln(1/7)`.

**The paper's words.** The abstract (page 533): "As a result of the weight adjustments, internal 'hidden' units which are not part of the input or output come to represent important features of the task domain, and the regularities in the task are captured by the interactions of these units." On symmetry breaking (page 535): "To break symmetry we start with small random weights." On local minima (page 535): "The most obvious drawback of the learning procedure is that the error-surface may contain local minima so that gradient descent is not guaranteed to find a global minimum."

**Say it aloud.**

- "Hidden units come to represent important features": "after training, each hidden unit's output answers some yes-or-no question about the input that helps the output unit decide."
- Permutation: "renumber the hidden units; carry each unit's incoming weights, bias and outgoing weight with it."
- `b₂ = ln(1/7)`: "b two equals the natural log of one seventh": "the output bias at which the sigmoid gives one eighth."
- `p(1 − p)(64p − 8) = 0`: "the output-bias derivative is p times one minus p times sixty-four p minus eight, which is zero at p equals one eighth."
- Do not say "a zero gradient means the network has learned". It means only that no small change of any weight lowers `E` to first order.

**How to think about it.**

1. Why can XOR not be done without hidden units? A single sigmoid unit outputs above 0.5 exactly when `w₁y₁ + w₂y₂ + b > 0`, which is one side of a straight line. No line puts `(0,1)` and `(1,0)` on one side and `(0,0)` and `(1,1)` on the other. (The letter says the same for symmetry; the tutorial's section 10 uses the XNOR slice.)
2. What must the hidden layer do? Move the four cases to new positions `(y3, y4)` where a line does separate them. Training finds such positions; nobody tells the hidden units what to compute. That is "learning a representation".
3. Is the learned representation unique? No. Swapping the two hidden units gives a different weight picture with the identical function, and different starting weights can give different solutions.
4. What breaks the tie between two hidden units? Different starting parameters can do so. If the incoming weights, hidden biases, outgoing weights and corresponding velocities start equal, the deterministic updates preserve equality, and the units stay one feature counted twice. Random draws are one way to break that equality; chosen unequal parameters can also do it, as DOC04-26 demonstrates. Unequal starts do not guarantee successful training.
5. What can stop training at a wrong answer? A point where all derivatives are 0 but the classification is wrong, such as the constant predictor of the tutorial's section 10.

**Why one repeated sigmoid feature gives a half-space or a constant.** Let both hidden activations be `h = σ(s)`, where `s = a·x + β` is an affine input score. Combine the two outgoing coefficients into `c`; the output is `p = σ(c σ(s) + b)`. Here `a` is the vector of incoming weights, `β` the hidden bias and `b` the output bias. With finite parameters, `0 < σ(s) < 1`.

1. At our threshold, `p ≥ 0.5 ⇔ c σ(s) + b ≥ 0`, because sigmoid is strictly increasing.
2. If `c = 0`, the prediction is constant: positive for `b ≥ 0`, negative for `b < 0`.
3. If `c > 0`, set `t = −b/c` and divide without reversing the inequality: `σ(s) ≥ t`. For `t ≤ 0` every input is positive; for `t ≥ 1` every input is negative. For `0 < t < 1`, invert sigmoid: `s ≥ ln(t/(1 − t))`.
4. If `c < 0`, division reverses the inequality: `σ(s) ≤ t`. For `t ≤ 0` every input is negative; for `t ≥ 1` every input is positive. For `0 < t < 1`, the decision is `s ≤ ln(t/(1 − t))`.
5. To derive the inverse, solve `t = 1/(1 + exp(−s))`: `1/t − 1 = exp(−s)`, then `ln((1 − t)/t) = −s`, hence `s = ln(t/(1 − t))`. Positivity of `t` and `1 − t` permits each division and logarithm.
6. The nonconstant cases compare an affine score `a·x + β` with a fixed number: an **affine half-space** is one side of the resulting flat boundary, including the boundary here. If `a = 0`, the score is constant too. Another probability threshold `τ` with `0 < τ < 1` replaces `b` by `b − ln(τ/(1 − τ))` in the same argument.

For example, `c = 2, b = −1` gives `t = 1/2` and the decision `s ≥ 0`. With `c = −2, b = 1`, it becomes `s ≤ 0`. Say it aloud: “a negative outgoing coefficient reverses which side is positive; an unreachable hidden threshold makes the classifier constant.”

On the XNOR slice in the original text, a rule `r₁ x₁ + r₆ x₆ + k ≥ 0` would need `k ≥ 0` and `r₁ + r₆ + k ≥ 0` for the positive corners `(0,0)` and `(1,1)`. Adding gives `r₁ + r₆ + 2k ≥ 0`. The negative corners would need `r₁ + k < 0` and `r₆ + k < 0`, whose sum gives `r₁ + r₆ + 2k < 0`: a contradiction. A rule with the other inequality can be negated to this form; a constant rule also cannot give both labels.

**By hand, every step.**

Task A: the permutation on the hand case `(1, 0)`. Swap units 3 and 4: the new unit 3 has weights `(−0.3, 0.8)`, bias 0.2, outgoing weight −0.6; the new unit 4 has `(0.5, −0.4)`, bias 0.1, outgoing 0.7.

1. New `x3 = 1 × (−0.3) + 0 × 0.8 + 0.2 = −0.1`; `y3 ≈ 0.475021`.
2. New `x4 = 1 × 0.5 + 0 × (−0.4) + 0.1 = 0.6`; `y4 ≈ 0.645656`.
3. New `x5 = −0.6σ(−0.1) + 0.7σ(0.6) + 0.05 ≈ 0.216947`. Use the unrounded sigmoid values, as in section 3; only the order of the two products changes.
4. The same `x5` as in section 3, because addition does not depend on order. Same output 0.554025, same error, same derivatives (swapped along with the units).

Task B: the tutorial's stationary constant predictor on the six-bit task: all weights 0 and `b₂ = ln(1/7)`.

5. `p = 1/(1 + e^(−ln(1/7))) = 1/(1 + 7) = 1/8 = 0.125` for every input (because `e^(−ln(1/7)) = e^(ln 7) = 7`).
6. Seed for a symmetric case (`y = 1`): `(1/8 − 1)(1/8)(7/8) = (−7/8)(7/64) = −49/512`.
7. Seed for a nonsymmetric case (`y = 0`): `(1/8)(1/8)(7/8) = 7/512`.
8. Output-bias derivative, summed: `8 × (−49/512) + 56 × (7/512) = (−392 + 392)/512 = 0`.
9. Output-weight derivatives: every hidden output is 0.5, so each is `0.5 × 0 = 0`. Hidden derivatives are 0 because `W₂ = 0`.
10. Error: `½ [8 × (7/8)² + 56 × (1/8)²] = ½ [8 × 49/64 + 56/64] = ½ × 448/64 = ½ × 7 = 3.5`.
11. Classification: `p = 0.125 < 0.5` for every input, so 56/64 correct and positive recall 0. A flat point with a wrong answer.

**In Python, line by line.** First the learned representation. Predict first: after training, which two XOR cases will the hidden layer put close together?

<!-- run:DOC04-26 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])


def forward_and_gradient(t):
    W1, b1, W2, b2 = t[:4].reshape(2, 2), t[4:6], t[6:8], t[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    g = np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])
    return 0.5 * ((y - d) ** 2).sum(), g, H, y


theta = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])
velocity = np.zeros(9)
E0, _, H0, y0 = forward_and_gradient(theta)
for sweep in range(2000):
    _, g, _, _ = forward_and_gradient(theta)
    velocity = -0.1 * g + 0.9 * velocity          # equation (9), eps 0.1, alpha 0.9
    theta = theta + velocity
E1, _, H1, y1 = forward_and_gradient(theta)
np.set_printoptions(precision=3, suppress=True)
for name, E, H, y in (("before", E0, H0, y0), ("after 2000 sweeps", E1, H1, y1)):
    print(f"{name}: E = {E:.4f}")
    for case, h, out in zip(X.astype(int).tolist(), H, y):
        print(f"   input {tuple(case)} -> hidden (y3, y4) = {h}   output {out:.3f}")
print("trained weights W1, b1, W2, b2:", theta.round(2))
```

<!-- out:DOC04-26 -->
```text
before: E = 0.5015
   input (0, 0) -> hidden (y3, y4) = [0.525 0.55 ]   output 0.522
   input (0, 1) -> hidden (y3, y4) = [0.426 0.731]   output 0.477
   input (1, 0) -> hidden (y3, y4) = [0.646 0.475]   output 0.554
   input (1, 1) -> hidden (y3, y4) = [0.55  0.668]   output 0.508
after 2000 sweeps: E = 0.0019
   input (0, 0) -> hidden (y3, y4) = [0.061 0.956]   output 0.031
   input (0, 1) -> hidden (y3, y4) = [0.91 1.  ]   output 0.971
   input (1, 0) -> hidden (y3, y4) = [0.    0.051]   output 0.965
   input (1, 1) -> hidden (y3, y4) = [0.049 0.959]   output 0.027
trained weights W1, b1, W2, b2: [-5.29 -6.01  5.06  6.06 -2.74  3.09  8.59 -8.06  3.73]
```

- Lines 17 to 23: 2,000 sweeps of equation (9) from the hand weights, with the letter's `ε = 0.1` and `α = 0.9`.
- Lines 26 to 29: each case's hidden outputs before and after.
- Before: the four cases sit near the middle of the square, about 0.4 to 0.7 in each coordinate, and the output is near 0.5 for all of them.
- After: `(0,0)` and `(1,1)` land almost on the same point, about `(0.05, 0.96)`. `(0,1)` goes to about `(0.91, 1.00)` and `(1,0)` to about `(0.00, 0.05)`. Unit 3 now fires only for `(0, 1)`; unit 4 is off only for `(1, 0)`. Each hidden unit answers one question: "is it `(0,1)`?" and "is it not `(1,0)`?".
- The output's trained weights (+8.6 on `y3`, −8.1 on `y4`, bias +3.7) then say: "on if unit 3 is on or unit 4 is off". In the new coordinates, a straight line separates the classes.

**Picture.** The four XOR cases in the plane of the two hidden outputs, before and after training:

![Two square panels with axes y3 and y4 from 0 to 1. Left, before training: the four XOR cases sit close together near the centre, the two target-1 cases drawn as filled circles and the two target-0 cases as open squares, with no straight line separating them cleanly. Right, after 2000 sweeps: the two target-0 cases overlap near the top-left corner, one target-1 case is near the top-right corner and the other near the bottom-left corner, and a dashed line where the output equals 0.5 separates the circles from the squares.](../../figures/DOC04_xor_hidden.png)

In the input plane, XOR's classes sit on opposite corners and no line separates them. The trained hidden layer moves the two target-0 cases on top of each other, so that one line suffices. This is the letter's claim, in its smallest example.

Now the permutation and the stationary point:

<!-- run:DOC04-27 -->
```python
import math

import numpy as np

sig = lambda t: 1 / (1 + np.exp(-t))
x = np.array([1.0, 0.0])
W1 = np.array([[0.5, -0.3], [-0.4, 0.8]]); b1 = np.array([0.1, 0.2])
W2 = np.array([0.7, -0.6]); b2 = 0.05
order = [1, 0]                                      # swap hidden units 3 and 4
out = sig(sig(x @ W1 + b1) @ W2 + b2)
out_swapped = sig(sig(x @ W1[:, order] + b1[order]) @ W2[order] + b2)
print(f"output {out:.15f}   after swapping hidden units {out_swapped:.15f}")

p = 1 / (1 + math.exp(-math.log(1 / 7)))
pos, neg = (p - 1) * p * (1 - p), p * p * (1 - p)
print(f"b2 = ln(1/7) = {math.log(1 / 7):.6f}   p = {p:.6f}")
print(f"seeds: symmetric {pos:.6f} (= -49/512 = {-49 / 512:.6f}), nonsymmetric {neg:.6f} (= 7/512)")
print(f"summed output-bias derivative 8*pos + 56*neg = {8 * pos + 56 * neg:.2e}")
print(f"half SSE = {0.5 * (8 * (p - 1) ** 2 + 56 * p ** 2):.6f}")
```

<!-- out:DOC04-27 -->
```text
output 0.554025002816688   after swapping hidden units 0.554025002816688
b2 = ln(1/7) = -1.945910   p = 0.125000
seeds: symmetric -0.095703 (= -49/512 = -0.095703), nonsymmetric 0.013672 (= 7/512)
summed output-bias derivative 8*pos + 56*neg = 0.00e+00
half SSE = 3.500000
```

- Lines 9 to 11: `W1[:, order]` swaps the two columns (hidden units), `b1[order]` the two hidden biases, `W2[order]` the two outgoing weights. The output is the same to all 15 printed digits.
- Line 14: `p = 1/8`, printed as 0.125000.
- Line 18: the derivative is exactly 0 here (steps 6 to 8). In general a sum like this is 0 only up to rounding; here the float64 terms happen to cancel exactly.
- Line 19: the error 3.5 of step 10.

**Common mistake.** Starting both hidden units with identical incoming weights, hidden biases, outgoing weights and velocities. Equations (6) and (7), followed by the same momentum recurrence, then keep the units equal for every sweep.

<!-- run:DOC04-28 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
theta = np.array([0.5, 0.5, -0.4, -0.4, 0.1, 0.1, 0.7, 0.7, 0.05])   # both hidden units identical
velocity = np.zeros(9)
for sweep in range(2000):
    W1, b1, W2, b2 = theta[:4].reshape(2, 2), theta[4:6], theta[6:8], theta[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    g = np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])
    velocity = -0.1 * g + 0.9 * velocity
    theta = theta + velocity
# Recompute at theta_2000, after the last committed update.
W1, b1, W2, b2 = theta[:4].reshape(2, 2), theta[4:6], theta[6:8], theta[8]
H = 1 / (1 + np.exp(-(X @ W1 + b1)))
y = 1 / (1 + np.exp(-(H @ W2 + b2)))
print("W1 columns equal:", np.allclose(W1[:, 0], W1[:, 1]), "  b1 equal:", b1[0] == b1[1], "  W2 equal:", W2[0] == W2[1])
print("outputs after 2000 sweeps:", y.round(3), "  E =", round(0.5 * ((y - d) ** 2).sum(), 4))
```

<!-- out:DOC04-28 -->
```text
W1 columns equal: True   b1 equal: True   W2 equal: True
outputs after 2000 sweeps: [0.339 0.328 0.951 0.334]   E = 0.3401
```

The three forward-pass lines after the loop refresh the values at `θ_2000`; values left from the loop's last iteration belonged to `θ_1999`. After 2,000 sweeps the two units are still equal and the network gets at least one case wrong. How to notice it: print the hidden units and their outgoing weights side by side. The letter uses small random weights to break the tie. Deliberately chosen unequal starting parameters can also break it: DOC04-26 starts from the fixed hand weights and learns XOR. Neither method guarantees that every derivative differs or that training succeeds.

**Why a researcher cares.** Permutation symmetry is why two trained networks cannot be compared weight by weight, and why model averaging or merging needs an alignment step first. The identical-unit trap motivates unequal initial parameters; randomness is one way to obtain them. Flat points with wrong answers are why REPORT.md (not included in public edition) reports recall and outputs, not only the loss: its seeds 0, 2 and 4 ended with all outputs near 0, and seed 3 near 1/8, close to the stationary point of Task B.

## 11. Read trace and snapshot timestamps precisely

The declared local runs use seeds 0–4 and exactly 1,425 committed full sweeps. All start with zero velocity. Snapshot labels 0,1,25,100,500,1000,1425 mean states **after** that many committed updates; snapshot 0 is the initialized state. A trace row for sweep `s` stores `loss_before=E(θ_(s-1))`, the gradient norm there, the norm of `v_s` after the recurrence, and `loss_after=E(θ_s)`. A gradient norm and post-update loss in the same row refer to different parameter timestamps.

A norm is a scalar magnitude: `||g||₂=sqrt(Σgᵢ²)`. Its decline does not certify correct class predictions or a global minimum. A loss increase can result from step size or momentum even when the derivative is correct. A finite-difference audit at selected parameters tests the derivative, not the stability of all future updates. Conversely, a training curve cannot substitute for a derivative check.

The [runner](recreate.py) preserves every fixed run, snapshots, all final predictions and continuation evidence. The [model](model.py) exposes the literal forward, reverse and momentum equations. The published rounded snapshot is identified separately in evidence. Results should report loss and confusion/recalls together, so the always-negative 56/64 baseline cannot masquerade as learning symmetry. No accuracy threshold controls whether a run is published or whether the numerical workflow passes.

Five local initializations are a finite initialization-sensitivity probe under this data and budget. They are not five historical published runs, a global convergence proof, a held-out experiment, or an invitation to choose the strongest seed. The family-tree experiment in the letter involves another architecture and historical case record; it is a source-reading extension, not silently included in this finite recreation.

### Step by step: one trace row, its two timestamps, and an exact resume

This part fills one row of the tutorial's training trace by hand for the first XOR sweep, so that "before" and "after" are attached to the right parameters, and then shows in Python that a run resumed from parameters, velocity and sweep count continues exactly, while a run resumed without velocity does not.

**The paper's words.** The letter reports one number of this kind: "The learning required 1,425 sweeps" (Figure 1 caption, page 534), and it defines `t` in equation (9) as "incremented by 1 for each sweep through the whole set of input-output cases" (page 535). It gives no trace format, snapshot convention or checkpoint rule; those are the tutorial's local conventions ([PROTOCOL.md](PROTOCOL.md)).

**Say it aloud.**

- `loss_before = E(θ_(s−1))`: "the loss before sweep s is the error at the parameters left by sweep s minus one."
- `loss_after = E(θ_s)`: "the loss after sweep s is the error at the parameters that sweep s produced."
- `‖g‖₂ = sqrt(Σ gᵢ²)`: "the two-norm of g is the square root of the sum of the squared coordinates": "the length of the gradient vector."
- "Snapshot 0": "the state after zero committed updates, the initial state." "Snapshot 25": "the state after exactly 25 updates."

**How to think about it.**

1. Each sweep touches two parameter vectors: the one it starts from (where the loss and gradient are measured) and the one it produces. A trace row that mixes them must say which number belongs to which.
2. The gradient norm in row `s` is measured at `θ_(s−1)`, the same point as `loss_before`. The velocity norm is of `v_s`, the change made in this sweep. `loss_after` is at `θ_s`, which is also the next row's `loss_before`.
3. What does a falling gradient norm mean? Only that the slope is getting smaller. It also falls on a flat plateau or at the stationary constant predictor of section 10.
4. What is the complete state for resuming? Parameters, velocity and the number of committed sweeps (to know how many remain). Nothing random happens after initialization, so no generator state is needed.

**By hand, every step.** Row 1 of the XOR trace, starting weights, `ε = 0.1`, `α = 0.9`, gradient from section 7 (DOC04-18). Compute with its unrounded entries; display each coordinate to six decimal places and its square to seven:

1. `loss_before = E(θ₀) ≈ 0.501502` (DOC04-11).
2. The nine gradient coordinates, displayed as `(0.004372, −0.000418, −0.000295, −0.001523, 0.004790, −0.004375, 0.011601, 0.008844, 0.016716)`, have squared values displayed as `0.0000191, 0.0000002, 0.0000001, 0.0000023, 0.0000229, 0.0000191, 0.0001346, 0.0000782, 0.0002794`.
3. Adding those seven-place displays gives exactly `0.0005559`. Adding the unrounded squared coordinates gives `Σᵢ gᵢ² ≈ 0.000556004882014`, displayed to fifteen decimal places, or `0.0005560` to seven.
4. From the unrounded sum, `‖g‖₂ = sqrt(Σᵢ gᵢ²) ≈ 0.023579755767 ≈ 0.023580`. Taking `sqrt(0.0005559)` instead gives about `0.023577532`, which rounds to `0.023578`. (Most of it comes from the three output-layer coordinates; the hidden-layer derivatives are smaller, as section 4's factor 0.25 predicts.)
5. `v₁ = −0.1 g + 0.9 × 0`, so `‖v₁‖₂ ≈ 0.1 × 0.023580 ≈ 0.002358`.
6. `loss_after = E(θ₁) ≈ 0.501447` (DOC04-18).
7. Row 2 starts from `loss_before ≈ 0.501447`, the same number as row 1's `loss_after`. The two columns overlap by one sweep; adding them would count each state twice.

**In Python, line by line.**

<!-- run:DOC04-29 -->
```python
import json

import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])


def error_and_gradient(t):
    W1, b1, W2, b2 = t[:4].reshape(2, 2), t[4:6], t[6:8], t[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return 0.5 * ((y - d) ** 2).sum(), np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])


def run(theta, velocity, first, last, trace=None):
    for s in range(first, last + 1):
        before, g = error_and_gradient(theta)
        velocity = 0.9 * velocity - 0.1 * g
        theta = theta + velocity
        if trace is not None:
            trace.append((s, before, np.linalg.norm(g), np.linalg.norm(velocity), error_and_gradient(theta)[0]))
    return theta, velocity


start = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])
trace = []
full_theta, full_v = run(start, np.zeros(9), 1, 200, trace)
print("sweep  loss_before  |g| at before   |v_s|      loss_after")
for row in trace[:3]:
    print("%5d  %.6f     %.6f        %.6f   %.6f" % row)

theta, v = run(start, np.zeros(9), 1, 100)
saved = json.dumps({"theta": theta.tolist(), "velocity": v.tolist(), "sweeps_done": 100})
state = json.loads(saved)
resumed_theta, _ = run(np.array(state["theta"]), np.array(state["velocity"]), state["sweeps_done"] + 1, 200)
reset_theta, _ = run(np.array(state["theta"]), np.zeros(9), state["sweeps_done"] + 1, 200)
print("resumed with velocity equals uninterrupted run exactly:", np.array_equal(resumed_theta, full_theta))
print(f"resumed with velocity reset to 0: largest parameter difference {np.abs(reset_theta - full_theta).max():.3e}")
```

<!-- out:DOC04-29 -->
```text
sweep  loss_before  |g| at before   |v_s|      loss_after
    1  0.501502     0.023580        0.002358   0.501447
    2  0.501447     0.022622        0.004384   0.501352
    3  0.501352     0.020848        0.006030   0.501234
resumed with velocity equals uninterrupted run exactly: True
resumed with velocity reset to 0: largest parameter difference 3.027e-02
```

- Lines 19 to 25: one sweep per loop. Line 20 measures the loss and the gradient at the current parameters (`loss_before` and `‖g‖` share one timestamp); lines 21 and 22 apply the tutorial's recurrence; line 24 records the row, with `loss_after` measured at the new parameters.
- Line 32: rows 1 to 3. Row 1 repeats the hand steps; each row's `loss_after` equals the next row's `loss_before`.
- Lines 35 to 38: run 100 sweeps, save parameters, velocity and the sweep count as JSON text, read it back, and continue to sweep 200. JSON stores each float with enough digits (Python writes the shortest decimal that reads back to the same float), so the restored arrays are bitwise equal.
- Line 39: the same continuation with the velocity set to 0.
- Line 40: the resumed run equals the uninterrupted one exactly (`np.array_equal`, not an approximate test).
- Line 41: dropping the velocity changes the parameters after 100 more sweeps.

**Picture.** Two consecutive trace rows on a time line of parameter states:

```text
state:        θ₀ ─────── sweep 1 ──────▶ θ₁ ─────── sweep 2 ──────▶ θ₂
measured at θ₀: loss_before(1), ‖g‖(1)
measured at θ₁:                  loss_after(1) = loss_before(2), ‖g‖(2)
stored change:          v₁ = θ₁ − θ₀                    v₂ = θ₂ − θ₁
snapshot label:  0                         1                          2
```

The snapshot label counts committed updates; the trace row number names the sweep that moves from one label to the next. The loss curve of section 8 plots `E(θ_k)` against completed updates `k`, the snapshot convention. Its plotted samples run from `k = 0` to `5999`; DOC04-22 also reports the final state `k = 6000` separately. Thus its threshold crossing at `k = 565` means `loss_after(565)`, or equivalently `loss_before(566)`, in this trace convention.

**Common mistake.** Treating the gradient norm and `loss_after` of one row as measurements at the same point, for example to argue "the gradient was small, and so was the loss". The two are one update apart; after a large momentum step they can disagree completely. How to notice it: check that row `s`'s `loss_after` equals row `s+1`'s `loss_before`, as in DOC04-29's output. The repair: name each column by its parameter timestamp, as the tutorial's section 11 does.

**Why a researcher cares.** Training logs are the main evidence in most machine-learning papers, and off-by-one timestamp errors in them are common: logging the loss after the update but the gradient before it, or labelling step 0 as the state after the first update. Exact resume tests (as in REPORT.md (not included in public edition)'s checkpoint verification) catch missing state such as the velocity, and they are cheap when nothing random happens after initialization.

## Speaking the language

Say `∂E/∂W₁ᵢⱼ` as “the partial derivative of total error with respect to the weight from input i to hidden unit j.” Say `δₙW₂ⱼ₁hₙⱼ(1-hₙⱼ)` as “output preactivation sensitivity times the current hidden-to-output weight times the hidden sigmoid derivative.” State which factors carry signs and which are nonnegative.

Say `Σₙ` as “sum over all examples at fixed current parameters.” Say a sweep as “one complete domain evaluation and one committed update,” rather than “one example.” Say `v_s=.9v_(s-1)-.1g_s` as “retain ninety percent of the previous parameter increment, subtract one tenth of the current sum gradient.” Name the gradient's evaluation point when distinguishing before and after values.

A **recreation** identifies its target and deviations. A **snapshot replay** runs a supplied state. A **learned representation** arises through parameter updates. A **seed** selects a local pseudorandom initialization sequence. A **checkpoint** describes current continuation state. A **classification threshold** turns a real-valued output into a label. None of these words alone implies successful generalization or historical identity.

## Translation practice

Translate “all three mirrored pairs agree” into three equality tests and into `d₁=d₂=d₃=0`. Explain why `x == x[::-1]` means elementwise list/tuple sequence equality for the standard-library enumeration, while an ndarray comparison needs an explicit reduction. Translate “sum the broadcast bias sensitivities over rows” into `gb₁ = D.sum(axis=0)`, and state its output shape (2,). Translate “keep the same update under a mean objective” into `η_mean=64η_sum`, keeping the velocity convention fixed.

Repair: “The output derivative is prediction minus target, so we can reuse BCE.” The prediction-space squared-error derivative is prediction minus target; its **preactivation** derivative also contains the output sigmoid derivative. Repair: “The model generalizes because all 64 test cases are correct.” These are all the training/domain cases; correct exhaustive classification establishes the defined finite function, not a withheld-domain generalization result. Repair: “The trace gradient and loss are at the same checkpoint.” Here the trace gradient is before the commit and `loss_after` is afterward.

## Exercises

Attempt all 24 [exercises](EXERCISES.md) before opening their solutions. They progress from enumerating labels and shapes to an every-block reverse trace, recurrence scaling, incomplete checkpoints, signed-difference collisions, representation permutation, stationary failure and evidence interpretation. Hand reasoning should precede code.

## Worked solutions

The [complete worked solutions](SOLUTIONS.md) show every requested calculation and explain its assumptions. The reverse and momentum worked examples above provide a first model. Verify a solution by deriving the equation, tracing its indices and checking its dimensions; agreeing with an answer is weaker than being able to reconstruct it without looking.

## Checkpoint

Without source code open: specify the 64-case domain and 8/56 class counts; write all four forward equations and all four parameter-gradient blocks; derive the squared-loss output seed; convert sum to mean learning rate; execute a two-step momentum fixture; name complete resume state; explain a hidden permutation and a signed-projection cancellation; and distinguish exhaustive domain fit from held-out evidence. Then inspect one declared run's complete confusion matrix, two snapshots and state replay record. If you cannot explain a discrepancy, return to the precise derivative, normalization, state or evidence concept instead of changing the experiment's seed or budget.

## Thinking like a researcher

**Questions to ask of this paper and of any reproduction of it.**

1. Which loss produced the published numbers, and what is its output seed? (Half summed squared error; `δ = (y − d)y(1 − y)`, section 5.)
2. Is the gradient a sum or a mean, and over how many cases? (A sum over all 64, one update per sweep, sections 7 and 8.)
3. Which state does the optimizer carry between updates? (The previous change `Δw(t−1)`, the velocity.)
4. What is reported, and what is left out? (One run, rounded weights, a sweep count; no seed, no stopping rule, no success rate, section 1.)
5. Which baseline must a result beat? (The constant predictor at 56/64, section 2; and the stationary constant `p = 1/8`, section 10.)
6. Has the derivative been checked independently of the code that uses it? (Finite differences and automatic differentiation, section 6.)
7. Is the explanation a property of one supplied network or of the procedure? (Figure 1 is one network; permutation and other solutions are possible, sections 9 and 10.)

**Where this lives in the repository.** In this folder, [model.py](model.py) holds the literal equations: `initialize` (line 96, one flat uniform draw of 17 numbers), the two-branch `sigmoid` (line 101), the output seed `dz = error * p * (1. - p)` (line 130, with the comment "squared loss AND output sigmoid derivative"), the hidden derivative `da = (dz @ w2.T) * h * (1. - h)` (line 133, the tutorial's `D`), the momentum recurrence `next_velocity = .9 * velocity - .1 * gradient` (line 145) and `next_theta` (line 146), and `rounded_figure_parameters` (line 169, Figure 1 in the same `(in, out)` orientation as DOC04-24). [recreate.py](recreate.py) runs the five declared seeds (`SEEDS`, line 30), the tape comparison (`tape_loss_gradient`, line 49) and the finite-difference audits (`numerical_loss`, line 63). Outside this folder, the main [chapter 15](../../../tutorial/15_backprop_by_hand.md) applies the same equations to every Transformer layer and checks them against PyTorch (its section 15.12), and [chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) is the shortest by-hand version, with one ReLU hidden unit.

**A small investigation: does momentum's speed-up follow 1/(1 − α)?**

- *Question.* Section 8 argued that with a gradient that keeps one direction, the step with momentum approaches `1/(1 − α)` times the plain step. Does the number of sweeps needed on XOR shrink by that factor?
- *Prediction, written before running.* From the hand weights with `ε = 0.1`, the ratio (sweeps to reach `E < 0.05` without momentum) / (sweeps with momentum `α`) is close to `1/(1 − α)`: about 2 for `α = 0.5`, 4 for `α = 0.75`, 10 for `α = 0.9`. For `α` near 1 the prediction should fail, because the gradient does not keep one direction for `1/(1 − α)` sweeps once the error falls fast.
- *Method.* The same network, data, start and `ε`; only `α` changes. Count completed updates `k` until `E(θ_k) < 0.05`, checking states `k = 0` through `19999` before each next update. A return value of 565 means 565 completed updates, the same timestamp as `loss_before(566)` in the one-based trace. One deterministic run per `α`; there is no randomness to average over.
- *Criterion, fixed in advance.* The prediction holds if, for `α ∈ {0.5, 0.75, 0.9}`, each ratio is within 25 % of `1/(1 − α)`. For `α = 0.95` it is expected to fall short of 20.

<!-- run:DOC04-30 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
start = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])


def error_and_gradient(t):
    W1, b1, W2, b2 = t[:4].reshape(2, 2), t[4:6], t[6:8], t[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return 0.5 * ((y - d) ** 2).sum(), np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])


def sweeps_to_threshold(alpha, eps=0.1, threshold=0.05, cap=20000):
    theta, velocity = start.copy(), np.zeros(9)
    for s in range(cap):
        E, g = error_and_gradient(theta)
        if E < threshold:
            return s
        velocity = alpha * velocity - eps * g
        theta = theta + velocity
    return None


plain = sweeps_to_threshold(0.0)
print(f"alpha 0.00: {plain} sweeps")
for alpha in (0.5, 0.75, 0.9, 0.95):
    n = sweeps_to_threshold(alpha)
    ratio, predicted = plain / n, 1 / (1 - alpha)
    verdict = "within 25%" if abs(ratio / predicted - 1) <= 0.25 else "outside 25%"
    print(f"alpha {alpha:.2f}: {n:5d} sweeps   ratio {ratio:5.2f}   1/(1-alpha) {predicted:5.2f}   {verdict}")
```

<!-- out:DOC04-30 -->
```text
alpha 0.00: 5248 sweeps
alpha 0.50:  2630 sweeps   ratio  2.00   1/(1-alpha)  2.00   within 25%
alpha 0.75:  1328 sweeps   ratio  3.95   1/(1-alpha)  4.00   within 25%
alpha 0.90:   565 sweeps   ratio  9.29   1/(1-alpha) 10.00   within 25%
alpha 0.95:   339 sweeps   ratio 15.48   1/(1-alpha) 20.00   within 25%
```

- *Result.* The ratios are 2.00, 3.95 and 9.29 against 2, 4 and 10: deviations of 0 %, 1 % and 7 %, all within the criterion. At `α = 0.95` the ratio is 15.5 against 20: short of the prediction, as expected, by 23 %. That is still inside the 25 % band, so the band chosen in advance was too loose to show the expected shortfall as a failure; a 10 % band would have separated `α = 0.95` from the other three. Report it this way rather than moving the band after seeing the numbers.
- *What this does and does not show.* On this network, from this start, the constant-gradient argument predicts the speed-up well up to `α = 0.9`. It is one start, one task, one `ε`; it does not show that momentum helps on every problem, or that larger `α` is always better (at large `α` and `ε` the error can oscillate). A next step would repeat the count over several random starts and report the spread.

**Say it in one minute.** "Back-propagation computes, for every weight, how the total error changes when that weight changes. The forward pass computes each unit's total input and output, layer by layer. The backward pass starts at the output with the error's derivative, multiplies by each sigmoid's slope `y(1 − y)` to get the derivative at each total input, multiplies by the sending unit's output to get each weight's derivative, and multiplies by the weights to pass the derivative one layer down. In the 1986 letter the derivatives are added over all cases, and the weights then change by minus epsilon times that sum plus alpha times the previous change. Hidden units are never told what to compute, but training makes them compute features, such as signed mirror differences, that let the output solve problems like symmetry or XOR, which a single unit cannot. The method finds a solution often, not always: in this folder's reproduction one of five seeds learned the whole task."

## More practice, fully worked

Try each problem on paper before opening its solution. Every problem uses the 2-2-1 network of this layer or the tutorial's six-bit network.

**Problem 1 (by hand: a second case).** For the 2-2-1 network with the starting weights, take the XOR case `(y1, y2) = (0, 1)`, `d = 1`. Fill the table of total input, output, `∂E/∂y` and `∂E/∂x` for units 3, 4 and 5, and give all nine weight derivatives.

<details><summary>Solution</summary>

Forward (equations (1) and (2)):

1. `x3 = 0 × 0.5 + 1 × (−0.4) + 0.1 = −0.3`; `y3 = 1/(1 + e^(0.3)) ≈ 1/2.349859 ≈ 0.425557`.
2. `x4 = 0 × (−0.3) + 1 × 0.8 + 0.2 = 1.0`; `y4 = 1/(1 + e^(−1)) ≈ 1/1.367879 ≈ 0.731059`.
3. `x5 ≈ 0.425557 × 0.7 + 0.731059 × (−0.6) + 0.05 ≈ 0.297890 − 0.438635 + 0.05 ≈ −0.090745`; `y5 ≈ 0.477329`.

Backward (equations (4) to (7)):

4. `∂E/∂y5 ≈ 0.477329 − 1 ≈ −0.522671`.
5. `y5(1 − y5) ≈ 0.477329 × 0.522671 ≈ 0.249486`; `∂E/∂x5 ≈ −0.522671 × 0.249486 ≈ −0.130399`.
6. `∂E/∂y3 ≈ −0.130399 × 0.7 ≈ −0.091279`; `∂E/∂y4 ≈ −0.130399 × (−0.6) ≈ +0.078239`.
7. `y3(1 − y3) ≈ 0.425557 × 0.574443 ≈ 0.244458`; `∂E/∂x3 ≈ −0.091279 × 0.244458 ≈ −0.022314`.
8. `y4(1 − y4) ≈ 0.731059 × 0.268941 ≈ 0.196612`; `∂E/∂x4 ≈ 0.078239 × 0.196612 ≈ +0.015383`.
9. Weights into unit 5: `∂E/∂w53 ≈ −0.130399 × 0.425557 ≈ −0.055492`; `∂E/∂w54 ≈ −0.130399 × 0.731059 ≈ −0.095329`; `∂E/∂b5 ≈ −0.130399`.
10. Weights into the hidden units: now `y1 = 0`, so `∂E/∂w31 = ∂E/∂w41 = 0`; `∂E/∂w32 ≈ −0.022314`, `∂E/∂b3 ≈ −0.022314`; `∂E/∂w42 ≈ +0.015383`, `∂E/∂b4 ≈ +0.015383`.

Check: `∂E/∂w53 ≈ −0.055492` is the second entry of section 7's table. A finite-difference check:

<!-- run:DOC04-31 -->
```python
import math

sig = lambda t: 1 / (1 + math.exp(-t))
names = ("w31", "w32", "b3", "w41", "w42", "b4", "w53", "w54", "b5")
w0 = dict(w31=0.5, w32=-0.4, b3=0.1, w41=-0.3, w42=0.8, b4=0.2, w53=0.7, w54=-0.6, b5=0.05)


def error(w, y1=0.0, y2=1.0, d=1.0):
    y3 = sig(y1 * w["w31"] + y2 * w["w32"] + w["b3"])
    y4 = sig(y1 * w["w41"] + y2 * w["w42"] + w["b4"])
    return 0.5 * (sig(y3 * w["w53"] + y4 * w["w54"] + w["b5"]) - d) ** 2


h = 1e-6
for n in names:
    up, down = dict(w0), dict(w0)
    up[n] += h
    down[n] -= h
    print(f"{n}: {(error(up) - error(down)) / (2 * h):+.6f}", end="   ")
print()
```

<!-- out:DOC04-31 -->
```text
w31: +0.000000   w32: -0.022314   b3: -0.022314   w41: +0.000000   w42: +0.015383   b4: +0.015383   w53: -0.055492   w54: -0.095329   b5: -0.130399
```

</details>

**Problem 2 (by hand: momentum under a constant gradient).** A weight has gradient `g = 1` at every sweep, `ε = 0.1`, `α = 0.9`, `Δw(0) = 0`. Compute the first four changes by equation (9), then the limit.

<details><summary>Solution</summary>

1. `Δw(1) = −0.1 × 1 + 0.9 × 0 = −0.1`.
2. `Δw(2) = −0.1 + 0.9 × (−0.1) = −0.1 − 0.09 = −0.19`.
3. `Δw(3) = −0.1 + 0.9 × (−0.19) = −0.1 − 0.171 = −0.271`.
4. `Δw(4) = −0.1 + 0.9 × (−0.271) = −0.1 − 0.2439 = −0.3439`.
5. Pattern: `Δw(s) = −0.1(1 + 0.9 + ... + 0.9^(s−1)) = −0.1(1 − 0.9^s)/(1 − 0.9) = −(1 − 0.9^s)`. Check: `s = 4` gives `−(1 − 0.6561) = −0.3439`.
6. Limit: `−0.1/(1 − 0.9) = −1`, ten times the plain step. This is the `1/(1 − α)` of section 8 and of the investigation above.

</details>

**Problem 3 (find and repair).** This function is meant to return the summed gradient of half squared error over the four XOR cases, in the flat order of section 3. It has three bugs. Find them by reasoning, then confirm with a finite-difference check.

```python
def buggy_gradient(W1, b1, W2, b2, X, d, eps=0.1):
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = y - d                                    # bug?
    gW2 = H.T @ dx5
    W2 = W2 - eps * gW2                            # bug?
    dxh = np.outer(dx5, W2) * H * (1 - H)
    gW1 = X.T @ dxh
    gb1 = dxh[-1]                                  # bug?
    return np.concatenate([gW1.ravel(), gb1, gW2, [dx5.sum()]])
```

<details><summary>Solution</summary>

1. Line 4: `dx5 = y - d` is the BCE seed. For half squared error it must be `(y - d) * y * (1 - y)` (equations (4) and (5)).
2. Line 6: `W2` is updated before the hidden derivatives use it, so equation (7) sees a weight that did not produce the error (section 6's common mistake). Delete the line; updates belong to the optimizer, after all derivatives.
3. Line 9: `dxh[-1]` keeps the last case's bias derivative; the bias is shared by all cases, so it must be `dxh.sum(0)` (section 7's common mistake).

<!-- run:DOC04-32 -->
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])
theta0 = np.array([0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05])
unpack = lambda t: (t[:4].reshape(2, 2), t[4:6], t[6:8], t[8])


def total_error(t):
    W1, b1, W2, b2 = unpack(t)
    y = 1 / (1 + np.exp(-((1 / (1 + np.exp(-(X @ W1 + b1)))) @ W2 + b2)))
    return 0.5 * ((y - d) ** 2).sum()


def buggy_gradient(W1, b1, W2, b2, eps=0.1):
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = y - d
    gW2 = H.T @ dx5
    W2 = W2 - eps * gW2
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return np.concatenate([(X.T @ dxh).ravel(), dxh[-1], gW2, [dx5.sum()]])


def repaired_gradient(W1, b1, W2, b2):
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dx5 = (y - d) * y * (1 - y)
    dxh = np.outer(dx5, W2) * H * (1 - H)
    return np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])


h = 1e-6
numeric = np.array([(total_error(theta0 + h * e) - total_error(theta0 - h * e)) / (2 * h) for e in np.eye(9)])
for name, g in (("buggy", buggy_gradient(*unpack(theta0))), ("repaired", repaired_gradient(*unpack(theta0)))):
    print(f"{name:8s} largest gap to finite differences: {np.abs(g - numeric).max():.2e}")
```

<!-- out:DOC04-32 -->
```text
buggy    largest gap to finite differences: 8.28e-02
repaired largest gap to finite differences: 1.01e-10
```

The buggy version is off by up to 0.08, more than the size of most true derivatives (which are below 0.02); the repaired version agrees to about 1e-10.

</details>

**Problem 4 (explain aloud).** At the tutorial's all-zero start of the six-bit network, the first gradient has 14 zeros: no hidden weight or hidden bias moves. Explain aloud, in four or five sentences, why this happens, why the hidden units nevertheless learn later, and why an initialization with two identical hidden units (not all zero) would never learn the task.

<details><summary>Solution</summary>

A model answer: "Equation (7) multiplies each hidden unit's output derivative by its outgoing weight, so zero outgoing weights give zero hidden derivatives on the first sweep. The output-weight derivatives are 3 and 3 and the bias derivative is 6, so the first update makes the outgoing weights −0.3 and −0.3 and opens a derivative path into the hidden layer. With equal incoming weights, hidden biases, outgoing weights and velocities, the two units still receive identical updates and remain one repeated feature. Thresholding one sigmoid feature followed by a sigmoid output gives an affine half-space or a constant decision, neither of which can classify the symmetry task. The units must escape that identical-feature restriction; random initialization is one way, and the fixed unequal parameters in DOC04-26 are another." (Sections 6 and 10; DOC04-28 shows the identical-unit case on XOR.)

</details>

**Problem 5 (coding, ML-connected: reproduce a reported table).** REPORT.md (not included in public edition) lists, for seeds 0 to 4, the initial and final half SSE of the six-bit network after exactly 1,425 sweeps. Using only the conventions stated in the tutorial and [SOURCE.md](SOURCE.md) (lexicographic data; `numpy.random.default_rng(seed).uniform(-.3, .3, size=17)` in the flat order of section 3; zero velocity; `ε = .1`, `α = .9`; summed gradient; two-branch sigmoid), write an independent trainer and compare your numbers with the report.

<details><summary>Solution</summary>

<!-- run:DOC04-33 -->
```python
from itertools import product

import numpy as np

X = np.array(list(product((0.0, 1.0), repeat=6)))
Y = np.all(X == X[:, ::-1], axis=1).astype(float)[:, None]


def sigmoid(v):
    out = np.empty_like(v)
    pos = v >= 0
    out[pos] = 1 / (1 + np.exp(-v[pos]))
    e = np.exp(v[~pos])
    out[~pos] = e / (1 + e)
    return out


def loss_and_gradient(theta):
    W1, b1, W2, b2 = theta[:12].reshape(6, 2), theta[12:14], theta[14:16].reshape(2, 1), theta[16:]
    H = sigmoid(X @ W1 + b1)
    P = sigmoid(H @ W2 + b2)
    err = P - Y
    dz = err * P * (1 - P)
    da = (dz @ W2.T) * H * (1 - H)
    g = np.concatenate([(X.T @ da).ravel(), da.sum(0), (H.T @ dz).ravel(), dz.sum(0)])
    return 0.5 * float(np.sum(err * err)), g, P


print("seed  initial half-SSE  final half-SSE  errors  symmetric recall")
for seed in range(5):
    theta = np.random.default_rng(seed).uniform(-0.3, 0.3, size=17)
    velocity = np.zeros(17)
    initial = loss_and_gradient(theta)[0]
    for sweep in range(1425):
        _, g, _ = loss_and_gradient(theta)
        velocity = 0.9 * velocity - 0.1 * g
        theta = theta + velocity
    final, _, P = loss_and_gradient(theta)
    pred = P >= 0.5
    errors = int((pred != (Y == 1)).sum())
    print(f"{seed:4d}  {initial:16.9f}  {final:14.9f}  {errors:3d}/64  {int((pred & (Y == 1)).sum()) / 8:.3f}")
```

<!-- out:DOC04-33 -->
```text
seed  initial half-SSE  final half-SSE  errors  symmetric recall
   0       9.387318707     3.999986111    8/64  0.000
   1       6.427427055     0.007304621    0/64  1.000
   2       9.927052747     3.999987605    8/64  0.000
   3       8.348842796     3.497208299    8/64  0.000
   4      10.900727735     3.999994547    8/64  0.000
```

All five rows agree with REPORT.md (not included in public edition)'s table to the 9 printed decimals: seed 1 learns the whole task (0 errors), seeds 0, 2, 3 and 4 end with 8 errors and symmetric recall 0. An independent implementation from the written conventions reproducing the reported numbers is evidence that the conventions are complete. It is not evidence about the 1986 run, whose seed is unknown.

</details>

**Problem 6 (ML-connected: minibatches).** A colleague trains the six-bit network with 4 minibatches of 16 cases per pass, a **mean** gradient per minibatch, and an update after each minibatch, with no momentum. (a) What learning rate makes one minibatch update equal to `ε = 0.1` applied to that minibatch's **summed** gradient? (b) Are four such updates the same as one sweep of the letter's scheme with `ε = 0.1`? Predict, then check at the all-zero start, where the first sweep's gradient is known (section 6).

<details><summary>Solution</summary>

(a) The mean over 16 cases is the sum divided by 16, so `ε_mean = 16 × 0.1 = 1.6` gives the same step for that minibatch.

(b) No. After the first minibatch update, the parameters change, so the second minibatch's gradient is computed at different parameters. Four updates are equal to one sweep only if the gradients were all computed at the same parameters (the tutorial's section 7).

<!-- run:DOC04-34 -->
```python
from itertools import product

import numpy as np

X = np.array(list(product((0.0, 1.0), repeat=6)))
Y = np.all(X == X[:, ::-1], axis=1).astype(float)[:, None]


def gradient(theta, rows):
    W1, b1, W2, b2 = theta[:12].reshape(6, 2), theta[12:14], theta[14:16].reshape(2, 1), theta[16:]
    H = 1 / (1 + np.exp(-(X[rows] @ W1 + b1)))
    P = 1 / (1 + np.exp(-(H @ W2 + b2)))
    dz = (P - Y[rows]) * P * (1 - P)
    da = (dz @ W2.T) * H * (1 - H)
    return np.concatenate([(X[rows].T @ da).ravel(), da.sum(0), (H.T @ dz).ravel(), dz.sum(0)])


theta0 = np.zeros(17)
sweep = theta0 - 0.1 * gradient(theta0, np.arange(64))
batched = theta0.copy()
for b in range(4):
    rows = np.arange(16 * b, 16 * (b + 1))
    batched = batched - 1.6 * gradient(batched, rows) / 16
np.set_printoptions(precision=4, suppress=True)
print("one sweep, sum, eps 0.1:      last three", sweep[-3:], "  hidden all zero:", bool(np.all(sweep[:14] == 0)))
print("4 minibatches, mean, eps 1.6: last three", batched[-3:], "  hidden all zero:", bool(np.all(batched[:14] == 0)))
```

<!-- out:DOC04-34 -->
```text
one sweep, sum, eps 0.1:      last three [-0.3 -0.3 -0.6]   hidden all zero: True
4 minibatches, mean, eps 1.6: last three [-0.2342 -0.2342 -0.4675]   hidden all zero: False
```

The sweep gives the tutorial's `−0.3, −0.3, −0.6` with all hidden parameters still 0. The minibatch run gives different output parameters, and its hidden parameters have already moved, because after the first minibatch the output weights are nonzero and equation (7) carries derivatives into the hidden layer within the same pass. Same data, same nominal step per case, a different algorithm.

</details>

**Problem 7 (by hand: translate the notation).** Rewrite the tutorial's `Dₙⱼ = δₙ W₂ⱼ₁ hₙⱼ(1 − hₙⱼ)` in the letter's notation, for one case, hidden unit 3 of the 2-2-1 network, naming the letter's equation used for each factor.

<details><summary>Solution</summary>

1. `Dₙⱼ` is `∂E/∂x3` (the derivative at hidden unit 3's total input).
2. `δₙ` is `∂E/∂x5` (equations (4) and (5) at the output).
3. `W₂ⱼ₁` is `w53` (the weight to unit 5 from unit 3; note the index order).
4. `δₙ W₂ⱼ₁` is `∂E/∂y3 = ∂E/∂x5 · w53` (equation (7), one term).
5. `hₙⱼ(1 − hₙⱼ)` is `y3(1 − y3)` (equation (5) applied at unit 3).
6. Together: `∂E/∂x3 = ∂E/∂x5 · w53 · y3(1 − y3)`. For the hand case: `−0.110192 × 0.7 × 0.228784 ≈ −0.017647`, the value in section 6's table.

</details>

## Notebook

The workbench [pqDOC04_learning_representations_by_backprop.ipynb](../../../notebooks/prereq_steps/pqDOC04_learning_representations_by_backprop.ipynb) follows this layer step by step on the 2-2-1 network: the forward pass (equations (1) and (2)); the sigmoid's slope with SymPy and finite differences; the error and the seed (equations (3) to (5)) against the cross-entropy seed; the backward pass (equations (6) and (7)) and the full table; a finite-difference check of every weight with a changeable `h`; one sweep and equation (8); momentum (equation (9)) for three sweeps; XOR training with a plot of the error curve for the `ε` and `α` you choose; the learned hidden representation before and after; the rounded Figure 1 network on all 64 inputs; and the momentum investigation of "Thinking like a researcher". Five "Try it" exercises with worked answers follow (a second case by hand, the cross-entropy seed bug, the hidden-unit permutation, the two-step momentum fixture, and the stationary constant predictor). It draws all six figures live from [fDOC04.py](../../../code/prereq_steps/figures/fDOC04.py), uses only the standard library, NumPy, Matplotlib and SymPy, and runs in a few seconds. The PyTorch comparison is in snippet DOC04-15 above, not in the notebook.

## Sources

**Primary sources**

- D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536 (9 October 1986), DOI [10.1038/323533a0](https://www.nature.com/articles/323533a0). Read for this layer in the [author-hosted scan](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf), opened 2026-12-08; its SHA-256 `d26997baf588222109d32545604a2a2ed400dc769a21fd49a5acdc4a955396ae` matches the one in [SOURCE.md](SOURCE.md). The scan has no text layer, so every quotation above was read from page images: the abstract and equations (1) and (2) on printed page 533; Figure 1 and its caption and equation (3) on page 534; equations (4) to (6) on page 534; equations (7) to (9), the per-case versus accumulated schemes, "To break symmetry we start with small random weights", the symmetry task and the local-minima paragraph on page 535. The scan carries the 1986 Nature copyright notice; it is linked, not copied.
- This folder's own records, read for this layer: [SOURCE.md](SOURCE.md), [PROTOCOL.md](PROTOCOL.md), REPORT.md (not included in public edition) (the five-seed table, reproduced to 9 decimals by DOC04-33), and [model.py](model.py) (line numbers cited in "Thinking like a researcher").

**Secondary sources to expand with**

- PyTorch 2.15 [Softmax](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Softmax.html) defines `Softmax(xᵢ) = exp(xᵢ)/Σⱼ exp(xⱼ)`. Its [CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) page requires probability targets with “the total distribution summing to 1”. Opened 2026-12-08 for the second review repair; these definitions support section 5's softmax derivation. DOC04-35 checks the two-class derivative with exact fractions.

- NumPy [numpy.outer](https://numpy.org/doc/2.5/reference/generated/numpy.outer.html), opened 2026-12-08 during review repair: “`out[i, j] = a[i] * b[j]`”. This is the element rule used in DOC04-18's new shape explanation.

- PyTorch 2.15 documentation: [torch.optim.SGD](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html), whose algorithm box gives the buffer `b_t ← μ b_(t−1) + (1 − τ) g_t` (with `b_1 = g_1`) and the step `θ_t ← θ_(t−1) − γ b_t`, with defaults `momentum = 0`, `dampening = 0`, `nesterov = False` (checked 2026-12-08; used in section 8's "Why a researcher cares"). The autograd mechanics used in DOC04-15 (`requires_grad`, `backward()`, `.grad`) are described in the [autograd tutorial and notes](https://docs.pytorch.org/docs/2.15/notes/autograd.html).
- Python 3.13 [math module](https://docs.python.org/3.13/library/math.html): its CPython implementation note says the module raises `OverflowError` "for results that overflow (for example, `exp(1000.0)`)", the behaviour shown in DOC04-08 (checked 2026-12-08). This is documented as an implementation detail of CPython.
- In this repository: the main tutorial's [chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) (backpropagation by hand on one ReLU unit) and [chapter 15](../../../tutorial/15_backprop_by_hand.md) (the backward pass of every Transformer layer, gradient checking in section 15.10 and the comparison with autograd in section 15.12); prereq lessons [045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) and [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md); and the neural-network chapters [01](../../research/neural_networks/01_neurons_and_representations.md) (which uses tanh hidden units) and [02](../../research/neural_networks/02_gradients_and_backpropagation.md) (which uses a binary cross-entropy output, so its seed is `p − y`, not the squared-error seed of this letter).

**Unverified**

- D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning internal representations by error propagation", *Parallel Distributed Processing*, volume 1, chapter 8. Not opened for this layer; nothing from it is quoted or used here. The tutorial's [SOURCE.md](SOURCE.md) describes it as a different primary work with a different symmetry run.
- The statement in section 4's "Why a researcher cares" that libraries use the two-branch form inside their log-sigmoid and logistic-loss functions was not checked against any library's source code for this layer.
- The remarks about modern interpretability methods (section 9) and model merging (section 10) are general orientation, not claims checked against a specific paper.
