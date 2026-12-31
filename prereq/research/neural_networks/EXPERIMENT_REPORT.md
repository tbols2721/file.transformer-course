# Dense neural network laboratory results

The first laboratory trains a 17-parameter dense tanh network to fit the complete four-row XOR truth table. Every declared seed fit all four training cases. This demonstrates the implemented forward pass, explicit backpropagation, and chosen update protocol at this scale. There is no held-out evaluation or generalization claim.

## Recorded protocol

Run date: 2026 October 04. Host: Linux `example-gpu-host`, ARM64. Interpreter: CPython 3.14.8 from the course uv environment. Dependencies: Python standard library only. Data: the four authored binary pairs 00,01,10,11 with targets 0,1,1,0. No collection, download, split, augmentation, or filtering occurred.

Architecture: two inputs, four tanh hidden units, one scalar logit, sigmoid for prediction. Parameters: eight input weights, four hidden biases, four output weights, one output bias. Objective: mean binary cross-entropy, evaluated directly from logits using a stable expression. Optimizer: full-batch gradient descent, learning rate 0.5, 4000 updates. Initialization and all five seeds 0–4 were fixed by the laboratory protocol. The declared success threshold was four correctly classified training cases and final mean loss below 0.03.

The [raw JSON record](results/xor_reference.json) includes trajectories and probabilities for every seed. It was produced by the current runner's `experiment` function, not transcribed from an external benchmark. Run `train.py --seed N` to reproduce an individual row. No timing or hardware-performance claim is made.

## Observed results

| Seed | Initial mean loss | Final mean loss | Correct training cases | Maximum initial gradient absolute discrepancy |
| --- | --- | --- | --- | --- |
| 0 | 0.694196128 | 0.000602141 | 4/4 | 7.58 × 10⁻¹¹ |
| 1 | 0.693949365 | 0.001185221 | 4/4 | 9.31 × 10⁻¹¹ |
| 2 | 0.692582694 | 0.001300311 | 4/4 | 9.30 × 10⁻¹¹ |
| 3 | 0.696884344 | 0.001192800 | 4/4 | 9.22 × 10⁻¹¹ |
| 4 | 0.704239580 | 0.001052060 | 4/4 | 7.48 × 10⁻¹¹ |

For seed zero, probabilities in 00,01,10,11 order were approximately 0.000317, 0.999474, 0.999265, 0.000830. Thresholding at 0.5 gives the required labels. The maximum discrepancy compares every analytic parameter derivative with a central difference using ε=10⁻⁶ at initialization. It measures local numerical agreement, not a proof over every possible parameter state.

## Correctness and failure evidence

The test suite checked a hand-computable forward example, all parameter gradients at three nonsymmetric fixtures, mean versus individual-example gradients, a small descent step, finite losses at logits ±1000, invalid-input handling, and all five training runs. It also established the expected all-zero-initialization failure: balanced XOR has zero gradients at that parameter state, and one update leaves every parameter zero.

A checkpoint test compared 300 uninterrupted updates with 123 updates, JSON serialization and restoration, then 177 further updates at seed three. Final parameter lists, completed-step counts, and final loss were exactly equal on this runtime. This result applies to the present deterministic full-batch optimizer, whose continuation requires no random state or momentum buffers.

Independent review reconstructed the forward equations and checked gradients in six input/hidden shapes beyond just the default configuration; the largest reported absolute discrepancy was 1.20 × 10⁻¹⁰. Review also found and prompted corrections to zero-step rate validation, null checkpoint handling, oversized numeric rejection, and schema typing. The regression cases now belong to the test suite.

## What remains untested

No claim is made about unseen continuous inputs, real data, calibration, robustness, other architectures, very deep gradient propagation, GPU execution, stochastic optimizers, or distributed recovery. Five successful fixed seeds do not prove optimization will succeed for every initialization. The XOR affine-limit proof establishes a restriction of a particular model class; it is separate from the empirical finding that this nonlinear implementation trained successfully.

Later studies must add held-out data and baselines, vectorized and framework implementations, deeper networks, initialization and optimizer ablations, statistical uncertainty, and systems measurements. Those are tracked in the [research program](README.md).
