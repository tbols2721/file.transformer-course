# Frozen protocol: batched dense NumPy reference, version 1

This protocol is declared before running the new implementation's numerical experiment. It preserves the existing scalar labs' model, parameter initialization, and XOR budget. It tests this authored implementation; it is not an empirical claim about real data, accelerator performance, or generalization. NumPy installation and repository dependency management belong to the parent task, not this experiment.

## Model and interfaces

Use float64 NumPy arrays on the CPU: X has shape (N,D), binary y has shape (N,1), W1 has shape (H,D), b1 has shape (1,H), W2 has shape (H,1), and b2 has shape (1,1). N,D,H are positive. Parameter flattening preserves the existing scalar order: W1 in hidden-major row order, b1, W2, b2. All public operations reject malformed ranks, shapes, nonfinite inputs, nonbinary targets, and bool or nonpositive dimensions/rates. Numerical kernels do not change caller data or parameters.

Forward: A=X@W1.T+b1, T=tanh(A), Z=T@W2+b2. The objective is the mean binary cross-entropy from logits, evaluated without logarithms of rounded probabilities. Backward starts with dZ=(sigmoid(Z)−y)/N and reduces each broadcast bias over the batch axis. The loss and its gradients each use one batch mean. This is manual array backpropagation, not an array-valued autodiff engine.

## Fixed initial states and examples

Initialization uses Python random.Random(seed), draws H·D uniform(-1,1) weights divided by sqrt(D), then H output weights divided by sqrt(H); all biases are zero. Every compared implementation receives the identical resulting flat list. NumPy's random generator is not substituted.

| Name | D | H | Seed | Examples (input; target) |
| --- | ---: | ---: | ---: | --- |
| d1_h2_seed2 | 1 | 2 | 2 | (−0.8;0), (0.4;1), (1.3;1) |
| d2_h3_seed7 | 2 | 3 | 7 | (0.2,−0.7;1), (1.3,0.4;0), (−0.8,0.6;1) |
| d3_h2_seed19 | 3 | 2 | 19 | (−0.4,0.7,1.1;0), (0.9,−0.6,0.3;1), (1.2,0.2,−0.8;1), (−0.7,−0.1,0.5;0) |
| singleton_d2_h3_seed7 | 2 | 3 | 7 | (0.2,−0.7;1) |

The first three fixtures reproduce the previous scalar comparison inputs; the fourth isolates N=1. These fixtures cover 44 parameter coordinates, nonsquare weights, and unequal batch and hidden widths. Check every coordinate, not a random sample.

## References and numerical gates

Build an independent scalar expression graph using the existing scalar tape primitives in `../autodiff/engine.py`. Compare array logits, mean loss, and every parameter gradient with it. Also compare loss and gradient with the existing manual scalar Network. The scalar references do not call the array forward or backward routines.

A separate Python/math forward expression, without NumPy kernels, scalar Network calls, or tape calls, supplies the finite-difference objective. Use central perturbations of fixed size h=10⁻⁵ in fresh flat lists. Divide by the actual representable upper-minus-lower span; reject collapsed or nonfinite perturbations, spans, objectives, and estimates. Record the largest midpoint shift and relative half-step asymmetry. The secant is centered at the representable midpoint, which need not equal the unperturbed parameter. This is an approximation and a corroborating implementation, not an independent specification of all mathematics.

Each ordinary comparison requires every coordinate to satisfy `abs(a−b) ≤ atol+rtol·max(abs(a),abs(b))`, with atol=10⁻¹² and rtol=10⁻¹⁰. Finite differences use atol=10⁻⁸ and rtol=10⁻⁵. Reject nonfinite or nonpositive comparison allowances. Report coordinate counts, largest absolute and scaled errors, and the worst coordinate. These tolerances and h are fixed; there is no epsilon sweep or result-based selection.

For each of the four fixtures, the eleven comparison groups are: scalar-AD loss, logits, gradient; manual loss and gradient; finite-difference gradient; one update versus the scalar-AD gradient at learning rate 0.5; duplicated-batch loss and gradient; and reversed-row-order loss and gradient. Duplicating a complete batch leaves its mean objective unchanged in real arithmetic. Finite-float comparisons use the stated tolerances.

Four additional hand-derived groups check a nonsquare affine intermediate, its two logits, and a zero-hidden-affine loss and complete gradient. Their exact constants and elementary tanh/log expressions are specified in the tests and recorded in the results.

## Deliberately wrong controls

On the fixed d3_h2_seed19 case, detect all four defects: taking only the first row for hidden bias gradient instead of reducing the batch; using X@W1 without its necessary transpose; dividing the already averaged gradient by N again; and subtracting a target of shape (N,) from logits of shape (N,1), creating a false (N,N) array. The transpose control must raise a shape error; the broadcast control must create the wrong shape and the correct public API must reject that target. The two numerical controls must fail the fixed comparison tolerance. These are falsification controls, not implementations eligible for model selection.

## Training and passing criteria

Train the full four-row XOR truth table, in 00,01,10,11 order, with D=2,H=4, seeds 0,1,2,3,4, learning rate 0.5, and exactly 4000 full-batch updates. These are the existing scalar labs' declared settings. Train only the array trajectory. At array states numbered 0,1,100,1000,4000, compare loss and every gradient with scalar AD and the manual scalar model: four comparison groups at each of 25 states. No claim of bitwise-identical separately trained trajectories is made. Record loss every 500 updates and the final probabilities/parameters. Each of the five runs must classify all four training inputs correctly at probability threshold 0.5 and finish with mean loss below 0.03.

The overall gate is all 148 comparison groups (44 fixture, four hand, 100 training-state), all four deliberately wrong controls detected, and all five training criteria satisfied. Counts describe declared checks, not independent statistical trials. Failures are reported, not hidden by changing seeds, tolerances, data, or budgets.

## Reproducible records and limits

The JSON contains this protocol's constants, raw fixture values, reference gradients, numerical estimates, controls, training summaries, Python/NumPy/platform metadata, and SHA-256 hashes of the array source, tests, protocol, and reused scalar source. The CLI prints JSON by default, writes only with an explicit `--output` path, and `--check` compares a fresh experiment with the saved record. Mathematical gates are evaluated before distinguishing provenance differences from numerical-record differences. Exact saved equality is scoped to the recorded runtime and platform; other builds can differ despite acceptable mathematical errors.

No timing benchmark is declared. No GPU, performance-scaling, mixed-precision, generalization, checkpoint-resume, optimizer-state, automatic array differentiation, or broad neural-network correctness claim is made. Extreme finite inputs may still overflow intermediate float64 arithmetic; invalid or nonfinite results must fail clearly. Underflow in stable exponential tails may round to zero.
