# Finite-difference gradient audit results

This audit checks whether the dense network's explicit backward pass agrees locally with finite differences of its scalar mean binary cross-entropy objective. At the fixed primary epsilon 10⁻⁵, all 31 parameter derivatives across three declared cases passed the stated absolute-plus-relative tolerance. Both deliberately incorrect gradient rules were rejected in every case, including every coordinate. This is evidence of backward consistency at these parameter states, not a proof that the network or its gradients are universally correct.

Run on 2026 October 04 on Linux `example-gpu-host`, aarch64, CPython 3.14.8. The implementation, fixtures, comparisons, and tests use only the Python standard library. No optimization updates, downloads, model selection, or external dependencies were involved.

## Frozen protocol

The complete record is [results/gradient_audit.json](results/gradient_audit.json). The [auditor](from_scratch/gradient_audit.py) declares its fixtures, epsilon sweep, primary epsilon, tolerances, and controls in source. These settings were fixed before the first audit run and were not adjusted in response to the observed pass counts.

| Case | Input width | Hidden width | Seed | Batch size | Parameters |
| --- | --- | --- | --- | --- | --- |
| `d1_h2_seed2` | 1 | 2 | 2 | 3 | 7 |
| `d2_h3_seed7` | 2 | 3 | 7 | 3 | 13 |
| `d3_h2_seed19` | 3 | 2 | 19 | 4 | 11 |

The initialization is exactly `Network.initialize(inputs, hidden, seed)`, with no subsequent parameter edits or training. The authored `(input, target)` observations are:

- First case: `([-0.8],0)`, `([0.4],1)`, `([1.3],1)`.
- Second case: `([0.2,-0.7],1)`, `([1.3,0.4],0)`, `([-0.8,0.6],1)`.
- Third case: `([-0.4,0.7,1.1],0)`, `([0.9,-0.6,0.3],1)`, `([1.2,0.2,-0.8],1)`, `([-0.7,-0.1,0.5],0)`.

The sweep is `10⁻²,10⁻³,10⁻⁴,10⁻⁵,10⁻⁶,10⁻⁷,10⁻⁸`. The primary acceptance epsilon is **10⁻⁵**, with absolute tolerance **10⁻⁸** and relative tolerance **10⁻⁵**. For a claimed analytical coordinate g and its finite-difference estimate n, the rule is:

```text
absolute_error = |g−n|
allowed_error = 10⁻⁸ + 10⁻⁵ max(|g|,|n|)
scaled_error = absolute_error / allowed_error.
```

A case passes at a given epsilon only if every coordinate has scaled error at most one. The scaled error is an error-to-allowance ratio, not a percentage or an ordinary relative error. The positive absolute floor gives a defined comparison near zero. The raw record includes both maximum absolute error and maximum scaled error, their potentially different worst coordinates, all numerical gradient vectors, and failed coordinate indices.

Each case must also have maximum absolute analytical gradient at least 10⁻³. This guards against negative controls becoming vacuous near a stationary point. Observed maxima were approximately 0.413632, 0.175867, and 0.166346. All individual coordinates were nonzero too; the respective minimum absolute signals were 0.0677920, 0.000700823, and 0.00610427. The guard is on the maximum, not a claim that every coordinate exceeds 10⁻³.

## Numerical stencil and oracle scope

In real arithmetic, the centered quotient for coordinate i is `(L(θ+h e_i)−L(θ−h e_i))/(2h)`. Floating-point addition may not produce the requested displacements exactly. The implementation uses the actual representable upper and lower parameter values, divides by their actual separation, and records their two half-steps, relative asymmetry, and midpoint offset. A collapsed or nonfinite perturbation is rejected instead of yielding an apparently perfect zero derivative.

If the actual half-steps differ, this secant is centered at a slightly shifted midpoint; it approximates the derivative there, not exactly at the original parameter. The audit compares it with the analytical derivative at the original point while exposing that shift. Every primary-epsilon stencil in these cases was exactly symmetric as represented. The largest relative half-step asymmetry anywhere in the sweep was approximately **2.78 × 10⁻¹⁵**, and the largest absolute midpoint shift was **2.78 × 10⁻¹⁷**; the raw record retains every stencil. These observations do not guarantee small asymmetry for arbitrary parameter scales or steps.

The analytical values come from `Network.loss_and_gradients`. Perturbed losses instead call `Network.forward` and `binary_loss`, sum the individual losses, and divide by the batch size. They do not execute backpropagation. The two routes still share forward computations and the scalar loss definition. Therefore, agreement can miss a bug shared by those components; the separate hand-forward tests remain necessary.

Each perturbed point is a fresh list, and its evaluation constructs a separate network. The source network's parameters and caller's parameter list are never modified, including when evaluation raises. The helper rejects nonfinite objective values, gradients, tolerances, or comparison results, as well as invalid domains and unrepresentable steps.

## Observed primary checks

The following rounded summaries come from the saved raw output. Coordinate labels use zero-based hidden-unit and input indices.

| Case | Maximum absolute discrepancy | Maximum scaled discrepancy | Worst scaled coordinate |
| --- | --- | --- | --- |
| `d1_h2_seed2` | 1.24311 × 10⁻¹¹ | 9.93709 × 10⁻⁶ | `hidden_bias[0]` |
| `d2_h3_seed7` | 1.28290 × 10⁻¹¹ | 6.64379 × 10⁻⁴ | `W[1,1]` |
| `d3_h2_seed19` | 9.85327 × 10⁻¹² | 2.79537 × 10⁻⁵ | `hidden_bias[0]` |

All are below the per-coordinate acceptance limit of one. No observed zero discrepancy is used as evidence of exact mathematical equality.

## Diagnostic sweep

These are the maximum scaled discrepancies in each case at each predeclared epsilon:

| Epsilon | First case | Second case | Third case | Cases within tolerance |
| --- | --- | --- | --- | --- |
| 10⁻² | 2.11246 | 4.81414 | 8.63134 | 0/3 |
| 10⁻³ | 0.0211265 | 0.0481444 | 0.0863185 | 3/3 |
| 10⁻⁴ | 0.000210205 | 0.000481748 | 0.000857464 | 3/3 |
| 10⁻⁵, primary | 0.00000993709 | 0.000664379 | 0.0000279537 | 3/3 |
| 10⁻⁶ | 0.000161058 | 0.00594922 | 0.000362735 | 3/3 |
| 10⁻⁷ | 0.000484495 | 0.0170758 | 0.00348824 | 3/3 |
| 10⁻⁸ | 0.00758492 | 0.241922 | 0.0277668 | 3/3 |

The coarse 10⁻² step failed at 4, 8, and 6 coordinates respectively. The other eighteen case/epsilon comparisons passed. Discrepancies decreased when moving from coarse to intermediate steps, then generally increased at the smallest steps. This is consistent with a change from truncation-dominated error to cancellation and rounding effects. The pattern does not isolate every numerical error source or establish an optimal step for other problems.

The sweep is **audit-only evidence**. Its best result is not used to select epsilon, change the acceptance rule, or tune training. For example, the second case has a smaller maximum scaled discrepancy at 10⁻⁴ than at the fixed primary 10⁻⁵; the primary check remains unchanged. A successful audit does not require every diagnostic epsilon to pass.

## Deliberate negative controls

The controls compare the same primary finite differences with altered claimed gradients. `reversed_sign` replaces g by −g. `double_averaging` replaces the already averaged mean-loss gradient g by g divided by batch size once more. These controls modify only the compared vector; they do not change the network implementation, its loss, or its parameters.

| Case | Reversed-sign maximum scaled error | Double-averaging maximum scaled error | Failed coordinates in each control |
| --- | --- | --- | --- |
| `d1_h2_seed2` | 199,518 | 66,505.9 | 7/7 |
| `d2_h3_seed7` | 198,869 | 66,289.7 | 13/13 |
| `d3_h2_seed19` | 198,805 | 74,551.8 | 11/11 |

All six control comparisons were detected. The signal guard and observed failed coordinates make this stronger than a control tested only at zero gradients. These two faults are examples, not an exhaustive catalogue of possible backward-pass bugs.

## Reproduction and validation

From the course root, the actual commands were:

```bash
.venv/bin/python -B research/neural_networks/from_scratch/gradient_audit.py > research/neural_networks/results/gradient_audit.json
.venv/bin/python -B research/neural_networks/from_scratch/test_gradient_audit.py
```

The auditor exited zero, meaning all three primary checks and signal guards passed and all six controls were detected. It would exit one for failure of that declared audit gate. Five test methods passed. They cover a hand-derived quadratic gradient, the known ε² central-difference term for a cubic, an asymmetric representable stencil for a linear function, the tolerance rule and controls, domain/nonfinite/collapse rejection, unchanged original inputs, protocol repeatability, and CLI execution outside the course directory.

One audit evaluates **434 perturbed scalar objectives**: two evaluations for each of 31 coordinates at seven epsilons. There are also three unperturbed scalar-loss consistency checks. Controls reuse the primary numerical gradients. This is a modest correctness experiment, not a training-throughput benchmark.

The JSON records Python implementation/version, OS, architecture, and SHA-256 hashes of `network.py` and `gradient_audit.py`. Exact saved-result equality is deliberately a **same-source, same-recorded-runtime evidence check**. A different recorded runtime or changed source hash produces a specific test failure before the full output comparison; that does not by itself show that the gradient formulas are wrong. Different machines or math-library builds may also change floating-point results despite matching the recorded metadata. Inspect the new run and its numerical criteria before replacing a baseline record; this report makes no cross-platform bitwise reproducibility claim.

## Limits

This checks three synthetic parameter states and one smooth tanh/BCE architecture. It does not prove gradients for every state, verify an independent forward implementation, test nonsmooth activation boundaries, establish stable behavior for arbitrary scales, or demonstrate generalization. Later studies must add independent reference implementations, shared-parameter accumulation, deeper graphs, masks, batch conventions, additional dtypes, and framework comparisons. No result here substitutes for those experiments.

[Auditor source](from_scratch/gradient_audit.py) · [Tests](from_scratch/test_gradient_audit.py) · [Research program](README.md)
