# Scalar reverse-mode autodiff laboratory

This laboratory builds a small automatic differentiation engine from ordinary Python functions, lists, and immutable tuple records. It then assembles the existing dense tanh network as scalar operations, compares every parameter derivative with two references, and trains the complete XOR truth table. The purpose is to understand graph structure and gradient accumulation; arrays, framework APIs, and advanced automatic differentiation remain later work.

The implementation uses only the standard library. All observations are authored synthetic fixtures. Read the earlier [gradient derivation](../02_gradients_and_backpropagation.md), [manual implementation](../from_scratch/network.py), and [finite-difference audit report](../GRADIENT_AUDIT_REPORT.md) first. Familiarity with Python functions, lists, tuples, loops, indexing, and exceptions is sufficient for the engine; no user-defined class is required by its API.

## Files and commands

| File | Role |
| --- | --- |
| [engine.py](engine.py) | Scalar primitives, tape validation, and reverse accumulation |
| [experiment.py](experiment.py) | Functional MLP graph, independent scalar objective, comparisons, control, and training |
| [test_engine.py](test_engine.py) | Hand identities, graph failures, domain checks, numerical comparisons, and external-directory CLI execution |
| results.json (not included in this public edition) | Actual fixed-protocol output with source hashes and runtime metadata |
| REPORT.md (not included in public edition) | Observations, interpretation, and remaining limitations |

Run from the course root:

```bash
uv run --offline python research/neural_networks/autodiff/experiment.py
uv run --offline python research/neural_networks/autodiff/test_engine.py
```

The experiment prints JSON and exits zero only when its stated comparison, control, and training gates pass. Its command-line interface accepts no protocol overrides. The tests include one complete experiment run from a temporary directory and compare it with the saved artifact. Exact artifact matching is scoped to the recorded source and runtime; inspect differing provenance separately from numerical failure.

## What the tape records

Start with an empty list. Each primitive forward operation appends one immutable node record and returns its integer index; sum and mean helpers compose those primitives. A record has the form:

```text
(computed_value, ((parent_index, local_partial), ...))
```

A leaf has no parents. For a multiplication node z=a×b, the edges record ∂z/∂a=b and ∂z/∂b=a, evaluated at the current forward values. An addition stores a local partial of one for each input. Parent indices must be strictly smaller than the new node's index, so the append order is already a topological order: inputs precede operations that consume them.

For x=2 and z=x×x, the tape contains:

```text
index 0: (2.0, ())
index 1: (4.0, ((0, 2.0), (0, 2.0)))
```

Both multiplication input slots refer to x. **Both edges must remain.** They represent two terms in the chain rule, not an accidental duplicate to remove. Seeding z's adjoint with one produces x's adjoint `1×2+1×2=4`.

An adjoint for node i means the derivative of the chosen scalar output with respect to that node's value. The tape stores local partials; the backward pass combines them into these output-dependent adjoints. A node's local derivative and its final adjoint are different quantities.

## Engine interface

Every operation takes the tape as its first argument. Operation inputs are node indices, except a leaf's numeric value and the loss primitive's fixed numeric target.

| Function | Meaning |
| --- | --- |
| `leaf(tape, number)` | Append a finite scalar with no parent edges |
| `value(tape, index)` | Read a validated node's stored value |
| `add(tape, left, right)` | Add two node values; retain both edges |
| `mul(tape, left, right)` | Multiply two values; retain both input-slot edges |
| `neg(tape, node)` | Negation, with local partial −1 |
| `exp(tape, node)` | Exponential, with local partial equal to its output |
| `log(tape, node)` | Natural logarithm for a positive input, local partial 1/x |
| `tanh(tape, node)` | Hyperbolic tangent, local partial 1−tanh²(x) |
| `binary_loss(tape, logit, target)` | Stable BCE value and sigmoid(logit)−target local partial |
| `sum_nodes(tape, nodes)` | Build additions; an empty sum creates a zero leaf |
| `mean_nodes(tape, nodes)` | Build a sum and multiply by a reciprocal count; reject an empty input |
| `validate(tape)` | Check record structure, finite numbers, and earlier-parent topology |
| `backward(tape, output, seed=1.0)` | Return a new adjoint list for the selected scalar output |

Leaves accept finite Python integers or floats and store floats. Booleans are rejected despite Python's numeric treatment of them. Indices must be existing nonnegative integers, excluding booleans. Loss targets must be numeric zero or one and are fixed data, not differentiable nodes. Logarithms require positive inputs; all stored values and local partials must be finite. Underflow or saturation can still round a very small value or derivative to zero, so finite-value checks do not imply exact arithmetic.

Integer node handles are local to their tape. Passing an index obtained from another tape is a caller error. Range and structural checks cannot detect this mix-up when that integer also names a valid node in the receiving tape; keep each tape and its handles together.

The list should be managed through the append operations. Do not change recorded values or edges manually. Structural validation can reject a self edge or a nonfinite partial, but it cannot prove that an arbitrary hand-written partial is the derivative of its claimed operation. It also cannot repair stale values after someone changes a previously used parameter.

## Reverse traversal and shared paths

`backward` validates the whole tape, finds the selected output's ancestors, allocates a fresh zero-filled adjoint list, and assigns the requested output seed. It then scans the already topologically ordered tape in descending index order, skipping nodes outside the ancestor set. No additional sorting is needed. Counting all tape nodes V and edges E, validation, ancestor discovery, and this scan require O(V+E) work under ordinary constant-time index and set operations. For every ancestor edge it performs:

```text
parent_adjoint += node_adjoint × local_partial
```

The addition matters. A node can influence the output through several paths. All downstream uses have been processed when its turn arrives in reverse order, so its accumulated adjoint includes every such contribution. Only output ancestors propagate derivatives. Disconnected nodes and later descendants of the chosen output remain zero, although their records are still structurally validated.

Calling `backward` twice does not add yesterday's gradients to today's: each result is a fresh list and the tape is unchanged. A negative seed scales every reachable adjoint by that negative number. A zero seed gives zero adjoints. For a fixed seed s, this computes derivatives of s times the selected scalar output.

The experiment's path-multiplicity control uses `q=x²`, `left=3q`, `right=q+x`, and `f=left+right`. At x=2, f=18 and `df/dx=8x+1=17`. An intentionally incorrect routine overwrites the parent's adjoint rather than adding contributions and returns six. This demonstrates both reuse of q across a diamond-shaped graph and the two input slots of x×x. The faulty routine is confined to the experiment; it does not alter the engine.

## Build the MLP from primitives

`mlp_loss_and_gradients(parameters, inputs, hidden, examples)` constructs a fresh tape for every call. Its returned dictionary contains `loss`, `gradient`, `logits`, and `tape_nodes`. The gradient list follows the existing parameter order:

1. Input weights, one hidden-unit row at a time.
2. Hidden biases.
3. Output weights.
4. The scalar output bias.

Each parameter has one leaf reused across every observation. Input values have separate leaves for each row. For each hidden unit, multiply feature leaves by weight leaves, add the hidden bias, and apply tanh. Multiply the hidden activations by output weights, add the output bias, and apply the stable binary-loss primitive. Finally average the losses once. Shared parameter leaves accumulate contributions from all examples automatically.

`backward` computes adjoints for constants and inputs as well, but the returned optimizer gradient selects only the parameter leaf indices. Having an adjoint does not automatically make an input a trainable parameter; that is an application decision.

After updating a parameter vector, build a new tape. The previous tape contains values and local partials from the previous state. This implementation has no automatic invalidation, mutable parameter nodes, saved-graph reuse, optimizer objects, or checkpoint format.

## Fixed comparisons and training

The comparison fixtures are the same three declared cases as the earlier gradient audit: input/hidden widths 1/2, 2/3, and 3/2, with seeds 2, 7, and 19. Their 7, 13, and 11 parameters give 31 checked coordinates. The complete data and initial parameters appear in the raw record.

There are three routes to a derivative comparison:

- The new tape engine propagates scalar local partials through the composed graph.
- The existing `Network.loss_and_gradients` uses its explicitly derived network-specific backward formulas.
- An independent scalar forward expression is perturbed one parameter at a time. It calls neither the tape nor the manual network.

For each coordinate a and reference b, acceptance requires `|a−b|≤atol+rtol·max(|a|,|b|)`. Manual comparisons use atol=10⁻¹² and rtol=10⁻¹⁰. Finite differences use fixed epsilon 10⁻⁵, atol=10⁻⁸, and rtol=10⁻⁵. They divide by the actual separation of the representable perturbed points and reject collapsed steps. As in the earlier audit, an asymmetric floating-point pair is centered at a shifted midpoint; this scalar experiment does not claim exact arithmetic or a universally suitable epsilon.

XOR training uses seeds 0–4, two inputs, four hidden tanh units, 17 parameters, learning rate 0.5, and 4000 full-batch updates. All four truth-table rows are training data. The gate requires four correct training classifications and final mean BCE below 0.03 for each seed. There is no held-out test or generalization claim.

The manual reference is evaluated at the same autodiff-trained parameter states at steps 0, 1, 100, 1000, and 4000. It does not run a separate training trajectory. These comparisons check local agreement along the observed training paths without assuming bitwise-identical arithmetic ordering between implementations. The parameter graph is rebuilt at each evaluation.

## Limits and next questions

This is introductory scalar reverse mode. It has no array broadcasting, vectorized kernels, arbitrary multi-output API, forward-mode JVP operation, higher-order derivative graph, automatic branching analysis, differentiable indexing, memory planner, or distributed execution. The local partials are ordinary numbers, so another call to `backward` does not differentiate the previous gradient computation.

All three MLP routes share the intended mathematical model and loss formula. Independent code and finite differences can reveal many errors, but they cannot rule out every shared conceptual mistake. Hand examples, explicit assumptions, and later comparisons with independent frameworks remain necessary. Training success on a four-row table does not establish a scalable autodiff framework or a completed deep-learning research program.

Observed report (not included in public edition) · [Research program](../README.md) · [Course map](../../../COURSE_MAP.md)
