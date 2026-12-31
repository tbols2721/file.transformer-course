# Read the mathematics into code

Begin with the [tutorial](TUTORIAL.md) and [eight-event arithmetic](WORKED_TRACE.md). This bridge connects loops and ownership to the actual scalar model (not included in public edition) and [ordinary code-reading guide](CODE_GUIDE.md). The unchanged API proposal (not included in public edition) remains historical context; no canonical wrapper or relocated scientific package is supplied.

## First reconstruct the measurement and state ownership

For one association row, expand the dot product before using array notation. Four-cell row 2 is `(1,1,0)`, so input `(1,0,1)` gives `1×1+1×0+0×1=1`; threshold one yields activity one. Generic `C` has association rows and sensory columns. A learner should name both index ranges before translating `sum_k C[j,k]x_k` into a loop.

The [Python control-flow lesson](../../lessons/04_python/032_control_flow_and_invariants.md) explains iteration and invariants; the [function-contract lesson](../../lessons/04_python/034_functions_scope_and_contracts.md) explains inputs, returns and validation. The following is deliberately **pseudocode**, not Python presented as runnable source:

```text
for association row j:
    start origin_sum at zero
    for sensory coordinate k:
        add fixed C[j,k] times x[k]
    store origin_sum and whether it meets fixed theta[j]
```

The loop visits every stored origin coordinate, even when many coefficients are zero. An implementation may optimize zero terms only after preserving the same fixed function. It may not introduce trained origin coefficients or thresholds merely because arrays resemble a dense layer.

## Read old values before proposing new values

Use two pure calculations: free scores from raw bits/old values, then actual activity from a forced source membership. A third calculation proposes `V_new=V_old+a`. Under alpha, the gain loop iterates over cells, never over response memberships or classifier mistakes. Keep the observations that justified each step rather than recording only final V.

The [copying lesson](../../lessons/04_python/033_collections_mutation_and_copying.md) explains why another name for a mutable list is not another state. The transition must return separately owned new values. Advancing one comparison arm cannot advance another. A read-only evaluator cannot update V or the event cursor. These properties matter before deciding how to serialize records.

For event 3, a useful reconstruction checkpoint is: old free difference `−1/2`, actual delta `(1,0,1,0)`, new difference `1/2`. If code chooses the free response from new values, it mislabels the old error as a correct prediction. State timing is part of the algorithm.

## Inspect actual existing code as a contrast

The existing [paper 04 model](../04_backpropagation/model.py) really defines `forward(theta,x)`, `loss_gradient(theta,x,y)` and `momentum_step(theta,velocity,gradient)`. Its shape declaration owns seventeen parameters in a sigmoid 6–2–1 network, including incoming weights and biases. The chain rule produces a gradient; momentum carries velocity. It implements a different mechanism and cannot be imported as a historical alpha transition.

The actual NN09 model (not included in public edition) defines `Network`, `forward`, `objective` and `reverse`. It has arbitrary-depth bank shapes, stable categorical loss and manual reverse adjoints. Those source objects exist, but they are not a P06 threshold/source-set/feedback API. No hidden gradient or optimizer call belongs inside `delta V=a`.

[NN01's hand representation](../../research/neural_networks/01_neurons_and_representations.md) is the conceptual connection: changing intermediate measurements can change a function class. The historical local proposal changes outgoing cell values while leaving origins fixed. [NN08](../../research/neural_networks/08_initialization_and_signal_propagation.md) distinguishes initial signal properties from training outcomes; here the complete structured classifier is already correct at initialization. The paper 04 report (not included in public edition) retains real successes/failures under its own protocol. None predicts the outcomes of the local alpha study; inspect its all-outcome report separately.

## Only then design continuation and records

The state recurrence and schedule cursor are different: a zero-gain presentation still advances the cursor. The declared checkpoint after event 73 needs V and the next schedule position, plus identities of all fixed objects. The origin generator is used once to materialize a prescribed random map, not on every presentation. Resume must use stored origins, not reconstruct a different map from a reused stream position.

The retention contract (not included in public edition) describes exact fixed failure stages. In its event-3 precommit failure, observed new values exist, but the accepted checkpoint remains after event 2. In a resume failure, active resumed arrays must remain separate from completed original arrays. The [file/data-validation lesson](../../lessons/04_python/036_files_and_data_validation.md) explains why persisted bytes, schema, shape and identity must be checked rather than trusted from a filename.

The [code guide](CODE_GUIDE.md) gives a concrete fresh-REPL import route for the public scalar API. Separate ordinary learner practice needs no agent approval. Evidence recording is a distinct concern after deriving the transition, and provides no hostile-filesystem security claim.

## Reconstruct before inspecting reference values

A learner's complete attempt should first calculate z/raw bits, then old scores/free response, then feedback/actual bits, then one cell delta, then new source totals and future-input score changes. Check the already-correct event, outside-union suppression, shared ownership, tie and zero-delta cursor. Compare each fixed expected quantity rather than importing an opaque implementation and observing a training curve. Only after those relationships are understood should you inspect the actual scalar model and readable runner.
