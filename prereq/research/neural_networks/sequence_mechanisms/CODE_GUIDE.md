# From equations to ordinary sequence code

Start with the [chapter](../14_sequence_networks_and_temporal_gradients.md) and [reconstruction route](READING_ROUTE.md). Predict a small forward value and every reverse contribution before opening the corresponding implementation. Read the complete guides below; this map connects them and does not replace their derivations, worked numbers or solved practice.

## 1. Selection and its transpose

In the actual initial source (not included in public edition), `embedding_forward(ids, table)` returns gathered rows and a matching cache. `embedding_reverse(cache, seeds)` sums the supplied input-feature seeds into the table rows selected by fixed integer IDs. Check the [complete core guide](CORE_GUIDE.md) for exact argument order, native float64/int64 arrays and shapes; integer IDs have no derivative. Draw example 1's three edges and reconstruct the signed row sum. The initial reference (not included in public edition) expresses the linear lookup as one-hot selection and its transpose, a different route from the scatter loop.

## 2. Values move forward; total seeds move backward

The same source provides `rnn_forward(inputs, initial, wx, wh, bias, active)` and `rnn_reverse(cache, seeds, final_seed=None)`. Returned `states[:,t]` is mathematical state h at time t+1, not h0. Saved history includes h0. Reverse combines direct and future sensitivities, takes the local tanh derivative, returns input/initial-state seeds and accumulates all shared-bank uses. An inactive state is an identity edge, not a zero state. An objective coefficient belongs in the supplied seeds, not in that edge's derivative.

Examples 2/3 use a linear hand graph to make every rational contribution visible; the actual `rnn_forward` API uses tanh. Read the [core guide](CORE_GUIDE.md) and fixed source checks (not included in public edition) before transferring the linear numbers to a nonlinear trajectory. For a full fixed-parameter two-chunk reverse, pass the right chunk's initial-state seed into the left chunk's final seed and add their bank gradients. Dropping that connection detaches; changing the carried value resets. The primitive provides neither a stream manager nor optimizer continuation.

## 3. Gates require their complete graph

The actual gated source (not included in public edition) and [complete gated guide](GATED_GUIDE.md) implement a modern peephole-free forget/input/output LSTM and a write-gate reset-before GRU. `lstm_forward` returns hidden/cell sequences, final hidden/cell values and a matching cache; `lstm_reverse` accepts their distinct sequence and final seeds. `gru_forward` and `gru_reverse` carry one state. The guide states every named W/U/b bank and signature. Complete LSTM reverse has two future-state banks; GRU candidate recurrence uses `u = r * old`, not the ungated old row.

Reconstruct the finite scalar gates and the noncommuting two-coordinate reset witness before inspecting independent forward-Jacobian references (not included in public edition) and fixed gated checks (not included in public edition). A direct forget factor is only one Jacobian block, not a guarantee of learned memory. The original 1997 LSTM and the selected modern forget-gate graph have different stated historical scope.

## 4. Add the head and define the objective once

Read composition.py (not included in public edition) beside the [full composition guide](COMPOSITION_GUIDE.md). `head_loss_forward` computes an affine vocabulary head and an explicitly weighted CE sum. Stable evaluation uses a shifted exponential sum plus the target score gap, rather than taking the log of a probability that may have underflowed. Reverse adds direct logit seeds to the loss route. `compose_forward` and `compose_reverse` connect lookup, the declared cell and the head. Tied mode requires H=D and one explicit embedding identity; its gradient is lookup contribution plus transposed head-bank contribution, updated once. Equal-valued untied arrays are two parameters.

The reference (not included in public edition) propagates full coordinate tangents forward, and the checks (not included in public edition) distinguish missing tied routes, extra averages, inactive output losses and ownership. After deriving the loss, read [interpretation](INTERPRETATION.md): its hypothetical input-independent scores show why CE decrease can coexist with a fixed decision. They are not saved scores from the study. [Math 072](../../../lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md) and [073](../../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) supply the distribution and stable-evaluation foundations.

## 5. Reconstruct the task before assessing the result

Follow the [complete task guide](TASK_GUIDE.md), task.py (not included in public edition) and study.py (not included in public edition). The fixed method stays at its real historical path (not included in public edition). The task distinguishes active BLANK transitions from inactive PAD, query input IDs from their targets, and training/validation/test payload buckets. One B4 batch has twelve query losses, each weight 1/12. The ordinary SGD wrapper selects trainable banks, combines tied routes before one global clip, constructs a new owned model and leaves initial-state derivatives outside the optimizer deliberately.

The retained first report (not included in public edition) describes the whole fixed budget and all twelve selected models. It is a negative task-learning result: every test triple is `[1,1,1]`. Read [interpretation](INTERPRETATION.md) after it to derive the sixteen correlated targets and explain why 25% token accuracy cannot be cubed to obtain triple accuracy. Missing logits, per-row CE and intermediate tapes prevent diagnosing the observed cause or reconstructing the entire numerical training trajectory.

## Ordinary practice and exact evidence boundaries

These are public code APIs for correctly typed learner-owned arrays. Build a separate small practice network, keep its cache paired with its own forward, and keep new practice outputs apart from immutable first-study evidence. No agent approval is required. The complete guides retain ordinary fixed-case commands from the workspace root, such as:

```text
/usr/bin/python3 -I -B staging/nn14_sequence_development/test_sequence.py
```

The scripts deliberately add their actual source directory instead of depending on the working directory as an import path. This map has not invoked them or supplied a new external-cwd replay. Their accepted saved outcomes remain separately scoped: initial 24 (two linear reference-only), gated 31, composition 23; the task's cumulative 8+5 retains both failed invocations. The [current reading overview](README.md) and final staged intake (not included in public edition) link the full retained records.

For the Transformer comparison, [notebook 07](../../../documents/03_transformer/notebooks/07_token_loss_smoothing_and_tying.ipynb) teaches selected-token loss/smoothing/tying, while [notebook 10](../../../documents/03_transformer/notebooks/10_greedy_beam_eos_and_failures.ipynb) teaches discrete decoding/EOS failures. Read their [notebook guide](../../../documents/03_transformer/notebooks/README.md). Their richer policies and scaled embeddings are distinct from the sequence APIs and fixed delayed-copy task.
