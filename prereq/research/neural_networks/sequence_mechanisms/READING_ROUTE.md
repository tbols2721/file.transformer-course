# Follow the edges, then write the loops

<span id="reading-route" data-nn14-reading-body="route"></span>

Read the [complete sequence chapter](../14_sequence_networks_and_temporal_gradients.md) from notation through all twelve worked calculations, twenty-four exercise/solution pairs and four reconstruction tasks. The mechanisms sit after its full mechanism discussion, before Exercises. The controls are designed examples: they expose an equation's consequences rather than teach a library by trial and error.

## Lookup before recurrence

Example 1 asks which **object** each occurrence uses. All occurrences of ID2 select the same table row. Write the three gathered rows on paper, then add reverse contributions into three table rows initialized to zero. Inspect embedding_forward and embedding_reverse (not included in public edition), lines70–103: the forward inner assignment copies a value; the reverse inner assignment adds into a bank. They are different jobs. Do not replace the addition by the final occurrence's assignment. Integer IDs choose a row and receive no derivative here.

Now read [Transformer notebook 01](../../../documents/03_transformer/notebooks/01_tokens_shapes_embeddings_positions.ipynb), and its inspectable [reference source](../../../documents/03_transformer/notebooks/reference.py). Transformer `embedding_forward(ids,table,d_model)` multiplies selected rows by sqrt(D) and adds positional rows; its reverse multiplies the seed by that scale before scatter-add. Sequence `embedding_forward(ids,table)` is unscaled and adds no position vector. Transferring the scatter-add idea does not transfer the scale or signature. Example 8's tying additionally requires one parameter identity with multiple graph routes; [notebook 07](../../../documents/03_transformer/notebooks/07_token_loss_smoothing_and_tying.ipynb) and [whole-graph backward](../../../documents/03_transformer/notebooks/backward.py) show that separate Transformer obligation. The initial sequence primitive has no output head to tie; the separate [composition guide](COMPOSITION_GUIDE.md) derives both tied routes.

## Forward history before reverse history

Examples 2 and 3 use a linear cell so each rational contribution can be checked by hand. The NumPy `rnn_forward` always uses tanh; the linear helper is an educational comparison, never a switch silently added to that API. Read [the full code guide](CORE_GUIDE.md), section2. At source lines128–145, first save h0 at history index0. The time loop reads only index t and writes index t+1. Returned outputs copy indices1..T into a different array: `states[:,0,:]` is h1. A diagram that labels this output h0 shifts every reverse seed to the wrong edge.

Before coding reverse, draw two arrows entering each h: one from its local objective, one from the next recurrence. Add their seeds, then apply the tanh slope. At lines165–187, descending time computes a fresh previous-state bank. Lines176–186 accumulate bias, input matrix, recurrent matrix and old-state seed. The bank is allocated once outside time, not overwritten by each cell. The displayed old state belongs to the saved forward; it is not the state after an optimizer update. Reverse returns an initial-state derivative as well as the parameter banks.

Example 4's zero trajectory has slope1; it is useful for an exact local product and insufficient to test every tanh slope. Example 5's row direction grows although both eigenvalues are1/2. Keep forward perturbations, reverse adjoints and norm bounds separate. [NN08 signal propagation](../08_initialization_and_signal_propagation.md) teaches why product geometry cannot be inferred from one coordinate variance or eigenvalue.

## Mask the function and weight the objective separately

Example 6 freezes inactive state: line132 branches before candidate arithmetic. Inactive outputs still exist and can carry arbitrary supplied seeds; lines170–172 send them through an identity. The state-active mask therefore cannot decide which losses count. Example 7 chooses objective weights explicitly; the separate `token_mean_weights` at lines191–205 refuses a zero denominator. `rnn_reverse` has no hidden denominator. A final-state probe in the mask panel is not the derivative of the panel's supplied numeric loss table; the table teaches objective coefficients, not an invented prediction head.

Use [stable softmax/log loss](../../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) to derive a real head's logit seeds, then multiply by the declared objective weight once. [NN07](../07_minibatches_and_held_out_evaluation.md) supplies selection/test boundaries for a later sequence task. No task or trainer is supplied by the primitive APIs.

## Carry values and carry derivatives deliberately

Examples 9 and 12 compare full reverse, detach and reset. A chunk's returned initial-state derivative can seed the preceding chunk's final state when both chunks use the same saved parameter version. Dropping that passed seed detaches; replacing the forward carried state resets. Equal output values do not prove equal derivatives. Source caches at lines49–67 own typed byte snapshots: reverse uses saved old arrays and returns fresh banks. This is an ordinary trusted learner cache, not a trainer, persistence format or adversarial security boundary. The [complete guide](CORE_GUIDE.md) states its supported ownership/refusal behavior.

## Gates are new graphs, not names for the same number

Examples 10/11 derive a stated LSTM/GRU. Neither is implemented by `sequence.py`; the separate [gated implementation and complete guide](GATED_GUIDE.md) supply their own accepted finite graph. In a modern separate-gate LSTM, the direct cell edge f is only one block of a two-state Jacobian; a hidden-state seed first travels through output gating and tanh. The local panel specifies all recurrent gate matrices, so its complete derivative is a defined one-cell derivative. It does not establish trained memory.

For the scalar GRU witness, all candidate, reset and update input/recurrent matrices are zero; finite biases produce hprev1/2, candidate−1/2, reset1/2 and write1/4. A retain gate3/4 is equivalent, including a sign change in its logit parameterization; retaining the number1/4 changes the function. In the matrix witness, reset-before uses `(r*hprev) Un` and reset-after uses `r*(hprev Un)`. Apply tanh to the displayed preactivations before interpolating. The reverse must follow the selected function; shared arrays cannot make noncommuting maps interchangeable.

## Build an ordinary practice implementation

A reader can use the public `embedding_forward`, `embedding_reverse`, `rnn_forward`, `rnn_reverse` and `token_mean_weights` with their own correctly typed arrays and matching caches. There is no agent-permission or fixture-approval requirement in those learner APIs. Start with explicit small loops and test every output/gradient bank; do not start by importing a trainer that hides them. The actual [source guide](CORE_GUIDE.md) provides the ordinary fixed-case script command and exact shape contracts; its dated evidence status is separate from the capability of ordinary function calls.

Then inspect independent references (not included in public edition): one-hot selection and its transpose, exact linear polynomials and forward Jacobian propagation. They intentionally take a different route from production reverse. The twenty-four source checks (not included in public edition) are owned and reviewed separately. New UI checks can verify these finite displays but cannot substitute for that core review, training evidence or a meaningful long-horizon task.

Continue through the [composition guide](COMPOSITION_GUIDE.md), [task guide](TASK_GUIDE.md), negative first-study report (not included in public edition) and [loss/memory interpretation](INTERPRETATION.md), in that order. The initial, gated and composition APIs have separate finite evidence; the task result is twelve constant-output models, not successful memory. The interpretation’s input-independent logits are a hypothetical counterexample, not recovered training observations. Full optimizer/stream continuation, broader tasks and generalization remain further work to understand; a successful three-step hand calculation does not settle them.