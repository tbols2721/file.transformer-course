# Twenty-four sequence solutions

These are the complete answers from the [full chapter](../14_sequence_networks_and_temporal_gradients.md). The chapter retains every question and adjacent solution. Use the [question sheet](EXERCISES.md) to control when you reveal the derivation.

## 1. Separate the axes

For \(B=2,T=3,V=5,D=2,H=4\), give every core shape and explain why time is not another batch member.

**Solution.** IDs `(2,3)`, table `(5,2)`, gathered input `(2,3,2)`, initial/current state `(2,4)`, input matrix `(2,4)`, recurrent matrix `(4,4)`, bias `(4)`. Output states `(2,3,4)`, cache including initial `(2,4,4)`. Each batch row has its own chain; adjacent times in a row share state. Treating six times as independent rows removes temporal edges, even if reshaping lookup alone is legal.

## 2. IDs do not measure token distance

If ID 1 changes to ID 2, can a derivative with respect to ID 1 predict the output change?

**Solution.** The lookup is defined on integer choices, not a differentiable interval. The change selects `E[2]-E[1]`, which can be arbitrary. Differentiation in the table with fixed IDs is valid and equals selection; a continuous interpolation between rows would introduce a new input/model. Consecutive numeric IDs imply no semantic closeness.

## 3. Scatter signed seeds

IDs `(1,1,0)`, scalar seeds `(2,-3,4)`: compute the table gradient.

**Solution.** Row 1 receives `2 + (-3) = -1`; row 0 receives 4. Unused rows get zero. Reverse adds even when signed contributions cancel. Overwrite would give row 1 `-3`; deduplicating token appearances would drop an objective edge. The forward table values do not enter this linear lookup derivative.

## 4. Derive the lookup adjoint identity

Explain \(\langle SE,G\rangle=\langle E,S^\mathsf TG\rangle\).

**Solution.** Expand the left as \(\sum_{btd}E_{I_{bt},d}G_{btd}\). Group terms by vocabulary row \(v\): \(\sum_{vd}E_{vd}\sum_{bt:I_{bt}=v}G_{btd}\). The inner sum is precisely the right’s scatter bank. The equality holds for any real table and seed with the declared finite shapes; it requires no token gradient or probability model.

## 5. Two steps with a nonzero initial state

Linear cell \(x=(1,-1),W_x=2,W_h=1/2,b=0,h_0=2\), objective final state. Compute states and reverse.

**Solution.** \(h_1=2+1=3\), \(h_2=-2+3/2=-1/2\). Incoming seeds `(1/2,1)`. \(\bar x=(1,2)\); \(\bar W_x=1/2-1=-1/2\); \(\bar W_h=2/2+3=4\); \(\bar b=3/2\); \(\bar h_0=1/4\). A zero-only initial-state test would not expose the first recurrent-bank term 1.

## 6. Add a direct early loss

In exercise 5 let \(L=3h_1+h_2\).

**Solution.** Time 2 seed is 1; time 1 receives `3 + 1/2 = 7/2`. Hence \(\bar x=(7,2)\), \(\bar W_x=7/2-1=5/2\), \(\bar W_h=2(7/2)+3=10\), \(\bar b=9/2\), \(\bar h_0=7/4\). The early direct edge and future edge both reach the same state and add before the local derivative.

## 7. Shared parameters are not independent copies

If each unrolled step had a separate \(W_{h,t}\), how recover the tied-bank derivative?

**Solution.** Compute each local \(\bar W_{h,t}=h_{t-1}^\mathsf T\bar z_t\), then sum over t because a single perturbation \(\delta W_h\) perturbs every occurrence. In example 2 the independent contributions are 0,1/2,5/2, whose sum is 3. Returning only the last is a derivative of a different parameterization.

## 8. Initial-state seeds have a real shape

Why is \(\bar h_0\) `(B,H)` rather than `(H,H)`? What if \(h_0\) is one learned row broadcast to all members?

**Solution.** Each member’s initial state is a vector, so its derivative is a vector, not a recurrent matrix. For an independent initial-state array keep every batch row. For a single learned row used in B places, sum those row seeds to `(H)` by the broadcast adjoint. Our initial API accepts independent `(B,H)` values and returns them; a learned shared row would be a separate reuse edge.

## 9. Explain a norm bound’s limitation

If every factor has norm at most 1/2 over ten edges, what follows?

**Solution.** The route norm is at most \(2^{-10}\) times its initial norm. This upper bound concerns that fixed chain, not all direct losses or parameter derivatives. If an individual factor bound is loose, actual shrinkage may be much stronger. A norm of 2 at each edge only gives an upper bound \(2^{10}\); it does not force growth in every direction.

## 10. Saturation at a nonzero state

With \(h_t=3/5\), total seed 5 and scalar input weight 2, find \(\bar z_t,\bar x_t\).

**Solution.** Local factor `1 − 9/25 = 16/25`. Thus \(\bar z_t=16/5\), \(\bar x_t=32/5\). Replacing the local factor by 1 returns 10, a zero-state rule incorrectly applied at a nonzero state. The hidden seed may already include future contributions; do not add them again after this computation.

## 11. Nonnormal two-step power

Compute example 5’s \(W_h^2\) and \(h_2\).

**Solution.** Multiplication gives \(\begin{pmatrix}1/4&0\\1&1/4\end{pmatrix}\); row `(0,1)` yields `(1,1/4)`. Squared norm is `17/16`, still above the initial 1. The off-diagonal formula `t(1/2)^(t−1)` gives 1 at t=2. Diagonal eigenvalues alone missed both early norms; eventual decay does not contradict them.

## 12. Full versus truncated reverse

For example 2, detach after time 1 instead of 2; derive what remains for a final-only objective.

**Solution.** Later chunk includes times 2,3 with initial constant 1. Time 3 seed 1; time 2 seed 1/2, so \(\bar x_2=1/2,\bar x_3=1\), earlier \(\bar x_1=0\). \(\bar W_x=1\), \(\bar W_h=1/2+5/2=3\), \(\bar b=3/2\) in this particular zero-initial fixture. The recurrent total happens to match full 3 because its omitted time-1 term was zero; other banks differ. One coincidentally equal gradient does not verify the full graph.

## 13. An inactive output can still seed earlier state

Length 1, three stored outputs all equal \(h_1\); direct seeds `(1,2,3)`. What reaches the real cell?

**Solution.** At time 3 seed 3 follows the inactive identity. At time 2 direct 2 adds to it, passing 5. At time 1 direct 1 adds to 5, so real cell receives 6. Inactive input gradients remain zero. If the intended objective is valid-only, it should supply `(1,0,0)` instead. State freeze alone does not mask losses.

## 14. Zero-length member

All steps inactive; initial state \(h_0\); output seeds \(s_1,s_2\) and final seed \(f\).

**Solution.** Outputs and final state all equal \(h_0\). No cell is evaluated for that member, and its input/parameter contributions are zero. Initial derivative is \(s_1+s_2+f\). A valid-token mean for a batch with no valid tokens refuses division by zero. The recurrence itself can still be a defined identity function on initial state.

## 15. Weights for token versus sequence mean

Lengths `(2,1)` and losses `(2,4)` / `(12)`; give means and seed weights.

**Solution.** Token mean `(2+4+12)/3=6`, each valid token weight1/3. Sequence mean `((2+4)/2+12)/2=15/2`, first-row token weights1/4, second-row1/2. Derivatives of individual losses use these coefficients once. If reverse already receives weighted seeds, dividing banks by3 or2 again is incorrect.

## 16. Why multiplication by a mask is insufficient

An inactive candidate preactivation overflows. Does `0*candidate + old` ensure finite output?

**Solution.** Floating-point `0*NaN` is NaN; even infinity multiplication can signal invalid. Our code validates all inputs finite and branches before inactive cell arithmetic, so it does not create that candidate. For active rows it checks intermediate sums/products and refuses nonfinite arithmetic rather than allowing tanh to hide an infinite preactivation. This is a finite-input/resource/overflow contract, not admission of NaN padding.

## 17. LSTM cell seed with a direct cell objective

Example 10 with additional direct cell seed 2: derive \(\bar c\) and \(\bar c^-\).

**Solution.** Add it to the hidden-through-tanh route: \(\bar c=2+(1/2)(1-v^2)\), direct \(\bar c^-=1+(1/4)(1-v^2)\). Gate seeds use this new total, while output seed remains \(\bar o=v\). Forgetting the direct cell seed omits an objective edge; sending it through output gate first is also wrong because it attaches directly to c.

## 18. Gate complement with logits

Original Cho retain logit \(q=\log3\). Find write gate and the changed parameters.

**Solution.** \(z_{Cho}=3/4\); write gate \(z=1/4=\sigma(-\log3)\). If \(q=xW+hU+b\), use `−W,−U,−b` for the write-gate logit. This preserves the entire forward function, not merely one gate value. Renaming z without sign changes gives a different function and reverse; its raw parameter coordinates are reparameterized too.

## 19. Reset placement reverse

For \(q=(r\odot h)U\) versus \(q=r\odot(hU)\), where does \(\bar r\) attach?

**Solution.** Reset-before: \(\bar u=\bar qU^\mathsf T\), then \(\bar r=\bar u\odot h\). Reset-after: \(v=hU\), \(\bar r=\bar q\odot v\), \(\bar v=\bar q\odot r\), then \(\bar h=\bar vU^\mathsf T\). These are different derivatives, matching example 11’s distinct forwards. The candidate matrix gradient is `u^T barq` versus `h^T barv`; substituting either rule into the other cell is invalid.

## 20. A gate does not guarantee memory

If an LSTM direct retain factor is 1/2 for ten steps, what is the direct cell route? Can the full derivative be inferred?

**Solution.** Direct route multiplies to1/1024. Hidden/gate-dependent routes may add, cancel or amplify, so full derivative requires the full state Jacobian. A finite sigmoid forget gate close to1 can slow decay, but finite precision, task/objective and training still matter. Mechanism alone establishes no learned long-delay success.

## 21. Tying table identities

An input table and output table have equal values. When add their derivatives?

**Solution.** Add only if the mathematical model declares one parameter object used by both edges. Equal numbers in separate objects define separate perturbations. Example8 with shared row yields2; untied rows each yield1. A numerical equality check cannot decide identity. Later tying API must make identity explicit; initial lookup-only core does not silently infer it.

## 22. Reconstruct two-chunk full reverse

Describe the exact sequence of calls and sums for fixed-version example12.

**Solution.** Forward chunk1 from h0; forward chunk2 from chunk1 final. Reverse chunk2 with its direct seeds; take its returned dh0 as chunk1 final seed and reverse chunk1, adding any chunk1 direct seeds. Sum dWx/dWh/db from both caches; concatenate dx and keep chunk1 dh0. Each cache owns its old arrays. Updating weights before the second forward breaks comparison to one uninterrupted fixed-weight forward; detach discards the passed seed intentionally.

## 23. Choose a falsifying check

A wrong reverse drops future seeds and overwrites repeated embedding rows. Why do zero-output or one-step tests fail to distinguish it?

**Solution.** One step has no future recurrence, and unique IDs have no repeated scatter. A zero objective gives zero seeds to both rules. Use nonzero h0, at least three steps, nonzero recurrent weights, repeated IDs, and signed direct seeds at multiple times. Compare every bank and dh0 to an independent forward Jacobian and exact linear controls; targeted wrong rules must disagree in a named coordinate. Fixed checks establish these fixtures only, not training performance.

## 24. Plan a memory study without leakage

What remains before claiming a network learned a delayed-copy task?

**Solution.** Specify train/validation/test sequence generation and disjoint evaluation settings; delay/length ranges; exact token vocabulary, targets and masks; majority/last-token/no-memory baselines; architecture/initialization/optimizer/budget; loss weights and early-stopping selection; held-out metrics with failures and seeds. Check full temporal derivatives, padding invariance and stream resets separately. Compare seen versus longer delays without presenting extrapolation as in-distribution performance. The separate fixed study and its retained data now exist; its constant outputs demonstrate no successful delayed copying. Read the report and interpretation after deriving this design. Stage 9’s broader task/memory obligation stays open.

