# Twenty-four sequence exercises

These are the complete questions from the [full chapter](../14_sequence_networks_and_temporal_gradients.md). The chapter retains every question and adjacent solution. Use the [full solution sheet](SOLUTIONS.md) to control when you reveal the derivation.

## 1. Separate the axes

For \(B=2,T=3,V=5,D=2,H=4\), give every core shape and explain why time is not another batch member.

## 2. IDs do not measure token distance

If ID 1 changes to ID 2, can a derivative with respect to ID 1 predict the output change?

## 3. Scatter signed seeds

IDs `(1,1,0)`, scalar seeds `(2,-3,4)`: compute the table gradient.

## 4. Derive the lookup adjoint identity

Explain \(\langle SE,G\rangle=\langle E,S^\mathsf TG\rangle\).

## 5. Two steps with a nonzero initial state

Linear cell \(x=(1,-1),W_x=2,W_h=1/2,b=0,h_0=2\), objective final state. Compute states and reverse.

## 6. Add a direct early loss

In exercise 5 let \(L=3h_1+h_2\).

## 7. Shared parameters are not independent copies

If each unrolled step had a separate \(W_{h,t}\), how recover the tied-bank derivative?

## 8. Initial-state seeds have a real shape

Why is \(\bar h_0\) `(B,H)` rather than `(H,H)`? What if \(h_0\) is one learned row broadcast to all members?

## 9. Explain a norm bound’s limitation

If every factor has norm at most 1/2 over ten edges, what follows?

## 10. Saturation at a nonzero state

With \(h_t=3/5\), total seed 5 and scalar input weight 2, find \(\bar z_t,\bar x_t\).

## 11. Nonnormal two-step power

Compute example 5’s \(W_h^2\) and \(h_2\).

## 12. Full versus truncated reverse

For example 2, detach after time 1 instead of 2; derive what remains for a final-only objective.

## 13. An inactive output can still seed earlier state

Length 1, three stored outputs all equal \(h_1\); direct seeds `(1,2,3)`. What reaches the real cell?

## 14. Zero-length member

All steps inactive; initial state \(h_0\); output seeds \(s_1,s_2\) and final seed \(f\).

## 15. Weights for token versus sequence mean

Lengths `(2,1)` and losses `(2,4)` / `(12)`; give means and seed weights.

## 16. Why multiplication by a mask is insufficient

An inactive candidate preactivation overflows. Does `0*candidate + old` ensure finite output?

## 17. LSTM cell seed with a direct cell objective

Example 10 with additional direct cell seed 2: derive \(\bar c\) and \(\bar c^-\).

## 18. Gate complement with logits

Original Cho retain logit \(q=\log3\). Find write gate and the changed parameters.

## 19. Reset placement reverse

For \(q=(r\odot h)U\) versus \(q=r\odot(hU)\), where does \(\bar r\) attach?

## 20. A gate does not guarantee memory

If an LSTM direct retain factor is 1/2 for ten steps, what is the direct cell route? Can the full derivative be inferred?

## 21. Tying table identities

An input table and output table have equal values. When add their derivatives?

## 22. Reconstruct two-chunk full reverse

Describe the exact sequence of calls and sums for fixed-version example12.

## 23. Choose a falsifying check

A wrong reverse drops future seeds and overwrites repeated embedding rows. Why do zero-output or one-step tests fail to distinguish it?

## 24. Plan a memory study without leakage

What remains before claiming a network learned a delayed-copy task?

