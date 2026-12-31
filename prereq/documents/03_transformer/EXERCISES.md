# Transformer exercises

Predict before running code. State objects, axes, domains, and assumptions. Numerical agreement is evidence for a tested point; do not turn it into a universal claim. Worked solutions are in [SOLUTIONS.md](SOLUTIONS.md).

1. Define sequence, token, embedding, contextual representation, encoder, decoder, logit, and autoregressive. Explain why token ID4 need not mean twice token ID2.
2. For B3,S5,T2,D12,H3,F20,V7, give shapes for source IDs, source embeddings, per-head decoder queries, cross-attention keys, cross scores, joined cross output, FF hidden activations, and token logits. Which axes normalize in attention and layer normalization?
3. Translate the scaled-attention formula into precise speech, ordinary language, and NumPy. Repair “attention normalizes over features.”
4. Compute softmax of[0,ln3]. Then add1000 to both logits. Explain why direct exponentiation fails but the probabilities stay unchanged.
5. Derive partial p_i/partial z_j from the quotient rule. For p[.25,.75] and incoming derivative[2,-1], compute the logit derivative and explain why its sum is zero.
6. For scalar query1, keys0 and ln3, values2 and6, compute attention weights/output. With L=output derive gradients for values, scores, query, and keys. What if both values are2?
7. Under independent mean-zero unit-variance query/key coordinates, derive variance of the dot product and scaled score. What assumption breaks if coordinates are correlated?
8. With two heads returning2 and6 and Wo=[[1,1],[1,-1]], calculate their joined output. Explain which operation preserves separate head outputs and which mixes them.
9. Draw the length-three causal keep matrix. For zero scores on allowed edges give every probability row. Explain why setting forbidden scores to0 rather than negative infinity is wrong. What if an entire query row is forbidden?
10. For targets[2,4,1,3], give shifted decoder inputs and available output history at each row. Show which answer is exposed by unshifted diagonal access. Then show the earliest leak with shifted inputs but full attention.
11. Compute sine/cosine positions at p0 and p1 for D4. Use the angle addition formulas to derive the pair transformation for offset r. Explain why this does not prove length extrapolation.
12. Embedding token2 occurs twice with incoming row derivatives[1,2] and[-3,4],D4. Compute the token2 table gradient. Explain the defect caused by last-write-wins assignment.
13. For normalization row[1,3],epsilon.25,gamma[2,1],beta[.5,-.5], compute mean, variance, normalized row, and output. What output does a constant row produce? Is the normalized variance exactly1?
14. For row[1,3],epsilon.25,gamma[1,1] and incoming derivative[1,0], use the layer-normalization reverse formula to compute input derivatives. Explain why epsilon cannot simply be discarded here.
15. For x[1,-2],W1=identity,b1[0,1],W2[[2,3],[4,5]],b2[.5,-.5], compute feed-forward output and all parameter/input gradients for L=sum(output). State the derivative convention at a ReLU input of0.
16. Write the exact order of the decoder's three residual/normalization sublayers. Contrast post-normalization with pre-normalization. Which operations read source positions?
17. A decoder cross-attention operation uses D1 as queries and M as keys/values. Identify all paths returning gradients to D1 and to M. Then identify all self-attention paths returning to its single input.
18. In a separate abstract two-class vocabulary (0 is a class here, not study BOS), for logits[0,ln3],correct token0, compute CE and its logit gradient for one token. Repeat if this row is one of two equally weighted tokens. Explain why the bias gradient is a sum rather than another mean.
19. Explain teacher-forced CE versus greedy accuracy using a two-token example where the first generated token is wrong. Does parallel teacher-forced training imply parallel generation?
20. There are48 held-out sequences of length4. A model predicts150 tokens correctly and32 whole sequences correctly. Compute token/exact accuracy. Explain why the denominator differs. Does this establish behavior at length8?
21. Derive the identity baseline's expected token and exact accuracy under the uniform distribution over all4^4 sources, not just the experiment's actual split. Explain why actual fixed-split metrics may differ.
22. Suppose training has position counts[1,3,0,0] for IDs1..4. Compute the add-one marginal baseline probabilities and argmax. If the counts are tied, what is the declared prediction? Why not fit these counts on test labels?
23. Explain what the source-rotation control, finite differences, and a disjoint split each test. Give one failure each cannot exclude. Explain why reported validation checkpoints cannot be used to retroactively select the test model under this protocol.
24. Estimate how attention-score storage changes when both source and target lengths double with other dimensions fixed. Describe which part of our greedy implementation repeats unnecessary work. Repair “the model passes17tests, therefore it reproduces the paper's BLEU.”

## Checkpoint

Without code, trace one source effect and one preceding-output effect to a logit; trace the loss derivative back through all branches. Then read PROTOCOL.md before REPORT.md. If you cannot identify a mask's normalization axis, an embedding's repeated-index accumulation, or the distinction between teacher-forced and generated prefixes, revisit the corresponding tutorial sections before interpreting the experiment.
