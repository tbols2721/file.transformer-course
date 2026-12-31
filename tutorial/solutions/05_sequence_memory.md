# Chapter 5 sequence and memory practice solutions

Attempt the exercises in [§§5.4–5.6](../05_sequences_before_transformers.md) before reading the corresponding solution.

## conditional-sequence

The third factor is conditioned on `the cat`. Changing it gives `math.prod([0.5, 0.4, 0.2])`, which returns `0.04`. The table gives neither the first-token probability for `a` nor the probabilities for `cat` after `a` and `<eos>` after `a cat`. Reusing the `the` row conditionals would silently change the question. A full model could supply the missing distributions.

## recurrent-steps

The changed input contributes `(0.5, 1.0)`, so the second preactivation becomes approximately `(0.731059, 1.380797)`. Applying tanh gives approximately `(0.623713, 0.881130)`. With zero recurrent weights, the second state depends only on the second input and bias; it cannot distinguish prefixes ending in that same input. With no inputs, no update occurs and the state remains `h_0`. Zero inputs in the sense of *zero-valued vectors* would still cause updates, so that phrase must not be confused with an empty sequence.

## gated-memory

With the candidate −0.4 the retained term is 0.6 and the written term is −0.2, giving a cell of 0.4 and hidden value `0.8 * math.tanh(0.4)`, approximately `0.303959`. Setting the output gate to zero makes the hidden value zero but leaves the cell at 0.4. A later step can retain that cell through its forget gate, even though computations using the exposed hidden state cannot read it at this step. With zero weights and biases, each gate is `sigmoid(0) = 0.5`, the candidate is `tanh(0) = 0`, and both new states remain zero. The gates are not zero just because their preactivations are zero. These are forward calculations with chosen parameters; they do not establish that training will discover an appropriate memory policy.
