# Retained early Transformer prototype

This directory contains an educational NumPy implementation of the encoder and
decoder mechanisms in Vaswani et al., [Attention Is All You Need](https://arxiv.org/html/1706.03762v7).
This tested early implementation is preserved as a separate prototype. The
canonical delivered paper treatment is now [Document 03](../../../documents/03_transformer/README.md),
with a substantial tutorial, 24 solved exercises, the copied and tested mechanism
implementation, a frozen three-seed held-out reversal study, recorded results,
and independent review. Use that folder for the accepted paper recreation and
its repeatable evidence. This retained prototype has no separate completed study.

[model.py](model.py) implements sinusoidal positions, multihead attention,
causal decoder self-attention, encoder-decoder attention, feed-forward layers,
residual connections, and post-residual layer normalization. Forward and backward
calculations use NumPy float64; no autodiff framework supplies the derivatives.
The module states its axis conventions and departures from the original paper.
The decoder input must be shifted right; masking alone does not prevent leakage
from an unshifted target at its own position.

[test_model.py](test_model.py) checks attention against an independent loop
calculation, finite-difference derivatives, normalization, token loss, causal
structure, source dependence, greedy/teacher-forced agreement, input validation,
and a small training-loss reduction. These checks do not establish translation
quality or generalization to unseen examples.

From the repository root, using the existing course environment:

```console
.venv/bin/python -B -m unittest discover -s research/neural_networks/transformer -p test_model.py -q
```

The broader [neural-network program](../README.md) and
course status (not included in public edition) remain authoritative. The prototype
code and tests are retained; only the canonical Document 03 is counted as a paper
recreation.
