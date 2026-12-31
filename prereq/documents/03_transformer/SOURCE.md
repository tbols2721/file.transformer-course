# Primary source and recreation boundary

Vaswani, Ashish; Shazeer, Noam; Parmar, Niki; Uszkoreit, Jakob; Jones, Llion; Gomez, Aidan N.; Kaiser, Łukasz; Polosukhin, Illia. **Attention Is All You Need.** Advances in Neural Information Processing Systems 30 (2017). Pinned teaching source: arXiv:1706.03762v7, dated 2023-08-02; original submission 2017-06-12.

Primary URL: <https://arxiv.org/abs/1706.03762v7>. Readable primary HTML: <https://arxiv.org/html/1706.03762v7>. Verified directly on 2026-10-04. Sections3.1–3.5 specify the mechanism; sections5–6 describe training/evidence. This folder contains our own derivations, hand examples, code, and synthetic experiment, not a redistributed copy of the paper.

## What is recreated

Scaled dot-product attention, projected multiple heads, sine/cosine positions, scaled embeddings, residual additions followed by layer normalization, positionwise ReLU feed-forward blocks, bidirectional encoder self-attention, causal decoder self-attention, decoder-to-encoder attention, token cross entropy, and a complete manual reverse pass. The finite numerical experiment studies a tiny fixed-length reversal task.

## What differs

The paper's base configuration has six layers per stack, width512, eight heads, and feed-forward width2048. Our single layer per stack uses width16, two heads, width32. Source/target/output matrices are separate here. We omit residual dropout, label smoothing, padding, variable-length termination, beam search, checkpoint averaging, and the original warm-up schedule. We use constant-rate Adam with .9/.999 and epsilon1e-8 rather than the paper's .9/.98 and epsilon1e-9. Our CPU float64 study cannot reproduce WMT translation scores or original compute comparisons. Subsequent Transformer designs are outside this original-architecture recreation.

## Reading claims carefully

The primary paper reports translation and parsing experiments. Those are evidence at their stated datasets/settings, not a theorem that attention always wins or that this tiny model understands language. Its abstract/table2 and English-to-French prose contain differing reported scores; we avoid choosing one as our result. A model that reverses held-out length-four combinations still has not demonstrated longer-length reversal or natural-language translation.
