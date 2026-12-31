# Explained solutions: tokenizer builder part 5

Attempt the problems in [Part 5](../00_tokenizer_build_5_frozen_rank_encoding.md) before reading this file.

Under the worked model, ab has rank zero and cc has rank one. In `ccabccab`, replace both ab occurrences first, then both cc occurrences. The final IDs are `[257,256,257,256]`. The absence of new vocabulary entries is as important as the numerical output.

The octopus was absent from the training text. Its UTF-8 byte IDs `[240,159,144,153]` still exist in the base vocabulary, and neither learned pair matches. Empty text returns `[]`. Both `[97,98]` and `[256]` concatenate to bytes 61 62. Decoding therefore agrees, but encoding `ab` applies the learned rank-zero rule and selects `[256]`. This is why D(E(s)) = s does not imply E(D(ids)) = ids for arbitrary segmentations.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise5
```

Observed output:

```text
Changed input: [257, 256, 257, 256]
Unseen emoji: [240, 159, 144, 153]
Empty: []
Same bytes, different segmentation: True
```
