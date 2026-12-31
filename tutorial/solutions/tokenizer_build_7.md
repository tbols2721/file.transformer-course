# Explained solutions: tokenizer builder part 7

Attempt the problems in [Part 7](../00_tokenizer_build_7_saving_and_validation.md) before reading this file.

Before the first rule, only IDs 0–255 exist. Operand 256 therefore references the ID the rule would create, making a self-reference. The loader rejects it before looking up a payload length. Allowing it would make payload construction depend on itself.

JSON true becomes Python True. Because Python Booleans are integer subclasses, an isinstance check alone would let it act like 1. Exact integer validation rejects it. Two identical pairs would assign different ranks and IDs to the same pair. A dictionary keyed by pair would retain only one of those ranks, so the saved ordered structure and lookup interpretation would disagree. Rejecting duplicates keeps the encoding rule unambiguous.

A different valid corpus can learn different rules while preserving round trips. For example, a model whose first rule is `(99,100)` assigns ID 256 to cd rather than ab. Exact save/load rule equality therefore checks something stronger than “my decoder got my string back.”

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise7
```

Observed output:

```text
[[256, 97]] -> a rule can only reference earlier IDs
[[97, True]] -> ordinary IDs must be nonnegative integers
[[97, 98], [97, 98]] -> duplicate rule
```
