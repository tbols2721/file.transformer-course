# Explained solutions: tokenizer builder part 3

Attempt the problems in [Part 3](../00_tokenizer_build_3_pairs_and_replacement.md) before reading this file.

In `abababa`, ab starts at positions 0, 2, and 4, while ba starts at 1, 3, and 5. The counts are tied at three. Rewriting ab consumes `(0,1)`, `(2,3)`, and `(4,5)`, leaving the final a at position 6. The result is `[256,256,256,97]`. Starting again from the original and rewriting ba leaves the initial a, then consumes `(1,2)`, `(3,4)`, and `(5,6)`, giving `[97,256,256,256]`. These are two separate experiments; the second is not applied to the first result.

Six repeated a IDs have five adjacent windows, but a non-overlapping pass consumes them as three disjoint pairs. After a matching branch consumes positions i and i+1, advancing only to i+1 would call a consumed item unread. That directly contradicts the consumed-prefix invariant. The next unread item must be i+2.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise3
```

Observed output:

```text
Counts: {(97, 98): 3, (98, 97): 3}
Merge ab: [256, 256, 256, 97]
Merge ba: [97, 256, 256, 256]
aaaaaa: {(97, 97): 5} [256, 256, 256]
```
