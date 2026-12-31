# Explained solutions: tokenizer builder part 4

Attempt the problems in [Part 4](../00_tokenizer_build_4_training_a_vocabulary.md) before reading this file.

Each `xyxy` prefix contains two xy windows and one yx window. Weights 1 and 2 therefore give xy count six and yx count three. The ! suffix contributes one y! window; the ? suffix contributes two y? windows. Choose xy to create 256, then `(256,256)` to create 257. The ? record now supplies `(257,63)` with weighted count two, so it creates 258. The ! record leaves `(257,33)` with count one. Training stops before using the whole budget because no repeated pair remains.

A stored record `("ab",2)` represents two copies for counting, so its single local ab window contributes two weighted occurrences and qualifies. Separate one-element records remain without pairs regardless of their weights. Multiplying zero local windows by a positive weight still gives zero. No boundary window is invented.

If you predicted an additional suffix merge, your replacement logic may have been correct while your stopping policy was not. That is a useful distinction to record in your log.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise4
```

Observed output:

```text
Counts: {(120, 121): 6, (121, 120): 3, (121, 33): 1, (121, 63): 2}
Rules: ((120, 121), (256, 256), (257, 63))
Weighted singleton: ((97, 98),)
No boundary pair: ()
```
