# Explained solutions: tokenizer builder part 6

Attempt the problems in [Part 6](../00_tokenizer_build_6_decoding_and_controls.md) before reading this file.

The four listed octopus bytes form one complete UTF-8 sequence. Decode after joining and obtain 🐙. Literal `</w>` is ordinary text in this byte course; there is no end-of-word control inserted by spelling that string.

`[-1,-1]` ends in an EOS control, but removing that final control leaves another negative identity in the ordinary prefix, so unframe raises ValueError. `[256]` under an empty rule tuple uses a nonnegative integer with no vocabulary entry, so ordinary decoding raises ValueError for an unknown ID. `[255]` names a real base byte but does not form valid UTF-8, so decoding raises UnicodeDecodeError. `[True]` fails the exact integer-identity check and raises ValueError before lookup.

These tests separate four failure causes rather than declaring that all bad inputs are “unknown text.” The byte alphabet is complete; the API contracts still matter.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise6
```

Observed output:

```text
Octopus assembled: 🐙
Literal delimiter: </w>
[-1, -1] ValueError
[256] ValueError
[255] UnicodeDecodeError
[True] ValueError
```
