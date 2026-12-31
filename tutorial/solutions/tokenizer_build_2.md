# Explained solutions: tokenizer builder part 2

Attempt the problems in [Part 2](../00_tokenizer_build_2_ids_and_payloads.md) before reading this file.

The byte IDs 195 and 169 retrieve payloads c3 and a9. Concatenating gives UTF-8 c3 a9, which decodes to é. Its Unicode code point is 233, a different number serving a different role.

ID 0 retrieves the NUL byte. `[0,65]` reconstructs NUL followed by A. NUL may be invisible in a terminal, but invisibility does not make it disposable. `repr` makes it visible as an escape. A first learned `(97,98)` rule creates ID 256 and payload `b'ab'`. An integer ID may be larger than 255 because it is a vocabulary key, not an eight-bit value.

The general point is that dictionary keys and dictionary values have independent meanings. We aligned them for base bytes as a convenience; merged entries make that distinction impossible to ignore.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise2
```

Observed output:

```text
é from IDs: é
NUL survives: '\x00A'
Merged identity: b'ab'
ID is not a byte: True
```
