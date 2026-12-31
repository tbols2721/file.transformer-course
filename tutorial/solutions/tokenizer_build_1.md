# Explained solutions: tokenizer builder part 1

Attempt the problems in [Part 1](../00_tokenizer_build_1_text_and_bytes.md) before reading this file.

For `Z界\t`, the Python elements are Z, 界, and tab: three elements. Calling `ord` once per element gives code points 90, 30028, and 9. Z and tab are in the ASCII range, so each uses one UTF-8 byte with the same numerical value. We still need to derive the bytes for 界 rather than treat its code-point number as a byte.

界 is U+754C. Its hexadecimal digits give the four-bit groups `0111 0101 0100 1100`, so the sixteen payload bits are `0111010101001100`. The three-byte template carries those bits in groups of four, six and six: `0111 | 010101 | 001100`. Insert the fixed prefixes from `1110xxxx 10xxxxxx 10xxxxxx`:

| Byte | Filled template | Decimal value from set-bit positions |
|---|---|---|
| Leading | `1110` + `0111` = `11100111` | 128 + 64 + 32 + 4 + 2 + 1 = 231 |
| First continuation | `10` + `010101` = `10010101` | 128 + 16 + 4 + 1 = 149 |
| Second continuation | `10` + `001100` = `10001100` | 128 + 8 + 4 = 140 |

We say: “place the code-point payload groups inside the fixed byte prefixes, then read each completed eight-bit pattern as an integer.” This gives `[231, 149, 140]`. Joining Z’s byte, these three bytes, and tab’s byte yields `[90, 231, 149, 140, 9]`. Therefore the original string has three Python elements but five bytes. The number 30028 names one code point; it is not one of those five bytes.

The check below constructs the sixteen binary positions with `format`, separates the payload groups, prepends the fixed prefix strings, and converts each completed byte with `int(bits, 2)`. Its assertions check every intermediate group above and compare the assembled byte list with `text_bytes("界")`. The displayed whole-string byte list uses these derived bytes, not a hard-coded answer.

The woman-scientist sequence contains woman, zero-width joiner, and microscope. Python counts three code points. A font and text renderer can combine them into one displayed emoji. This lesson does not claim to implement grapheme segmentation. A lone surrogate is rejected by strict UTF-8 encoding; replacing it would be a different contract that loses the original value.

A useful transfer explanation names the representation before each number. Saying “three characters” without defining character leaves the ambiguity unresolved.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise1
```

Observed output:

```text
Code points: [90, 30028, 9]
Bytes: [90, 231, 149, 140, 9]
Lengths: 3 5
Joiner sequence elements: 3
```
