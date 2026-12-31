# Build a tokenizer in Python, part 1: Text is not yet a list of tokens

> **Level:** 101–201. Assumes ordinary Python values, indexing, a for loop, and a function call.
> **Goal:** Distinguish displayed text, code points, UTF-8 bytes, and Python representations; write the text-to-byte boundary.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_1_text_and_bytes.ipynb](../notebooks/nb00b_1_text_and_bytes.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

This is an original eight-part course. It builds a small byte-level tokenizer from an empty Python file. You will type the mechanism, explain its state changes, save its learned rules, and test it on text it never saw during training. It complements [Chapter 14](14_tokenization_from_scratch.md), whose main implementation uses characters and an end-of-word marker. These are different designs with different contracts. Neither implementation replaces the other. We do not reproduce a lecture or an outside repository.


## T1.1 Start with the problem, before the algorithm

A language model needs a finite collection of input identities. Our program begins with text such as `Aé🙂\n`. We want to turn that text into a list of integers and later restore exactly the same string. We also want frequently repeated byte sequences to use fewer integers. Those are two different goals: **reversibility** concerns recovering the original input; **token efficiency** concerns how many IDs represent it. We can satisfy the first goal before learning any merges.

A **tokenizer** is the program and its saved rules for converting between text and token IDs. A **token** is one element of the resulting sequence. In this course it has an integer identity and a byte payload. We will define those two pieces carefully in Part 2. The integer does not measure a word’s meaning. It names an entry that a later model can look up.

You need to be able to assign a value to a name, index a sequence, run a loop, and call a function. If any of those operations is unfamiliar, use [031: values and expressions](../prereq/lessons/04_python/031_values_names_and_types.md), [032: control flow](../prereq/lessons/04_python/032_control_flow_and_invariants.md), [033: containers](../prereq/lessons/04_python/033_collections_mutation_and_copying.md), and [034: functions](../prereq/lessons/04_python/034_functions_scope_and_contracts.md). You do not need calculus, neural-network training, classes, or regular expressions for this builder.

Work in a new learner file named `core.py` under `work/day0/tokenizer_build/code/`. Add each function when its part introduces it. Keep repository reference files unchanged. At first the file contains only `text_bytes`. By Part 6 it contains the full encoder and decoder. Part 7 adds a sibling `model.py`; Part 8 runs a transfer project. The reference commands work immediately, but typing and predicting your own implementation is the learning task.

> **Mental model:** Text, bytes, and IDs are three representations of one message. Every arrow needs a precise rule. A displayed glyph is not a promise about the number of items in any representation.

## T1.2 Separate the displayed mark from the string element

A **glyph** is a rendered shape produced by a font and layout engine. The same underlying text can look different in another font. A **code point** is a numbered position in Unicode’s code space. Python’s `str` presents a sequence of code points. Indexing a string selects one such element; it does not ask the font how many shapes were painted.

A **grapheme cluster** is a sequence grouped by Unicode text-segmentation rules as a useful approximation to a user-perceived character. A base letter plus a combining mark can form one cluster. An emoji sequence can contain several code points joined into one displayed symbol. This course does not implement grapheme segmentation; it must therefore avoid claiming that `len(text)` counts visible characters. [Unicode’s text segmentation annex](https://www.unicode.org/reports/tr29/) defines the algorithm and its limitations. [from docs]

Consider two strings that often look alike: `"é"` and `"e\u0301"`. The first contains U+00E9. The second contains U+0065 followed by U+0301, a combining acute accent. The notation `U+` introduces a hexadecimal code-point value. **Hexadecimal** writes numbers using sixteen digit values, `0` through `9` and `A` through `F`; it is another numeral system, not another character encoding. U+00E9 is the code point whose decimal value is 233.

The escape `\u0301` is Python source notation. Python reads it while constructing the string; the resulting string contains the combining mark, not a backslash and five printed letters. Likewise, `\n` in a Python literal denotes one line-feed element. A representation such as `repr(text)` adds visible escapes so that an invisible newline is inspectable. Do not count the characters printed by `repr` as if they were the original string.

**Normalization** is a Unicode-defined conversion between equivalent forms, such as composed and decomposed spellings. Our tokenizer does not normalize. It preserves the exact code-point sequence supplied to it. That choice makes the reversibility claim clear. If an application normalizes before tokenization, decoding can restore the normalized input, but cannot generally recover the original spelling without extra information. The Unicode normalization specification is [UAX #15](https://www.unicode.org/reports/tr15/). [from docs]

## T1.3 Why a code point is not a byte

A **byte** here is an eight-bit value, so it can take any integer value from 0 through 255. A **bit** has two possible values. Eight positions therefore give $2^8=256$ possible patterns. We say: “two to the eighth power equals two hundred and fifty-six.” This counts possible byte values, not Unicode characters.

**UTF-8** is an encoding: a rule that maps Unicode scalar values to sequences of bytes. A **Unicode scalar value** is a code point other than the surrogate range U+D800–U+DFFF. Standard UTF-8 encodes scalar values using one to four bytes. ASCII-range scalar values use the same numerical byte values. Other values use structured multibyte sequences. The [Unicode core specification, §3.9](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-3/) defines the permitted sequences. [from docs]

For `A`, the code point is 65 and the UTF-8 sequence is `[65]`. That equality is convenient, but it is not the general rule. For `é`, the code point is 233 and the UTF-8 sequence is `[195, 169]`. For `🙂`, the code point is 128578 and the sequence is `[240, 159, 153, 130]`. The newline contributes `[10]`. All byte values fit in 0–255 even though the smiling-face code point does not.

We can derive the two bytes for é rather than treating the list as magic. **Binary** is base-two notation: each digit is 0 or 1, and positions from the right have values 1, 2, 4, 8, and so on. The number 233 is 128 + 64 + 32 + 8 + 1, so its binary digits are `11101001`. For the two-byte UTF-8 form, write that value in eleven payload-bit positions: `00011101001`. Split those positions into a group of five and a group of six: `00011 | 101001`.

The two-byte template is `110xxxxx 10xxxxxx`. The fixed prefix bits identify the leading byte and its continuation; the x positions carry the code-point bits. Insert our groups to obtain `11000011 10101001`. The first is 128 + 64 + 2 + 1 = 195. The second is 128 + 32 + 8 + 1 = 169. That is the byte list observed in Python. The **continuation byte** is a later byte in the same encoded scalar value, identified here by its leading `10` bits.

This derivation applies to scalar values in the two-byte UTF-8 range; it is not permission to encode every small number using extra leading bytes. UTF-8 requires the appropriate shortest form and restricts which combinations are valid. Python’s strict codec enforces those rules. You do not need to reimplement the codec to build BPE, but you should know what information its bytes contain. Once bytes exist, BPE treats them as exact data and can place a token boundary inside one multibyte encoding.

How do you discover a code-point number for unfamiliar text? Python’s built-in function `ord` takes a string containing exactly one code point and returns that point’s integer value. Thus `ord("界")` returns `30028`. It does not return a UTF-8 byte or ask the font what the symbol means. Calling `ord` separately for each element is how the checkpoint obtains its code-point list. Passing a whole multi-element string to one `ord` call raises `TypeError`; select or iterate over its elements first.

Let us derive all three bytes for 界. Its code point is U+754C. In hexadecimal, C is the digit value twelve, so $7\times16^3+5\times16^2+4\times16+12=30028$. We say: “seven times sixteen cubed, plus five times sixteen squared, plus four times sixteen, plus twelve equals thirty thousand and twenty-eight.” U+754C lies in the three-byte range U+0800 through U+FFFF and outside the excluded surrogate range. The three-byte template is `1110xxxx 10xxxxxx 10xxxxxx`. The leading byte carries four payload bits; each continuation carries six. Together they carry sixteen code-point bits.

Each hexadecimal digit corresponds to four binary positions: `7 → 0111`, `5 → 0101`, `4 → 0100`, and `C → 1100`. Joining those groups gives `0111010101001100`. The first zero pads the written value to sixteen positions without changing its value. Now regroup from the left into four, six, and six payload bits, and insert the fixed prefixes:

```text
Code-point bits:     0111 0101 0100 1100
Payload groups:     0111 | 010101 | 001100
UTF-8 template:     1110xxxx | 10xxxxxx | 10xxxxxx
Completed bytes:    11100111 | 10010101 | 10001100
Decimal bytes:          231 |      149 |      140
```

The first completed byte is $128+64+32+4+2+1=231$. The second is $128+16+4+1=149$. The third is $128+8+4=140$. We say each equality as “the sum of these set-bit position values equals the byte’s decimal value.” This derives `[231, 149, 140]` from the code point. The code point 30028 and these three byte values are two representations of the same element. They are not four successive values in one representation.

For a Python check of the intermediate states, `format(ord("界"), "016b")` returns the sixteen-position binary string. Here `format` produces a textual representation, `b` selects binary notation, `16` sets the minimum width, and the initial `0` requests zero padding. This changes how a number is displayed; it does not encode text as UTF-8. Conversely, `int("11100111", 2)` reads binary digits as an integer and returns 231; its second argument names the numeral base. The delayed exercise check uses those operations to assemble the three bytes and then compares them with Python’s strict UTF-8 codec. No hand-written codec replaces `text_bytes` in our builder.

Read the lanes vertically. Brackets in the byte lane mark the encoding of one Python element; they are not future BPE token boundaries.

```text
Python element:        A             é                    🙂                \n
Code point, decimal:  65            233                 128578              10
UTF-8 bytes:         [65]        [195,169]       [240,159,153,130]          [10]
Byte offsets:         0            1,2                 3,4,5,6               7
```

An **offset** is a position measured from the start of a sequence. We start counting positions at zero because Python indexes lists that way. A **span** `[start, end)` includes the start offset and excludes the end offset. Thus the bytes for `é` occupy `[1,3)`. Its length is `3-1=2` bytes. These spans let the lab align representations without relying on browser string indexing, which uses UTF-16 code units rather than Python’s code-point indices.

## T1.4 Write the first boundary function

A **contract** states what a function accepts, what it returns, and how it fails. This function accepts a Python string that strict UTF-8 can encode. It returns a newly allocated list of byte integers. Empty text is valid and returns an empty list. A bytes object is not silently decoded; a number is not silently converted to text.

Python can hold a lone surrogate in a string, even though it is not a Unicode scalar value. Strict encoding raises `UnicodeEncodeError` for such input. This is why our claim will be “all UTF-8-encodable Python strings,” not “every object Python can call a string.” A **raised exception** interrupts the current operation; it is an explicit failure, not an empty successful result.

<!-- source: core.py#text_bytes -->
```python
def text_bytes(text):
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return list(text.encode("utf-8", errors="strict"))
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 10 | Define a function named text_bytes with one input, text. The indented body runs when the function is called, not when Python defines it. |
| 11 | Check that the supplied object is a Python string. isinstance returns a Boolean; not reverses it. Bytes are intentionally not accepted as if they were text. |
| 12 | Raise a TypeError and stop this call if the object has the wrong type. The message describes the public contract. |
| 13 | Encode the string as strict UTF-8, then convert the bytes object to a list of integer byte values. Return that list. For é this returns [195, 169]; strict rejects a lone surrogate instead of replacing it. |


Read the nested call from the inside outward. `text.encode(...)` creates a bytes object. Iterating over a bytes object yields integer byte values. `list(...)` collects them. `return` passes the completed list back to the caller. It does not print it. The checkpoint script prints values so you can inspect them. Python’s own [Unicode HOWTO](https://docs.python.org/3/howto/unicode.html) documents the `str`/`bytes` boundary. [from docs]

## T1.5 Predict before inspecting the checkpoint

For `"Aé🙂\n"`, predict four things separately: the number of Python string elements, the decimal code points, the byte list, and the number of bytes. Explain which representation contains the number 233 and which contains 195. Then predict whether composed and decomposed é compare equal as Python strings.

The reference experiment below checks these exact statements. Its byte list is evidence about these examples. The UTF-8 specification provides the general encoding rule; seeing one emoji work does not establish all Unicode behavior. In the visual lab, choose **Multibyte pieces** or **Combining mark**. Before stepping, use the exact text alternative to inspect the code-point and byte spans. You can complete this lesson using the static lane diagram and transcript alone.

## T1.6 Practice before opening the solution

1. For `"Z界\t"`, predict every code point, every UTF-8 byte, and both lengths. You may use `ord` to discover the code points. Reconstruct 界 from the three-byte template above before using `.encode()` to check your prediction.
2. Explain why `"👩\u200d🔬"` can display as one symbol but contains more than one Python element.
3. State what a strict encoder should do with a lone surrogate; do not solve it by silently replacing the input.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_1.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Test a representation claim

Prediction: does replacing ASCII with a multibyte symbol change the Python-element count and byte count in the same way? First use the published check, then choose your own replacement.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part1
```

Observed output:

```text
Python elements: 4
Code points: [65, 233, 128578, 10]
UTF-8 bytes: [65, 195, 169, 240, 159, 153, 130, 10]
Byte count: 8
Same appearance, same string: False
Composed/decomposed lengths: 1 2
Decomposed bytes: [101, 204, 129]
é payload bits: 00011101001
é UTF-8 byte bits: ['11000011', '10101001']
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part1/`. The named metric is the pair (number of Python string elements, number of UTF-8 bytes). There is no random seed or sampling variance in this fixed conversion; differences across chosen strings are input variation. This does not show that Python counts grapheme clusters. Evidence that would change your mind is a predicted one-byte-per-element relationship failing on a changed input.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part1/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: How would normalization change the contract? Revisit Part 1 and compare Chapter 14.

## T1.7 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 1 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 1 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. What does len count for a Python str, and why might that differ from visible symbols?
2. Why does the number 233 not appear as the UTF-8 byte for é?
3. Explain what strict encoding rejects, and what the function returns for empty text.

Next: [Part 2: Give bytes reversible identities →](00_tokenizer_build_2_ids_and_payloads.md)
