# Build a tokenizer in Python, part 6: Decode bytes and keep controls separate

> **Level:** 101–201. Assumes Parts 1–5 of this series.
> **Goal:** Reconstruct bytes before text, reject malformed sequences, and insert or remove a control only through an explicit framing API.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_6_decoding_and_controls.ipynb](../notebooks/nb00b_6_decoding_and_controls.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 5: Encode new text with frozen ranks](00_tokenizer_build_5_frozen_rank_encoding.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T6.1 Invert the representation in the correct order

Decoding has two operations: look up and concatenate byte payloads, then interpret the complete bytes as UTF-8. Keeping these operations separate gives us useful failure information. An unknown ID is a vocabulary error. Known IDs whose bytes are not valid UTF-8 are a text-decoding error. Neither should silently become an empty string.

<!-- source: core.py#decode_bytes -->
```python
def decode_bytes(ids, rules):
    vocab = vocabulary(rules)
    require_ids(ids)
    pieces = []
    for token_id in ids:
        if token_id not in vocab:
            raise ValueError("unknown ordinary token ID")
        pieces.append(vocab[token_id])
    return b"".join(pieces)
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 174 | Define reconstruction of bytes from ordinary IDs and a valid model. |
| 175 | Validate the rules and build the mapping from every ordinary ID to its byte payload. |
| 176 | Reject malformed IDs, including negative control identities and Boolean values. |
| 177 | Start a list of byte payloads. We will join once after looking up every ID. |
| 178 | Read input IDs in their original sequence order. |
| 179 | Check vocabulary membership separately from the earlier integer/type checks. |
| 180 | Reject a nonnegative integer that has no entry, such as 256 in an unmerged vocabulary. |
| 181 | Append the exact bytes stored for this token. Do not decode the fragment to text yet. |
| 182 | Join the pieces with an empty byte separator. The b prefix matters: this joins bytes rather than strings; an empty pieces list produces b''. |


`pieces` is a list of bytes objects, not a list of text strings. `b"".join(pieces)` concatenates them with an empty byte separator. Joining once avoids repeatedly copying an ever-growing prefix in a loop. The function returns bytes, including arbitrary byte sequences if the supplied IDs name them. It does not promise that those bytes are text.

<!-- source: core.py#decode -->
```python
def decode(ids, rules):
    return decode_bytes(ids, rules).decode("utf-8", errors="strict")
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 187 | Define strict text decoding on top of byte reconstruction. |
| 188 | First obtain all bytes, then interpret the complete sequence as UTF-8. errors="strict" raises for invalid byte sequences instead of inventing text. |


For `[195,169]`, the payloads are `b'\xc3'` and `b'\xa9'`. Joined bytes `b'\xc3\xa9'` decode as é. For `[195]`, the only byte begins a multibyte sequence but lacks its continuation, so strict UTF-8 raises `UnicodeDecodeError`. For `[255]`, the byte exists in the base vocabulary but cannot occur as a valid UTF-8 start or continuation byte. It also raises. The existence of an ID does not prove that an arbitrary whole sequence is a valid message.

> **Mental model:** Individual tiles can contain fragments of a letter’s byte encoding. Assemble the complete strip before asking what text it spells. Drawing a replacement character on each fragment permanently loses the intended bytes.

## T6.2 Complete the round-trip argument

For any UTF-8-encodable input s, `text_bytes(s)` yields the bytes produced by strict UTF-8. The base vocabulary maps each one to itself. Every merge replaces two adjacent payloads by their concatenation and preserves the left-to-right byte order. By induction, the final ID sequence reconstructs the initial byte sequence. Strict UTF-8 decodes that sequence back to s.

This is a conditional proof: it assumes the rules satisfy the vocabulary contract and the encoder uses the replacement function as specified. The tests exercise those assumptions and try to find implementation mistakes. They do not replace the argument, and the argument does not excuse an untested implementation.

The proof applies independently to each training record and to each new encoded string. It does not imply that joining separately encoded pieces equals encoding their joined text. A merge can cross the newly introduced join within one text record. For example, encoding `a` and `b` separately can produce `[97] + [98]`, while encoding `ab` under a learned ab rule produces `[256]`. Both decode to the same concatenated text, but their ID boundaries differ. Streaming requires an explicit buffering policy if it must match whole-string tokenization.

## T6.3 Separate data that looks special from actual controls

A **control token** is an identity an application interprets as an instruction about structure, such as end of sequence, rather than literal message bytes. A **delimiter** is a marker used to separate parts. A delimiter-looking string in a document is still ordinary text unless an API explicitly gives it control semantics.

Our ordinary IDs are nonnegative. We reserve the negative identity `EOS_ID = -1` for an instructional **end-of-sequence** control. This keeps its identity disjoint from all ordinary vocabulary entries, independent of how many merges were learned. The spelling `<eos>` is merely a human label; its literal characters remain ordinary text. So do `<bos>` and `</w>`. We never identify controls by string equality against decoded payloads.

This negative control is an API demonstration, not a directly usable row index for a neural-network embedding table. Python and tensor libraries can interpret negative indexes specially or reject them. A real model interface should map controls into explicitly reserved nonnegative embedding rows and record that mapping in its checkpoint. Do not feed these framed lists directly into an existing model. Its vocabulary size and meanings were trained under another tokenizer contract.

<!-- source: core.py#controls -->
```python
EOS_ID = -1


def frame(text, rules):
    return encode(text, rules) + [EOS_ID]


def unframe(ids, rules):
    if not isinstance(ids, (list, tuple)):
        raise TypeError("framed IDs must be a list or tuple")
    if not ids or type(ids[-1]) is not int or ids[-1] != EOS_ID:
        raise ValueError("a frame must end with EOS_ID")
    return decode(ids[:-1], rules)
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 193 | Reserve -1 as the instructional end-of-sequence control identity. Ordinary IDs are nonnegative, so the sets are disjoint. |
| 196 | Define explicit framing of text for an application that wants one terminal control. |
| 197 | Encode literal text normally, then append the actual control ID. The string "<eos>" is never searched or substituted. |
| 200 | Define the inverse operation for a single frame containing exactly one final EOS control. |
| 201 | Require a list or tuple before checking length or indexing. |
| 202 | Reject any other outer representation. |
| 203 | Reject an empty frame or a last element that is not exactly the integer -1. or short-circuits to avoid indexing an empty list; -1.0 and True are not accepted as control IDs. |
| 204 | State the framing error explicitly instead of silently deleting the last element. |
| 205 | Slice off exactly the final control and decode the ordinary prefix. A second control in that prefix is rejected by require_ids; no hidden control is discarded. |


A **frame** here is exactly one ordinary encoded message followed by one EOS control. `frame` explicitly inserts that control. `unframe` requires it and removes exactly the final identity before ordinary decoding. The slice `ids[:-1]` means all items except the last. A second EOS inside that prefix is rejected because the ordinary decoder rejects negative IDs. The API does not silently skip embedded controls.

For literal `<eos>`, base encoding produces `[60,101,111,115,62]`. Explicit framing appends -1. Unframing recovers the literal five-character string. There is no cleanup such as `.replace('<eos>', '')`; such cleanup would erase legitimate user data. Empty text can be framed as `[-1]`, while an empty list is not a valid frame because it has no terminal control.

## T6.4 Make the error policy a table

| Input or condition | Policy | Why |
|---|---|---|
| A UTF-8-encodable str not seen in training | Encode its bytes and apply known rules | Base-byte coverage supplies every needed elementary ID |
| A non-str passed as text | TypeError | Text and already encoded bytes have distinct contracts |
| A lone surrogate in a str | UnicodeEncodeError | Strict UTF-8 does not encode surrogate code points |
| A Boolean, float, string, or negative ordinary ID | ValueError | Do not coerce values into identities |
| A nonnegative ID absent from the model | ValueError | Guessing a payload would destroy reversibility |
| Known IDs with malformed UTF-8 bytes | UnicodeDecodeError at text conversion | Raw bytes are preserved; invented replacement text is avoided |
| Literal control-looking text | Ordinary bytes | Labels do not create control semantics |
| Missing terminal EOS in unframe | ValueError | The caller supplied a malformed frame |

`UnicodeDecodeError` and `UnicodeEncodeError` are subclasses of `UnicodeError`, itself a kind of `ValueError` in Python. The more specific names explain what failed. Catch the category appropriate to your application; do not catch every exception and substitute an apparently successful empty result.

## T6.5 Compare carefully with Chapter 14

[The tokenizer text-contract supplement](00_primer_tokenizer_text_contract.md) explains the repository’s character/EOW tokenizer after its literal/control identity fix. Its boundary markers, alphabet coverage, whitespace policy, and unknown-character behavior belong to that implementation. This byte builder preserves exact whitespace and provides a complete base byte vocabulary under strict UTF-8. You cannot transfer one implementation’s round-trip guarantee to the other by calling them both BPE.

The two courses share a deeper lesson: meaning follows identity and explicit interfaces. Literal text must not accidentally become a control just because its payload is printed using a familiar label. Neither implementation is a drop-in replacement for a checkpoint trained with a different ID mapping.

The lab’s final three events make decoding order visible. First inspect the per-token hex payloads. Next inspect the joined hex sequence. Only the final event shows the decoded string. Multibyte fragments stay as bytes throughout; the browser never fills gaps with replacement characters.

## T6.6 Practice before opening the solution

1. Decode `[240,159,144,153]` by joining bytes first.
2. Predict the round trip of literal `</w>` and say whether it creates a boundary.
3. Classify the failures for a frame `[-1,-1]`, ordinary IDs `[256]` under an empty model, `[255]`, and `[True]`.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_6.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Test a failure boundary

Predict which calls fail at vocabulary membership and which fail at UTF-8 interpretation. Then test a literal control label and an explicitly inserted control.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part6
```

Observed output:

```text
Partial payload: c3
Partial text: UnicodeDecodeError
Assembled text: é
Literal text: [60, 101, 111, 115, 62]
Explicit frame: [60, 101, 111, 115, 62, -1]
Restored frame: <eos>
Control in ordinary decode: ValueError
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part6/`. The named metric is exact restored bytes/text and the exception class for each invalid input. There is no random variance; the deliberately changed input category is the factor. This does not show that arbitrary known-ID sequences must be valid UTF-8. Evidence that would change your mind is literal marker text disappearing or an invalid frame being silently accepted.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part6/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: How should an application allocate control embedding rows? Compare Chapter 19 and the text-contract supplement.

## T6.7 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 6 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 6 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Explain how known IDs can still decode to invalid text.
2. Distinguish a literal <eos> string from the actual end control.
3. Why is stripping unknown or control IDs during ordinary decoding a different contract?

Next: [Part 7: Save a model and validate what you load →](00_tokenizer_build_7_saving_and_validation.md)
