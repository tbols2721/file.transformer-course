# Build a tokenizer in Python, part 2: Give bytes reversible identities

> **Level:** 101–201. Assumes Parts 1–1 of this series.
> **Goal:** Construct a complete byte vocabulary and explain a reversible ID-to-payload lookup.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_2_ids_and_payloads.ipynb](../notebooks/nb00b_2_ids_and_payloads.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 1: Text is not yet a list of tokens](00_tokenizer_build_1_text_and_bytes.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T2.1 An identity is not its payload

Suppose ID 65 names the byte payload `b'A'`. An **ID**, short for identifier, is a label used to retrieve something. A **payload** is the data stored under that label. Here the data is a bytes object. The **vocabulary** is the finite mapping from IDs to payloads. In Python, a **dictionary** maps keys to values; `vocab[65]` retrieves the value stored at key 65.

Initially, each ID from 0 through 255 names the one-byte payload of the same numerical value. This is a chosen convention. It lets us turn a byte list directly into the initial ID list. Later, ID 256 can name `b'ab'`. The number 256 is then an identifier; it cannot itself be an eight-bit byte value. Renumbering IDs would require updating every rule and every model using them, even if the payload bytes stayed unchanged.

Do not read “token 256 is ab” as saying that a token is a printed string. It means “the vocabulary entry with identity 256 has byte payload 61 62 in hexadecimal.” We will often show readable ASCII payloads as `b'ab'` for convenience. Other payloads may be a piece of a multibyte character and have no valid text interpretation alone.

> **Mental model:** An ID is a library call number. The payload is the book retrieved under that call number. The number is useful because everyone agrees which payload it names; its magnitude is not the meaning of the payload.

## T2.2 Build the complete base vocabulary

A **dictionary comprehension** constructs a dictionary from a loop written inside braces. The expression before the colon creates each key; the expression after the colon creates its value. `range(256)` produces 0, 1, and so on up to 255. The endpoint is excluded. It does not produce 256.

`bytes([value])` constructs a bytes object from a sequence of byte values. The one-item list is essential. In contrast, `bytes(value)` treats an integer argument as a requested length and produces that many zero bytes. Two similar-looking calls express different contracts.

<!-- source: core.py#byte_vocabulary -->
```python
def byte_vocabulary():
    return {value: bytes([value]) for value in range(256)}
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 18 | Define a function with no inputs. Each call creates a new mapping; callers cannot accidentally share a modified dictionary. |
| 19 | For each value produced by range(256), create an entry whose key is that integer and whose value is the one-byte bytes object bytes([value]). The square brackets matter: bytes(65) would create 65 zero bytes, not the byte with value 65. |


Every possible byte value now has an entry, whether or not it occurred in training. This is **coverage** of the byte alphabet: the alphabet is the collection of elementary symbols from which our inputs are built. We do not need to observe every Unicode character because UTF-8 expresses each valid input as bytes drawn from this fixed alphabet.

This does not mean there are only 256 possible strings. Arbitrarily long sequences can be assembled from a finite alphabet. It also does not mean that every sequence of bytes is valid UTF-8. Coverage and validity are different questions.

## T2.3 Trace the first round trip by hand

A **round trip** applies a transformation and then its intended inverse. Starting from `Aé`, obtain byte IDs `[65, 195, 169]`. Look up each payload: 65 maps to `b'A'`, 195 to `b'\xc3'`, and 169 to `b'\xa9'`. In a bytes representation, `\x` followed by two hexadecimal digits denotes one byte. The strings `41`, `c3`, and `a9` printed by the checkpoint’s `.hex()` calls are hexadecimal displays of the byte values.

**Concatenation** places one sequence immediately after another. Joining the three payloads with no separator yields `b'A\xc3\xa9'`. Decode the entire sequence as UTF-8 and recover `Aé`. Do not decode `b'\xc3'` independently; it begins a multibyte sequence but does not complete one.

```text
Text                  Aé
UTF-8 / base IDs      [65, 195, 169]
Lookup                [b'A', b'\xc3', b'\xa9']
Join with b''         b'A\xc3\xa9'
Strict UTF-8 decode   Aé
```

Here is the initial correctness argument. Let $b_0,\ldots,b_{n-1}$ be the byte values of an input. We say: “b sub zero through b sub n minus one are the bytes, in order.” The vocabulary entry for each $b_i$ is exactly that one byte. Concatenating those entries therefore reconstructs the same byte sequence, in the same order. Strict UTF-8 decoding reverses strict UTF-8 encoding on this input domain. The empty sequence also works: joining no payloads yields empty bytes, which decode to an empty string.

This argument relies on the vocabulary being correct. A successful test on one string does not prove that an accidentally modified dictionary still satisfies it. We rebuild the base dictionary rather than mutating a single shared global dictionary.

## T2.4 Validate IDs without confusing type and membership

A **list** is an ordered, mutable sequence. A **tuple** is an ordered sequence whose items cannot be replaced in place. `(97, 98)` is a two-item tuple. `()` is an empty tuple. A pair of integer IDs can serve as a dictionary key because such a tuple is **hashable**: Python can use its stable value to locate the corresponding dictionary entry. Lists cannot be used as dictionary keys because they can change.

We accept lists and tuples as ordinary ID sequences. Every element must be an actual nonnegative integer. `True` is especially instructive: Python treats `bool` as a subclass of `int`, and `True == 1` is true. We use an exact type check here so a Boolean cannot accidentally become a token identity.

<!-- source: core.py#require_ids -->
```python
def require_ids(ids):
    if not isinstance(ids, (list, tuple)):
        raise TypeError("ids must be a list or tuple")
    for token_id in ids:
        if type(token_id) is not int or token_id < 0:
            raise ValueError("ordinary IDs must be nonnegative integers")
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 24 | Define the ordinary-ID validator. It checks representation, not membership in a particular learned vocabulary. |
| 25 | Accept lists or tuples. The tuple (list, tuple) is a collection of allowed Python types passed to isinstance. |
| 26 | Reject other containers or objects before iterating. A string of digits is not an ID sequence. |
| 27 | Visit each element without changing it. For an empty sequence the loop body runs zero times. |
| 28 | Require the exact int type and a value at least zero. bool is an int subclass in Python, so using type here prevents True from silently acting like ID 1. or short-circuits: the numerical comparison is skipped for a non-integer. |
| 29 | Raise ValueError for a malformed element. Reaching the end without raising means the structural check passed; the implicit return value is None. |


This validator checks the **shape and type contract**. It cannot decide whether ID 999 exists in a particular model. Vocabulary membership is a separate check because it depends on the learned rules. Likewise, a valid sequence of known IDs may reconstruct invalid UTF-8. We will implement both later. Separating these checks makes error messages explain which boundary failed.

A validator that reaches its end without an explicit `return` returns `None`. Its success is the absence of an exception; it does not need to return the input again. Calling it does not alter the caller’s list.

## T2.5 Reversibility precedes compression

The base vocabulary already provides exact text round trips. Learning merges will reduce the number of IDs on some inputs while preserving their concatenated bytes. It cannot improve the exactness of a round trip that is already exact. This matters when comparing tokenizers: an unknown-character substitution may produce shorter output while losing information. Our byte design has no unknown-text substitution within its stated domain.

The checkpoint uses the completed reference decoder to demonstrate this first round trip. You have not yet written that decoder, so trace the lookup-and-join operations yourself before relying on its name. The full implementation arrives in Part 6; there is no hidden neural-network operation inside it.

## T2.6 Practice before opening the solution

1. Reconstruct text from base IDs `[195,169]`. Explain why neither ID is the code point for é.
2. Trace `[0,65]` and say whether the first byte should disappear.
3. Suppose the first learned rule joins IDs 97 and 98. State the new ID and its payload, and explain why that ID is not a byte value.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_2.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Test the base-vocabulary invariant

Predict whether an unseen Unicode scalar value needs a new base entry. Trace its bytes through the lookup and concatenation before decoding.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part2
```

Observed output:

```text
IDs: [65, 195, 169]
Payloads: ['41', 'c3', 'a9']
Joined: b'A\xc3\xa9'
Restored: Aé
Empty: ''
Byte values supported: 256
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part2/`. The named metric is exact byte equality before and after the lookup. The fixed mapping has no run-to-run variance; vary the input byte pattern instead. This does not show that each byte is independently decodable text. Evidence that would change your mind is a byte mismatch or silently changed input.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part2/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: Which property must a learned merge preserve? Continue to Part 3 and Chapter 14.

## T2.7 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 2 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 2 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Explain the difference between ID 256 and byte value 256.
2. Why does bytes([65]) differ from bytes(65)?
3. Draw the path from Aé to IDs and back without assuming that every byte is a character.

Next: [Part 3: Count pairs, then replace without overlap →](00_tokenizer_build_3_pairs_and_replacement.md)
