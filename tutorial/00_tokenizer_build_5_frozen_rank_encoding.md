# Build a tokenizer in Python, part 5: Encode new text with frozen ranks

> **Level:** 101–201. Assumes Parts 1–4 of this series.
> **Goal:** Apply a frozen rule order to unseen text without retraining; prove termination and test against an independent reference.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_5_frozen_rank_encoding.ipynb](../notebooks/nb00b_5_frozen_rank_encoding.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 4: Learn a vocabulary from a corpus](00_tokenizer_build_4_training_a_vocabulary.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T5.1 Training answers a different question from encoding

Training asks: “Which pair should enter the vocabulary next, given this corpus?” Encoding asks: “Which already learned operation applies first to this new sequence?” A **frozen model** is a fixed set of learned parameters or rules used without updating them. Here the frozen object is the rule tuple. There is no gradient, optimizer, or neural network involved in learning this vocabulary.

**Held-out text** is input set aside from vocabulary training and used to inspect its behavior afterward. It may contain new words, new combinations, or Unicode scalar values absent from the training corpus. The encoder begins this input from base byte IDs. It then applies only learned rules, with their saved priorities and IDs.

The distinction is easy to lose because both procedures inspect adjacent pairs and call the same replacement helper. The deciding key is different. Training chooses highest weighted frequency; encoding chooses the smallest frozen rank among pairs currently present. A **priority** is an ordering used to choose which eligible operation goes first. Rank zero has highest priority in this course.

> **Mental model:** Training writes an ordered recipe. Encoding follows that recipe on another bowl of ingredients. It may discover that a step has nothing to do, but it cannot rewrite the recipe to suit the bowl.

## T5.2 Work a case where frequency gives the wrong answer

Train on `abababcccc` with a two-merge budget. Initially `ab` occurs three times and `cc` occurs three times. Lexicographic tie-breaking chooses `(97,98)`, creating ID 256 with payload `b'ab'` at rank 0. Recounting leaves `cc` as the next winner, creating ID 257 with payload `b'cc'` at rank 1. The saved rules are `((97,98),(99,99))`.

Now encode `abcccc`. Its initial counts are `(97,98):1`, `(98,99):1`, and `(99,99):3`. A trainer started on this input would prefer `cc`. Our encoder must first choose `ab` because rank 0 precedes rank 1. The unlearned `bc` pair is ineligible even though it occurs.

```text
Frozen rank 0: (97, 98) -> ID 256 -> bytes 61 62
Frozen rank 1: (99, 99) -> ID 257 -> bytes 63 63

New input:        [97, 98, 99, 99, 99, 99]
Apply rank 0:     [256,    99, 99, 99, 99]
Apply rank 1:     [256,       257,    257]
No learned pair:  return [256, 257, 257]
```

This example makes the **selection trace** distinguish training from encoding, even though choosing the two disjoint pairs in the other order would happen to produce the same final list here. That last qualification matters: a test of only the final output would not detect this particular wrong selection order. The recorded select events explicitly test which rule was applied first.

## T5.3 Build the rank-selection encoder

An **eligible pair** is one that is both adjacent in the current input and present in the learned pair-to-rank dictionary. Iterating over a dictionary yields its keys; membership `pair in ranks` asks whether that pair is a key. The list comprehension retains only eligible keys. The `min` key now uses rank alone. Counts are not used to choose it.

<!-- source: core.py#encode -->
```python
def encode(text, rules, observer=None):
    vocabulary(rules)
    ids = text_bytes(text)
    ranks = {pair: rank for rank, pair in enumerate(rules)}
    emit(observer, "encode", "start", [ids], rules)
    while True:
        counts = pair_counts(ids)
        eligible = [pair for pair in counts if pair in ranks]
        emit(observer, "encode", "count", [ids], rules)
        if not eligible:
            emit(observer, "encode", "stop", [ids], rules, reason="no learned pair present")
            return ids
        pair = min(eligible, key=lambda item: ranks[item])
        emit(observer, "encode", "select", [ids], rules, pair)
        ids = replace_pair(ids, pair, 256 + ranks[pair])
        emit(observer, "encode", "replace", [ids], rules, pair)
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 154 | Define encoding of new text using an already learned rule tuple and an optional recorder. |
| 155 | Reconstruct and validate the vocabulary. The returned dictionary is not needed in this function; invalid rules must still fail even for empty text. |
| 156 | Start the new input from its UTF-8 byte IDs, independently of the training sequence. |
| 157 | Make a dictionary mapping each learned pair to its rank. enumerate uses the same order as vocabulary, so pair rank r always creates ID 256+r. |
| 158 | Record the new input before any merge. [ids] is a one-record container for the shared snapshot helper. |
| 159 | Repeat until an explicit return. The termination reason is that every successful pass shortens ids. |
| 160 | Find which adjacent pairs currently exist and their counts. The counts locate pairs; their frequencies will not choose the winner. |
| 161 | Build a list containing only currently present pairs that have a frozen learned rank. Membership in ranks checks dictionary keys. |
| 162 | Record this inspection without changing the IDs or rules. |
| 163 | When the eligible list is empty, no learned operation applies. |
| 164 | Record the stop reason for replay. |
| 165 | Return the current list of IDs; unlike train_records, encode returns a sequence, not a model. |
| 166 | Choose the eligible pair with the smallest rank. Its held-out frequency is absent from this key. |
| 167 | Record the chosen frozen rule while retaining the pre-replacement IDs. |
| 168 | Rewrite all left-to-right non-overlapping occurrences using that rule’s original ID. No rule or payload is added. |
| 169 | Record the changed IDs with the same rules. The loop then searches the shortened sequence again. |


The initial vocabulary call is validation. Even for empty text, malformed rules are rejected. This avoids an inconsistent API in which invalid models appear to work only because the input happens to bypass the main loop.

`while True` looks unbounded syntactically, but its progress argument is concrete. When an eligible pair exists, at least one occurrence is replaced. Each replacement consumes two IDs and emits one, so the sequence becomes strictly shorter. A nonnegative integer length cannot decrease forever. When no pair remains, the explicit return exits. Rules never change, and all new IDs are the IDs already assigned to those rules.

The byte-preservation invariant is exactly the one proved earlier. The initial bytes are those of the new input. Every applied rule concatenates its old payloads. Thus decoding can recover this new input even when its segmentation differs substantially from the training records.

## T5.4 Why a second reference algorithm helps

A **reference algorithm** is a simpler alternative used to check another implementation. For this particular rule representation, one can start with bytes and visit every rule exactly once in ascending rank order, replacing its current occurrences and moving on. That differs from repeatedly searching for the smallest eligible rank. It may perform passes for rules that do not occur.

Why should the two agree? After processing an earlier rule, no later replacement can create a new occurrence of that earlier pair. A later replacement inserts an ID created later than either operand of the earlier rule. It never deletes a token without inserting another, so it cannot make two old tokens become adjacent across the replacement site without that new ID between them. Therefore the earlier pair cannot newly appear. Rules that become applicable through a new ID necessarily have later ranks because operands must refer backward.

The tests implement this ordered-rule reference and compare it with the encoder across exhaustive small strings, random Unicode inputs, and trained rule sets. They separately test the replacement primitive against an independent string-replacement oracle. The shared UTF-8 boundary is a deliberate common assumption; these are complementary checks, not two completely unrelated software stacks.

An **oracle** in a test is the source of the expected answer. A hard-coded hand calculation, a trusted primitive, or an independently derived algorithm can serve. Re-running the same function and comparing it with itself is not an independent oracle, although it can check determinism.

## T5.5 Unseen text, zero rules, and non-unique segmentations

If the training text contains no `界`, the encoder still represents it as `[231,149,140]` because every byte ID exists. No unknown-character token is needed. The byte coverage claim is narrower than a language understanding claim: the model may have no useful learned merge for those bytes, and a language model using this vocabulary may still be poor at that language.

With zero learned rules, every pair is ineligible and encoding returns the byte IDs unchanged. Empty text returns an empty list after model validation. Whitespace, NUL bytes in valid text, tabs, and newlines are neither stripped nor normalized.

The equation $D(E(s))=s$ means “decoding the encoding of string s returns s,” for valid text and a valid model. We say exactly that sentence, not “encoding and decoding are interchangeable.” The reverse equation need not hold for arbitrary ID sequences. Both `[97,98]` and `[256]` can decode to `ab` under the worked model, but the encoder chooses the merged form. Thus decoding can be many-to-one over token sequences, and re-encoding a decoded arbitrary sequence may canonicalize its boundaries.

The algorithm also makes no promise to find the fewest possible tokens among every segmentation allowed by its vocabulary. It follows merge ranks, a specific deterministic policy. A shortest-segmentation problem would have a different objective and algorithm. Do not interpret the word “compression” as a proof of optimality.

The lab preset **Frequency versus frozen rank** makes this boundary visible: training freezes before the input changes. The rules table must remain identical throughout encoding. Changing the preset or importing another trace starts again and invalidates the old dependent result. Back only restores an earlier snapshot of the current trace.

## T5.6 Practice before opening the solution

1. Encode `ccabccab` with the two-rule worked model. Write the rank order as well as the final IDs.
2. Encode an unseen octopus and empty text under that same model.
3. Explain why decoding `[97,98]` and `[256]` can agree while re-encoding chooses only one segmentation.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_5.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Discriminate two selection rules

Predict the first selected pair for held-out abcccc using the published model. Contrast a frequency-based prediction with a frozen-rank prediction before running.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part5
```

Observed output:

```text
Frozen rules: ((97, 98), (99, 99))
Held-out counts: {(97, 98): 1, (98, 99): 1, (99, 99): 3}
Selected pairs: [[97, 98], [99, 99]]
Encoded IDs: [256, 257, 257]
Unseen text: [231, 149, 140]
Rules unchanged: ((97, 98), (99, 99))
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part5/`. The named metric is the ordered selected-pair trace, not only the final ID list. There is no seed variance; different held-out strings provide controlled input variation. This does not show minimum-token segmentation or language-model quality. Evidence that would change your mind is the encoder preferring a later rank because its new frequency is higher.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part5/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: What would a streaming interface need to preserve these boundaries? Compare Part 6 and Chapter 14.

## T5.7 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 5 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 5 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Explain why a less frequent pair can be selected first during encoding.
2. Show why no new ID can appear beyond the frozen vocabulary.
3. Distinguish round-trip correctness from minimum possible token count.

Next: [Part 6: Decode bytes and keep controls separate →](00_tokenizer_build_6_decoding_and_controls.md)
