# Build a tokenizer in Python, part 4: Learn a vocabulary from a corpus

> **Level:** 101–201. Assumes Parts 1–3 of this series.
> **Goal:** Train ordered merge rules over weighted records with explicit boundaries, ties, stopping, and vocabulary reconstruction.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_4_training_a_vocabulary.ipynb](../notebooks/nb00b_4_training_a_vocabulary.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 3: Count pairs, then replace without overlap](00_tokenizer_build_3_pairs_and_replacement.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T4.1 Decide what counts as the corpus

A **corpus** is the collection of training text used to learn the vocabulary. A **record** is one separate unit of that collection, such as a document or line whose boundary we choose to preserve. Our input is a list of `(text, weight)` tuples. A **weight** is a positive integer saying how many identical copies of that record contribute to counts.

For this worked example, use `[("abab!", 2), ("abab?", 1)]`. Each record contains two `ab` windows, so the total weighted count for `(97,98)` is `2×2 + 2×1 = 6`. Each contains one `ba`, contributing `1×2 + 1×1 = 3`. The final `b!` contributes 2; `b?` contributes 1. We store one sequence per distinct listed record and multiply counts by the supplied weight. We do not allocate repeated copies just to count them.

A boundary between records is not an adjacent pair. Training on `[('a',1),('b',1)]` has no pair at all. Joining those strings into `'ab'` would create one. Joining with a separator would create different pairs involving that separator. Neither transformation is silently equivalent to keeping the records separate. The same policy applies during replacement: each record is rewritten independently.

Let $c_j(p)$ be the number of positions of pair $p$ within record $j$, and $w_j$ its positive integer weight. Then $C(p)=\sum_j w_j c_j(p)$. We say: “capital C of p equals the sum, over records j, of weight j times the local count of p in record j.” The unit is occurrences across the repeated records. The formula introduces no cross-record windows.

<!-- source: core.py#prepare_records -->
```python
def prepare_records(records):
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    sequences = []
    weights = []
    for record in records:
        if not isinstance(record, tuple) or len(record) != 2:
            raise TypeError("each record must be a (text, weight) tuple")
        text, weight = record
        if type(weight) is not int or weight < 1:
            raise ValueError("record weights must be positive integers")
        sequences.append(text_bytes(text))
        weights.append(weight)
    return sequences, weights
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 94 | Define validation and UTF-8 conversion for a finite collection of weighted text records. |
| 95 | Require a list or tuple so record boundaries are explicit. A single string is handled by the train convenience function later. |
| 96 | Reject another outer type rather than interpreting individual characters as separate records. |
| 97 | Start the list that will hold one ID sequence per record. |
| 98 | Start the matching list of positive repetition weights. |
| 99 | Read records one at a time. Do not join their text. |
| 100 | Require each record to be a (text, weight) tuple of exactly two items. |
| 101 | Reject malformed records before unpacking them. |
| 102 | Assign the record’s first item to text and its second to weight. |
| 103 | Require a positive integer repetition count, excluding bool. Zero-weight records are rejected to avoid ambiguous ignored inputs. |
| 104 | Raise ValueError for an invalid weight; no training has started. |
| 105 | Convert this record alone to UTF-8 byte IDs and append the resulting list as one item of sequences. |
| 106 | Append the corresponding weight at the same list position. |
| 107 | Return both lists as a two-item tuple. For [("ab", 2)] they are [[97, 98]] and [2]. |


<!-- source: core.py#corpus_counts -->
```python
def corpus_counts(sequences, weights):
    counts = {}
    for ids, weight in zip(sequences, weights, strict=True):
        for pair, count in pair_counts(ids).items():
            counts[pair] = counts.get(pair, 0) + count * weight
    return counts
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 112 | Define aggregation over already prepared sequences and weights. This internal helper assumes prepare_records has validated them. |
| 113 | Start fresh aggregate counts for the current training iteration. |
| 114 | zip pairs each sequence with its corresponding weight. strict=True raises if their lengths differ, rather than quietly dropping an unmatched item. |
| 115 | Count within one record, then iterate through its (pair, count) dictionary entries using items(). There is no iteration across record boundaries. |
| 116 | Add the local occurrence count multiplied by the record’s repetition weight. Two copies of a record containing two ab windows contribute 4, not 2. |
| 117 | Return the totals once all records have contributed. |


The pair-counting helper already knows how to count one sequence. Aggregation adds weighting and record boundaries; it does not change the meaning of an adjacent window. `zip(..., strict=True)` is a built-in operation that walks corresponding elements together and rejects unequal list lengths. The prepared lists have equal lengths by construction.

## T4.2 State every training policy before writing the loop

**Byte-pair encoding**, abbreviated **BPE**, repeatedly combines selected adjacent units. Our initial units are bytes. A **merge rule** is an ordered pair of existing token IDs together with the convention for assigning a new ID. A **rank** is the rule’s zero-based position in the learned order. The rule at rank r creates ID `256+r`. The saved model is the ordered tuple of pair rules; counts are not part of that model.

Our training policy chooses the pair with maximum weighted occurrence count. If several pairs tie, it chooses the smallest integer pair in **lexicographic order**: first compare left IDs, then right IDs if the left ones are equal. For tied pairs `(97,98)` and `(98,97)`, the first wins. This is deliberate and differs from Chapter 14’s first-seen tie rule. Neither is a law of BPE; repeatability requires stating which convention you used.

The trainer stops when the requested merge budget is reached, no pair exists, or the largest weighted count is less than two. Thus `max_merges` is an upper bound, not a requested final vocabulary size. The count-two threshold avoids learning a pair seen only once in the weighted corpus. Other BPE implementations can choose a different stopping rule. Documenting ours prevents surprising comparisons.

Choosing by overlapping counts does not necessarily maximize immediate token reduction. For `aaaa`, count three leads to two simultaneous replacements. We use frequency as the specified heuristic, not as a theorem about optimal compression. A **heuristic** is a procedure chosen for useful behavior without a proof that it optimizes the ultimate goal.

## T4.3 Reconstruct payloads from prior identities

A rule may reference only IDs that already exist. This makes the learned structure acyclic: the payload of a new ID depends only on earlier entries. **Acyclic** means no chain of references leads back to itself. We can therefore reconstruct payloads in rank order with no guessing or recursive search.

<!-- source: core.py#vocabulary -->
```python
def vocabulary(rules):
    if not isinstance(rules, tuple):
        raise TypeError("rules must be a tuple")
    vocab = byte_vocabulary()
    seen = set()
    for rank, pair in enumerate(rules):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each rule must be a two-item tuple")
        require_ids(pair)
        left, right = pair
        if left not in vocab or right not in vocab or pair in seen:
            raise ValueError("rules must use earlier IDs and cannot repeat a pair")
        vocab[256 + rank] = vocab[left] + vocab[right]
        seen.add(pair)
    return vocab
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 65 | Define a decoder vocabulary reconstructed from ordered merge rules. The base vocabulary is fixed; rules supply the rest. |
| 66 | Require the outer immutable tuple used by the course API. |
| 67 | Reject the wrong outer representation rather than guessing or silently converting it. |
| 68 | Create IDs 0–255 and their one-byte payloads. No learned payload exists yet. |
| 69 | Create an empty set of pairs already processed. A set supports membership tests without counting duplicates. |
| 70 | enumerate yields (0, first_pair), (1, second_pair), and so on. rank is the rule’s zero-based position, not its token ID. |
| 71 | Require each rule to be a tuple with exactly two operands. |
| 72 | Reject the wrong rule shape before unpacking it. |
| 73 | Require both operands to be nonnegative integers, excluding Booleans. |
| 74 | Unpack the two operands into left and right names without changing their order. |
| 75 | Require both IDs to already exist and the pair not to have appeared earlier. These checks forbid forward references, cycles, and duplicate pair rules. |
| 76 | Raise before constructing an invalid payload; a partially built local vocabulary is never returned. |
| 77 | Assign the next new ID, 256 + rank, the left payload followed by the right payload. With pair (97, 98), the concatenation is b'a' + b'b' = b'ab'. |
| 78 | Record this exact ordered pair in seen so a later duplicate is rejected. |
| 79 | Return the fully reconstructed ID-to-bytes dictionary. |


Consider rule `(256,256)` after `(97,98)`. ID 256 already names `b'ab'`, so the new payload is `b'abab'`. ID 257 names that payload. The rule does not join decimal digits from the string `'256256'`; it looks up two byte payloads and concatenates those bytes.

A dictionary can contain the same byte payload under different IDs if different rules happen to build equivalent strings. Our representation does not confuse identity with payload equality. Duplicate **pairs** are forbidden because a pair-to-rank map must have a single answer. Duplicate payload bytes are not themselves a violation of reversibility.

## T4.4 Record observations without changing the algorithm

An **observer callback** is a function supplied by a caller so it can receive observations. `None` means no observer. A callback is still an ordinary Python function or callable method; passing it does not execute it. Calling `observer(snapshot)` does. For a list named `events`, passing `events.append` lets the helper append each snapshot to that list.

The builder works with no observer. The visual lab supplies one and exports its recorded states. We include this small helper so trace generation uses the real training loop. Each snapshot copies mutable ID lists; later changes cannot rewrite history. The callback is trusted local instrumentation. This is not a promise to isolate a hostile callback that raises errors or performs unrelated work.

<!-- source: core.py#emit -->
```python
def emit(observer, stage, action, sequences, rules, pair=None, reason=""):
    if observer is not None:
        observer({"stage": stage, "action": action,
                  "sequences": [list(ids) for ids in sequences],
                  "rules": [list(rule) for rule in rules],
                  "pair": None if pair is None else list(pair), "reason": reason})
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 84 | Define the optional snapshot helper. observer defaults at the caller to None; pair defaults here to None and reason to an empty string. Default arguments may be omitted. |
| 85 | Only call a recorder when one was supplied. With None this function has no effect on tokenization. |
| 86 | Call the observer with one dictionary and begin it with the stage and action labels. The following physical lines continue this same dictionary expression. |
| 87 | Copy every current sequence into a new list. Earlier snapshots will retain their old IDs when the algorithm later rebinds sequences. |
| 88 | Copy each immutable rule pair into a list for JSON-friendly recording. This does not replace the canonical rules tuple. |
| 89 | Record no selected pair as None, or copy its two IDs when it exists; also include a stop reason. The closing braces and parenthesis finish the dictionary and the observer call. |


The dictionary spans several physical lines but is one function-call argument. Its labels are observational metadata: `stage` says training or encoding; `action` says start, count, select, replace, or stop. Neither label determines which pair wins. All selection remains in the canonical loop below.

## T4.5 Build the training loop

A **lambda** is a short function expression. `lambda item: (-counts[item], item)` receives a pair and returns its sorting key. `min` evaluates these keys and returns the original pair whose key is smallest. Negative counts turn “largest count” into “smallest key”: a count of 6 produces -6, which is smaller than -3. If those values tie, Python compares the pair component. The key is therefore a tuple containing a number and another tuple.

<!-- source: core.py#train_records -->
```python
def train_records(records, max_merges, observer=None):
    if type(max_merges) is not int or max_merges < 0:
        raise ValueError("max_merges must be a nonnegative integer")
    sequences, weights = prepare_records(records)
    rules = ()
    emit(observer, "train", "start", sequences, rules)
    for rank in range(max_merges):
        counts = corpus_counts(sequences, weights)
        emit(observer, "train", "count", sequences, rules)
        if not counts:
            emit(observer, "train", "stop", sequences, rules, reason="no adjacent pair")
            return rules
        pair = min(counts, key=lambda item: (-counts[item], item))
        if counts[pair] < 2:
            emit(observer, "train", "stop", sequences, rules, reason="no repeated pair")
            return rules
        emit(observer, "train", "select", sequences, rules, pair)
        sequences = [replace_pair(ids, pair, 256 + rank) for ids in sequences]
        rules = rules + (pair,)
        emit(observer, "train", "replace", sequences, rules, pair)
    emit(observer, "train", "stop", sequences, rules, reason="merge budget reached")
    return rules
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 122 | Define vocabulary training, accepting weighted records, a maximum number of learned merges, and an optional snapshot callback. |
| 123 | Require a nonnegative integer budget, excluding bool. A budget of zero is valid. |
| 124 | Stop with ValueError before reading records when the budget is invalid. |
| 125 | Validate records and obtain separate byte-ID sequences and repetition weights. |
| 126 | Begin with the empty tuple of learned rules. The 256 base byte IDs already exist conceptually. |
| 127 | Record the initial state if an observer exists. No pair has been selected. |
| 128 | Visit ranks 0 up to max_merges-1. Early returns may stop training before that budget is exhausted. |
| 129 | Recount adjacent pairs over the current sequences, weighted by record repetition. Old counts are not reused after merges. |
| 130 | Record the after-count event; IDs and rules still have their previous values. |
| 131 | An empty dictionary means no adjacent pair exists in any record. |
| 132 | Record this reason for stopping. This call is skipped internally when observer is None. |
| 133 | Return the rules already learned; do not invent a pair for empty or singleton input. |
| 134 | Choose the pair whose key (-frequency, pair) is smallest. Negating frequency makes the largest frequency win; Python compares the pair’s integer components to resolve ties. |
| 135 | This course stops if the winning weighted count is less than two. The threshold is a chosen teaching policy, not a universal definition of BPE. |
| 136 | Record that no repeated pair remains, distinguishing this from an exhausted budget. |
| 137 | Return the current model without learning a singleton pair. |
| 138 | Record selection before applying it. The snapshot still contains the pre-replacement sequences. |
| 139 | Rewrite each record independently with the fresh ID 256 + rank. The comprehension builds a new outer list, and replace_pair builds each new inner list. |
| 140 | Append the chosen pair to the immutable rule tuple by making a new tuple. The trailing comma in (pair,) creates a one-item tuple containing the pair. |
| 141 | Record the after-replacement state, including the new vocabulary rule. The rule and changed IDs become visible together. |
| 142 | After a full loop, record that the merge budget was reached. With budget zero this follows the start event immediately. |
| 143 | Return the learned rules alone. Future encoding receives these rules, not training counts or the mutable training sequences. |


<!-- source: core.py#train -->
```python
def train(text, max_merges, observer=None):
    return train_records([(text, 1)], max_merges, observer)
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 148 | Define the one-string convenience function used by the visual lab and the first experiments. |
| 149 | Wrap text as one record with weight 1 and call the same corpus trainer. Return its rules; this does not define a second training algorithm. |


Walk the weighted corpus through the loop:

| Rank being learned | Chosen pair / weighted count | New ID and payload | Record sequences after replacement |
|---|---|---|---|
| 0 | `(97,98)` / 6 | 256, `b'ab'` | `[256,256,33]` with weight 2; `[256,256,63]` with weight 1 |
| 1 | `(256,256)` / 3 | 257, `b'abab'` | `[257,33]` with weight 2; `[257,63]` with weight 1 |
| 2 | `(257,33)` / 2 | 258, `b'abab!'` | `[258]` with weight 2; `[257,63]` with weight 1 |
| Stop | `(257,63)` / 1 | No new entry | Unchanged |

The last pair is present, but it fails our minimum frequency policy. A trainer allowed to merge singletons could create ID 259 for `b'abab?'`; ours does not. The observed output below verifies the policy actually implemented. This is a useful case where a plausible hand continuation is wrong unless you also carry the stopping contract.

For `babab`, `ba` is encountered first while scanning, but `ab` and `ba` each occur twice. Lexicographic tie-breaking chooses `ab`. Reversing the order of records changes dictionary insertion order, but cannot change this explicit winner rule. It would matter under some other tie conventions.

## T4.6 State the invariant and the cost

After every training iteration, each record’s current IDs reconstruct its original UTF-8 bytes under the vocabulary built so far. The base case follows from Part 2. The induction step follows from Part 3’s partition argument plus the vocabulary’s concatenation rule. **Induction** here means showing a property at the initial state and showing that one valid update preserves it; then it holds after any finite number of such updates.

The loop terminates because the budget is finite, and it may stop early. With $N$ total stored input bytes and $M$ attempted merges, repeated scans take at most work proportional to $MN$ for counting and replacement, ignoring Python dictionary hashing details and payload reconstruction. We say: “M times N.” Weighting avoids multiplying N by repeated-record counts. This is a transparent teaching implementation, not a fast trainer for a large corpus. Large systems maintain more specialized statistics; our implementation deliberately recounts so each state is inspectable.

The learned rules depend on the corpus, record boundaries, weights, ties, and stopping policy. Deterministic does not mean corpus-independent. It means the same complete inputs and conventions produce the same rules.

## T4.7 Practice before opening the solution

1. Train `[ ("xyxy!",1), ("xyxy?",2) ]` with a budget of four. Predict every rule and the stop reason.
2. Does a single stored record `("ab",2)` meet the repeated-pair threshold? Distinguish stored records from their weights.
3. Explain why `[ ("a",3), ("b",3) ]` still has no pair.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_4.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Ablate a corpus convention

An ablation changes one feature while holding the rest fixed. Predict the effect of changing only one record weight; then separately test record reordering under the explicit tie rule.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part4
```

Observed output:

```text
Weighted counts: {(97, 98): 6, (98, 97): 3, (98, 33): 2, (98, 63): 1}
Rules: ((97, 98), (256, 256), (257, 33))
New payloads: [b'ab', b'abab', b'abab!']
Boundary-safe: ()
Tie on babab: ((97, 98),)
Reversed record order: True
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part4/`. The named metric is weighted pair counts and the exact ordered rule tuple. The algorithm has no seed variance; corpus sampling and policy choices are sources of variation across experiments. This does not show that this vocabulary is best for held-out text. Evidence that would change your mind is record order alone changing a lexicographically resolved tie, or an invented cross-record pair.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part4/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: How well do these rules transfer? Continue to Part 5 and Chapter 39.

## T4.8 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 4 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 4 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Reconstruct the weighted example’s three rules and explain why training stops.
2. Why must you recount after each replacement?
3. Explain how record boundaries, weighting, tie policy, and the merge budget can each change a vocabulary.

Next: [Part 5: Encode new text with frozen ranks →](00_tokenizer_build_5_frozen_rank_encoding.md)
