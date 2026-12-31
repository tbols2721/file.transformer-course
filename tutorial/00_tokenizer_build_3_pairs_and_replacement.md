# Build a tokenizer in Python, part 3: Count pairs, then replace without overlap

> **Level:** 101–201. Assumes Parts 1–2 of this series.
> **Goal:** Count overlapping adjacent windows and implement a non-overlapping rewrite with a consumed-prefix invariant.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_3_pairs_and_replacement.ipynb](../notebooks/nb00b_3_pairs_and_replacement.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 2: Give bytes reversible identities](00_tokenizer_build_2_ids_and_payloads.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T3.1 Make adjacent windows explicit

An **adjacent pair** consists of two consecutive current token IDs. The word “current” matters: after a merge, a pair can involve a newly created ID rather than a base byte ID. For `[97,97,97,97]`, candidate windows start at positions 0, 1, and 2. Each window contains `(97,97)`.

```text
Positions:     0     1     2     3
IDs:          97    97    97    97
Window 0:     [------]
Window 1:           [------]
Window 2:                 [------]
```

There are three **occurrences**, meaning three start positions where the pair appears. Windows 0 and 1 **overlap** because both include the item at position 1. Overlapping observations are legitimate for counting. They do not license consuming the same input item twice during a rewrite.

For a sequence of length $n$, the number of adjacent start positions is $\max(n-1,0)$. We say: “the greater of n minus one and zero.” If $n=4$, it is 3. If $n=1$ or $n=0$, it is zero. The maximum handles empty input without inventing a negative number of windows.

A **frequency** here is a raw occurrence count, not a probability. Its unit is pair start positions. In Part 4 a repetition weight will multiply these counts, so we will state which count we mean.

## T3.2 Count with a dictionary

The count dictionary uses the pair tuple as its key. On the first observation of a pair, there is no entry yet. `counts.get(pair, 0)` means “retrieve its current count, or use zero if absent.” Adding one and assigning back updates that pair only.

<!-- source: core.py#pair_counts -->
```python
def pair_counts(ids):
    require_ids(ids)
    counts = {}
    for position in range(len(ids) - 1):
        pair = (ids[position], ids[position + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 34 | Define pair_counts. It receives an ordered ID sequence and will return a dictionary from ordered ID pairs to occurrence counts. |
| 35 | Reject malformed ordinary IDs before computing. This does not require a vocabulary because pair counting treats each integer as an opaque identity. |
| 36 | Start an empty dictionary for this call; no counts are carried over from earlier calls. |
| 37 | Visit candidate start positions 0 through len(ids)-2. range excludes its upper endpoint. For length 0 or 1 there are no iterations. |
| 38 | Read the token at the current position and its immediate successor. Parentheses and the comma make a two-item tuple suitable as a dictionary key. |
| 39 | Look up the previous count, using 0 if the key is absent; add 1 and store the result. For aaaa the same key is updated to 1, then 2, then 3. |
| 40 | Return the complete count dictionary after the loop. The indentation places this return outside the loop, so it does not stop after the first pair. |


Track the mutable dictionary through `aaaa`. It begins `{}`. After position 0 it is `{(97,97):1}`. After position 1 it is `{(97,97):2}`. After position 2 it is `{(97,97):3}`. The loop ends before position 3 because a pair starting there would need position 4, which does not exist.

The input list remains unchanged. The dictionary is a new object created inside the call. This distinction between **mutation** of a count dictionary and **observation** of an input list will make training easier to reason about.

## T3.3 Select a pair separately from applying it

For now, assume someone chose `(97,97)` and assigned it the new ID 256. Our task is only to rewrite one pass. Scan the old sequence left to right. When the chosen pair starts at the current unread position, append 256 and advance by two old positions. Otherwise, copy the current ID and advance by one.

The result for `aaaa` is `[256,256]`. It is not `[256,256,256]`: that would represent six a bytes even though the original had four. It is not `[256,97,97]` either, because a second non-overlapping match remains at old positions 2 and 3. For `aaaaa`, the final unmatched a is copied, producing `[256,256,97]`.

> **Mental model:** Counting places transparent windows over the input; windows may overlap. Replacement cuts the input into disjoint pieces. A cut piece is consumed once.

<!-- source: core.py#replace_pair -->
```python
def replace_pair(ids, pair, new_id):
    require_ids(ids)
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError("pair must be a two-item tuple")
    require_ids(pair)
    require_ids([new_id])
    output = []
    position = 0
    while position < len(ids):
        if position + 1 < len(ids) and (ids[position], ids[position + 1]) == pair:
            output.append(new_id)
            position += 2
        else:
            output.append(ids[position])
            position += 1
    return output
```

Read every line against the source [here](../code/tokenizer_build/core.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 45 | Define a rewrite of one chosen pair into one supplied new ID. Selection of that pair belongs to the caller. |
| 46 | Validate the input ID sequence while leaving it unchanged. |
| 47 | Check that pair is a tuple of exactly two items. or short-circuits, so len is not attempted on a non-tuple. |
| 48 | Reject a malformed pair shape before accessing either operand. |
| 49 | Check that the two operands are ordinary integer IDs. |
| 50 | Wrap new_id in a one-item list to reuse the validator. Freshness of that ID is the training caller’s responsibility. |
| 51 | Create a separate output list. Appending here will not change ids or the positions still being scanned. |
| 52 | Point to the first unread input item. An empty list starts with this position already at the end. |
| 53 | Continue while at least one input item remains unread. |
| 54 | First test that a successor exists. Only then, because and short-circuits, form the pair and compare it with the chosen pair. This protects an odd final item from an out-of-range lookup. |
| 55 | For a match, append a single new ID to the output. A list method changes this output object in place. |
| 56 | Advance past both consumed input items. This is position = position + 2, not a skip over two output positions. |
| 57 | Use the other branch when no match starts here, including when only one final item remains. |
| 58 | Copy the current unmatched input ID unchanged to output. |
| 59 | Consume exactly that one input item. The next iteration checks its successor as a new start. |
| 60 | Return the finished output once every original input item has been consumed exactly once. |


The condition has two tests connected by `and`. Python evaluates left to right and stops if the first is false. This is **short-circuit evaluation**. When the current position is the last item, `position + 1 < len(ids)` is false, so Python never tries to read the nonexistent successor. The `else` branch then copies the last item safely.

## T3.4 Follow the running state

A **state** is the collection of values needed to continue an execution. Here the changing state is `position` and `output`; `ids`, `pair`, and `new_id` remain fixed during the pass.

| Before iteration | Unread original input | Action | State after iteration |
|---|---|---|---|
| position 0; output `[]` | `[97,97,97,97,97]` | Match old positions 0 and 1 | position 2; output `[256]` |
| position 2; output `[256]` | `[97,97,97]` | Match old positions 2 and 3 | position 4; output `[256,256]` |
| position 4; output `[256,256]` | `[97]` | No successor; copy the final ID | position 5; output `[256,256,97]` |

The loop condition now fails because position 5 equals the input length. Output indexes never determine the scan position. If you scan a list that you are shortening in place, original positions move beneath you. A separate output list keeps the proof and implementation aligned.

An **invariant** is a statement that remains true at a chosen point in every loop iteration. At the top of this loop: “the output represents exactly the already consumed prefix `ids[:position]`, in order, and no item at or after position has been consumed.” The slice endpoint is excluded, so position itself is the next unread item.

Initially the consumed prefix and output are both empty. A match consumes two items whose concatenated payload equals the new token’s payload, preserving the invariant. A non-match copies one unchanged item, also preserving it. Position strictly increases, by one or two, so the loop must eventually reach the finite input length. At termination the consumed prefix is the whole input. This proves non-overlapping coverage and byte preservation **provided the caller assigns the new ID the concatenated payload**. The rewrite helper alone cannot guarantee that vocabulary fact.

## T3.5 Challenge the tempting shortcuts

Changing `position += 2` to `position += 1` in the matching branch reuses an already consumed item. Dropping the unmatched final item loses bytes. Returning inside the loop stops after the first piece. Assigning `output = ids` instead of `output = []` aliases the input list; appending would mutate the object you are scanning. These are different bugs with different counterexamples.

The core tests compare every short binary-ID sequence against Python’s independent non-overlapping string replacement behavior. The property is not just “this output looks shorter.” The property is exact partitioning of the original sequence by the chosen pair and untouched singletons. You should be able to explain that property before reading the test code.

In the lab choose **Overlap: aaaa**. The count event shows three positions. The select event highlights participating tokens; the position column distinguishes the overlapping windows. The replace event shows two new IDs. Back must restore the old four-ID sequence and its old vocabulary state. The static diagram and state table above teach the same distinction without the lab.

## T3.6 Practice before opening the solution

1. Count both pair types in `abababa`. Rewrite it once for ab, then independently once for ba.
2. For `aaaaaa`, predict overlapping occurrence count and simultaneous replacement count.
3. Explain, using the consumed-prefix invariant, why advancing by one after a match is wrong.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_3.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Separate observations from actions

Predict both the adjacent-pair count and the number of actual replacements for an odd-length run of repeated IDs. Record them separately.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part3
```

Observed output:

```text
Counts: {(97, 97): 3}
Replacement: [256, 256]
Odd tail: [256, 256, 97]
Input unchanged: [97, 97, 97, 97]
Other boundaries: {} {}
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part3/`. The named metric is pair occurrences and non-overlapping replacements. There is no stochastic variance; input length and overlap structure are the controlled factors. This does not show that highest frequency always maximizes immediate reduction. Evidence that would change your mind is a rewrite that consumes a byte twice or loses the final unmatched byte.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part3/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: Would changing the overlap policy alter the learned model? Continue to Part 4 and Chapter 14.

## T3.7 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 3 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 3 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Explain why aaaa has three adjacent aa occurrences but only two replacements in one pass.
2. At a given position, which original input has already been consumed?
3. What would break if the match branch advanced by one?

Next: [Part 4: Learn a vocabulary from a corpus →](00_tokenizer_build_4_training_a_vocabulary.md)
