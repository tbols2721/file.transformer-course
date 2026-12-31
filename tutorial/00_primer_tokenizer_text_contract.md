# Raw text, control identity and exact round trips

> **Level:** 201. Assumes Chapter 4’s strings, lists and dictionaries, and Chapter 14.2’s BPE merges.
> **Goal:** Distinguish a token’s printed label from its identity. State exactly when this tokenizer reconstructs raw text.
> **Code:** `code/tokenizer_text_contract.py`; `code/test_bpe.py`. · notebook: [notebooks/nb00p_tokenizer_text_contract.ipynb](../notebooks/nb00p_tokenizer_text_contract.ipynb)
> **Time:** One sitting; repeat the changed-input practice before moving on.

## T.1 The characters you receive are data

**Prerequisites.** You can concatenate strings and explain a dictionary lookup. Review [Python in Chapter 4](04_coding_from_zero.md) if either operation is new. You can trace a merge that joins adjacent symbols. Use [Chapter 14.2](14_tokenization_from_scratch.md#142-the-bpe-training-algorithm-step-by-step) for that trace; its frequency counting, tie rule and left-to-right scan remain the algorithm here.

**Vocabulary.** *Raw text* is the Python string passed to the tokenizer before any deliberate transformation. A *data token* represents characters from that text. A *control token* directs the surrounding program: pad fills unused positions, beginning marks a sequence start, and end marks a sequence finish. The unknown control records missing vocabulary coverage. A *token ID* is an integer that identifies an entry in the fitted tokenizer. A *display label* is a printable description of that entry. Two entries can have the same label and different identities.

Consider a document that discusses padding and contains the literal text `<pad>`. That text consists of characters to preserve. It does not ask the program to pad a batch. The real paper corpus in this program contains such labels in its attention figures. Deleting those labels would change the document.

The current API therefore treats every raw spelling as data, including `<pad>`, `<bos>`, `<eos>`, `<unk>` and `</w>`. It does not recognize a control by searching the string. `encode(text, add_special=True)` inserts actual beginning and end control IDs around the encoded data. A caller can also supply actual pad IDs when constructing a padded batch. Neither operation changes what the raw characters mean.

> **Mental model:** A label on a storage box does not identify the box. Use the token ID and its associated data or control identity. Do not reconstruct IDs by looking up printed labels alone.

## T.2 Trace the literal boundary counterexample

Take raw text `a</w>b`. Train on this word with no merges. The characters are `a`, `<`, `/`, `w`, `>`, and `b`. BPE also appends an end-of-word boundary. This boundary is metadata: information about the word, rather than another character from the word.

The previous implementation displayed that boundary as `</w>`, concatenated all displayed strings, then deleted every occurrence of `</w>`. Follow each step slowly:

1. Character segmentation gives `('a', '<', '/', 'w', '>', 'b')`.
2. Appending the displayed boundary gives `('a', '<', '/', 'w', '>', 'b', '</w>')`.
3. Joining those strings produces `'a</w>b</w>'`.
4. Global deletion removes both the literal substring and the appended marker. The result becomes `'ab'`.

Every character was known. No unknown ID appeared. The loss happened during decoding, after the vocabulary lookups had succeeded. Thus “no unknown IDs” did not prove that the old decoder preserved information.

The corrected implementation stores a data symbol as `_Symbol(text, end)`. `text` holds the literal payload: the characters that decoding must return. `end` is a Boolean flag that records the appended word boundary. Say “symbol with text … and end flag …”. A plain character has a false flag. The appended boundary has empty text and a true flag.

For this example, the payload list is `['a', '<', '/', 'w', '>', 'b', '']`. The flags are `[False, False, False, False, False, False, True]`. Decoding joins the payloads. Joining the first payloads restores the literal `a</w>b`; joining the empty final payload changes nothing. The decoder never searches that string for marker spellings.

A merge joins the two text payloads and retains the boundary flag if either component has it. For example, merging `('b', False)` with `('', True)` yields `('b', True)`. Its display label is `b</w>`, but its decoded payload is only `b`. By contrast, a data symbol whose payload is the literal string `b</w>` has a false flag and must decode to that entire string. The labels can match. The identities differ.

This is why changing global deletion to “remove the final displayed suffix” is not the general solution. At intermediate merge budgets, a token’s displayed suffix can come from literal data. A flag states which boundary the training procedure appended; a string search guesses.

## T.3 Trace a control-label collision

Train on the literal word `<pad>` with a merge budget of four. These observed merges retain Chapter 14’s first-seen tie rule:

```text
start: ('<', 'p', 'a', 'd', '>', '</w>')
merge #1 '<'+'p': ('<p', 'a', 'd', '>', '</w>')
merge #2 '<p'+'a': ('<pa', 'd', '>', '</w>')
merge #3 '<pa'+'d': ('<pad', '>', '</w>')
merge #4 '<pad'+'>': ('<pad>', '</w>')
```

The real pad control has ID `0`. The learned literal data symbol has ID `13`. Both display as `<pad>`. The boundary has ID `9`. Encoding the literal word yields `[13, 9]`. Decoding joins the data payload `<pad>` and the empty boundary payload, so it returns the literal word.

Previously, constructing one dictionary from display strings to IDs made the later learned entry overwrite the control entry. `pad_id` became `13`. The decoder then dropped the learned literal as though it were a pad control. The corrected tokenizer separates controls from data and uses full data identities for encoding. `vocab['<pad>']` names control ID `0`; it cannot also name the literal data ID. Use `encode('<pad>')` to obtain the data IDs.

`id_to_token`, `tokenize`, `encode_word`, `merges` and `merge_rank` remain readable display views. They preserve the established ordinary-corpus teaching examples. Labels alone can be ambiguous on marker-rich inputs. The private payload/boundary tables retain the distinction for training, encoding, truncation and decoding. The standalone `word_to_symbols` helper also returns display labels; it does not establish token identities.

There is no tokenizer save/load API in this implementation. Do not treat a list of display labels as a complete serialized tokenizer. The [Karpathy tokenizer companion](https://karpathy.ai/) discusses identity, byte representations and persistence checks in its separate implementation. A model’s embedding rows belong to the exact fitted tokenizer: changing their identity mapping changes what those rows mean.

## T.4 State the reconstruction contract

Let $x$ denote raw text; say “ex”. Let $A$ denote the fitted base character alphabet; say “capital A”. Let $E$ denote encoding and $D$ denote decoding; say “E” and “D”. Let $E(x)$ mean “encode ex”. Let $D(E(x))$ mean “decode the encoding of ex”. The equation

$$D(E(x)) = x$$

says that decoding the encoding returns exactly the input string. This is an exact string equality, including case, punctuation, accents, whitespace and literal marker spellings. It is not a statement about meaning or model quality.

The supported fitting domain is word-count dictionaries with nonempty, non-whitespace words and positive integer frequencies, or raw strings passed to `train`. Use a nonnegative merge budget. For `truncated`, keep a prefix between no merges and the fitted number of merges. Explicit alphabets normally contain individual characters in the desired ID order. Their order is preserved; duplicate entries keep the historical last-entry lookup behavior. Legacy multi-character string entries remain data entries, but initial word segmentation still starts from characters. Such an entry does not replace missing base characters. No literal marker spelling is excluded from raw strings.

For a fixed fitted tokenizer, full character coverage is a sufficient condition for the equation: every character of $x$, including each whitespace character, belongs to $A$. Encoding performs no normalization. Default decoding skips actual pad, beginning and end controls. It preserves unknown controls visibly as `<unk>`. The equation also holds for `add_special=True` with default decoding, because only the inserted beginning and end controls disappear. With `skip_special=False`, those control labels remain, so the resulting string intentionally includes them.

Here is the reason for the sufficient condition. Pre-tokenization preserves the exact concatenation of the input chunks. Word symbols start with the input characters plus an empty boundary payload. Each merge preserves the concatenation of payloads because it replaces adjacent payloads by their concatenation. Encoding maps those complete identities to IDs; with covered base characters, the data symbols that survive are present in the fitted table. Decoding retrieves their payloads. Whitespace symbols contribute their original characters. Joining all payloads therefore returns the original string. Truncation changes which joins occur, but not this argument.

This argument applies to IDs produced by the same fitted tokenizer. It does not promise that arbitrary model-generated IDs reproduce a previous input. It does not promise compatibility with another tokenizer, or with a manually edited display table. A successful round trip does not measure compression quality.

**Three different changes.** Keep these causes separate:

| Cause | Operation | Contract |
|---|---|---|
| Intentional normalization | A caller collapses whitespace before encoding | Reconstruct the transformed string; the original spacing has already been lost |
| Missing character coverage | A character maps to the unknown control | Emit visible `<unk>`; do not claim exact reconstruction |
| Identity collision | Data is mistaken for boundary metadata or a control | This was a bug; literal data must retain its payload |

Let $N(x)$ mean “normalize ex”. If a caller encodes $N(x)$, the relevant equality is $D(E(N(x)))=N(x)$ under character coverage. It is not $D(E(N(x)))=x$ unless normalization left $x$ unchanged. Review [Chapter 14.1](14_tokenization_from_scratch.md#141-why-tokenization-matters) and [14.7](14_tokenization_from_scratch.md#147-tokenization-pitfalls-that-affect-models) for the existing whitespace examples.

## T.5 Run the checks, then change the input

The script prints identities and verifies the changed-input solutions with direct literal expectations. It uses private metadata only to expose the teaching trace, not as a new public interface.

[run here]

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/tokenizer_text_contract.py
```

Observed output, saved in `runs/bpe_identity_fix/supplement_examples.txt`:

```text
literal marker IDs: [7, 5, 4, 9, 6, 8, 10]
display labels: ['a', '<', '/', 'w', '>', 'b', '</w>']
data payloads: ['a', '<', '/', 'w', '>', 'b', '']
boundary flags: [False, False, False, False, False, False, True]
decoded: 'a</w>b'
historical global deletion: 'ab'
```

These checks establish the printed examples and exercise answers. They do not substitute for the general payload-preservation argument above.

**Independent practice.** Attempt these before opening the solutions. Change both the word and the setting rather than repeating the worked input.

1. Train counts `{'c</w>d': 2, '<eos>': 1, 'cd': 1}` with an explicit alphabet containing all characters in `c</w>d<eos> \t\n`. Compare no merges, two merges and twenty requested merges. What should decoding `c</w>d\t<eos>\n` return? Explain why changing the budget cannot delete its literal marker.
2. For that fitted tokenizer, predict decoding of `encode('<eos>', add_special=True)` with each `skip_special` setting. Identify the literal data and each inserted control separately.
3. Fit only counts `{'cd': 1}` without an explicit alphabet. Predict decoding of `c d`. Which character was absent? Explain why counting unknown IDs and checking exact equality answer different questions.
4. A caller normalizes `c\t d\n` to `c d` before encoding with full character coverage. State the equation it can claim. What information would it need to restore the original raw string?
5. Explain encoding and decoding of empty text with and without inserted controls. Does an empty result prove that controls were absent?

<details><summary>Explained solutions — open after an attempt</summary>

1. The result is exactly `c</w>d\t<eos>\n` at each budget. The fitted alphabet includes the whitespace characters. Joins preserve payload concatenation; the literal marker is payload, not boundary metadata. Some budgets can stop before the requested number of merges if no pair remains. That does not affect the invariant.
2. Default decoding returns the literal `<eos>`. Keeping controls returns `<bos><eos><eos>`. The first and last labels come from inserted control IDs; the middle spelling comes from raw data. Equal visible spellings do not imply equal identities.
3. The result is `c<unk>d`. The implicit alphabet contains the letters but no space. The space becomes the unknown control. Counting unknown IDs locates vocabulary fallback. String equality checks the whole reconstruction, including decoder behavior; the historical marker example passed coverage while failing equality.
4. The justified equation is $D(E(N(x)))=N(x)$. The original tab, extra space and newline were removed before encoding. Restoring them would require a separate record of the original whitespace; this tokenizer cannot infer it from the normalized string.
5. Without inserted controls, encoding returns `[]` and decoding returns `''`. With inserted controls, encoding returns `[1, 2]`. Default decoding still returns `''`. Thus an empty result can contain skipped control IDs. Keeping controls makes their labels visible.

The executable script asserts these answers independently of the historical global-deletion shortcut. It also checks an unseen `z`, which decodes to `<unk>`.

</details>

### 🔬 Do

Run a boundary-case experiment. Choose your own marker-rich word and a whitespace character; record a prediction before running. Train once with full character coverage and once with that whitespace character omitted. Vary the merge budget while keeping word counts and alphabet order fixed.

Run `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/tokenizer_text_contract.py` to inspect the reference mechanism, then put your own probe in `work/day0/primer_tokenizer_text_contract/code/`. Name your metric **exact reconstruction**, measured by string equality. Also report the unknown-ID count and the actual decoded string. There are no random seeds in this deterministic procedure; the variance source is the chosen input, alphabet and merge budget. A covered character disappearing at any budget would falsify the payload-preservation claim. This experiment does not show that more merges improve a language model.

### 📓 Act

Record date, question, prediction, result, surprise and next step in `work/day0/primer_tokenizer_text_contract/log.md`, using the [research log template](../code/research/research_log_template.md). Score your prediction as hit, near or miss. Keep open questions about literal identities separate from missing alphabet coverage. Submit your trace and explanation for critique using [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md).

## ✅ Check yourself

1. Can no unknown IDs prove exact decoding for any implementation? *(No. Vocabulary coverage does not establish the decoder’s correctness; the historical literal-marker trace is a counterexample.)*
2. Does raw `<pad>` request actual padding in this API? *(No. It is data; a real pad control is a separate ID.)*
3. Why can a merge change segmentation without changing reconstructed text? *(It joins adjacent payloads while preserving their concatenation.)*

**Ready for the next step?** Explain the literal-marker trace from memory. Then explain why a covered unseen combination can round-trip, while an unseen character can fail. Distinguish a display label, a data identity and a control ID without relying on their spelling.

## Sources

Accessed 2026-12-08. This lesson describes this repository's own tokenizer, so its primary evidence is the code. The script in T.5 was re-run that day and its output is byte-identical to `runs/bpe_identity_fix/supplement_examples.txt`.

**Primary sources**

1. `code/08_bpe_from_scratch.py`, `code/tokenizer_text_contract.py` and `code/test_bpe.py` in this repository. Every ID, label, payload and decoded string in T.2–T.5.
2. R. Sennrich, B. Haddow and A. Birch, “Neural Machine Translation of Rare Words with Subword Units”, 2015, <https://arxiv.org/abs/1508.07909>. The byte-pair-encoding word segmentation that Chapter 14 and this lesson implement. Used in T.1–T.2.

**Secondary sources to expand with**

- Andrej Karpathy, “Let's build the GPT Tokenizer” (the [companion](https://karpathy.ai/) in this repository): byte-level BPE with special tokens kept outside the text path.
- Hugging Face, *Tokenizers* documentation, “Added tokens” and “The tokenization pipeline”: how a production library separates special tokens from data.
- Unicode Standard Annex #15, “Unicode Normalization Forms”: what a normalizing tokenizer changes before encoding.

**Unverified claims**

- That the `</w>` end-of-word marker comes from the Sennrich et al. paper's algorithm listing: only the abstract page was opened. (unverified)

Next: return to [Chapter 14.4: encoding in learned order](14_tokenization_from_scratch.md#144-encoding-at-inference-merges-in-learned-order), then compare the [Karpathy tokenizer companion](https://karpathy.ai/).
