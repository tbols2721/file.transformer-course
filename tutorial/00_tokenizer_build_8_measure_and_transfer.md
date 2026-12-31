# Build a tokenizer in Python, part 8: Measure, test, and rebuild on new data

> **Level:** 101–201. Assumes Parts 1–7 of this series.
> **Goal:** Measure held-out token efficiency, separate evidence from claims, and rebuild and test your own tokenizer on a changed corpus.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_8_measure_and_transfer.ipynb](../notebooks/nb00b_8_measure_and_transfer.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 7: Save a model and validate what you load](00_tokenizer_build_7_saving_and_validation.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T8.1 Assemble the complete learner implementation

You now have a reconstruction path, not just a finished listing. Your `core.py` should contain the functions introduced in Parts 1–6: text conversion, base vocabulary, ID validation, pair counting, replacement, record preparation, weighted counts, payload reconstruction, optional observation, training, frozen encoding, byte decoding, text decoding, and explicit framing. Python resolves a function’s global helper names when the function is called, so these definitions can follow the teaching order. Execute calls only after the definitions have been loaded.

Your sibling `model.py` contains the imports and constants, duplicate-key hook, validated loader, and serializer from Part 7. The reference versions are [core.py](../code/tokenizer_build/core.py) and [model.py](../code/tokenizer_build/model.py). Each displayed definition in the series is extracted from these checked files; the line explanations and lab snippets are tied to the actual statements. If your learner copy differs, compare its behavior first and then inspect the smallest mismatching function.

The full runnable project recipe below is independent of the interactive lab. Save it as `save_demo.py` next to your learner `core.py` and `model.py`. It writes the learned model beside that script, not into the repository’s reference files. It uses no downloaded corpus and no external package.

<!-- recipe: save_demo.py -->
```python
from pathlib import Path
from core import train_records, encode, decode
from model import dumps_model, loads_model

records = [("mint mint!", 2), ("mint tea", 1)]
heldout = "mint café 🐙"
rules = train_records(records, 6)
path = Path(__file__).resolve().with_name("my-tokenizer.json")
path.write_text(dumps_model(rules), encoding="utf-8")
restored = loads_model(path.read_text(encoding="utf-8"))
ids = encode(heldout, restored)
assert restored == rules
assert decode(ids, restored) == heldout
print("rules:", restored)
print("held-out IDs:", ids)
print("restored text:", decode(ids, restored))
```

The first import brings in the standard-library path object. The next two imports load functions from your sibling files. `records` chooses the weighted training corpus; `heldout` is deliberately separate. `train_records` returns rules, not encoded text. `Path(__file__)` identifies this script; `resolve()` makes the path absolute, and `with_name(...)` selects a sibling filename. `write_text` writes the serialized JSON using UTF-8; `read_text` reads that same text back. The loader returns the validated immutable rule tuple. Encoding uses the restored model. The first assertion checks identity of the learned rules; the second checks the held-out round trip. An **assertion** raises `AssertionError` when its condition is false. The three print calls show the model, the encoded IDs, and the reconstructed text. None of the assertions trains on the held-out string.

Run your file with the repository’s Python executable and your learner file path. The recipe is also executed in a temporary directory by the course tests, with its expected output recorded in the author evidence (local/historical artifact omitted). That evidence is a check, not the artifact you submit. Change both the records and held-out text for your independent project.

## T8.2 Measure a ratio with the correct units

A **metric** is a stated numerical quantity used to compare observations. Our first metric is **bytes per token**, abbreviated BPT: the number of UTF-8 input bytes divided by the number of ordinary output IDs. It measures how many original bytes each token represents on average for this particular text and vocabulary.

For nonempty text, $\mathrm{BPT}(s)=|\mathrm{UTF8}(s)|/|E(s)|$. We say: “bytes per token of s equals the length of its UTF-8 byte sequence divided by the length of its encoded token sequence.” The numerator has units of bytes; the denominator has units of tokens; the ratio has units of bytes per token. For empty text the ratio is undefined because both lengths are zero. We report `None`, not zero, infinity, or a misleading average.

On the worked `cacao` corpus, the checkpoint below records 17 training bytes represented by 3 tokens. On held-out `cacao café`, it records 11 bytes represented by 6 tokens. On unseen `🐙界`, 7 bytes remain 7 tokens. The repeated training phrase receives more useful merges, but the unfamiliar text still round-trips exactly. These examples illustrate corpus dependence; they do not establish average performance on a language.

BPT is not compressed file size. Token IDs may be stored in fixed-width integers; vocabulary storage and framing also cost bytes. BPT is not language-model quality, semantic understanding, latency, fairness, or accuracy. A model can use fewer tokens while performing worse on a task. If you claim a systems benefit, measure that system under its own constraints.

When combining several records, divide total bytes by total tokens if you want a corpus-level ratio. An unweighted average of each record’s BPT gives short and long records equal influence, answering a different question. Decide which question you mean before comparing tokenizers. Keep the same held-out records when comparing two training corpora.

## T8.3 Test examples, invariants, and failures separately

An **example test** checks a named input and expected output, such as the `aaaa` rewrite or the two-rule held-out example. A **property test** checks a relationship across many inputs, such as `decode(encode(text,rules),rules) == text`. An **exhaustive test** checks every input in a finite chosen domain. A **randomized test** samples a larger domain; a fixed seed makes that sample reproducible. None of these automatically covers all possible inputs.

Our tests combine independently worked integer fixtures, exhaustive short sequences, a separate ordered-rule encoding reference, fixed-seed Unicode strings, malformed-input tests, and generated trace checks. A round-trip test alone is insufficient: an encoder and decoder can share a compensating mistake. Therefore test the exact code-point/byte values, chosen pairs, ranks, payloads, and IDs independently too.

Use these categories when writing your own tests:

| Operation | Evidence to demand | A boundary that challenges it |
|---|---|---|
| Text conversion | Exact UTF-8 bytes, not merely a successful decode | Multibyte scalar values, combining marks, lone surrogates |
| Pair counting | Every start position counted once | Empty, singleton, repeated overlapping pairs |
| Replacement | Exact left-to-right partition and unchanged input | Odd tail, pair absent, overlapping match opportunities |
| Corpus training | Weighted counts, deterministic ties, record boundaries | Reordered records, repeated weight, zero merge budget |
| Frozen encoding | Exact rank choices and no model mutation | More frequent later-ranked pair, unseen text |
| Decoding | Exact payload concatenation before text conversion | Unknown ID, known IDs with invalid UTF-8 |
| Controls | Explicit insertion/removal only | Literal labels, embedded control, missing final EOS |
| Serialization | Exact rules and encoding survive save/load | Corrupt version, duplicate fields, Boolean/negative/forward IDs |

Before reading a test’s assertion, write what bug it would detect. A test that merely asserts a helper returned its own previously computed value may be a consistency check, but it does not establish an independent expected answer.

## T8.4 Use the visual lab as an inspectable experiment

Open [Tokenizer Workshop](../interactive/tokenizer-lab/tokenizer-lab.html) directly from the checkout. It is one offline HTML file. Choose a preset, predict, and Step. A step shows the state **after** an event. Count and select events leave the ID sequence unchanged; replacement changes it. Back restores all recorded algorithm state. Reset returns the current valid replay to its beginning and clears the prediction and explanation reveal. Changing the preset resets all dependent results. No automatic play timer is used.

The lanes show Python code points and their byte spans, UTF-8 byte values, and current token IDs with payload spans. Python exports the code-point spans, so the browser does not accidentally use UTF-16 indexes as code-point or byte indexes. Raw hex payloads avoid guessing text for incomplete UTF-8 fragments. The exact text alternative exposes the same information without relying on color or alignment.

The displayed counts and learned vocabulary come only from the current snapshot. Future merges and final token counts remain hidden until reached. During encoding, the vocabulary is frozen. Decoding separates payload lookup, byte joining, and text conversion. A literal control label remains text throughout these examples; framing is taught by the Python API.

To inspect arbitrary small input, the canonical [trace exporter](../code/tokenizer_build/trace.py) accepts `--training`, `--heldout`, and `--merges`, then prints JSON to standard output. Redirect it to a file and import that file in the lab. The exporter uses the actual `train` and `encode` functions with observers, and asserts equality with untraced calls. Its bounds are 128 UTF-8 bytes per text and 12 merges. The browser accepts at most 160 events and 512,000 file bytes, checks schema, integer IDs, spans, payloads, counts, rule history, and stage order, and renders imported text using text nodes.

Import is replay, not browser Python execution. A structurally valid imported trace is not proof that its producer followed the advertised selection policy. The browser deliberately does not implement another BPE trainer. Built-in fixtures are regenerated and compared against Python; custom traces should come from your local exporter. Invalid imports preserve a visibly labeled last-valid state and disable advancement until reset or replacement. Imports and predictions stay in memory and do not write learner files or award completion credit.

## T8.5 Distinguish this builder from production tokenizers

This implementation is complete for its educational contract. It is not a drop-in replacement for a production tokenizer or a trained model’s vocabulary. Its choices are deliberately visible: complete base-byte coverage, no normalization, no pre-tokenization, one document boundary per record, integer repetition weights, explicit deterministic ties, a minimum count of two, and a simple rescan-based encoder.

**Pre-tokenization** splits input into regions before subword merging, often constraining which boundaries merges may cross. **Normalization** changes text into a selected form before tokenization. These choices can alter both segmentation and reversibility. Production implementations also need efficient training and lookup structures, compatible model files, control-token policies, concurrency and streaming behavior, and testing against real workload distributions. Different tokenizer families solve different objectives; Chapter 14 introduces WordPiece and Unigram as further comparisons.

Sennrich, Haddow, and Birch’s [2016 subword paper](https://aclanthology.org/P16-1162/) describes adapting BPE to subword segmentation for neural machine translation. Its word/character setup is not identical to our byte-level course. OpenAI’s [tiktoken repository](https://github.com/openai/tiktoken) documents a production BPE implementation and explicitly distinguishes mergeable ranks and special-token definitions in its extension interface. These are primary references for context, not source code copied into this builder. [from docs]

Byte coverage ensures representability under the stated UTF-8 contract. It does not ensure equal token counts for equivalent amounts of information across languages or scripts. Assess that with a suitably designed multilingual held-out set, and do not equate bytes with linguistic units. This course’s tiny examples are designed to make operations auditable by hand, not to represent a population of natural language.

## T8.6 Carry out the independent transfer project

Choose two small, original training corpora from a domain you can explain: for example, your own inventory labels and your own short messages. Keep record boundaries explicit and include different repetition weights. Choose held-out text before training. Include whitespace, a combining sequence, a multibyte symbol absent from at least one training corpus, and literal `<eos>` or `</w>` text. Do not use private datasets or checkpoints merely to make this exercise larger.

Before running, predict which corpus will produce fewer IDs on each held-out record and identify one pair likely to win a tie. Record the prediction. Train each corpus with the same budget. Save both models, reload them, and verify exact rules, exact encodings, and exact text round trips. Compute total bytes, total tokens, and the corpus BPT for each model on the same held-out set. Include a zero-merge baseline.

Build a failure gallery alongside your successful cases: one invalid model, one unknown ordinary ID, one known-ID sequence that is invalid UTF-8, and one malformed control frame. State the expected exception class and the contract it protects. Keep both the input and actual observed exception. A program that never fails on invalid data is not necessarily robust; it may be silently changing the task.

Your completion artifact belongs in `work/day0/tokenizer_build/project/`: your reconstructed source, chosen records, predictions made before running, saved JSON models, raw outputs, tests, and a short explanation of one surprising result. You are done when a fresh process loads your models and reproduces every declared output, your tests distinguish the named failure cases, and you can derive one replacement pass and one rank decision from memory. Copying an author transcript does not satisfy this changed-data project.

For a spoken rehearsal, explain the full pipeline in two minutes using one multibyte input. Then answer: Why can a payload be invalid UTF-8 alone? Why are training counts irrelevant to encoding priority? Why is a byte-efficient vocabulary not automatically a better model vocabulary? Ground each answer in a trace or invariant, and distinguish the statement you proved from the sample you tested.

## T8.7 Practice before opening the solution

1. Compare training on `xyxy xyxy` and `abcd abcd`, each with budget four, then measure both on held-out `xyxy!`. Predict the byte and token counts.
2. Explain why the larger BPT does not establish better language-model accuracy.
3. Carry out the independent changed-corpus project in §T8.6 and present its evidence.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_8.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Measure transfer under fixed evaluation text

Predict training and held-out token counts separately. Compare two corpora on the same held-out strings, including an empty record and an unseen multibyte symbol.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part8
```

Observed output:

```text
'cacao cacao cacao' bytes= 17 tokens= 3 bytes/token= 5.666666666666667
'cacao café' bytes= 11 tokens= 6 bytes/token= 1.8123456789005333
'🐙界' bytes= 7 tokens= 7 bytes/token= 1.0
'' bytes= 0 tokens= 0 bytes/token= None
Training rules: ((99, 97), (256, 111), (256, 257), (32, 258))
Held-out round trip: True
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part8/`. The named metric is total UTF-8 bytes divided by total ordinary tokens, with undefined empty ratios reported explicitly. There is no seed variance in a fixed run; corpus selection and evaluation sampling determine the uncertainty of broader claims. This does not show compressed file size, latency, fairness, or model quality. Evidence that would change your mind is the predicted transfer advantage reversing on the preselected held-out records.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part8/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: How would you design a representative evaluation rather than a toy demonstration? Continue to Chapters 42 and 63.

## T8.8 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 8 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 8 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Explain what bytes per token measures and what it cannot establish.
2. State the invariant, the input domain, and one boundary test for every core operation.
3. Rebuild the full path on your own data and explain a case where frequency, rank, and payload length disagree.

Next: [Chapter 14: compare tokenizer families →](14_tokenization_from_scratch.md), then [Chapter 19: build a language model](19_build_a_modern_gpt.md).
