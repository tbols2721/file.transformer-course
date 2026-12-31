# Chapter 39: Data engineering for pre-training: from raw text to a training-ready corpus

> **Level:** 201–301. Part V: Going deeper. Assumes Chapters 14, 19, 22–23 and Part III; use Chapter 36's experiment records.
> **Goal:** Turn real text into an inspected, cleaned, tokenized corpus that the lab GPT can consume; explain which decisions change the learning problem and which make it run efficiently.
> **Code:** `code/data/{inspect_corpus.py,clean.py,dedup_minhash.py,train_tokenizer.py,tokenize_shards.py,loader.py,test_data.py}`, plus `experiments.py`, `train_shards.py` and `plot_curves.py`. · notebook: [notebooks/nb39_data_engineering.ipynb](../notebooks/nb39_data_engineering.ipynb)

---

A **corpus** is a collection of texts selected for a learning task. **Pre-training** fits a model to broad text before task-specific or instruction training. The objective here stays the next-token prediction objective from Chapter 19. What changes is the stream of examples supplied to it. A corpus pipeline decides what the model gets opportunities to learn, how frequently it sees each kind of writing, and how honestly we can measure its progress.

Run the commands from `~/file.transformer`. This chapter was executed on `example-gpu-host`, using the shared `.venv`. Outputs labelled **[run on the Spark]** are observations, including CPU work performed on that host. **[from docs]** statements link their sources. **[expected] (unverified)** means a proposed behavior has not been established by this run. We retain logs and artifacts under `runs/39/`. Your own runs of the `code/data/` scripts read and write `work/chapters/ch39/` instead, so the paths printed in the Spark transcripts (`runs/39/...`) differ from yours.

The short GPU experiment teaches how to establish a data pipeline and read its early learning curve. It cannot establish that a model will never overfit. That stronger conclusion would require a substantially longer, controlled study. Treat the measurements as evidence for the time and distribution actually observed.

### 🧠 Think: the question behind this chapter

Does a storage choice quietly change the training distribution? [Hoffmann and colleagues](../paper/explainers/hoffmann_chinchilla_2203.15556.md) asked how data and model size should share compute; meaningful token accounting requires knowing what is sampled. The tempting prior is that drawing files uniformly draws training evidence uniformly. This chapter's loader instead counts legal window starts. We test that mechanism directly, using deliberately unequal shards so sampling bias is visible without another corpus download or training run.

Prediction: ____ (write it in your log before continuing). The 🔬 block draws 10,000 training windows of 16 tokens (plus one target token) from two files holding 17 and 113 tokens. Write two numbers: how many windows you expect from the 17-token file when the loader picks a legal window start uniformly, and how many when it first picks one of the two files uniformly. Add how far you expect those counts to wander between three seeds.

## 39.1 Why a paper-sized corpus overfits

> **Mental model — what, why, how**
>
> ```text
> paper file -> character IDs -> repeated random windows
>                               -> GPT -> next-character loss -> optimizer
> held-out tail ------------------------> validation loss only
> ```
>
> **Model:** Each optimizer update reuses available evidence; extra updates do not create new evidence.
>
> **Misconception replaced:** A falling training loss proves that the model is learning general language.
>
> **Experiment:** Count the actual corpus and read the preserved Spark validation curve. Neither command starts training. The first inspects files and package metadata; the second selects observations from an existing log.

```bash
HF_HOME="$PWD/work/chapters/ch39/hf_cache" OMP_NUM_THREADS=4 \
  .venv/bin/python code/data/inspect_corpus.py
rg '^ *[0-9]+ ' work/chapters/ch27/train.log | tee work/chapters/ch39/paper_curve.log
```

**[run on the Spark]**
```text
host example-gpu-host arch aarch64 python 3.12.3
packages {"datasets": "5.1.0", "numpy": "2.5.2", "pandas": "3.0.6", "pytest": "9.1.1", "sentencepiece": "0.2.2", "torch": "2.14.1+cu130"}
paper chars 39652 vocab 104 train chars 35686
parameters 1000000 budget_tokens 20000000
parameters 10000000 budget_tokens 200000000
parameters 100000000 budget_tokens 2000000000
HF_HOME /home/learner/file.transformer/runs/39/hf_cache
  500   0.300   3.102 9.77e-04     7s  *best
 1000   0.152   3.945 8.87e-04    13s
 1500   0.126   4.167 7.43e-04    19s
 2000   0.107   4.447 5.68e-04    26s
 2500   0.086   4.664 3.91e-04    32s
 3000   0.086   4.705 2.39e-04    38s
 3500   0.079   4.818 1.36e-04    43s
 4000   0.071   4.881 1.00e-04    49s
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

The informal “40 KB paper” is Chapter 19's whitespace-collapsed text. A **byte** is storage, a **character** is a symbol, and a **token** is a vocabulary item. They match only under particular representations; here each retained character is one token.

In the preserved character run, training loss falls while validation rises: **overfitting** is training improvement that fails to transfer. The paper's held-out references/captions also differ from the body; the curve does not separate memorization from distribution shift.

The shell passes the cache environment to the exact venv interpreter. Python reads and normalizes the paper, then computes counts without CUDA. `rg` reads a saved log; these are historical observations inspected now. `tee` also saves the selected lines to `paper_curve.log`, which the §39.7 plot reads.

An **epoch** traverses the training corpus once. Random windows sampled with replacement provide equivalent exposure, not guaranteed coverage. Let $S$ count optimizer steps, $B$ sequences per batch, $T$ targets per sequence, and $D$ stored training tokens. Without padding or accumulation:

$$E=\frac{SBT}{D}.$$

`experiments.py mix` below reproduces the arithmetic. In the preserved paper run, substituting its logged settings gives $E=4000\times4096/35686=459.1156195707$ equivalent passes. This is repeated exposure to a tiny source. The sampled windows overlap, so even this large value is not a count of independent examples.

Enough to debug a loop is different from enough to learn held-out language or use a compute budget efficiently. Define success and evaluation before treating size alone as quality.

**[from docs]** Hoffmann et al., *Training Compute-Optimal Large Language Models*, study allocating compute between parameter count and token count. The familiar Chinchilla approximation uses about **20 training tokens per parameter**; it is a planning heuristic for that study's setting, not a universal threshold or a promise for this small model. [Paper](https://arxiv.org/abs/2203.15556).

Write $P$ for trainable parameters and $D_{\text{plan}}$ for planned training tokens:

$$D_{\text{plan}}\approx20P.$$

The factor comes from the cited heuristic; the multiplication is printed by the first experiment. **[run on the Spark; arithmetic using the documented approximation]**

| Model parameters $P$ | Planned tokens $20P$ |
|---:|---:|
| 1,000,000 | 20,000,000 |
| 10,000,000 | 200,000,000 |
| 100,000,000 | 2,000,000,000 |

“Needs” here means a rough compute-balanced budget, not “cannot train with less.” You can train a smaller demonstration with less, repeat data, or deliberately train longer for deployment reasons. Count tokens using the tokenizer you actually use. WikiText's name refers to its original word-token accounting, not the exact number our BPE will produce. Parameter counts also change when you enlarge the vocabulary: the tied embedding has $Vd$ entries, where $V$ is vocabulary size and $d$ is model width.

## 39.2 Sources, licenses and web-scale pipelines

> **Mental model — what, why, how**
>
> ```text
> publisher/site -> collection snapshot -> extracted documents + provenance
>                                      -> filters -> selected training distribution
> source rights ---------------------------> conditions attached to use
> ```
>
> **Model:** A dataset is a selection process plus source records, not merely a download URL.
>
> **Misconception replaced:** Publicly downloadable text has one uniform permission and one uniform quality level.
>
> **Experiment:** Inspect an acquired document's source identity and split. The command reads JSONL, a file with one JSON object per line; hashing demonstrates stable content identity without changing the source.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py sources
```

**[run on the Spark]**
```text
source Salesforce/wikitext split validation id validation:1 title = Homarus gammarus =
same text hash equal True
```

A **document** is the unit kept together: here, an article. **Provenance** records origin and transformations: repository, revision, split, identifier and title. A **hash** fingerprints bytes to detect changes without duplicating the entire text.

The experiment parses a saved record and reads its provenance fields, then hashes UTF-8 text. Equal bytes give equal hashes. A fingerprint establishes identity, not quality, appropriate collection or privacy.

Use this source map before thinking about scale. All descriptions in this table are **[from docs]**; the linked source is the place to verify a particular release and its terms.

| Source | What it contributes | What to inspect before use |
|---|---|---|
| [Wikipedia / WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) | Selected Wikipedia articles with existing language-model splits | WikiText card license metadata and prose differ; preserve the release and inspect upstream terms |
| [Project Gutenberg](https://www.gutenberg.org/ebooks/1342) | Books; this lab downloads *Pride and Prejudice* | Book-specific copyright status and Gutenberg redistribution terms; status varies by jurisdiction |
| [OpenWebText](https://skylion007.github.io/OpenWebTextCorpus/) | An open recreation of the linked-web-text collection idea | Packaging is CC0; authors explicitly do not own the underlying extracted text |
| [The Pile](https://arxiv.org/abs/2101.00027) | A mixture of sources including academic and professional material | Component-specific origins and conditions; a mixture is not a single source license |
| [RedPajama](https://github.com/togethercomputer/RedPajama-Data) | Data preparation and web-data quality signals | Repository code license and dataset/source terms are distinct; identify the version |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Filtered English Common Crawl text | ODC-By dataset license and Common Crawl terms |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | FineWeb text selected with an educational-quality classifier | The inherited source conditions and the classifier's selection criterion |
| [Dolma](https://huggingface.co/datasets/allenai/dolma) | A mixture of web, code, academic, book and reference sources | Versioned source composition, processing and current ODC-By terms |

Source descriptions do not determine every text's rights. The WikiText card advertises CC-BY-SA-3.0/GFDL in metadata but links CC-BY-SA-4.0 in prose. Preserve this discrepancy and verify upstream terms. [Card](https://huggingface.co/datasets/Salesforce/wikitext).

**Web-scale** collections require coordinating many files or machines. **Common Crawl** supplies crawl snapshots; extracted HTML text can still contain advertisements, navigation and repeated templates.

**[from docs]** [CCNet](https://github.com/facebookresearch/cc_net) hashes paragraphs, removes duplicates, identifies language with fastText, scores text using language models, and groups outputs by language and perplexity. Its published overview does not establish a comprehensive PII-removal stage; do not add that claim to it.

**[from docs]** [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb/raw/main/README.md) describes text extraction, language and quality filtering, MinHash deduplication, and regex formatting for emails and public IP addresses. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) adds selection by an educational-quality classifier. [Dolma's paper](https://arxiv.org/abs/2402.00159) and [toolkit](https://github.com/allenai/dolma) describe source mixing, filtering, deduplication and personal-information processing. These are different pipelines, not interchangeable guarantees.

A **language classifier** predicts a language label; a **quality filter** applies a selected quality criterion. Textbook-like selection can discard useful dialogue, dialect or code. Define quality in terms of the intended use.

Preserve raw records, extract and annotate text, apply policy, deduplicate, process privacy patterns, reserve evaluation data and write shards. Coordinate stages: normalization can change duplicate identity, and held-out matches must be excluded from training.

## 39.3 Download and inspect real text

> **Mental model — what, why, how**
>
> ```text
> shell exports HF_HOME -> Python child -> datasets / Hub revision
>                         -> cached compressed files -> Arrow rows
>                         -> pandas statistics -> article JSONL in work/chapters/ch39
> Gutenberg HTTPS response -----------------> separate original book file
> ```
>
> **Model:** Downloading makes source bytes available; inspection establishes what unit those bytes represent.
>
> **Misconception replaced:** A dataset row is automatically an independent training document.
>
> **Experiment:** Run acquisition and inspect its cache footprint. The first command writes project-local source artifacts; `du` measures allocated disk space rather than model memory.

```bash
HF_HOME="$PWD/work/chapters/ch39/hf_cache" OMP_NUM_THREADS=4 \
  .venv/bin/python code/data/inspect_corpus.py --download
 du -sh work/chapters/ch39/hf_cache
```

**[run on the Spark; progress-bar lines omitted, exact result lines]**
```text
source Salesforce/wikitext revision b08601e04326c79dfdd32d625aee71d232d685c3
{"articles": 63, "chars": 1285622, "duplicate_rows": 1565, "empty": 1467, "fingerprint": "c30409b5a24d230f", "length_quantiles": {"0.5": 35.0, "0.9": 914.3000000000002, "0.99": 1566.0}, "rows": 4358, "split": "test"}
{"articles": 29437, "chars": 538294333, "duplicate_rows": 827936, "empty": 636321, "fingerprint": "7dabb830ac9ebb0d", "length_quantiles": {"0.5": 33.0, "0.9": 923.0, "0.99": 1604.0}, "rows": 1801350, "split": "train"}
{"articles": 61, "chars": 1142150, "duplicate_rows": 1398, "empty": 1299, "fingerprint": "ea37ea707fafbf9f", "length_quantiles": {"0.5": 36.0, "0.9": 933.0, "0.99": 1520.0999999999985}, "rows": 3760, "split": "validation"}
Gutenberg 772386 bytes SHA256 3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75
Gutenberg markers ['*** START OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***', '*** END OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***']
826M	runs/39/hf_cache
```

The installed packages are already reported in §39.1. No change to torch was made. `datasets.load_dataset("wikitext","wikitext-103-raw-v1")`, the short name many older tutorials use, failed in this installed client:

**[run on the Spark; exact final error from `runs/39/download.log`]**
```text
huggingface_hub.errors.HfUriError: Invalid HF URI 'hf://datasets/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/.huggingface.yaml'. Repository id must be 'namespace/name', got 'wikitext'.
```

The working script uses `Salesforce/wikitext`, the canonical repository, with the same configuration. It obtains a revision identifier and passes it explicitly to `load_dataset`. Pinning the revision means an upstream update cannot silently replace the corpus midway through a reproduction. The printed dataset fingerprint identifies the resulting dataset object, but preserving the source revision is still useful because a fingerprint depends on library processing as well.

**[from docs]** The WikiText card lists roughly **549 MB** of generated data for this configuration, distinct from its compressed download size. The often-quoted approximate **540 MB** is a reasonable storage-scale description, not a transfer measurement. Our output measures characters, and `du` measures the particular cache created here. [WikiText storage metadata](https://huggingface.co/datasets/Salesforce/wikitext).

Follow the command's path carefully. Bash exports `HF_HOME` into the new Python process. The Hub client reads that environment setting before creating its cache. `cache_dir` additionally directs the datasets cache beneath this run. HTTPS requests obtain metadata and source files. The library materializes **Arrow**, a columnar storage representation, and exposes iterable rows. The script asks pandas, a table-processing library, to calculate text lengths, empty counts, duplicate-row counts and length quantiles. Finally it groups rows into article records and writes JSONL.

`OMP_NUM_THREADS` bounds participating OpenMP pools, not all workers. The separate worker count matters. A launched child's environment is fixed at execution; later parent exports do not alter it (Chapter 27.2).

A **quantile** marks a selected fraction of observations; the median marks the middle. Short raw rows include blanks and headings. `Series.duplicated()` counts repetitions beyond the first, including blanks; it does not estimate article duplication.

Inspect `documents()` in `inspect_corpus.py`. It recognizes a top-level article heading, collects following rows until the next top-level heading, and emits the accumulated article. Subheadings remain inside that article. The tiny CPU test distinguishes these cases. Initial blank rows can form an empty preamble record; cleaning removes it. This explicit reconstruction matters: random row splitting would put nearby paragraphs of one article in both training and validation.

The Gutenberg request preserves UTF-8 bytes, prints their size/hash and locates wrapper markers. Keep that original; remove the wrapper into a separate cleaned file. The book stays outside the WikiText comparison.

## 39.4 Cleaning, exact deduplication, near deduplication and PII

> **Mental model — what, why, how**
>
> ```text
> article text -> Unicode normalization -> line policy -> PII replacement
>              -> language score -> SHA256 exact check -> MinHash candidates
>              -> exact Jaccard confirmation -> retained record + counts
> held-out hashes -------------------------------------> training exclusion
> ```
>
> **Model:** Cleaning is a recorded transformation of the learning distribution, with measurable losses as well as benefits.
>
> **Misconception replaced:** A “clean” corpus is objectively correct, private and duplicate-free.
>
> **Experiment:** Transform a synthetic contact sentence, download the official language model, then apply the policy to the real articles. These are CPU commands: they read text, allocate ordinary host memory and write cleaned records, without using CUDA.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py clean
OMP_NUM_THREADS=4 .venv/bin/python code/data/inspect_corpus.py --lid-download
OMP_NUM_THREADS=4 .venv/bin/python code/data/clean.py \
  --near --lid work/chapters/ch39/lid.176.ftz
```

**[run on the Spark]**
```text
NFKC 'Alice writes about the office and shares alice@example.org and 212-555-1234.'
clean ('Alice writes about the office and shares [EMAIL] and [PHONE].', 2)
heuristic admits French True
lid bytes 938013 SHA256 8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83
language predictions ([['__label__en'], ['__label__fr']], [array([0.93449485], dtype=float32), array([0.98639673], dtype=float32)])
language_filter fasttext English >=0.8
validation {"after_chars": 1117877, "after_documents": 60, "before_chars": 1142150, "before_documents": 61, "empty_removed": 1, "near_candidates_checked": 0, "pii_replacements": 0, "seconds": 0.392}
test {"after_chars": 1255323, "after_documents": 62, "before_chars": 1285622, "before_documents": 63, "empty_removed": 1, "near_candidates_checked": 0, "pii_replacements": 0, "seconds": 0.436}
train {"after_chars": 520587215, "after_documents": 28758, "before_chars": 538294333, "before_documents": 29437, "empty_removed": 358, "exact_removed": 278, "heldout_exact_removed": 1, "language_removed": 42, "near_candidates_checked": 89, "pii_replacements": 6, "seconds": 235.382}
Gutenberg cleaned chars 684906 PII replacements 0
```

[Chapter 55 §55.5](55_safety_alignment_and_responsible_research.md#555-responsible-data-licences-consent-pii-and-memorization) covers licences, consent, PII and memorization as research responsibilities.

**Normalization** maps alternative forms into a chosen representation. Unicode **NFKC** folds compatibility forms and composes characters: the demo turns full-width `Ａ` into `A` and the ligature into `ffi`. That loss of distinctions may be inappropriate for code or historical transcription.

`clean_text` applies NFKC, strips explicit Gutenberg wrappers, collapses line whitespace, drops short lines, headings and narrow **boilerplate** patterns, then rejoins paragraphs. Boilerplate means recurring template material; these patterns do not understand every website.

The line threshold is policy, not a fact about valid language. It can remove poems, equations and useful headings. Review rejected examples before applying it to another source.

For language identification we installed **[run on the Spark]** `fasttext-wheel==0.9.2` and its dependency `pybind11==3.1.0`. The host install output is preserved in `runs/39/fasttext_host_install.log`; the restricted snap launcher failed before installation, so the successful attempt used host execution. Torch stayed at the reported version. **[from docs]** The official compressed fastText language model supports **176 languages**, and its documentation describes the model and license. [fastText language identification](https://fasttext.cc/docs/en/language-identification.html).

Keep articles labelled English with score at least the configured `0.8`. Scores are not audited probabilities; useful mixed-language articles can be misclassified. The ASCII-letter heuristic fallback admits French in the demo and must not be called an English detector.

The installed fastText wrapper has a scalar prediction path using NumPy's `copy=False`. We use its public batch prediction interface with a list containing the article. That avoids the scalar conversion issue with this NumPy version while retaining the model's own predictions; no package patch or NumPy downgrade is required. It also makes the eventual batching extension clear.

**PII** means personally identifying information. Our regex pass replaces recognizable email addresses and a limited phone-number format with markers. A **regular expression**, or regex, is a pattern matcher over text. It can recognize spelling structure without understanding whose information it is. The synthetic example demonstrates both replacements; the real-data counts report how often the patterns matched.

This pass misses names, addresses, identifiers, unusual phone formatting and indirect identification. It can also replace fictional examples or public business contacts. “PII replacements” means pattern matches, not a complete privacy audit. Do not emit sensitive matching examples into a log just to prove a filter works. Our proof uses deliberately synthetic text, and the real run reports counts.

**Exact deduplication** computes SHA-256 on cleaned UTF-8 text. Matching hashes identify identical transformed documents. Hash after normalization; whole-article identity still misses repeated paragraphs inside otherwise different articles.

We process official validation and test before training, preserving their split membership. Their cleaned hashes are put into an exclusion set. If an entire training article matches one, it is removed from training. We also remove exact repetition within each split. This check does not establish absence of paragraph overlap, near duplicates across splits or benchmark contamination. Those limitations matter again in §39.8.

### MinHash: compare similarity without comparing every pair

Two documents can share most of their wording while differing in a date or sentence. Their exact hashes will differ. **Near deduplication** tries to remove these almost-identical copies. We represent each article as a set of **shingles**: overlapping sequences of words. Here the width is `5`, as configured in `shingles()`. Case folding and `\w+` word extraction are part of the similarity definition; punctuation and frequency within the document do not contribute.

For sets $A$ and $B$, **Jaccard similarity** is

$$J(A,B)=\frac{|A\cap B|}{|A\cup B|}.$$

$A\cap B$ is the set of shared shingles; $A\cup B$ contains all distinct shingles appearing in either text; vertical bars mean set size. Run the small arithmetic experiment:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/dedup_minhash.py
```

**[run on the Spark]**
```text
intersection 3 union 5 Jaccard 0.6 estimate 0.625
similarity 0.5 candidate_probability 0.4032805261667818
similarity 0.85 candidate_probability 0.9972749294876767
similarity 1.0 candidate_probability 1.0
```

For $A=\{a,b,c,d\}$ and $B=\{b,c,d,e\}$, the intersection has `3` elements and the union has `5`, giving $J=3/5=0.6$. This toy uses symbols as set elements so you can check the arithmetic; real elements are word shingles. Order within each shingle matters, but order among shingles does not.

**MinHash** stores the smallest hash value of a set under each of several hash orderings. With an ideal random permutation of the union, the smallest element is equally likely to be any union element. Both sets choose the same minimum precisely when that element lies in their intersection. Therefore the probability of a matching minimum is $J(A,B)$.

With $K$ independent orderings, estimate similarity by

$$\widehat J=\frac{1}{K}\sum_{k=1}^{K}\mathbf{1}[m_k(A)=m_k(B)].$$

Here $m_k(A)$ is the minimum under ordering $k$, and the indicator $\mathbf{1}[\cdot]$ is one when its condition holds and zero otherwise. The demo uses `128` signature entries and measures `0.625`. It approximates the true `0.6`; it does not have to equal it. More entries reduce sampling noise but require more calculation and storage.

The code uses BLAKE2b integer hashes and seeded affine functions modulo a large prime to approximate hash orderings. They are not literal independent permutations; the proof explains the sketch's model rather than guaranteeing this family's exact probabilities.

**LSH**, locality-sensitive hashing, narrows comparisons to likely similar candidates. Divide a signature into $b$ bands with $r$ entries per band. Documents sharing every entry in any band become candidates. Under the ideal independence model, a pair with similarity $s$ has candidate probability

$$p_{\text{candidate}}=1-(1-s^r)^b.$$

Here the production sketch uses `32` entries, `4` rows per band and `8` bands. A band matches with approximate probability $s^r$. No band matches with probability $(1-s^r)^b$; subtracting from one gives the expression. The measured arithmetic prints candidate probabilities for `0.5`, `0.85` and `1.0`. These are values of the idealized formula, not measured recall on Wikipedia.

`duplicate()` forms shingles, computes a signature, retrieves identifiers sharing a band, and confirms exact Jaccard against the configured `0.85` threshold. Otherwise it stores the article and band keys. Empty shingle sets bypass LSH, avoiding one bucket that collapses unrelated short texts.

Exact confirmation prevents sketch false positives from causing removals under our set-similarity definition. LSH can still miss qualifying pairs. The policy is also order dependent: an early retained representative is kept, while a later similar copy is removed. We do not build transitive duplicate clusters, so this is not a claim that every pair of retained documents lies below the threshold.

### Before and after

**[run on the Spark]** Whole-article statistics from `clean_stats.json`:

| Split | Articles before → after | Characters before → after | Exact / held-out exact removed | Near removed | Language removed | PII matches |
|---|---:|---:|---:|---:|---:|---:|
| train | 29,437 → 28,758 | 538,294,333 → 520,587,215 | 278 / 1 | 0 | 42 | 6 |
| validation | 61 → 60 | 1,142,150 → 1,117,877 | 0 / 0 | 0 | 0 | 0 |
| test | 63 → 62 | 1,285,622 → 1,255,323 | 0 / 0 | 0 | 0 | 0 |

The corpus was already curated before we obtained it. A small deduplication yield is therefore informative, not a reason to invent more aggressive rules. The table measures this policy on reconstructed articles, not paragraph-level web duplication. Counts also reflect the order of operations: “near removed” is after empty, language and exact checks. It cannot be added to a separate near-dedup-only experiment as if the inputs were the same.

Accepted records retain source, split, original identifier and cleaned-content hash. Aggregate rejection counts are recorded; a full rejection ledger and versioned review samples remain extensions for production.

## 39.5 Train a tokenizer and write token shards

> **Mental model — what, why, how**
>
> ```text
> cleaned TRAIN articles -> training-only text sample -> BPE merge vocabulary
> cleaned split records + frozen vocabulary -> CPU worker encoders
>                  -> ordered ID sequences + EOS -> uint16 .bin files + index
> ```
>
> **Model:** Tokenizer training learns a vocabulary; encoding applies that frozen vocabulary without learning anything new.
>
> **Misconception replaced:** Calling a tokenizer on validation text trains it, or a binary shard knows its own tokenizer.
>
> **Experiment:** Train the vocabulary, encode the splits and calculate actual storage ratios. These commands write project artifacts using CPU workers; the storage experiment reads them and compares their sizes.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/train_tokenizer.py
OMP_NUM_THREADS=4 .venv/bin/python code/data/tokenize_shards.py
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py storage
```

**[run on the Spark]**
```text
vocab 16000 training_lines 100000 seconds 4.094
model SHA256 e80a983758c4cf5b16d4dd7288d82719c39ef5390ed5001430f227909dccdce4
text The Transformer learns from text.
pieces ['▁The', '▁Trans', 'form', 'er', '▁learns', '▁from', '▁text', '.']
ids [325, 3712, 700, 265, 10470, 403, 3708, 13867]
decoded The Transformer learns from text.
special IDs 0 1 2 3
train documents 28758 tokens 121027410 bytes 242054820 shards 61 seconds 24.319
train characters/token 4.3014
validation documents 60 tokens 256220 bytes 512440 shards 1 seconds 0.17
validation characters/token 4.363
test documents 62 tokens 292074 bytes 584148 shards 1 seconds 0.185
test characters/token 4.298
train UTF8_bytes 521524252 binary_bytes 242054820 UTF8/binary 2.1546 tokens 121027410
validation UTF8_bytes 1119897 binary_bytes 512440 UTF8/binary 2.1854 tokens 256220
test UTF8_bytes 1257265 binary_bytes 584148 UTF8/binary 2.1523 tokens 292074
uint16 max 65535 uint16 bytes 2 int64 bytes 8
```

Chapter 14.2 explained **BPE**, byte-pair encoding: begin with small symbols, count adjacent pairs, merge frequent pairs, and store the learned merges. Our SentencePiece run uses the same broad merge idea in a compiled implementation. It also has its own boundary representation, training rules and special pieces. Matching the algorithm family does not make two tokenizers' integer vocabularies interchangeable.

The script uses only training articles, taking the first `100000` eligible paragraph lines for a `16000`-piece BPE. The printed settings bound this deterministic lab. A production sample should reproducibly cover its intended mixture; a prefix favors earlier articles.

Identity normalization avoids another hidden Unicode transformation after cleaning. SentencePiece whitespace rules still apply; the printed single-space sentence round-trips, but arbitrary newlines/repeated spaces need not. Read Chapter 23.4's decoding example with that scope.

**Byte fallback** represents unseen characters with UTF-8 byte pieces instead of dropping them. **EOS** marks an end, **BOS** a beginning, **PAD** padded slots, and **UNK** an unknown piece. Their IDs are explicit and printed. Our packed loader uses EOS without padding.


A short Python example makes byte fallback visible. Run the exact example through the supplied wrapper, which loads the frozen CPU tokenizer and performs no training:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/snippets.py tokenizer
```

Its central Python lines are:

```python
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file='work/chapters/ch39/bpe.model')
text = 'A 🐙 swims.'
ids = sp.encode(text)
print('pieces', sp.encode(text, out_type=str))
print('round trip', sp.decode(ids) == text)
print('whitespace changed', sp.decode(sp.encode('A  swims.')) != 'A  swims.')
```

The import exposes the implementation; construction loads saved rules. `encode` returns IDs, while `out_type=str` reveals their piece spellings. `decode` checks recovered text. The final line demonstrates that byte fallback does not guarantee preserving repeated whitespace.

**[run on the Spark]**
```text
pieces ['▁A', '▁', '<0xF0>', '<0x9F>', '<0x90>', '<0x99>', '▁sw', 'ims', '.']
round trip True
whitespace changed True
```

In the training call, `input` names the training file; `model_prefix` names outputs; `model_type='bpe'` selects merges; `vocab_size` bounds the piece inventory. `character_coverage` retains observed characters, byte fallback covers unseen ones, and `num_threads=4` limits threads. [Options, **from docs**](https://github.com/google/sentencepiece).

**Multiprocessing** starts independent CPU Python workers. Each loads the frozen tokenizer. Spawn-context `imap` returns encoded articles in source order despite varying worker completion times, preserving reproducible offsets.

`encode()` converts one article to integer IDs and appends EOS. The parent converts the list into a NumPy array of dtype `<u2`, meaning an unsigned integer with `2` bytes stored in little-endian order. “Unsigned” means no negative values. The storage experiment prints its maximum representable ID, `65535`; the tokenizer-size guard rejects vocabularies that would exceed this representation. A larger vocabulary needs a wider format such as uint32, with corresponding loader changes.

A **shard** is one file containing part of a larger dataset. Our target is `2000000` tokens per shard, a configuration value. We roll to a new file before an article would cross that target, so a single very long article can exceed the target. The target is not a hard truncation limit. Keeping complete article records makes boundary accounting simple and avoids silently dropping tails.

The format is deliberately minimal:

| Artifact | Exact interpretation |
|---|---|
| `<split>_NNN.bin` | Headerless little-endian uint16 IDs, including one appended EOS per stored article |
| `<split>.index.json` | Version, dtype, tokenizer SHA-256, EOS ID, token count, file list and document records |
| File record | Name, byte length and SHA-256 |
| Document record | Original ID, shard name, token offset within that shard, and length including EOS |
| `bpe.model` | The vocabulary and tokenizer rules that give the IDs their meaning |

An **offset** locates a record's start. Here it counts tokens; multiply by the dtype width for a byte offset. Length includes EOS, which the integration test verifies.

**Compression ratio** needs a named numerator and denominator. Let $U$ be the cleaned UTF-8 text's byte count and $N$ the encoded token count including EOS. Our token files occupy $2N$ bytes, so

$$R_{\text{storage}}=\frac{U}{2N}.$$

The training output supplies the substitution: $R=521524252/242054820=2.1546$ after rounding. This is storage reduction for the text payload, not gzip compression, and excludes the index and tokenizer. Character-per-token ratios answer a different question: how much text a model context covers. The measured training ratio is `4.3014` characters per stored token. UTF-8 bytes per token differ because some characters use multiple bytes.

## 39.6 Loaders, document boundaries and sequence packing

> **Mental model — what, why, how**
>
> ```text
> shard on NVMe -> OS page cache -> read-only mmap -> slice view
>              -> stacked int64 batch -> torch host views -> device transfer
>              -> embeddings -> causal attention -> next-token targets
> ```
>
> **Model:** Memory mapping avoids loading the whole corpus into a Python array; assembling and transferring a training batch still requires work.
>
> **Misconception replaced:** “Zero-copy” means the entire path from disk to GPU is free of copies.
>
> **Experiment:** Demonstrate shared memory and shifted targets, show an EOS boundary numerically, then benchmark CPU DataLoader workers. These commands touch token files and ordinary host buffers; they do not initialize a GPU workload.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/loader.py --iterations 30000
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py packing
OMP_NUM_THREADS=4 .venv/bin/python code/data/bench_workers.py --workers 2
```

**[run on the Spark]**
```text
memmap dtype uint16 view shares memory True writable False
shape (16, 128) dtype int64 shift correct True
torch shares int64 buffer True
warm CPU loader batches 30000 tokens 61440000 seconds 2.245074 tokens/s 27366583
stream [10, 11, 2, 20, 21, 22, 2] x [10, 11, 2, 20, 21, 22] y [11, 2, 20, 21, 22, 2]
boundary mask row at next document [0, 0, 0, 1, 0, 0, 0]
padded slots 14 useful tokens 7 packed slots 7
CPU DataLoader workers 2 pin False warmup_seconds 0.7873 timed_batches 100 seconds 0.1342 tokens/s 1526355
```

Known issue: the lab GPT's `get_batch` never draws the last legal window start; the fix is deferred (see the hub's [Known issues](00_START_HERE.md#known-issues)).

Enumerate the legal windows of a loader with [Chapter 62 §62.6](62_project_test_and_eval_suite_for_this_repo.md#626-audit-data-boundaries-before-trusting-a-score).

A **memory map**, or mmap, asks the operating system to expose file bytes through a virtual-memory range. **Virtual memory** is the address space a process uses; the kernel arranges which physical pages or file contents back those addresses. Accessing a page not already available can trigger a **page fault**, causing the kernel to fetch it. Once cached, repeated reads can be much cheaper. Mapping a file is not a promise that all its bytes reside in RAM immediately. [NumPy memmap, **from docs**](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html).

`ShardLoader` reads the index, checks dtype and file lengths, then opens each shard with `np.memmap(...,mode='r')`. Read-only mode keeps training from accidentally editing corpus IDs. A contiguous slice is a view into mapped storage, and the printed `shares memory True` proves that relationship. Reading the slice can still require disk activity when its pages are cold.

This is the storage idea used by [nanoGPT's batch loader, **from docs**](https://github.com/karpathy/nanoGPT/blob/master/train.py): maintain compact token files, select windows, and materialize only the current batch. Our code adds a multi-shard index. The view alone cannot supply the model: embeddings expect integer index tensors, our disk IDs are uint16, and a batch combines distinct source windows.

Follow `batch_numpy()` step by step. It chooses random legal start positions across the shards. Each shard contributes `length - block` starts because a window needs `block + 1` IDs to supply both inputs and next-token targets. Sampling uniformly over the cumulative start counts weights shards by their legal windows. Uniformly choosing a shard first would overrepresent a short final shard.

The method selects a `T+1`-token slice from each chosen file, stacks slices into one array and widens uint16 to int64. Stacking and widening allocate a new host buffer. Inputs are all positions except the final one; targets are all positions except the initial one. They have shape `(B,T)`, where $B$ is batch size and $T$ is context length. The test checks `x[:,1:] == y[:,:-1]`, proving the shift rather than relying on a diagram alone.


Here is the storage-to-target operation stripped to its essentials. The wrapper executes these exact lines and prints observed IDs from the first real training shard:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/snippets.py window
```

```python
import numpy as np
data = np.memmap('work/chapters/ch39/shards/train_000.bin', dtype='<u2', mode='r')
window = data[:9]
x, y = window[:-1], window[1:]
print('x', x.tolist(), 'y', y.tolist())
print('shift', np.array_equal(x[1:], y[:-1]), 'mapped view', np.shares_memory(data, x))
print('model index dtype', x.astype(np.int64).dtype)
```

`memmap` describes file bytes without reading the entire corpus. The slice leaves an extra token for the target shift. Inputs drop the final ID; targets drop the initial ID. The sharing check observes an alias, while `astype` deliberately allocates wider integer storage for model indices.

**[run on the Spark]**
```text
x [2823, 13907, 13937, 883, 506, 1434, 13864, 3738] y [13907, 13937, 883, 506, 1434, 13864, 3738, 486]
shift True mapped view True
model index dtype int64
```

`torch.from_numpy` then wraps the int64 host buffers without copying their payload; the matching data pointer in the experiment proves that limited zero-copy relationship. Moving the tensors to CUDA is a separate operation. On the Spark's unified-memory hardware, CPU and GPU share a physical memory pool, but PyTorch's host and device storage semantics still matter. Do not infer that `.to('cuda')` is automatically an alias or that the dtype conversion vanished.

**Random-window sampling** draws locations with replacement, so it mixes positions but can repeat some and miss others. **Sequential loading**, provided by `sequential()`, improves locality and makes coverage explicit but correlates updates with source order. Distributed samplers must partition positions and preserve their own states.

**The research question, at the line of code that answers it.** The 🧠 question asked whether a storage choice quietly changes the training distribution. This loader's answer is in its denominator: it picks one legal window start uniformly from the cumulative count over all shards, so a shard's share of training windows is its legal starts divided by the total, not one over the number of shard files. That rules out "how I split the corpus into files does not matter" for any loader that picks a file first. It does not tell you which policy is right; that is a choice about documents and coverage, made in §39.8. The 🔬 block measures the difference on two deliberately unequal shards.

### What happens at EOS?

The packing experiment builds two toy documents and concatenates them. It prints both shifted sequences and an example boundary-aware mask. EOS is just a learned vocabulary item; adding it does not alter the lab GPT's causal mask. Tokens in the second document can still attend to earlier tokens from the first if both occur in one sampled window.

**Sequence packing** fills fixed-size sequences with multiple documents. The toy packs `7` useful tokens into `7` slots instead of `14` padded slots. Actual compute savings depend on the mask and kernel.

Boundary policies differ: ordinary EOS concatenation predicts the next document after EOS; strict isolation combines causal and same-document masking; ignoring a crossing target removes that loss term but leaves cross-document attention. The toy prints an isolated mask row.

Our run concatenates EOS-separated articles with ordinary causal attention. It does not reset RoPE, mask crossing targets or isolate documents. Those changes must coordinate model, positions and loss. Windows never cross shard files.

### Workers and pinned memory

A **DataLoader worker** prepares CPU samples for its parent. Startup, communication and buffering cost time. This benchmark opens mappings lazily and seeds each indexed window deterministically; it measures sample-and-collate work rather than the direct batch path.

For comparison, this command runs the same benchmark in the parent process without workers. It reads the same files and performs the same CPU preparation; it changes where that preparation executes.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/bench_workers.py --workers 0
```

**[run on the Spark]**
```text
CPU DataLoader workers 0 pin False warmup_seconds 0.1556 timed_batches 100 seconds 0.5148 tokens/s 397853
```

Compare worker startup and warmed timings for the actual workload. Cold disk or online augmentation can change the result. These CPU benchmarks exclude GPU transfer and overlap; the direct batch loader and sample-based DataLoader also perform different work.

**Pinned memory** is host storage that remains available for transfer without being paged out in the ordinary way. It can support asynchronous transfers with `non_blocking=True`. Pinning itself allocates or copies storage, and useful overlap also depends on the execution stream and available work. The training run here keeps `pin=False`; GPU pinning comparisons are **[expected] (unverified)**, not a measured optimization claim. [PyTorch pinning and non-blocking tutorial, **from docs**](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html).

Chapter 31 explains streams and memory; Chapter 32.10 shows why host-transfer timing belongs inside a measured training path. The meaningful question is whether loader preparation plus transfer keeps up with the model. Our direct CPU benchmark is a warm supply ceiling. The GPU training output in §39.7 measures actual consumption with this loader, including its device transfer. It is that latter path you would profile before adding workers or pinning.

## 39.7 A bounded GPT experiment and a matching paper control

> **Mental model — what, why, how**
>
> ```text
> shell -> flock file descriptor -> kernel advisory lock -> timeout
>      -> Python -> mapped batch -> torch/autocast -> CUDA kernels -> GB10
>      -> backward + AdamW -> fixed train/validation windows -> run records
>      -> process exits -> descriptor closes -> lock released
> ```
>
> **Model:** The data pipeline supplies the same next-token objective with different evidence; a lock coordinates GPU access and a timeout bounds execution after acquisition.
>
> **Misconception replaced:** A successful short run proves complete pre-training, or timeout includes time spent waiting outside it.
>
> **Experiment:** Demonstrate lock behavior on a separate CPU-only lock, prepare the paper's subword control, then check CUDA under the real lock. The preparation reads the paper and writes CPU token files; the preflight queries host/device visibility and other compute processes.

Known issue: `code/lab_gpt/train_gpt.py` omits the last legal window start; the fix is deferred because it changes seeded batches and the Chapter 19/36 transcripts (see the [hub’s known issues](00_START_HERE.md#known-issues)).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/lock_demo.py
OMP_NUM_THREADS=4 .venv/bin/python code/data/prepare_paper.py
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/data/preflight.py
```

**[run on the Spark]**
```text
while first descriptor holds lock, second flock exit 75
after first descriptor closes, second flock exit 0
train documents 1 tokens 10290 bytes 20580 shards 1 seconds 0.165
validation documents 1 tokens 1206 bytes 2412 shards 1 seconds 0.144
host example-gpu-host architecture aarch64 pid 365273
torch 2.14.1+cu130 runtime 13.0 CUDA available True
device NVIDIA GB10 capability 12 1 memory_GiB 121.688
no GPU compute processes
```

An **advisory lock** coordinates cooperating processes using an opened file description and the file's inode identity. A second caller blocks or fails non-blocking. The toy observes failure then success after closure. It does not prevent unrelated CUDA submissions.

Put `flock` outside `timeout` exactly as shown. Waiting for the lock is then outside the execution deadline; the timeout starts after the lock is acquired. Lock waits can be substantial when other chapters have queued jobs. Keep the machine user informed while waiting, and never kill another process to obtain the GPU. The live preflight distinguishes host access from a restricted execution surface: during authoring, a sandboxed `nvidia-smi` could not reach the driver, while permitted host execution could. No driver setting changed.

Enlarging the character vocabulary of Chapter 22.12's “10M” preset would enlarge total parameters. We resize its body while reusing Chapter 19's GPT, keeping the total near 10M parameters (10,422,912 printed in §39.7). Config and printed count specify this different architecture.

The paper control encodes Chapter 19's contiguous split with the WikiText tokenizer, giving matching token units. Source selection, validation composition and evidence amount still differ.

Run each job sequentially. The interpreter receives its CPU-thread bound, `flock` waits for ownership, and `timeout` limits the child. `/usr/bin/time` reports complete job wall time on stderr. Each training script also stops its loop at its configured internal budget. The outer deadline is a second guard, not a replacement for choosing a short experiment.

```bash
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  /usr/bin/time -p .venv/bin/python code/data/train_shards.py \
  --device cuda --corpus paper --steps 1000 --seconds 450 --out work/chapters/ch39/paper_control
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  /usr/bin/time -p .venv/bin/python code/data/train_shards.py \
  --device cuda --corpus wikitext --steps 1000 --seconds 450 --out work/chapters/ch39/wikitext
```

**[run on the Spark; complete training result lines]**
```text
device cuda parameters 10422912 tokens/step 2048
step 0 train 9.7468 val 9.446 ppl 12657.26 seconds 0
step 100 train 2.0846 val 6.7997 ppl 897.56 seconds 1.92
step 200 train 0.2046 val 7.3449 ppl 1548.25 seconds 3.87
step 300 train 0.1263 val 8.0594 ppl 3163.54 seconds 5.83
step 400 train 0.0935 val 8.385 ppl 4380.7 seconds 7.75
step 500 train 0.0807 val 8.3964 ppl 4431.18 seconds 9.7
step 600 train 0.0704 val 8.2619 ppl 3873.56 seconds 12.16
step 700 train 0.0601 val 8.3287 ppl 4141.22 seconds 14.6
step 800 train 0.0522 val 8.4075 ppl 4480.47 seconds 16.59
step 900 train 0.046 val 8.6295 ppl 5594.14 seconds 18.52
step 1000 train 0.042 val 8.7972 ppl 6615.55 seconds 20.43
trained_tokens 2048000 train_seconds 19.019 train_tokens/s 107680 wall_seconds 20.614
fractional_sampled_epoch 199.028183
sample 'The history of science Nikiarz, Andy Davis, Quoc Le, Geoffrey Hinton, and right halves of recurrent neural networks on Empirical Methods in Table tree annot product, 2016. [15] Romain Paulus, Caiming Xiong, and'
real 23.01
user 21.66
sys 0.83
device cuda parameters 10422912 tokens/step 2048
step 0 train 9.7621 val 9.7607 ppl 17339.1 seconds 0
step 100 train 6.9513 val 6.9095 ppl 1001.75 seconds 2.27
step 200 train 6.4646 val 6.4306 ppl 620.54 seconds 4.88
step 300 train 6.2335 val 6.2047 ppl 495.07 seconds 7.25
step 400 train 6.0763 val 6.0496 ppl 423.96 seconds 9.24
step 500 train 5.9499 val 5.9147 ppl 370.45 seconds 11.23
step 600 train 5.8727 val 5.829 ppl 340.0 seconds 13.22
step 700 train 5.7964 val 5.7456 ppl 312.82 seconds 15.42
step 800 train 5.7492 val 5.6964 ppl 297.79 seconds 17.42
step 900 train 5.7165 val 5.6619 ppl 287.68 seconds 19.54
step 1000 train 5.6878 val 5.6349 ppl 280.04 seconds 22.0
trained_tokens 2048000 train_seconds 20.073 train_tokens/s 102029 wall_seconds 22.203
fractional_sampled_epoch 0.016922
sample "The history of science . The final game is only seen as a number of all four weeks on the season and was written by the first week of the game . The single was the first @-@ time player , which was the second season of the game 's third season . It was a new single , who would be released"
real 24.53
user 22.80
sys 1.04
```

Following Chapter 36.1, each run saves resolved config, metrics, environment, checkpoints and a completion marker, with its captured log adjacent. Existing directories are refused. Checkpoints include weights, optimizer, step, sampler and torch/CUDA random states, plus corpus/tokenizer identities. Continuation state is saved, but a resume interface remains an extension.

In a step, Python samples `(B,T)` integer windows and transfers them to CUDA. The torch dispatcher selects embedding, matrix, normalization and attention implementations. Autocast uses bf16 where eligible, with deliberate fp32 normalization/loss. CUDA kernels run on a stream using the Spark's shared physical memory pool through device storage.

Logits `(B,T,V)` score vocabulary items. Cross-entropy compares shifted targets; autograd records differentiation dependencies. `backward()` calculates gradients, clipping limits their norm, AdamW updates parameters/moments, and `zero_grad(set_to_none=True)` clears gradients. Synchronization makes timing include completed GPU work.

Evaluation disables gradients and measures fixed training/validation windows with a reset seed, restoring the training sampler afterward. This avoids comparing one noisy training batch with averaged validation. `eval()`/`train()` preserve correct semantics for future dropout extensions.

**Perplexity** expresses mean next-token cross-entropy as an effective branching factor. With mean natural-log loss $L$,

$$\operatorname{PPL}=\exp(L).$$

For the synthetic $L=2$ example, `experiments.py mix` prints $\exp(2)=7.38905609893065$. Compute the mean loss first, then exponentiate; averaging batch perplexities generally produces a different value. The command also prints that difference for losses `1` and `3`. The training script uses the mean loss across equally sized sampled batches. This is a sampled-window validation estimate, not a full sequential evaluation of every validation token.

![Training and validation loss for matched subword WikiText and paper runs, alongside the historical character curve](figures/39_data_curves.png)

Generate the figure from saved observations. The plotting command reads metrics and the preserved log, writes the PNG and reports the endpoint summary; it does not restart a model.

```bash
MPLCONFIGDIR="$PWD/work/chapters/ch39/mpl" OMP_NUM_THREADS=4 \
  .venv/bin/python code/data/plot_curves.py
```

**[run on the Spark]**
```text
paper_control steps 1000 initial_val 9.446 final_train 0.042 final_val 8.7972 final_ppl 6615.55
wikitext steps 1000 initial_val 9.7607 final_train 5.6878 final_val 5.6349 final_ppl 280.04
saved tutorial/figures/39_data_curves.png
```

**[run on the Spark]** The paper control reaches training loss `0.0420` while its validation rises from the observed step-100 `6.7997` to `8.7972`. WikiText's validation instead falls from `9.7607` to `5.6349`; its final training loss is `5.6878` and sampled perplexity is `280.04`. There is no observed overfitting turn in that measured WikiText budget. Its exposure is only `0.016922` equivalent epochs, compared with the paper control's `199.028183`. Complete job times were `23.01` and `24.53` seconds, totaling `47.54` seconds for training jobs, far below the assigned GPU budget. CUDA checks add only brief read-only jobs.

**What this run answered, and what it did not.** The question was whether a larger, different corpus removes the paper control's overfitting within the same 1,000-step budget and model. The measurement that answers it is the endpoint table above: the paper control's validation loss rose from `6.7997` at step 100 to `8.7972` while its training loss fell to `0.0420`; WikiText's validation loss fell from `9.7607` to `5.6349`, with training and validation losses close together. That rules out the idea that this model and optimizer overfit at this budget regardless of data. It does not show that WikiText is "better data": the two runs see different exposure (`0.016922` versus `199.028183` equivalent epochs), evaluate different distributions, and use one seed each.

Compare curve direction and train/validation separation. Historical character perplexity uses different units; even matched subword losses evaluate different distributions and cannot isolate a dataset-quality effect.

The generated sample verifies the tokenizer/model/decoder path and illustrates early behavior. It is not a benchmark; retain the declared prompt/settings and printed sample even when awkward or wrong.

**[run on the Spark]** The warmed direct CPU loader supplies `27,366,583` tokens/s; the WikiText training path consumes `102,029` tokens/s, measured over training steps including data delivery, forward, backward and updates. Its `20.073` training seconds exclude periodic evaluation and checkpoint work; complete job wall time includes those and startup. The much larger CPU supply rate indicates preparation is not the obvious bottleneck in this warm configuration. It does not measure cold disk or asynchronous overlap. Chapter 32.9's character-vocabulary preset has different body, batch, context and vocabulary settings, so compare profiling principles rather than treating its throughput as the same workload.

The corpus and early held-out observations are verified. Full-budget pre-training, broader evaluation, multiple seeds and immunity to later overfitting remain **[expected] (unverified)** reader experiments.

## 39.8 Mixing, curriculum, repetition and contamination

> **Mental model — what, why, how**
>
> ```text
> source corpora + token counts -> mixture probabilities -> sampled tokens
>                           -> repeated exposure -> parameter updates
> held-out tasks + overlap checks -----------------------> honest evaluation
> instruction examples -> roles/template/loss mask ------> different objective data
> ```
>
> **Model:** Sampling probabilities determine the model's effective diet, even when the stored corpus never changes.
>
> **Misconception replaced:** A balanced list of source names means balanced training, or repeated tokens equal new information.
>
> **Experiment:** Calculate exposures in a toy mixture, then audit real shard hashes, offsets, EOS markers and exact split overlap. The arithmetic changes no corpus files; the audit reads artifacts and fails if their recorded invariants disagree.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py mix
OMP_NUM_THREADS=4 .venv/bin/python code/data/experiments.py audit
```

**[run on the Spark]**
```text
source tokens [80, 20] mixture probabilities [0.5, 0.5]
sampled tokens [500, 500] equivalent epochs [6.25, 25.0]
paper sampled epochs 459.1156195707
ppl at loss 2 7.38905609893065
mean loss [1.0, 3.0] ppl exp(mean) 7.38905609893065 mean ppl 11.401909375823356
train document offsets, token sums, EOS, shard SHA256 OK
validation document offsets, token sums, EOS, shard SHA256 OK
test document offsets, token sums, EOS, shard SHA256 OK
train/exact-heldout-overlap 0
```

**Data mixing** samples multiple sources by policy. Specify whether “half books, half web” refers to documents, bytes, tokens, batches or loss weight: longer documents otherwise contribute more targets.

Let $q_i$ be the probability of drawing a token from source $i$, let $N$ be total sampled training tokens, and let $D_i$ be unique stored tokens in that source. Its equivalent exposure is

$$E_i=\frac{q_iN}{D_i}.$$

The toy has source sizes `[80,20]`, mixture probabilities `[0.5,0.5]` and total sampled tokens `1000`. Both sources contribute `500` sampled tokens, but their exposures are `6.25` and `25` equivalent epochs. The smaller source receives much more repetition. These are synthetic numbers calculated by the script, not a recommended production mixture.

**Curriculum learning** changes the sampling policy over training, often arranging easier, shorter or more domain-specific examples at different stages. An easy-to-hard order can be useful, but “easy” must have a measurable definition. Short text is not necessarily conceptually easy. A scheduled mixture also interacts with the learning-rate schedule: data encountered while updates are large can have different effects from data encountered near the end. Record the schedule alongside the optimizer settings.

Repetition can help exploit limited data, but does not create independent facts. **[from docs]** Muennighoff et al. find initially useful repetition with diminishing returns as reuse grows; their effective-data model separates unique data from exposure. [Study](https://arxiv.org/html/2305.16264v2).

**Contamination** is evaluation content or revealing related material entering training. Overlapping article windows, duplicate pages, benchmark quotations, answer discussions and transformed copies can inflate measured generalization.

The audit verifies storage and whole-document exact exclusion, not external benchmark cleanliness. For Chapter 42 evaluation, reserve tasks, check relevant paragraph/token spans and inspect near matches. Record removals; do not discard difficult test examples to improve scores.

**Instruction data** changes the unit of supervision. Chapter 24 introduces supervised fine-tuning: examples include roles such as user and assistant, a chat template converts them into a token sequence, and a loss mask specifies which positions contribute to the objective. Plain corpus packing trains next-token prediction over all supplied text. Instruction training may intentionally train only assistant responses. Treating both formats as anonymous strings can teach the wrong role behavior or include prompt tokens in an objective intended only for answers.

Preserve conversation boundaries, source permissions and template identity in the same way that we preserve article and tokenizer identity. Mask padding and any excluded role spans, then verify the actual shifted labels. An EOS or end-of-turn token must mean what the target model expects. A tokenizer alone cannot infer the conversation contract. Chapter 46 connects these records to the Hugging Face ecosystem; Chapter 24 explains the post-training objective.

## 39.9 Troubleshooting and final checks

> **Mental model — what, why, how**
>
> ```text
> symptom -> identify stage -> inspect that stage's input/output contract
>        -> tiny CPU reproduction -> targeted correction -> remeasure
> source / tokenizer / shard identities -----------------> preserved evidence
> ```
>
> **Model:** Find the earliest broken contract before changing downstream training settings.
>
> **Misconception replaced:** Every bad loss is a model bug, or every slow run needs more GPU compute.
>
> **Experiment:** Run CPU-only tests for reconstruction, cleaning, MinHash, shifts and spawned tokenization. They create tiny temporary fixtures, assert content and boundary invariants, and never select CUDA.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/data/test_data.py
```

**[run on the Spark]**
```text
............                                                             [100%]
12 passed in 0.66s
```

| Symptom | Inspect | Explanation and targeted response |
|---|---|---|
| Short dataset name raises `HfUriError` | Preserved acquisition error and canonical repository ID | Use the namespaced repository with a pinned revision; do not change torch |
| Disk grows far beyond compressed download size | Cache plus raw, cleaned and token artifacts | Each representation occupies storage; measure before removing anything and retain provenance |
| Median row length looks implausibly short | Blank rows, headings and article reconstruction | A row is not an article; inspect document-level statistics |
| Language filter rejects useful articles | Label, score and source-specific review sample | Classifiers make errors; tune the policy deliberately and version the result |
| fastText scalar prediction fails with NumPy | Installed wrapper's scalar conversion | Use the tested public batch interface; avoid an unrelated environment downgrade |
| Dedup removes nothing | Shingle definition, candidate count and exact threshold | A curated corpus may have few whole-article near copies; test with synthetic duplicates |
| Shard IDs look like enormous nonsense | Endianness, dtype, tokenizer hash and file length | Headerless bytes need the recorded format; correct the reader rather than retraining |
| Targets are wrong despite valid IDs | Adjacent input/target equality | Fix the shift before interpreting any loss curve |
| Loader benchmark is fast but GPU waits | Cold cache, transfer and full-step profile | CPU supply timing alone does not measure device delivery |
| Extra workers reduce throughput | Startup, sample granularity and process exchange | Pre-tokenized windows may favor the direct loader or fewer workers |
| Validation is suspiciously excellent | Split units and paragraph/benchmark overlaps | Low loss can reflect leakage; exact article hashing is only one check |
| GPU check fails in restricted execution | Host-level preflight under the lock | Distinguish shell visibility from driver failure; do not reinstall a healthy host driver |
| Existing run path is refused | `config.json` and completion records | Preserve the old result and use a new name for a new experiment |
| Timeout leaves partial results | Exit code, metrics and missing completion marker | Partial observations remain useful; do not report completed planned training |

This smoke command runs a small CPU GPT through the actual shard path, writes isolated records and generates text. It tests software execution, not the §39.7 learning result, and refuses existing output directories.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/data/train_shards.py \
  --device cpu --steps 2 --tiny --seconds 30 --out work/chapters/ch39/cpu_smoke
```

**[run on the Spark]**
```text
device cpu parameters 521312 tokens/step 64
step 0 train 9.6935 val 9.6884 ppl 16129.65 seconds 0
step 2 train 9.6934 val 9.6884 ppl 16129.23 seconds 0.06
trained_tokens 128 train_seconds 0.062 train_tokens/s 2066 wall_seconds 0.112
fractional_sampled_epoch 1e-06
sample 'The history of science been inceived component 1977 1977 turningப $ type aimedasury\x1b浜 Microsoft USD FlemingightsГ peninsula� scheduled superst decre triangle Contचचx sheet vul Bolilityighedរx Conserv Wald defenders 166 seasons Antar Constantiniral martial practices Digital pilot profile Anglo discussion intern reactions inclusion nothing begins Outache December citing'
```

### 🔬 Do: an experiment, end to end

**Research move: a prediction with a threshold, checked against an analytic expectation and a seed spread.** The sampling rule fixes the expected count before you run anything; the experiment checks the code against that arithmetic, and three seeds show how far draw noise alone moves the count.

**Hypothesis.** The loader picks every legal window start with equal probability, so a file's share of windows equals its legal starts divided by all legal starts, not one over the number of files. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch39/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/data/loader.py:ShardLoader` on two constructed uint16 shards, lengths 17 and 113, with block length 16. They contain distinct marker IDs, making source membership observable. The extra target token leaves 1 and 97 legal starts. Compare the actual loader against uniform selection of the two file IDs; both draw 10,000 times at each seed 0, 1 and 2. No tokenizer is needed because this experiment concerns integer storage and sampling, not language. Marker repetition permits checking both next-token alignment and read-only mappings. The baseline tests file probabilities only, so it is not a loader throughput comparison.

**Run it** **[run here]** (CPU, under a second; no download). Your output goes to `work/chapters/ch39/mine/`. The tracked files directly under `runs/research/reference/ch39/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch39_shard_sampling.py --out work/chapters/ch39/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch39/`.

```text
legal_starts=1,97 expected_short_fraction=0.010204
seed draws weighted_short uniform_short shifted read_only
0 10000 114 4970 True True
1 10000 85 4997 True True
2 10000 105 5045 True True
```

**[run here]** The same command on a CPU-only x86 laptop reproduced all six counts exactly. With fixed seeds the draws are deterministic across machines, so any difference in your run points at the code or its inputs, not at chance.

**Metric:** the number of the 10,000 windows drawn from the short shard, per policy and seed (divide by 10,000 for the fraction). **Error bar / variance source:** draw noise across seeds 0, 1 and 2. Arithmetic gives its size in advance: under legal-start weighting the expected count is 10,000 × 1/98 ≈ 102.0 with binomial standard deviation √(10,000 × (1/98) × (97/98)) ≈ 10.0; under uniform file choice it is 5,000 with standard deviation 50. **What would change your mind:** if any weighted count falls outside 102 ± 30 (three standard deviations: 72–132), or any uniform count outside 5,000 ± 150, the loader is not using the denominator you think it uses; inspect `ShardLoader`'s cumulative-count lookup before explaining anything else. A failed shift or read-only check also overturns the result. **What this does not show:** that legal-start weighting is the right training policy. Uniform starts are not uniform documents, unique coverage or good data, and constant marker tokens carry no language, so nothing here measures model quality.

Fill this table in your log from `work/chapters/ch39/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Seed | Draws | Weighted short count | Uniform short count | Weighted inside 72–132? | Uniform inside 4,850–5,150? | Shift and read-only checks |
|---:|---:|---:|---:|---|---|---|

Divide each count by 10,000 and set it beside 1/98 = 0.0102. Is the seed-to-seed spread of the weighted counts about the size the binomial standard deviation predicts? The policy difference (about 4,900 windows) is hundreds of times the draw noise: which of the two is your finding, and which is its error bar? Equal-length shards should remove this particular bias.

### 🛠 Build: the artefact

Keep three things in `work/chapters/ch39/`: the driver output in `mine/` (`raw.txt`, `results.json`, `environment.json` and the two generated shard files); an `audit.md` sampling audit with your filled table and an annotated diagram of the two shard files that marks every legal start and the denominator 98; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch39/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch39')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
assert [x['seed'] for x in r['rows']] == [0, 1, 2] and all(x['draws'] == 10000 for x in r['rows'])
assert all(x['shifted'] and not x['writable'] for x in r['rows']), 'shift and read-only checks must pass'
assert 'legal start' in (d / 'audit.md').read_text().lower(), 'audit.md must explain the legal-start denominator'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We tested whether storage partitioning changes example exposure" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 39 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 39 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `audit.md` explains the legal-start denominator. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — the file-selection rule changes which windows the model sees; **why** — the loader's denominator is legal starts (1 and 97), not files (2); **evidence** — your weighted and uniform counts at three seeds, against 102 ± 10 and 5,000 ± 50; **caveat** — two constructed shards of constant markers, no language, no training. Fill the transitions with your own numbers from `work/chapters/ch39/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: derive legal starts as shard length minus block length using a window with one extra target token; draw the cumulative-count lookup. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch39/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We tested whether storage partitioning changes example exposure using the chapter's read-only memory-mapped loader. Two constructed shards supplied one and ninety-seven legal starts for a fixed context length. Across 10,000 draws per seed, legal-start weighting selected the short shard 114, 85 and 105 times. Uniform file selection selected it 4,970, 4,997 and 5,045 times under the corresponding seeds. Shifted targets remained aligned and both mappings remained read-only. These measurements support the claim that uniform file selection would substantially overrepresent this short shard relative to uniform legal starts. They demonstrate a sampling mechanism, not an improvement in language-model quality. Constant marker tokens identify source membership but contain no meaningful linguistic distribution. Random windows also repeat evidence and do not guarantee complete coverage. A follow-up with equal-length shards should remove the file-size imbalance; a document-aware comparison would then test a different definition of balanced exposure while preserving token and boundary accounting explicitly.

Research discussion:

- “Why not sample documents equally?” *That is a different policy. Longer documents then receive fewer opportunities per token unless explicitly reweighted.*
- “What bug could constant markers conceal?” *A shift by two positions could still match repeated markers. A follow-up with unique increasing IDs would test exact offsets separately.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your weighted counts sit near 102. How do you know that is the loader's rule and not a coincidence of these two lengths?” *A good answer changes the design, not the rhetoric: copy the driver, predict the count for a new length pair before running it (equal lengths should give about 5,000 each; a different block length changes every legal-start count), and show the measured counts track length minus block length for each file. A rule that predicts new configurations is evidence; a match on one configuration is only a consistency check.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch39/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch39/mine/environment.json`), result (every arm, with a link to `work/chapters/ch39/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if both predicted counts fall inside the three-standard-deviation bands of the measured means (72–132 and 4,850–5,150), **near** if you had the direction and order of magnitude right but missed a band, **miss** if you predicted that the two policies give similar counts; write the criterion you applied on the same line. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [How can repeated examples distort evaluation?](42_evaluation.md)
- [How should mixture quality affect a compute budget?](../paper/explainers/hoffmann_chinchilla_2203.15556.md)
- [Should a published data mixture be stated per file, per document or per token, so another lab can reproduce it?](49_reproducing_papers.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch39/log.md ABSTRACT=work/chapters/ch39/abstract.md \
  RESULTS=work/chapters/ch39/audit.md RAW=work/chapters/ch39/mine/raw.txt \
  > work/chapters/ch39/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why can more steps on the paper make validation worse? *(They repeatedly optimize limited training evidence; the validation tail also differs in distribution. Falling training loss does not establish generalization.)*
2. Does WikiText's raw-row duplicate count measure duplicated articles? *(No. Blank lines and headings contribute repeated rows; reconstruct and compare the chosen document unit.)*
3. What does a language score above the threshold prove? *(Only that the classifier output meets the recorded rule. It does not certify every sentence or the filter's correctness.)*
4. Why confirm LSH candidates with exact Jaccard? *(A matching sketch band only proposes a pair. Exact set similarity decides whether the recorded removal threshold is met.)*
5. Why store the tokenizer hash in a shard index? *(The binary integers have meaning only under a particular vocabulary and its rules; the hash ties that representation to its tokenizer.)*
6. Which parts of this loader are zero-copy? *(A contiguous memmap slice shares mapped storage, and torch wraps the prepared int64 host array. Stacking, dtype widening, optional pinning and device transfer require separate work.)*
7. Does EOS prevent attention across articles? *(No. EOS is a token. Strict isolation needs a coordinated attention-mask, position and loss policy.)*
8. What does falling WikiText validation loss in this run establish? *(Improvement on its fixed sampled held-out windows during the measured budget, not completed pre-training or immunity to future overfitting.)*

Previous: [Chapter 38: Study guide: how to learn all of this ←](38_study_guide.md)

Next: [Chapter 40: Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4 →](40_numerics_and_mixed_precision.md)
