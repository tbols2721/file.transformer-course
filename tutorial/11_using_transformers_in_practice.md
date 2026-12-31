# Chapter 11: Using Transformers in practice

> **Level:** 201–301.
> **Goal:** Go from "I built one" to "I can use real ones": the three model families and when to use each, Hugging Face, tokenizers and attention masks in practice, inference, fine-tuning, and choosing a model for your hardware.
> **Code:** `code/04_use_pretrained.py`, `code/06_finetune_classifier.py`. Both need `pip install transformers sentencepiece sacremoses` and download ~1 GB of weights on first run. · notebook: [notebooks/nb11_using_transformers_in_practice.ipynb](../notebooks/nb11_using_transformers_in_practice.ipynb)

---

## 11.1 Three families, one architecture

Everything you built in Chapter 9 maps directly onto the three families of models in use today:

| Family | Which part of the paper | Attention mask | Pre-training task | Good at | Examples |
|---|---|---|---|---|---|
| **Encoder–decoder** | the whole thing | encoder: bidirectional; decoder: causal + cross | translation, or "fill in the corrupted spans" | input → output transformations: translation, summarization, speech-to-text | original Transformer, T5, BART, MarianMT, Whisper |
| **Encoder-only** | left half | **bidirectional**: every token sees every token | **masked language modeling**: hide 15% of tokens, predict them | understanding: classification, search/embeddings, named-entity tagging | BERT, RoBERTa, DeBERTa, sentence-transformers, ViT (images) |
| **Decoder-only** | right half, minus cross-attention | **causal** | **next-token prediction** | generation: chat, code, writing, and (at scale) almost everything else | GPT-2/3/4, Llama, Claude, Gemini, Mistral, Qwen |

Rule of thumb today:
- **Embeddings / classification at scale, cheaply** → encoder-only (small, fast).
- **Translation / speech recognition** → encoder–decoder.
- **Anything open-ended, or "I want to just describe the task in English"** → decoder-only LLM.

---

### 🧠 Think: the question behind this chapter

Real systems never classify one sentence at a time: they stack many into a *batch* (Chapter 9), and every sentence shorter than the longest gets padded with filler tokens. So here is a question every deployed model has to answer: **can putting a sentence in a batch change the model's answer for that sentence?** Since [Devlin and colleagues' BERT](../paper/explainers/devlin_bert_1810.04805.md) (2018), the standard way to reuse a pretrained model is through a tokenizer that returns, besides the token IDs, an `attention_mask` that marks the padding. The promise of that interface is that padding is invisible. Lab Step 8 built the same mask; this chapter checks the promise.

Picture "good film" classified alone, then classified again in a batch next to "a much longer film review", so it gets padded. With the attention mask passed, does its positive-class probability change exactly zero, by a tiny amount (below 0.001) or by a large amount? And if the mask is left out?

Prediction: ____ (write it in your log before continuing)

## 11.2 The Hugging Face ecosystem

| Library | What it does |
|---|---|
| `transformers` | model architectures + pretrained weights for thousands of models |
| `tokenizers` | fast tokenizers (BPE, WordPiece, Unigram) |
| `datasets` | download and process datasets |
| Hugging Face **Hub** (huggingface.co) | where models and datasets are hosted, each with a "model card" |

```bash
pip install transformers sentencepiece sacremoses
```
Weights download automatically on first use and are cached in `~/.cache/huggingface/`.

### The fastest way in: `pipeline`
```python
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
clf("I loved this tutorial!")           # [{'label': 'POSITIVE', 'score': 0.9998...}]

fill = pipeline("fill-mask", model="distilbert-base-uncased")
fill("Paris is the [MASK] of France.")  # top answer: 'capital' (0.98)
```
`pipeline` hides tokenization, the model, and post-processing. Great for quick results. The rest of this chapter opens the hood. (The library changes quickly: in `transformers` 5.x some task names, such as `"translation"`, were removed from `pipeline`. The explicit tokenize → model → decode pattern below works everywhere.)

---

## 11.3 The three-step pattern: tokenize → model → decode

Every Hugging Face model follows the same pattern you used in the lab:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-de").eval()

batch = tok(["The cat sat on the mat.", "Attention is all you need."],
            return_tensors="pt", padding=True)
print(batch.keys())          # input_ids, attention_mask
out = model.generate(**batch, num_beams=4)
print(tok.batch_decode(out, skip_special_tokens=True))
```

### What the tokenizer returns
- **`input_ids`**: token IDs, shape (B, T), padded to the longest sentence. Same as `src` in the lab.
- **`attention_mask`**: 1 for real tokens, 0 for padding. This is **exactly the padding mask** from Chapter 6.5 / lab Step 8 (`make_src_mask`). The library turns it into the −∞ mask internally. That sentence is a claim about someone else's code, and it is the claim the 🧠 question puts to the test: if the library got it wrong, padding would leak into short sentences and batching would change answers. The 🔬 experiment at the end of this chapter measures it, with a mask-off arm that shows what a leak would look like. Chapter 14.2 and 14.5–14.7 explain the `</w>`, `Ġ`, `▁` and `##` markers you'll see in token lists, and why you must use the model's own tokenizer.

```python
tok.convert_ids_to_tokens(batch.input_ids[0])
# ['▁The', '▁cat', '▁sat', '▁on', '▁the', '▁mat', '.', '</s>']    ← subword tokens (▁ marks a word start)
```

### `Auto*` classes
`AutoTokenizer` and `AutoModel…` read the model's config and build the right architecture. The suffix picks the **head** on top:

| Class | Head | Output |
|---|---|---|
| `AutoModel` | none | hidden states (B, T, d): contextual embeddings |
| `AutoModelForSeq2SeqLM` | LM head on a decoder | logits over vocab; has `.generate()` |
| `AutoModelForCausalLM` | LM head, decoder-only | logits over vocab; has `.generate()` |
| `AutoModelForMaskedLM` | LM head, encoder-only | logits for masked positions |
| `AutoModelForSequenceClassification` | small classifier on one summary token (the first token for BERT-style models; GPT-style models use the last non-pad token) | logits (B, num_labels) |

---

## 11.4 Walkthrough: `code/04_use_pretrained.py`

```bash
python code/04_use_pretrained.py
```

### Part 1: Encoder–decoder: the paper's own task
```
layers enc/dec=6/6  d_model=512  heads=8  d_ff=2048  vocab=58101  -> essentially the paper's base config
subword tokens of sentence 3: ['▁The', '▁agreement', '▁on', '▁the', '▁European', '▁Economic', '▁Area', ...]
  EN: The cat sat on the mat.
  DE: Die Katze saß auf der Matte.
  EN: Attention is all you need.
  DE: Achtung ist alles, was du brauchst.
  EN: The agreement on the European Economic Area was signed in August 1992.
  DE: Das Abkommen über den Europäischen Wirtschaftsraum wurde im August 1992 unterzeichnet.
```
MarianMT has **6+6 layers, d_model 512, 8 heads, d_ff 2048**: the shape of the paper's base Transformer, trained on public translation data. It's not *byte-for-byte* the paper's model, though. It uses a SiLU activation instead of ReLU, adds a bias to the output logits, lays out its sinusoidal encodings differently (all sines, then all cosines), and starts decoding with its pad token. You'd have to match those details before loading its weights into your Chapter 9 code. (Note the literal "Achtung ist alles…": "attention" as in "Achtung!", a nice reminder that models translate statistics, not intent.)

### Part 2: Encoder-only: fill in the blank
```
Paris is the [MASK] of France, and Berlin is the capital of Germany.
       capital  0.997
    birthplace  0.001
```
The encoder sees **both sides** of `[MASK]` (no causal mask), so the right-hand context ("Berlin is the capital of Germany") helps.

### Part 3: Decoder-only: next-token prediction, by hand
```
prompt: 'The Transformer is a neural network architecture that'
most likely next tokens:
           ' is'  0.079
          ' can'  0.072
       ' allows'  0.048
attention tensors: 12 layers x (1, 12, 9, 9) (B, heads, T, T)
upper triangle of layer-0 head-0 is all zero (causal mask): True
```
GPT-2 has 12 layers × 12 heads. Its attention maps are lower-triangular, exactly as your `make_tgt_mask` produces. (Chapter 20 builds a full interpretability toolkit on this `output_attentions` call: head detectors, the logit lens, ablations, probes.) Then the script writes the **generation loop by hand** with a KV cache (Chapter 10.8):
```python
gen, past = ids, None
for _ in range(25):
    o = model(gen[:, -1:] if past is not None else gen, past_key_values=past, use_cache=True)
    past = o.past_key_values                       # cached K,V of earlier tokens
    nxt = o.logits[:, -1].argmax(-1, keepdim=True)  # greedy
    gen = torch.cat([gen, nxt], dim=1)
```
That's your lab's `greedy_decode`, plus caching. `model.generate(...)` is a polished version of this loop with beam search and sampling options.

---

## 11.5 Fine-tuning: adapting a pretrained model to your task

**Pre-training** is the expensive part: learning language in general from billions of words. **Fine-tuning** is cheap: continue training on a small labelled dataset for your specific task. Because the model already understands language, a few hundred to a few thousand examples often suffice. The 24-example run below demonstrates the mechanics; its tiny test set does not establish robust generalization. Use separate train/validation/test data and multiple seeds for a quality claim.

`code/06_finetune_classifier.py` fine-tunes DistilBERT (a 6-layer BERT) for sentiment with a plain PyTorch loop:

```python
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

for epoch in range(6):
    for batch_texts, batch_labels in batches:
        enc = tok(batch_texts, padding=True, return_tensors="pt")
        out = model(**enc, labels=batch_labels)      # HF computes the cross-entropy for you
        opt.zero_grad(); out.loss.backward(); opt.step()
```
Same four-step loop as always. Output:
```
Before fine-tuning, P(positive): ['0.49', '0.48', '0.49', '0.50'] (the head is random)
epoch 0  loss 0.683
...
epoch 5  loss 0.059
After fine-tuning:
  0.96  POSITIVE  What a lovely, charming little film
  0.04  negative  The battery died within an hour, very annoying
  0.96  POSITIVE  Our waiter was kind and the dessert was excellent
  0.04  negative  I regret buying this, total rubbish
```
None of the test sentences appeared in training ("battery," "waiter," "regret" were never seen with labels). The pretrained encoder's understanding of language transfers. Read that as a researcher would: the question is whether pretraining transfers to a task the head saw only 24 examples of, and the evidence is four held-out sentences moving from about 0.49 to 0.96 or 0.04. That rules out "the new head only memorized its 24 examples" *for these four sentences*; with one run and four items it cannot say how often the classifier is right (Check yourself 4, and Chapter 42 on how many test items a claim needs).

**The load report** printed at startup is worth understanding: `classifier.weight | MISSING` means a **new, randomly initialized** head was created for our 2 classes; `vocab_projector… | UNEXPECTED` means the pre-training head (for masked-word prediction) was discarded.

**Fine-tuning tips:**
- Use a **small learning rate** (1e-5 to 5e-5). You're nudging, not retraining.
- 2–5 epochs is typical. Watch validation loss for overfitting.
- For large models, **parameter-efficient fine-tuning** (LoRA, via the `peft` library) trains small low-rank adapter matrices instead of all weights. The LoRA paper reports 10,000× fewer trainable parameters and 3× less GPU memory than full fine-tuning for GPT-3 175B (gradients and optimizer state shrink; the frozen weights and activations still need memory). Chapter 17.9–17.10 derives LoRA and implements it from scratch on this same classifier (1.10% trainable parameters, identical outputs after merging).
- `transformers.Trainer` wraps the loop with evaluation, checkpointing, mixed precision and multi-GPU support.

---

## 11.6 Prompting decoder-only LLMs (no training at all)

Large decoder-only models can perform new tasks from instructions and examples in the prompt alone (**in-context learning**), with no weight updates:
```
Translate English to German.
English: The cat sat on the mat.   German: Die Katze saß auf der Matte.
English: I like apples.            German:
```
The model just continues the text, which is the same next-token prediction as your tiny GPT, at a vastly larger scale. Chat models (Claude, ChatGPT, …) are decoder-only Transformers further fine-tuned to follow instructions and trained with human/AI feedback. Behind every API call is the generation loop from Chapter 10.8.

[Chapter 35 §§35.7](35_reasoning_agents_rag_moe.md#357-retrieval-augmented-generation-a-memory-you-can-read)–35.10 goes beyond prompting: retrieval, chain of thought, self-consistency and tool use.

Concepts that map straight onto what you've learned:
- **Tokens** (billing and limits are in tokens): BPE subwords, Chapter 5.2.
- **Context window** (e.g. 200K tokens): the maximum sequence length $n$ attention runs over; cost grows with $n^2$ in naive attention (Chapter 8.13).
- **Temperature / top-p** parameters: sampling, Chapter 10.8.
- **Latency per output token**: one decoder forward pass per token, with a KV cache.

---

## 11.7 Choosing and running a model on your hardware

**Memory to hold the weights** ≈ parameters × bytes per parameter:

| Precision | Bytes/param | 125M (GPT-2 small) | 7B | 70B |
|---|---|---|---|---|
| float32 | 4 | 0.5 GB | 28 GB | 280 GB |
| bfloat16 / float16 | 2 | 0.25 GB | 14 GB | 140 GB |
| int8 | 1 | 0.13 GB | 7 GB | 70 GB |
| int4 | 0.5 | 0.06 GB | 3.5 GB | 35 GB |

Add room for the KV cache (grows with context length × layers × $d_\text{model}$) and activations. **Training** needs roughly 4–8× more than inference: gradients plus Adam's two moment estimates per parameter.

Practical tips:
- Move model and data to the GPU: `model.to("cuda")`, `batch = {k: v.to("cuda") for k, v in batch.items()}`.
- Load in half precision: `from_pretrained(name, dtype=torch.bfloat16)` (older versions call this argument `torch_dtype`).
- Always `model.eval()` and `torch.no_grad()` for inference.
- Read the **model card** on the Hub: intended use, license, training data, context length, prompt format.

For serving, see Chapter 33.3–33.5.


---

### 🔬 Do: an experiment, end to end

**Research move: an invariance test with a positive control, repeated across seeds.** An invariance claim ("padding does not change the answer") is easy to "confirm" with a test that cannot see anything. So the design includes an arm where the effect *must* appear (the mask switched off), and it repeats everything over three random initializations so a lucky seed cannot carry the result.

- **Hypothesis.** Right padding is inert only when masked: with the attention mask, batching "good film" next to a longer sentence leaves its probability unchanged; without the mask, the padded positions leak in and the probability moves.
- **Prediction.** You wrote it in the 🧠 block; do not change it now. Also write your tolerance: below what change will you call the masked arm "unchanged"?
- **Design.** Run the unchanged `predict()` definition from `code/06_finetune_classifier.py` with an explicitly local fixture (a small stand-in model built inside the test, so nothing is downloaded): an untrained DistilBERT classifier, two layers, width 16, two heads, float64, dropout disabled. Its fixed word-ID tokenizer adds a leading token and right padding; it is not the pretrained tokenizer. Three arms per seed: "good film" alone (the baseline), in a masked batch with "a much longer film review", and in the same batch with every mask entry set to one (the positive control). Only masking changes between the two batch arms. The driver loads the original function without executing the file's download or training statements.
- **Metric.** The absolute change in the positive-class probability of "good film" relative to the solo run (`masked_delta`, `unmasked_delta`).
- **Variance source.** Seeds 0, 1 and 2 repeat the random initialization; report the range of each delta across seeds, not one value.

From the repository root (CPU; no downloads; about 3 seconds). The `mine/` folder keeps your run apart from the author's reference files, which sit directly in `runs/research/reference/ch11/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch11_padding.py --out work/chapters/ch11/mine
```

Fill this table from *your* output before reading the reference:

| seed | solo_p | masked_delta | unmasked_delta | within my tolerance? |
| --- | --- | --- | --- | --- |
| 0 | | | | |
| 1 | | | | |
| 2 | | | | |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch11/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch11; smoke=False
seed | solo_p | masked_delta | unmasked_delta
0 | 0.499381 | 0 | 4.93452e-06
1 | 0.496698 | 0 | 7.84667e-06
2 | 0.498153 | 0 | 9.38963e-06
```

**Analysis.** The unmasked effect is small: why is it still a useful positive control? (Hint: an untrained model's probabilities all sit near 0.5, so *every* change is small; compare the unmasked delta with the masked one, not with 1.) Distinguish numerical invariance from sentiment correctness.

**What would change your mind.** If masked padding changes the probability above your tolerance on any seed, the hypothesis is wrong for this interface; inspect position IDs, evaluation mode and padding side before blaming pretraining. If the unmasked control never changes anything, the test lacks sensitivity and a zero in the masked arm means nothing.

**What this does not show.** The fixture is an untrained two-layer model with a toy tokenizer, so the result says nothing about sentiment accuracy, pretrained representations or fine-tuning, and nothing about *left* padding (which shifts position IDs) or about decoder-only models, which pool the last non-pad token instead of the first.

### 🛠 Build: the artefact

Keep a padding-invariance regression table and a fixture-versus-pretrained scope note under `work/chapters/ch11/mine/`: the driver writes `raw.txt`, `results.json` and `environment.json` (with source hashes) there. Write `results.md` yourself: your filled table, then a scope note of three or four sentences saying what the fixture can and cannot tell you about a *pretrained* model. Add your `abstract.md` in the same folder and your log at `work/chapters/ch11/log.md`. Compare with the author's reference files directly in `runs/research/reference/ch11/`; do not copy them.

**Done when** this prints `ok`: every seed in your own run passes masked invariance within `1e-12` while the unmasked positive control changes the probability, your `results.md` contains a scope note that mentions the pretrained model, your abstract exists, and your log holds a scored prediction (the last `grep` rejects the unedited template line). On a fresh clone `work/chapters/ch11/mine/` does not exist, so it fails.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch11/mine/results.json')); assert [x['seed'] for x in r] == [0, 1, 2] and all(x['masked_delta'] < 1e-12 < x['unmasked_delta'] for x in r)" \
  && grep -qi "pretrained" work/chapters/ch11/mine/results.md \
  && test -s work/chapters/ch11/mine/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch11/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "does batching change the answer?" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "With the attention mask, batching a short sentence next to a long one changed its probability by ____; without the mask, by ____."
- *Why (40 s):* "Padding adds positions the short sentence never had. The mask ____ those positions before attention normalizes its weights, so ____. Without it, the first token's summary ____."
- *Evidence (40 s):* "Across seeds 0, 1 and 2: masked deltas ____, unmasked deltas ____ to ____."
- *Caveat (20 s):* "An untrained fixture tests an interface, not language understanding, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw the short sentence alone and padded inside a batch; mark which keys its first token may read in each arm, and where the mask's zeros become $-\infty$. Revisit it tomorrow and next week; `code/research/anki_export.py` turns it into a flashcard (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own in `work/chapters/ch11/mine/abstract.md` from *your* numbers first, then compare with the author's model abstract (also in `runs/research/reference/ch11/abstract.md`):

> We tested whether batching preserves predictions in the tutorial’s classification interface. The original predict function was executed with a local untrained DistilBERT fixture using two layers, width 16, two attention heads and float64 CPU arithmetic. Across three initialization seeds, masked right padding produced zero measured change in the positive-class probability of the short input. Treating padded positions as valid keys changed that probability by 4.93452e-06 to 9.38963e-06. The unmasked arm provides a positive control showing that this fixture can detect padding effects. These results support a narrow invariance claim for the tested inputs and configuration. They provide no evidence about sentiment accuracy, pretrained representations or fine-tuning gains. The small effect is expected to depend on initialization and input length. A subsequent regression should use the deployed tokenizer and checkpoint, test realistic length differences, and retain the same paired control before extending the claim to production inference. Deployment still needs validation.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"You tested right padding on an encoder. A colleague batches prompts for a decoder-only chat model with left padding. Does your result protect them?"* Answer aloud before reading on. *(A good answer says no, and says why: left padding shifts every real token's position, so the position embeddings change even with a perfect mask, and a decoder-only classifier pools a different token. The result transfers only to the configuration tested; the colleague needs the same paired test, with the same unmasked control, on their own model, padding side and pooling.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- “Why use random weights when this chapter is about pretrained models?” *The mask contract can be isolated without downloads; task quality needs a separate pretrained evaluation.*
- “What breaks the invariance claim?” *Left padding can change positions; training-mode dropout can change outputs even with a correct mask.*

### 📓 Act: the researcher's log

Create `work/chapters/ch11/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 11, using Transformers in practice
Date (include timezone):
Question:    Does batching "good film" with a longer sentence change its predicted probability, with and without the attention mask?
Prediction:  (🧠) masked: exactly zero / tiny / large: __ ; unmasked: exactly zero / tiny / large: __ ; my tolerance: __
Setup:       code/research/experiments/ch11_padding.py --out work/chapters/ch11/mine; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; untrained 2-layer DistilBERT fixture, float64
Result:      masked deltas __, __, __; unmasked deltas __, __, __ (reference: 0, 0, 0; 4.93452e-06 to 9.38963e-06)
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output. Replace the template line with one word and a reason: "hit" if you said *exactly zero* masked and *nonzero* unmasked; "near" if the masked half was right but you expected the unmasked change to be large (it is about 1e-5 here, because an untrained model's outputs barely depend on anything); "miss" if you expected the masked arm to change. Keep the decision record and any protocol amendments. At the monthly [mentor review](../MENTOR.md), use this entry as evidence for your five-skill self-score.

**Open questions this chapter leaves** (pick one for "Next"):

- How do tokenizer IDs become a contract between a checkpoint and its tokenizer? ([Chapter 14](14_tokenization_from_scratch.md))
- How should a four-sentence test set limit a transfer-learning claim, and how many items would a real one need? ([Chapter 42](42_evaluation.md))
- Does the same invariance hold for batched generation with a KV cache and left padding? ([Chapter 46](46_huggingface_ecosystem.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch11/log.md ABSTRACT=work/chapters/ch11/mine/abstract.md \
  RESULTS=work/chapters/ch11/mine/results.md RAW=work/chapters/ch11/mine/raw.txt > work/chapters/ch11/mine/critique_prompt.txt
```

Read the critique, wait at least an hour, then save it (with the model and date) under "Critique received" and write three lines under "My response": **agree** / **disagree, with evidence** / **next step**. Then make the highest-leverage revision.

## ✅ Check yourself

1. Which family would you choose for (a) spam classification of 10M emails/day, (b) speech-to-text, (c) a coding assistant? *(encoder-only; encoder–decoder; decoder-only)*
2. What does `attention_mask` in a tokenizer's output correspond to in your lab code? *(`make_src_mask`, the padding mask)*
3. Why does BERT see both sides of a word but GPT doesn't? *(bidirectional vs causal mask; different pre-training objectives)*
4. Why does fine-tuning with 24 examples work at all? *(Pre-training already maps sentences to representations in which sentiment is nearly separable, so the new head only has to find that direction and the encoder only needs small nudges. Four test sentences show the mechanics, not robust accuracy.)*
5. How much memory do the weights of a 13B-parameter model need in bf16? *(~26 GB)*

## Sources

All URLs were opened on 2026-12-08. The repository has `transformers` 5.27.0, `tokenizers` 0.23.3 and `datasets` 5.2.0 installed; the Hugging Face pages opened describe the current release. The recorded outputs of `code/04_use_pretrained.py` and `code/06_finetune_classifier.py` are the repository's own and are not sourced here. The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_11_practice.md` (local/historical artifact omitted).

**Primary sources**

1. J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding”, 2018, <https://arxiv.org/abs/1810.04805> (“we mask 15% of all WordPiece tokens”; bidirectional; the `[CLS]` token in front of every input; fine-tuning with learning rates 5e-5 to 2e-5 for 2 to 4 epochs; §11.1, 🧠, §11.3, §11.5). Accessed 2026-12-08.
2. A. Vaswani and 7 co-authors, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (the encoder–decoder and its base configuration, 6 + 6 layers, 512, 8 heads, 2048; §11.1, §11.4). Accessed 2026-12-08.
3. Hugging Face, *Transformers documentation*. [Glossary: attention mask](https://huggingface.co/docs/transformers/glossary): “1 indicates a value that should be attended to, while 0 indicates a padded value” (§11.3). [Installation](https://huggingface.co/docs/transformers/installation): the default cache `~/.cache/huggingface/hub` (§11.2). [Pipelines](https://huggingface.co/docs/transformers/main_classes/pipelines): the `"sentiment-analysis"` and `"fill-mask"` task names (§11.2). [Models](https://huggingface.co/docs/transformers/main_classes/model): the `dtype` argument of `from_pretrained`, formerly `torch_dtype` (§11.7). [BERT](https://huggingface.co/docs/transformers/model_doc/bert): the pooled output is the “last layer hidden-state of the first token of the sequence (classification token)” (§11.3). [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer): “feature-complete training … distributed training on multiple GPUs/TPUs, mixed precision” (§11.5). [Text generation](https://huggingface.co/docs/transformers/main_classes/text_generation): `generate` covers greedy, beam-search and sampling decoding (§11.4). Accessed 2026-12-08.
4. Hugging Face, *transformers* source and release notes on GitHub. [`MIGRATION_GUIDE_V5.md`](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md): `Text2TextGenerationPipeline`, “including its related `SummarizationPipeline` and `TranslationPipeline`, were deprecated and will now be removed” (§11.2). [`modeling_gpt2.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py): `GPT2ForSequenceClassification` “uses the last token … it finds the last token that is not a padding token in each row” (§11.3). [`modeling_marian.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/marian/modeling_marian.py): sinusoidal features “are not interleaved. The cos features are in the 2nd half of the vector”; `final_logits_bias` (§11.4). [`activations.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/activations.py): `"swish"` maps to `nn.SiLU` (§11.4). Accessed 2026-12-08.
5. Hugging Face Hub, model files. [`Helsinki-NLP/opus-mt-en-de` config](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/main/config.json): 6 encoder and 6 decoder layers, `d_model` 512, 8 heads, FFN 2048, vocabulary 58101, activation `swish`, `decoder_start_token_id` 58100 equal to `pad_token_id` (§11.4). [`openai-community/gpt2` config](https://huggingface.co/openai-community/gpt2/blob/main/config.json): 12 layers, 12 heads (§11.4). [`distilbert/distilbert-base-uncased` config](https://huggingface.co/distilbert/distilbert-base-uncased/blob/main/config.json): 6 layers (§11.5). Accessed 2026-12-08.
6. V. Sanh, L. Debut, J. Chaumond and T. Wolf, “DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter”, 2019, <https://arxiv.org/abs/1910.01108> (“the number of layers is reduced by a factor of 2”; §11.5). Accessed 2026-12-08.
7. E. J. Hu and 7 co-authors, “LoRA: Low-Rank Adaptation of Large Language Models”, 2021, <https://arxiv.org/abs/2106.09685> (“reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times” for GPT-3 175B; §11.5), and Hugging Face, [*PEFT documentation*](https://huggingface.co/docs/peft/index) (§11.5). Accessed 2026-12-08.
8. The model papers behind the table in §11.1: C. Raffel and 8 co-authors, “Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer” (T5), *JMLR* 21, 2020, <https://arxiv.org/abs/1910.10683> (encoder–decoder, span corruption); M. Lewis and 7 co-authors, “BART”, 2019, <https://arxiv.org/abs/1910.13461> (a denoising sequence-to-sequence model); A. Radford and 5 co-authors, “Robust Speech Recognition via Large-Scale Weak Supervision” (Whisper), 2022, <https://arxiv.org/abs/2212.04356> (an encoder–decoder Transformer); A. Dosovitskiy and 11 co-authors, “An Image is Worth 16x16 Words” (ViT), 2020, <https://arxiv.org/abs/2010.11929> (a standard Transformer encoder); A. Radford and 5 co-authors, “Language Models are Unsupervised Multitask Learners” (GPT-2), 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>; T. B. Brown and 30 co-authors, “Language Models are Few-Shot Learners” (GPT-3), 2020, <https://arxiv.org/abs/2005.14165> (few-shot learning from the prompt; §11.6); OpenAI, “GPT-4 Technical Report”, 2023, <https://arxiv.org/abs/2303.08774> (“a Transformer-style model pre-trained to predict the next token”); H. Touvron and 13 co-authors, “LLaMA”, 2023, <https://arxiv.org/abs/2302.13971>; Gemini Team, “Gemini: A Family of Highly Capable Multimodal Models”, 2023, <https://arxiv.org/abs/2312.11805> (“build on top of Transformer decoders”); A. Q. Jiang and 17 co-authors, “Mistral 7B”, 2023, <https://arxiv.org/abs/2310.06825>. Accessed 2026-12-08.
9. L. Ouyang and 19 co-authors, “Training language models to follow instructions with human feedback”, 2022, <https://arxiv.org/abs/2203.02155>, and Anthropic, *Claude documentation: Glossary*, <https://platform.claude.com/docs/en/about-claude/glossary> (“autoregressive language models (such as Claude's underlying model) are pretrained to predict the next word”; “fine-tuned and trained using RLHF”; §11.6). Accessed 2026-12-08.

**Secondary sources to expand with**

- Hugging Face, *LLM Course*, <https://huggingface.co/learn/llm-course/chapter1/1>: the same tokenize, model, decode pattern, then fine-tuning and the Hub, chapter by chapter.
- J. Yang and 7 co-authors, “Harnessing the Power of LLMs in Practice: A Survey on ChatGPT and Beyond”, 2023, <https://arxiv.org/abs/2304.13712>: when to choose encoder-only, encoder–decoder or decoder-only models, with a family tree.
- D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: textbook chapters on masked language models, fine-tuning and prompting.
- Stanford CS224N, *Natural Language Processing with Deep Learning*, <https://web.stanford.edu/class/cs224n/>: lectures on pretraining and the three model families.

**Unverified claims**

- Claude as a “decoder-only Transformer” (§11.1, §11.6): Anthropic's glossary confirms an autoregressive next-word model fine-tuned with RLHF; the page does not use the word Transformer. Qwen, RoBERTa, DeBERTa, MarianMT's own paper and sentence-transformers in the table of §11.1 were not opened.
- “Since BERT (2018), the standard way to reuse a pretrained model is through a tokenizer that returns an `attention_mask`” (🧠): the interface is Hugging Face's, confirmed in its glossary; the history as stated was not sourced.
- “Training needs roughly 4–8× more than inference” and the KV-cache size rule (§11.7): rules of thumb; no source was opened. The memory table itself is arithmetic (parameters × bytes).
- “A few hundred to a few thousand examples often suffice” and “2–5 epochs is typical” (§11.5): BERT's own recipe is 2 to 4 epochs on its tasks; the general statements were not sourced.
- “125M” for GPT-2 small (§11.7): rounded; the GPT-2 paper's table lists the smallest model as 117M, and the count from the Hub configuration is about 124M (not recomputed here).
- “Context window (e.g. 200K tokens)” (§11.6): an example value; not checked against a model's documentation.

Next: [Chapter 12: After the paper: how the Transformer evolved →](12_after_the_paper.md)
