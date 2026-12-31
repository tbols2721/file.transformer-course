# Chapter 13: Exercises, glossary, references

> **Level:** 101–401 (each exercise is marked 🟢/🟡/🔴). Assumes Chapters 2–12; each exercise names the chapters it draws on.
> **Goal:** Check and consolidate Part I: solve 20 exercises by hand and in code, look up any term in the glossary, and know which primary sources to read next.
> **Code:** no new script; the exercises use `code/transformer.py`, `code/07_modern_blocks.py` and your Chapter 9 lab code.

---

## 13.1 Exercises

Levels: 🟢 basic · 🟡 intermediate · 🔴 advanced. Hints and answers are in the collapsible blocks. Try first!

### 🧠 Think: the question behind this chapter

How do you turn a proof into an experiment that could catch a bug? Exercise 5 below asks you to *prove* that, with the causal mask, the output at position $i$ cannot depend on anything at a later position. [Vaswani and colleagues](../paper/explainers/attention_is_all_you_need_1706.03762.md) (§3.2.3) needed that property so the decoder could train on every position at once while each one still sees only earlier tokens. An RNN got that ordering for free, because it reads tokens one after another; a parallel decoder has to enforce it, and a plausible-looking loss does not show that it does (Chapter 9, challenge 1: without the mask the loss falls *faster*). A proof says what *should* happen; only a measurement says what your code *does*.

Take six positions, and add 10 to every number in the values of the last three. Predict two things. (1) With the causal mask, by how much do the first three outputs change: exactly 0, a tiny amount, or a lot? (2) Without the mask, is the largest change in the first three outputs below 10, exactly 10, or above 10?

Prediction: ____ (write it in your log before continuing)

### Math (Chapters 2, 8)

**1 🟢** Compute $\text{softmax}([1, 2, 3])$ by hand (use $e\approx2.718$, $e^2\approx7.389$, $e^3\approx20.09$).
<details><summary>Answer</summary>Sum = 30.19 → [0.090, 0.245, 0.665].</details>

**2 🟢** $Q$ is $10\times64$, $K$ is $12\times64$, $V$ is $12\times32$. Give the shapes of $QK^\top$, the attention weights, and the output.
<details><summary>Answer</summary>10×12, 10×12, 10×32.</details>

**3 🟡** Show that $\text{softmax}(s + c\mathbf 1) = \text{softmax}(s)$ for any constant $c$. Why does code subtract $\max(s)$?
<details><summary>Answer</summary>$e^{s_i+c}/\sum_j e^{s_j+c}$; the $e^c$ cancels. Subtracting the max makes the largest exponent $e^0=1$, so nothing overflows.</details>

**4 🟡** If $q, k\in\mathbb R^{d}$ have i.i.d. entries with mean 0 and variance $\sigma^2$ (not 1), what should we divide $q\cdot k$ by to get unit variance?
<details><summary>Answer</summary>$\operatorname{Var}(q\cdot k)=d\sigma^4$, so divide by $\sigma^2\sqrt d$.</details>

**5 🟡** Prove that for the causal mask, the attention output at position $i$ is unaffected by inputs at positions $j>i$ (in a single layer). Then argue it holds for a stack of layers.
<details><summary>Hint</summary>Weights $A_{ij}=0$ for $j>i$, so output $i$ is a function of $v_1..v_i$, which depend only on inputs $1..i$. Induct over layers. FFN, residual and LayerNorm are per-position.</details>

Exercise 5 is the 🧠 question's proof. The 🔬 experiment at the end of this chapter is its measurement: the same claim, tested on random inputs with a control that shows the test could have failed. Do the proof first; then see whether the numbers agree with it.

**6 🔴** Derive $dS = A\odot(dA - \operatorname{rowsum}(dA\odot A))$ from the softmax Jacobian. Then verify by running `pytest code/ -k backward`.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**7 🔴** Show that the sinusoidal $PE_{pos}$ vectors all have the same norm. What is it?
<details><summary>Answer</summary>Each (sin, cos) pair has norm 1, so $\|PE_{pos}\|^2 = d/2$, giving $\sqrt{d/2}$ = 16 for $d=512$.</details>

**8 🔴** For a decoder-only model with $L=32$, $d=4096$, SwiGLU $d_\text{ff}=11008$, vocab 32,000, untied embeddings, no biases, RMSNorm: count the parameters. (This is Llama-7B's shape.)
<details><summary>Answer</summary>Per layer: attention $4d^2$ = 67.1M; SwiGLU $3\,d\,d_\text{ff}$ = 135.3M; 2 norms $2d$. ×32 = 6.48B. Embedding + output $2Vd$ = 262M. Total ≈ **6.74B**.</details>

### Concepts (Chapters 5–7)

**9 🟢** Name the three kinds of attention in the original Transformer and where each one's Q, K, V come from.

**10 🟢** Why does the paper multiply embeddings by $\sqrt{d_\text{model}}$?

**11 🟡** The paper's base and big models both have $d_k=64$. What changes between them in the attention, and why keep $d_k$ fixed?
<details><summary>Answer</summary>$d_\text{model}$ 512→1024 and $h$ 8→16. Keeping $d_k=64$ means more heads of the same size. Table 3 (B) shows small $d_k$ hurts.</details>

**12 🟡** In Table 3 (A), why does 1 head use $d_k=512$ while 32 heads use $d_k=16$?
<details><summary>Answer</summary>To keep total computation constant: $h\cdot d_k = 512$.</details>

**13 🟡** Explain why an encoder-only model like BERT can't easily generate text left to right.

### Coding (Chapters 4, 9, 10)

**14 🟢** Run `python -m pytest code/ -q`. All tests should pass. Pick three tests and explain what property each one checks.

**15 🟡** Add a `return_attention=True` option to your lab model that returns every layer's attention weights, and plot one head with `matplotlib.pyplot.imshow`.

**16 🟡** Implement **beam search** for your lab model. Compare with `beam_search` in `code/transformer.py`.

**17 🟡** Implement a **KV cache** for the decoder's self-attention in your lab model and confirm greedy outputs are identical with and without it. Measure the speedup at length 200.

**18 🔴** Convert your lab model into a decoder-only GPT with pre-norm, RMSNorm, SwiGLU and RoPE (use `code/07_modern_blocks.py` as a reference). Train it on `paper/attention_is_all_you_need.txt` and compare validation loss with `code/03_train_tiny_gpt.py` at equal parameter count.

**19 🔴** Train the full-size base model on a real translation dataset (Chapter 10.11) on a GPU. Report BLEU with `sacrebleu`.

### Experiments (Chapter 9 challenges, repeated here)

**20 🟡** Remove, one at a time: the causal mask, positional encodings, the $\sqrt{d_k}$ scaling, the residual connections, LayerNorm. For each, predict what happens before running the reversal task, then explain what you observe. This is the research loop in miniature: write each prediction in your log as a `Prediction:` line *before* the run, keep the seed fixed so the only difference between runs is the part you removed (an **ablation**, like the paper's Table 3), and treat the gap between prediction and result as the thing to study. An ablation that changes nothing is a result too; write it down.

---

### 🔬 Do: an experiment, end to end

Chapter 6's 🔬 checked the mask on one hand-made example. One example, however carefully chosen, can pass by luck: maybe its numbers happened to hide a leak.

**Research move: replicate a hand-checked result on fresh random inputs, with a positive control and a derived bound.** Move from one worked example to several random ones (seeds), keep a mask-off arm that must show the effect, and before running derive the largest effect the mask-off arm *can* show, so the measurement can contradict the algebra as well as the hypothesis.

- **Hypothesis.** A causal prefix is invariant to a future-value intervention: changing the values at later positions leaves every earlier output exactly unchanged when the mask is on.
- **Prediction.** You wrote two in the 🧠 block; do not change them now. Add your decision rule: "unchanged" means a difference of exactly 0 in float64 (the masked weights are exact zeros, so no rounding is expected).
- **Design.** This chapter adds no new script; reuse `scaled_dot_product_attention` from `code/transformer.py`, the reference implementation cited by the coding exercises. Hold random Q, K and V fixed for each of seeds 0, 1 and 2, with one head, six positions, width four and float64 arithmetic. Add 10 to each coordinate of the values at positions 3–5, counting from zero. Compare the first three outputs before and after. Repeat without a mask as the positive control (a case where the change *should* show up, which proves the test can detect it).
- **Metric.** `prefix_max_delta`, the largest absolute change in any coordinate of outputs 0–2.
- **Variance source.** Seeds 0, 1 and 2 redraw Q, K and V; the unmasked deltas will differ by seed, and their range is the spread you report.

From the repository root (CPU; no downloads; under a second). The `mine/` folder keeps your run apart from the author's reference files, which sit directly in `runs/research/reference/ch13/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch13_causal_control.py --out work/chapters/ch13/mine
```

Fill this table from *your* output before reading the reference:

| seed | causal | prefix_max_delta | below my bound? |
| --- | --- | --- | --- |
| 0 | True | | |
| 0 | False | | |
| … | | | |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch13/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch13; smoke=False
seed | causal | prefix_max_delta
0 | True | 0
0 | False | 8.67714
1 | True | 0
1 | False | 5.51886
2 | True | 0
2 | False | 7.46778
```

**Analysis.** Could two identical outputs just mean your perturbation did not reach the computation? Use the unmasked arm to reject that explanation. Explain why the unmasked effect is a weighted fraction of the added value (the attention weights on positions 3–5 sum to less than 1 in every earlier row), and why it can never exceed 10.

**What would change your mind.** Any nonzero causal-prefix delta would overturn the hypothesis. A zero unmasked delta (a dead positive control) would invalidate the experiment, and an unmasked delta above 10 would mean the weights do not sum to 1, a bug in the softmax rather than the mask.

**What this does not show.** This tests only how one attention call mixes values. It does not test future *keys* (the whiteboard task below), stacked layers, target shifting or data preprocessing, any of which can leak the future in a full model; it is not a causality check of the whole model (Chapter 9's lab has that one).

### 🛠 Build: the artefact

Keep a causal intervention table and a short test-design note explaining the positive control under `work/chapters/ch13/mine/`: the driver writes `raw.txt`, `results.json` and `environment.json` (with source hashes) there. Write `results.md` yourself: your filled table, then a test-design note of three or four sentences on what the positive control rules out and what the bound of 10 checks. Add your `abstract.md` in the same folder and your log at `work/chapters/ch13/log.md`. Compare with the author's reference files directly in `runs/research/reference/ch13/`; do not copy them.

**Done when** this prints `ok`: in your own run every causal prefix delta is exactly zero and every paired unmasked delta lies strictly between 0 and 10, your `results.md` explains the positive control, your abstract exists, and your log holds a scored prediction (the last `grep` rejects the unedited template line). On a fresh clone `work/chapters/ch13/mine/` does not exist, so it fails.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch13/mine/results.json')); c=[x['prefix_max_delta'] for x in r if x['causal']]; u=[x['prefix_max_delta'] for x in r if not x['causal']]; assert len(c) == len(u) == 3 and all(d == 0 for d in c) and all(0 < d < 10 for d in u)" \
  && grep -qi "positive control" work/chapters/ch13/mine/results.md \
  && test -s work/chapters/ch13/mine/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch13/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "how I know the mask holds" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "With the causal mask, changing the values at positions 3–5 changed the first three outputs by ____ in every seed; without it, by ____ to ____."
- *Why (40 s):* "Masked attention weights are exactly zero, so the changed values ____. Without the mask, each earlier output changes by 10 times ____, which is why the change stays below ____."
- *Evidence (40 s):* "Three seeds, six positions, width four, float64: causal deltas ____; unmasked deltas ____."
- *Caveat (20 s):* "A property of one attention call is not yet a property of the complete training pipeline, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** design a second intervention that changes a future *key* while keeping values fixed; predict which output rows could move with and without the mask, and why. Revisit it tomorrow and next week; `code/research/anki_export.py` turns it into a flashcard (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own in `work/chapters/ch13/mine/abstract.md` from *your* numbers first, then compare with the author's model abstract (also in `runs/research/reference/ch13/abstract.md`):

> We converted the tutorial’s causal-mask exercise into a paired intervention test using its reference attention implementation. Random queries, keys and values had six positions and width four, with float64 CPU arithmetic. Adding 10 to all coordinates of the final three values left the first three causal outputs unchanged in three seeded trials. Removing the mask produced maximum prefix changes of 8.67714, 5.51886 and 7.46778. The positive control shows that the perturbation affected the computation when future access was permitted. The observations agree with zero masked weights blocking contributions from future values. They establish only a local property of the tested attention call, not correctness of positional encodings, stacked blocks or target shifting. A follow-up should perturb future input tokens through the complete decoder and compare earlier logits. Keeping both controls would distinguish a successful causal boundary from a test whose chosen input or intervention has no effect. Stacked tests follow.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your attention call passes. Name one way a model built from this exact function could still see the future during training."* Answer aloud before reading on. *(A good answer gives at least one concrete leak outside the tested call: targets that are not shifted right, so position $t$ is asked to predict the token it was given; a padding or batching step that mixes sequences; or a normalization computed over the whole sequence. It then says which test would catch it: perturb a future *input token* of the whole model and check that earlier logits do not move, the check Chapter 9's lab runs.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- “Why not accept the causal zero alone?” *A disconnected value tensor or ineffective perturbation can also produce zero; the unmasked control checks sensitivity.*
- “Would a causal kernel prevent all training leakage?” *No. Incorrectly shifted targets or preprocessing that uses future information can leak outside that kernel.*

### 📓 Act: the researcher's log

Create `work/chapters/ch13/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 13, exercises, glossary, references
Date (include timezone):
Question:    Does changing future values move any earlier output, with and without the causal mask? How large can the unmasked change be?
Prediction:  (🧠) masked: exactly 0 / tiny / large: __ ; unmasked largest change: below 10 / exactly 10 / above 10: __
Setup:       code/research/experiments/ch13_causal_control.py --out work/chapters/ch13/mine; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; one head, six positions, width 4, float64
Result:      causal deltas __, __, __; unmasked deltas __, __, __ (reference: 0, 0, 0; 8.67714, 5.51886, 7.46778)
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output. Replace the template line with one word and a reason: "hit" if you said *exactly 0* masked and *below 10* unmasked; "near" if the masked half was right but you expected the unmasked change to reach or pass 10; "miss" if you expected the masked prefix to change. Keep the decision record and any protocol amendments. At the monthly [mentor review](../MENTOR.md), use this entry as evidence for your five-skill self-score. Part I ends here: read back over your logs from Chapters 0–13 and write one line in this entry on the pattern in your misses.

**Open questions this chapter leaves** (pick one for "Next"):

- How do you audit every gradient path through attention, not just the forward pass? ([Chapter 15](15_backprop_by_hand.md))
- Which training bugs can survive a falling loss, and how would you catch a leaked future in a real run? ([Chapter 44](44_debugging_training_runs.md))
- Does a future-*key* intervention behave like the future-value one? (your whiteboard design; [Chapter 20](20_inside_a_trained_transformer.md) runs interventions on a trained model)

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch13/log.md ABSTRACT=work/chapters/ch13/mine/abstract.md \
  RESULTS=work/chapters/ch13/mine/results.md RAW=work/chapters/ch13/mine/raw.txt > work/chapters/ch13/mine/critique_prompt.txt
```

Read the critique, wait at least an hour, then save it (with the model and date) under "Critique received" and write three lines under "My response": **agree** / **disagree, with evidence** / **next step**. Then make the highest-leverage revision.

## 13.2 Glossary

| Term | Definition (chapter) |
|---|---|
| **Activation function** | Non-linear function applied after a linear layer (ReLU, GELU, SiLU). Without it, stacked layers collapse to one linear map. (3) |
| **Adam / AdamW** | Optimizer with per-parameter adaptive step sizes from running averages of gradients and squared gradients; AdamW decouples weight decay. (10) |
| **Attention** | Output = weighted average of values, weights = softmax of query·key similarities. (6) |
| **Attention mask** | Boolean/0-1 tensor marking which query→key pairs are allowed; blocked pairs get −∞ before softmax. (6) |
| **Autoregressive** | Generating one token at a time, each conditioned on the previous ones. (5) |
| **Autograd** | PyTorch's automatic differentiation: records operations and applies the chain rule backward. (4) |
| **Backpropagation** | Computing gradients of the loss w.r.t. all parameters by the chain rule, from output to input. (3) |
| **Batch** | Group of examples processed together. (3) |
| **Beam search** | Decoding that keeps the $k$ most probable partial sequences at each step. (10) |
| **BLEU** | Translation metric based on n-gram overlap with references, with a brevity penalty. (10) |
| **BPE (byte-pair encoding)** | Subword tokenization built by repeatedly merging the most frequent symbol pair. (5) |
| **Broadcasting** | Automatic expansion of size-1 dimensions so arrays of different shapes combine. (4) |
| **Causal mask** | Lower-triangular mask preventing a position from attending to later positions. (6) |
| **Chain rule** | Derivative of a composition = product of derivatives of the parts. (2) |
| **Context window** | Maximum sequence length a model processes at once. (11) |
| **Cross-attention** | Attention whose queries come from one sequence (decoder) and keys/values from another (encoder output). (6) |
| **Cross-entropy** | Loss $-\log p(\text{correct})$, averaged. (2, 10) |
| **Decoder** | Stack that generates the output sequence; uses causal self-attention (+ cross-attention in enc-dec models). (7) |
| **Dot product** | $\sum_i a_ib_i$; measures alignment/similarity of two vectors. (2) |
| **Dropout** | Randomly zeroing activations during training for regularization. (3) |
| **Embedding** | Learned vector for each token; a lookup table of shape vocab × $d$. (3, 5) |
| **Encoder** | Stack that reads the input and produces contextual vectors; bidirectional self-attention. (7) |
| **Epoch** | One pass over the whole training set. (3) |
| **FFN (position-wise feed-forward network)** | Two linear layers with a non-linearity, applied to each token independently. (7) |
| **Fine-tuning** | Further training a pretrained model on a specific task. (11) |
| **FlashAttention** | Exact attention computed in tiles with online softmax, avoiding the $n\times n$ memory. (12) |
| **Gradient** | Vector of partial derivatives; points toward steepest increase. (2) |
| **Gradient descent** | Repeatedly moving parameters against the gradient: $w \leftarrow w - \eta\nabla L$. (2) |
| **GQA / MQA** | Grouped-/multi-query attention: query heads share fewer key/value heads to shrink the KV cache. (12) |
| **Greedy decoding** | Always choose the most likely next token. (9, 10) |
| **Head (attention head)** | One of $h$ parallel attention computations, each with its own projections. (6) |
| **Inference** | Using a trained model to make predictions. (1) |
| **KV cache** | Stored keys/values of past tokens so generation only computes the newest token. (10) |
| **Label smoothing** | Training against a target that puts $1-\epsilon$ on the true class and spreads $\epsilon$ over others. (10) |
| **Layer normalization** | Normalize each token's vector to mean 0 / variance 1, then learned scale and shift. (3) |
| **Learning rate** | Step size $\eta$ in gradient descent. (2, 10) |
| **Logits** | Raw, unnormalized scores before softmax. (3) |
| **Loss** | Scalar measuring how wrong the model is; minimized in training. (3) |
| **Masked LM** | Pre-training by predicting hidden tokens from both sides (BERT). (11, 12) |
| **Matrix multiplication** | $(n\times k)(k\times m)\to(n\times m)$; each entry a row·column dot product. (2) |
| **MoE (mixture of experts)** | Many FFN "experts" with a router sending each token to a few. (12) |
| **Multi-head attention** | $h$ attention heads in parallel, concatenated and projected by $W^O$. (6) |
| **Overfitting** | Fitting training data at the expense of generalization. (3, 10) |
| **Parameter** | A learned number (weight or bias). (1) |
| **Perplexity** | $e^{\text{cross-entropy}}$; effective branching factor of the model's predictions. (2, 10) |
| **Positional encoding** | Vector added to (or rotation applied to) token representations to convey position. (7, 8, 12) |
| **Post-LN / Pre-LN** | LayerNorm after the residual add (paper) vs before the sub-layer (modern). (7, 12) |
| **Pre-training** | Large-scale self-supervised training before task-specific use. (11, 12) |
| **Query / Key / Value** | Projections of token vectors: what I seek / what I'm matched on / what I provide. (6) |
| **ReLU** | $\max(0, x)$. (3) |
| **Residual connection** | $x + F(x)$; gives gradients a direct path through deep networks. (3) |
| **RMSNorm** | Normalization by root-mean-square only (no mean subtraction). (12) |
| **RoPE** | Rotary position embedding: rotate q and k by position-dependent angles. (12) |
| **Self-attention** | Attention where queries, keys and values come from the same sequence. (6) |
| **Seq2seq** | Mapping an input sequence to an output sequence (translation). (5) |
| **Shifted right** | Decoder input = `<bos>` + target without its last token, so position $i$ predicts token $i+1$. (7) |
| **Softmax** | $e^{s_i}/\sum_je^{s_j}$; turns scores into a probability distribution. (2) |
| **Teacher forcing** | Feeding the true previous tokens (not the model's guesses) during training. (7, 10) |
| **Temperature / top-k / top-p** | Sampling controls for generation. (10) |
| **Tensor** | Multi-dimensional array. (2, 4) |
| **Token / tokenizer** | Unit of text the model processes / the algorithm that splits text into tokens. (5) |
| **Vector** | Ordered list of numbers. (2) |
| **Warmup** | Gradually increasing the learning rate at the start of training. (10) |
| **Weight tying** | Sharing the embedding matrix with the output projection. (7) |

---

## 13.3 References

### The paper
- Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. **Attention Is All You Need.** NeurIPS 2017. arXiv:1706.03762. *(in `paper/`)*
- Authors' code: tensor2tensor, https://github.com/tensorflow/tensor2tensor

### Background cited in the tutorial
- Hochreiter & Schmidhuber (1997). Long Short-Term Memory. *Neural Computation.*
- Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks. arXiv:1409.3215
- Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate. arXiv:1409.0473
- Luong, Pham, Manning (2015). Effective Approaches to Attention-based NMT. arXiv:1508.04025
- Sennrich, Haddow, Birch (2015). Neural Machine Translation of Rare Words with Subword Units (BPE). arXiv:1508.07909
- He et al. (2015). Deep Residual Learning for Image Recognition. arXiv:1512.03385
- Ba, Kiros, Hinton (2016). Layer Normalization. arXiv:1607.06450
- Srivastava et al. (2014). Dropout. *JMLR.*
- Kingma & Ba (2014). Adam. arXiv:1412.6980
- Szegedy et al. (2015). Rethinking the Inception Architecture (label smoothing). arXiv:1512.00567
- Press & Wolf (2016). Using the Output Embedding to Improve Language Models (weight tying). arXiv:1608.05859
- Wu et al. (2016). Google's Neural Machine Translation System (GNMT; length penalty). arXiv:1609.08144
- Gehring et al. (2017). Convolutional Sequence to Sequence Learning. arXiv:1705.03122
- Papineni et al. (2002). BLEU. *ACL.*
- Glorot & Bengio (2010). Understanding the difficulty of training deep feedforward networks. *AISTATS.*

### After the paper
- Radford et al. (2018). Improving Language Understanding by Generative Pre-Training (GPT).
- Devlin et al. (2018). BERT. arXiv:1810.04805
- Radford et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2).
- Raffel et al. (2019). T5. arXiv:1910.10683
- Shazeer (2019). Fast Transformer Decoding: One Write-Head is All You Need (MQA). arXiv:1911.02150
- Zhang & Sennrich (2019). Root Mean Square Layer Normalization. arXiv:1910.07467
- Xiong et al. (2020). On Layer Normalization in the Transformer Architecture. arXiv:2002.04745
- Shazeer (2020). GLU Variants Improve Transformer (SwiGLU). arXiv:2002.05202
- Kaplan et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361
- Brown et al. (2020). Language Models are Few-Shot Learners (GPT-3). arXiv:2005.14165
- Katharopoulos et al. (2020). Transformers are RNNs (linear attention). arXiv:2006.16236
- Dosovitskiy et al. (2020). An Image is Worth 16x16 Words (ViT). arXiv:2010.11929
- Geva et al. (2020). Transformer Feed-Forward Layers Are Key-Value Memories. arXiv:2012.14913
- Fedus, Zoph, Shazeer (2021). Switch Transformers. arXiv:2101.03961
- Su et al. (2021). RoFormer: Rotary Position Embedding. arXiv:2104.09864
- Hu et al. (2021). LoRA. arXiv:2106.09685
- Hoffmann et al. (2022). Training Compute-Optimal LLMs (Chinchilla). arXiv:2203.15556
- Ouyang et al. (2022). Training language models to follow instructions with human feedback. arXiv:2203.02155
- Dao et al. (2022). FlashAttention. arXiv:2205.14135
- Touvron et al. (2023). LLaMA. arXiv:2302.13971
- Ainslie et al. (2023). GQA. arXiv:2305.13245
- Gu & Dao (2023). Mamba. arXiv:2312.00752

### Learning resources
- **The Annotated Transformer** (Harvard NLP), the paper as line-by-line PyTorch: https://nlp.seas.harvard.edu/annotated-transformer/
- This tutorial's own paragraph-by-paragraph annotation of the paper text is [Chapter 21](21_the_annotated_paper.md).
- **The Illustrated Transformer** (Jay Alammar), visual intuition: https://jalammar.github.io/illustrated-transformer/
- **Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out"** (video) and **nanoGPT**: https://github.com/karpathy/nanoGPT
- **3Blue1Brown, Neural Networks series** (includes visual chapters on transformers and attention): https://www.3blue1brown.com/topics/neural-networks
- **Dive into Deep Learning**, attention & Transformer chapters: https://d2l.ai
- **Hugging Face LLM Course**: https://huggingface.co/learn


---

## ✅ Check yourself

1. Exercise 4 needs mean 0. Where exactly is it used? *($\operatorname{Var}(q_ik_i)=\mathbb E[q_i^2]\,\mathbb E[k_i^2]-(\mathbb E[q_i]\,\mathbb E[k_i])^2$. With mean 0 the subtracted term vanishes and $\mathbb E[q_i^2]=\sigma^2$, giving $\sigma^4$ per term. Independence is what lets the expectations factor and the $d$ variances add.)*
2. Exercise 8 counted 6.74B parameters with untied embeddings. How many would tying the input embedding and output projection save? *($Vd=32{,}000\times4{,}096\approx131$M, leaving ≈6.61B.)*
3. A padding mask and a causal mask both put −∞ into the scores. What does each block, and why? *(The padding mask blocks keys that are padding, so batching sentences of different lengths does not change any result. The causal mask blocks keys at later positions, so training in parallel matches one-token-at-a-time generation.)*
4. Perplexity and cross-entropy: how are they related, and why can't you compare a per-wordpiece perplexity with a per-word one? *(Perplexity $=e^{\text{cross-entropy}}$ with the loss in nats per token. The loss is averaged per token, so changing what a token is changes the number; Chapter 10.9.)*
5. Which reference does each of the paper's training and decoding choices come from: label smoothing, the length penalty, weight tying? *(Szegedy et al. 2015; Wu et al. 2016 (GNMT); Press & Wolf 2016.)*

---

← Back to the [README](../README.md) · Next: [Part II, Chapter 14: Tokenization from scratch →](14_tokenization_from_scratch.md)

Next: [Chapter 14: Tokenization from scratch →](14_tokenization_from_scratch.md)
