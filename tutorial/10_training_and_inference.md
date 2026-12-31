# Chapter 10: Training and inference in depth

> **Level:** 301. Assumes Chapters 3, 7 and 9.
> **Goal:** Understand every training choice in the paper's §5 (loss, label smoothing, Adam, the warmup schedule, dropout, batching) and every inference choice in §6 (greedy, beam search, length penalty, checkpoint averaging), plus sampling and KV caching used by modern LLMs.
> **Code:** `code/transformer.py` (`label_smoothed_loss`, `noam_lr`, `greedy_decode`, `beam_search`), `code/02_train_reverse_task.py`, `code/03_train_tiny_gpt.py`. · notebook: [notebooks/nb10_training_and_inference.ipynb](../notebooks/nb10_training_and_inference.ipynb)

---

## 10.1 Training is parallel; generation is sequential

| | Training | Inference (generation) |
|---|---|---|
| Decoder input | the **true** target, shifted right (teacher forcing) | the model's **own** previous outputs |
| Positions processed | **all at once**, in one forward pass | **one new token per step** |
| Why it works | the causal mask stops position $t$ from seeing $t+1, \dots$ | there's no future to see |

This asymmetry is a big reason Transformers won. An RNN needs $T$ sequential steps even in training; a Transformer trains on a whole sentence in a single parallel pass.

---

### 🧠 Think: the question behind this chapter

In Chapter 9 your training loss stopped near 0.5–0.6 instead of falling to 0, and the lab (Step 10, "Why doesn't the loss go to 0?") blamed *label smoothing*. Here is the question underneath: **does making a correct prediction more confident always lower the loss?** With the plain cross-entropy of Chapter 2.12 (the loss is $-\ln$ of the probability on the right answer), it seems obvious that it should. The paper does not train with plain cross-entropy, though. It trains against a softened target, "the right word with 90% certainty, the other 10% shared among the rest", an idea [Szegedy and colleagues](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md) introduced in 2015 to stop image classifiers from becoming overconfident, and which [Vaswani and colleagues](../paper/explainers/attention_is_all_you_need_1706.03762.md) (§5.4) carried over to translation. §10.3 defines it properly.

Take a four-word vocabulary and a model whose probability on the correct word rises from 0.9 to 0.99. Predict the direction for each loss: does the plain loss go up or down? Does the softened ("smoothed") loss go up or down?

Prediction: ____ (write it in your log before continuing)

## 10.2 The loss

For each target position $t$ (ignoring padding), the model outputs a distribution $p_t$ over the vocabulary; the loss is the average cross-entropy against the true next token:
$$\mathcal L = -\frac{1}{\#\text{tokens}}\sum_{\text{sentences}}\sum_{t}\log p_t(y_t)$$
In code: flatten logits to (B·T, V) and targets to (B·T), then `F.cross_entropy(..., ignore_index=PAD)`.

**Reference values:** a uniform guess over $V=37{,}000$ gives $\ln 37000\approx10.5$. The paper's base model reached dev perplexity 4.92, i.e. loss $\ln 4.92\approx1.59$ per subword. Why cross-entropy and not something else: Chapter 16.4 (it is maximum likelihood) and 16.6 (the loss can never go below the data's entropy).

---

## 10.3 Label smoothing ($\epsilon_{ls}=0.1$, §5.4)

### Simple version
Normal training says "the answer is *Katze* with 100% certainty." Label smoothing says "the answer is *Katze* with 90% certainty, and the remaining 10% is spread over everything else." This stops the model from becoming overconfident (pushing logits toward infinity), which tends to generalize better.

### Formal version
Replace the one-hot target $y$ with
$$\tilde y_i = \begin{cases}1-\epsilon & i = \text{correct}\\ \epsilon/(V-1) & \text{otherwise}\end{cases}\qquad\mathcal L = -\sum_i\tilde y_i\log p_i$$

**Worked example** ($V=4$, $\epsilon=0.1$, correct class 0, so $\tilde y=[0.9, 0.033, 0.033, 0.033]$):

| model's prediction $p$ | plain CE $-\log p_0$ | smoothed CE |
|---|---|---|
| [0.70, 0.10, 0.10, 0.10] | 0.357 | 0.551 |
| [0.90, 0.033, 0.033, 0.033] | 0.105 | **0.435** ← minimum |
| [0.99, 0.003, 0.003, 0.003] | 0.010 | 0.579 ← over-confidence is *penalized* |

The smoothed loss is minimized when $p=\tilde y$, and its minimum equals the **entropy** of $\tilde y$ (0.435 here). That's why the loss in our training runs plateaus around 0.5–0.6 instead of reaching 0 (`test_label_smoothing_optimum` checks this). This table is the answer to the 🧠 question: score your two directions now. What it rules out is "more confidence always lowers the training loss"; under smoothing, confidence past the target is penalized. What it does not show is that smoothing produces a better *translator*; that evidence is the paper's own, below, and it is one run per setting. Chapter 16.6 splits this loss into $H+\text{KL}$; Chapter 16.10 measures the resulting calibration.

**Effects reported by the paper:** "This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score." Table 3 row (D): without smoothing, BLEU 25.3 vs 25.8.

**Equivalent view:** $\mathcal L_\text{smooth}=(1-\epsilon')\,\text{CE}(y,p)+\epsilon'\,\text{CE}(u,p)$ with $\epsilon'=\epsilon V/(V-1)$, a mix of the normal loss and a penalty for deviating from the uniform distribution $u$. (PyTorch's built-in `label_smoothing=ε` spreads $\epsilon$ over all $V$ classes including the correct one, giving target probabilities 0.925/0.025/0.025/0.025 at $V=4$, $\epsilon=0.1$, versus 0.9 and three entries of $0.1/3$ in the exclude-correct convention. Two implementations that both say "ε = 0.1" therefore aim at different targets. How much that changes the loss numbers is a measurable question, and the 🔬 experiment at the end of this chapter measures it.)

---

## 10.4 The Adam optimizer ($\beta_1=0.9,\ \beta_2=0.98,\ \epsilon=10^{-9}$, §5.3)

### Simple version
Plain gradient descent takes the same-sized step for every parameter. Adam keeps, for each parameter, (1) a running average of its gradient (**momentum**: keep rolling in a consistent direction, smooth out noise) and (2) a running average of its squared gradient (how large the gradients typically are). It divides (1) by the square root of (2), so each parameter gets a step of roughly the learning rate's size, whether its raw gradients are tiny or huge.

### Formal version
For each parameter $\theta$ with gradient $g_t$ at step $t$:
$$\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t && \text{(1st moment: momentum)}\\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2 && \text{(2nd moment: scale)}\\
\hat m_t &= m_t/(1-\beta_1^t),\quad \hat v_t = v_t/(1-\beta_2^t) && \text{(bias correction for zero init)}\\
\theta_t &= \theta_{t-1} - \eta_t\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}$$

The paper's $\beta_2=0.98$ (vs the default 0.999) makes $v_t$ adapt faster (an average over ~50 steps instead of ~1000), which helps stability when gradient scales shift during training. Modern LLMs typically use **AdamW** (decoupled weight decay) with $\beta_2$ of 0.95–0.98; `code/03_train_tiny_gpt.py` uses AdamW. Chapter 18.3 derives the bias correction and AdamW, and checks a NumPy Adam against `torch.optim.Adam`.

---

## 10.5 The learning-rate schedule (Eq. 3)

$$\eta(\text{step}) = d_\text{model}^{-0.5}\cdot\min\!\big(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5}\big),\qquad\text{warmup}=4000$$

### Reading it
- For small steps, the second term is smaller: $\eta = d^{-0.5}\cdot\text{step}\cdot\text{warmup}^{-1.5}$, which rises **linearly**.
- For large steps, the first term is smaller: $\eta = d^{-0.5}\cdot\text{step}^{-0.5}$, which decays like $1/\sqrt{\text{step}}$.
- They're equal at step = warmup, the **peak**: $\eta_\text{max} = (d\cdot\text{warmup})^{-0.5} = (512\cdot4000)^{-0.5}\approx 7.0\times10^{-4}$.

| step | 1 | 100 | 1,000 | **4,000** | 8,000 | 16,000 | 100,000 |
|---|---|---|---|---|---|---|---|
| $\eta$ | 1.7e-7 | 1.7e-5 | 1.7e-4 | **7.0e-4** | 4.9e-4 | 3.5e-4 | 1.4e-4 |

![lr schedule](figures/lr_schedule.png)

### Why warm up?
1. **Adam's statistics are unreliable at the start**: $v_t$ is estimated from very few gradients, so early steps can be badly scaled. Small steps give it time to settle.
2. **Post-LN Transformers have large gradients near the output at initialization** (Chapter 8.10). A big learning rate at step 1 can push the model into a bad region it never recovers from. Without warmup, post-LN Transformers often diverge. Chapter 18.4 shows a post-LN run collapsing without warmup, and 18.5 measures the per-layer gradient scale behind it.

### Why decay?
Large steps make fast progress early; small steps let the model settle into a good minimum later. Modern recipes typically use warmup followed by **cosine decay** to ~10% of the peak.

In code (`code/transformer.py`): `LambdaLR(Adam(lr=1.0), lambda s: noam_lr(s+1))`. The base LR of 1.0 gets multiplied by the formula each step. (The authors' tensor2tensor code calls this schedule `noam`; the name is usually taken to honour co-author Noam Shazeer (unverified).)

---

## 10.6 Regularization and averaging

- **Residual dropout** ($P_\text{drop}=0.1$): applied to each sub-layer's output before the residual add, and to the embeddings+positions sum. Table 3 (D): no dropout → 24.6 BLEU vs 25.8.
- **Attention dropout** (on the softmax weights) and **FFN dropout** (after ReLU): the paper names attention dropout (§6.3) without specifying its tensor, and does not describe dropout inside the FFN. Both appear in our `transformer.py` (Chapter 21.11). For attention placement in the authors' code, `dot_product_attention` in [`tensor2tensor/layers/common_attention.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/common_attention.py#L1533-L1547) applies dropout to softmax weights before multiplying by values (opened 2026-12-08).
- **Checkpoint averaging** (§6.1): save a checkpoint every 10 minutes and **average the weights** of the last 5 (base) or 20 (big). A common interpretation: the average sits in a flatter, better-generalizing spot than any single checkpoint. It costs no extra training (Chapter 23.7 measures one case where it helps and one where it hurts).

---

## 10.7 Batching

"Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens" (§5.1).
- **Group by length** so little compute is wasted on padding.
- **Batch by tokens**, not sentences, so every batch is about the same amount of work and memory.
- **Big batches** (25K tokens on 8 GPUs ≈ 3K per GPU) give stable gradients. On one small GPU, emulate them with **gradient accumulation**: run several mini-batches, calling `loss.backward()` each time (gradients add up), then `optimizer.step()` once.

---

## 10.8 Inference: turning probabilities into text

The model gives $P(y_t\mid y_{<t}, x)$. We need a sequence. The ideal would be the most probable whole sequence, $\arg\max_y\prod_tP(y_t\mid y_{<t},x)$, but there are $V^T$ possibilities. Practical strategies:

### Greedy decoding
Take the single most likely token at every step. Fast, but short-sighted: a locally best word can lead to a worse sentence overall. (`greedy_decode`; also the lab's Step 11.)

### Beam search (the paper: beam size 4)
Keep the **$k$ best partial sequences** ("beams") at each step:
1. Start with one beam: `<bos>`.
2. Extend every beam by every possible token; score each by the **sum of log-probabilities**.
3. Keep the top $k$ overall. Beams that produce `<eos>` are moved to a "finished" list.
4. Stop when enough beams are finished or the max length is reached; return the best finished one.

Tiny example with $k=2$:
```
step 1:  "Die" (logp −0.2)   "Der" (−1.8)               ← keep both
step 2:  "Die Katze" (−0.5)  "Der Kater" (−2.0)  "Die Hund" (−3.1) ...  ← keep top 2
step 3:  ...
```
Greedy would never revisit "Der"; beam search can recover if "Der …" later turns out to score better overall.

### Length penalty ($\alpha=0.6$)
Summing negative log-probs favours **short** outputs (each extra token adds a negative number). The paper uses Google NMT's penalty: rank finished hypotheses by
$$\frac{\log P(Y)}{lp(Y)},\qquad lp(Y)=\left(\frac{5+|Y|}{6}\right)^{\alpha}$$
With $\alpha=0.6$: $lp$ = 1.0, 1.36, 1.73, 2.35 for lengths 1, 5, 10, 20. Dividing by it softens the penalty on long sentences. The paper also caps output length at input length + 50.

### Sampling (how chatbots generate)
For open-ended generation, the "most probable" text is bland and repetitive. Instead, **sample** from the distribution:
- **Temperature** $\tau$: use $\text{softmax}(\text{logits}/\tau)$ (Chapter 2.9). $\tau<1$ is sharper and safer; $\tau>1$ is more random and creative.
- **Top-k**: sample only among the $k$ most likely tokens.
- **Top-p (nucleus)**: sample among the smallest set of tokens whose probabilities sum to $p$ (e.g. 0.95).

`code/03_train_tiny_gpt.py` uses temperature 0.7 with top-k 10; `code/04_use_pretrained.py` uses temperature 0.8 with top-p 0.95. Chapter 16.9 derives what temperature does to the entropy, and why greedy is not the most likely sequence.

### KV caching: making generation fast
Naively, generating token $t$ re-runs the decoder over all $t$ previous tokens, which costs $O(t^2d)$ attention work at step $t$, hence $O(T^3d)$ over $T$ generated tokens (fixed layer count, growing context). Cached attention costs $O(td)$ per step and $O(T^2d)$ total; projections and FFNs fall from $O(T^2d^2)$ to $O(Td^2)$. But thanks to the causal mask, earlier positions' keys and values **never change** when new tokens are appended. So cache each layer's $K$ and $V$, and at each new step compute Q, K, V **only for the newest token**, append its K and V to the cache, and attend over the cache. Production LLM serving relies on this (unverified as a universal claim). `code/04_use_pretrained.py` shows it by hand with GPT-2's `past_key_values`. (Our simple `greedy_decode` recomputes everything for clarity. Chapter 19 Step 3 implements a KV cache and Step 10 measures its speedup.)

---

## 10.9 Evaluation metrics

**Perplexity** $=\exp(\text{average cross-entropy})$ (Chapter 2.12). Lower is better. It's only comparable between models with the same tokenization (the paper warns its per-wordpiece perplexities "should not be compared to per-word perplexities"). Conversion to bits per character: Chapter 16.7.

**BLEU** (translation quality): compares the candidate's n-grams (1- to 4-word chunks) with reference translations:
$$\text{BLEU}=\text{BP}\cdot\exp\Big(\tfrac14\textstyle\sum_{n=1}^{4}\log p_n\Big),\qquad \text{BP}=\min\big(1,\;e^{\,1-r/c}\big)$$
where $p_n$ = fraction of the candidate's n-grams that appear in the reference (counts clipped), $c$ = candidate length, and $r$ = reference length. BP penalizes translations that are too short.

Example: reference "the cat sat on the mat", candidate "the cat is on the mat":
- 1-grams: 5/6 match. 2-grams: "the cat", "on the", "the mat" = 3/5. 3-grams: "on the mat" = 1/4. 4-grams: 0/3.
- One zero precision makes the geometric mean 0. That's why BLEU is computed over a **whole test set** (counts summed across thousands of sentences), never for single sentences. Use the `sacrebleu` package for standard, comparable scores.

---

## 10.10 Run the project's training scripts

### Reversal with the full implementation (`code/02_train_reverse_task.py`)
The same task as the lab, but using `code/transformer.py` with the paper's label-smoothed loss and Noam schedule, plus **beam search** and an attention printout:
```bash
python code/02_train_reverse_task.py
```
```
model: 234,304 parameters
step   250  loss 1.091  lr 3.92e-03  exact-match  45.7%  (4s)
step  1000  loss 0.691  lr 3.95e-03  exact-match  94.5%  (17s)
step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (41s)

Samples (greedy | beam search):
  in : 8 4 6 3 7 1 3 4 2    out: 2 4 3 1 7 3 6 4 8    | 2 4 3 1 7 3 6 4 8
Cross-attention (rows = output step, cols = input digit 1..6), averaged over heads:
out  6: 0.00  0.00  0.00  0.00  0.00  1.00
out  5: 0.00  0.00  0.00  0.00  1.00  0.00
...
out  1: 1.00  0.00  0.00  0.00  0.00  0.00
```

### A GPT on the paper itself (`code/03_train_tiny_gpt.py`)
A **decoder-only** model (no encoder, no cross-attention) trained character by character on the text of "Attention Is All You Need," ~40K characters:
```bash
python code/03_train_tiny_gpt.py
```
```
model: 806,656 parameters
step     1  train 7.397  val 8.154  (perplexity 3477.2)  0s  *best
step   500  train 1.964  val 2.563  (perplexity  13.0)  181s  *best
step   900  train 1.730  val 2.419  (perplexity  11.2)  323s  *best
step  1000  train 1.822  val 2.477  (perplexity  11.9)  352s
restored best checkpoint: val loss 2.419
--- sample ---
The Transformer the table sub-lomizes arch to of the furent and convolutions encoder in and of the the en to ...
```
**Two lessons are built in:**
(Rerun on the x86 workstation with `OMP_NUM_THREADS=4`; the reversal run repeated exactly, while the GPT's validation numbers can differ from another run or machine in the second decimal place, and its time depends on the CPU.)

1. **Overfitting.** 40K characters is tiny for a 0.8M-parameter model. Train longer (`--steps 3000`) and the training loss keeps falling while the validation loss rises (unverified: the 3,000-step run was not repeated for this review): the model memorizes the paper instead of learning English. The script keeps the best-validation checkpoint ("early stopping"). Real LLMs avoid this by training on trillions of tokens.
2. **Scale matters.** The output has the paper's vocabulary and rhythm ("encoder", "the Transformer", "attention") but no meaning. The architecture is the same as GPT's. What differs is data and size, by factors of a million. (Chapter 19 trains a Llama-style model on the same split with the modern recipe and reaches a lower validation loss in a fraction of the time.)

**Two shortcuts in this script that a careful experiment does not take.** Each keeps the script short. Neither belongs in a result you report. The counts below were measured on 2026-12-08 by loading the script's text and model. `[run here]`

- **The vocabulary is built from the whole text, before the split.** Line 99 collects the distinct characters of all 39,652 characters. Lines 104 and 105 then cut off the last tenth as validation text. So the validation text had a say in what the vocabulary is. Here the effect is small and it can be counted. The vocabulary has 104 symbols, and 3 of them (`>`, `‘` and `’`) occur only in the validation tenth: 39 of its 3,966 characters. During training the model never reads one of those three as an input. Because the input embedding and the output layer share one matrix (line 65), their rows are trained in one way only: as outputs that never come next. The careful order is the other one: split first, build the vocabulary from the training part alone, and give every character that is not in it one reserved "unknown" symbol. The rule behind it is general: nothing computed from held-out data may shape the model or its inputs. (`code/01_first_taste.py` builds its vocabulary in the same order, lines 204 and 205.)
- **Weight decay is applied to every parameter.** Lines 120 and 121 hand `model.parameters()` to AdamW with `weight_decay=0.1`. That decays the biases and the LayerNorm gains and biases too: 6,912 of the 806,656 parameters (4,608 biases, 1,152 gains, 1,152 LayerNorm biases). Decoupled weight decay multiplies each decayed value by a factor just below 1 at every step, which pulls it toward 0. For a weight matrix that is the regulariser you asked for. A LayerNorm gain starts at 1, the value that leaves its input unscaled, so decay pulls it away from that neutral value. Common practice exempts these parameters. BERT's reference optimizer does: it uses a decay rate of 0.01 and skips every parameter whose name contains `LayerNorm`, `layer_norm` or `bias` (google-research/bert, [`optimization.py`](https://github.com/google-research/bert/blob/master/optimization.py), function `create_optimizer`; opened 2026-12-08). In PyTorch you do it with two parameter groups: `torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1}, {"params": the_rest, "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.98))`, where `matrices` holds the parameters with two or more dimensions and `the_rest` the one-dimensional ones. With this model the two groups hold 799,744 and 6,912 values. What the change does to the numbers printed above was not measured (unverified).

---

## 10.11 Scaling up to the real paper experiment (outline)

To reproduce the actual EN→DE result you need a GPU and ~1–2 days of compute. (A single modern GPU, for example a DGX Spark or an RTX 4090, has far more throughput than the paper's P100s, but one GPU vs eight still means more wall-clock time per step.) The outline below is a roadmap, not a tested script in this repo.

1. **Data:** WMT14 EN-DE, e.g. via Hugging Face `datasets` (`load_dataset("wmt14", "de-en")`).
2. **Tokenizer:** train a shared ~37K BPE vocabulary with `sentencepiece` or Hugging Face `tokenizers` on both languages.
3. **Batching:** bucket sentence pairs by length; ~25K tokens per step (use gradient accumulation).
4. **Model:** `Transformer(TransformerConfig())` from `code/transformer.py` (63M params). Move to GPU with `.to("cuda")`, and use mixed precision (`torch.autocast(device_type="cuda", dtype=torch.bfloat16)`).
5. **Train:** 100K steps, Adam(0.9, 0.98, 1e-9), Noam schedule with warmup 4000, label smoothing 0.1, dropout 0.1.
6. **Decode & score:** average the last 5 checkpoints, beam search (k=4, α=0.6), detokenize, score with `sacrebleu` on newstest2014. Expect ~27 BLEU.

For pretrained models instead of training from scratch, see Chapter 11. This outline became a tested pipeline in Chapter 23 (34 BLEU on Multi30k after 15 CPU minutes; checkpoint averaging worth +2.8 BLEU there), and Chapter 22 does the memory and time arithmetic for a GPU.

---

### 🔬 Do: an experiment, end to end

§10.3's worked table already answered the 🧠 question for one convention, so rerunning it would teach nothing. The experiment asks the question §10.3 left open: **do two implementations that both say "label smoothing 0.1" give the same loss?** One is this repository's `label_smoothed_loss` (`code/transformer.py`), which spreads ε over the *wrong* classes only ("exclude-correct"); the other is PyTorch's built-in `cross_entropy(..., label_smoothing=0.1)`, which spreads it over *all* classes, the correct one included (target 0.925 / 0.025 / 0.025 / 0.025).

**Research move: a replication across implementations, with a tolerance set in advance.** Run the same inputs through two pieces of code that claim to compute the same thing, and decide *before* looking how close counts as "the same". Researchers do this whenever they compare their numbers with a paper's or a library's.

- **Hypothesis.** The two smoothing implementations disagree, because they score different target distributions; they agree on the direction of the confidence effect.
- **Prediction (write both before running).** (1) Do the built-in and exclude-correct losses agree within `1e-6` nats at every confidence: yes / no? If no, which is larger? (2) Under the *built-in* convention, which of the three confidences 0.7, 0.9, 0.99 gets the lowest loss? Prediction: ____
- **Design.** Four classes, correct class 0, correct-class probability 0.7, 0.9 or 0.99 with the rest split equally, float64. The one thing that changes is confidence; the arms are the three loss functions (plain cross-entropy is the baseline). `pad_idx=-1`, so no position is silently dropped as padding.
- **Metric.** Loss in nats, per arm and confidence.
- **Error bar.** Nothing is random (no seed, no training), so the only variation is rounding in float64, around `1e-16`; that is why a tolerance of `1e-6` is generous, and any difference above it is a real disagreement between the conventions.

Run on the CPU (under a second). The `mine/` folder keeps your run apart from the author's reference files, which sit directly in `runs/research/reference/ch10/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch10_smoothing.py --out work/chapters/ch10/mine
```

Fill this table from *your* output before reading the reference below:

| p_correct | plain_nats | exclude_correct_nats | builtin_nats | builtin − exclude | my prediction |
| --- | --- | --- | --- | --- | --- |
| 0.7 | | | | | |
| 0.9 | | | | | |
| 0.99 | | | | | |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch10/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch10; smoke=False
p_correct | plain_nats | exclude_correct_nats | builtin_nats
0.7 | 0.356675 | 0.551266 | 0.502618
0.9 | 0.105361 | 0.434944 | 0.352548
0.99 | 0.0100503 | 0.579424 | 0.43708
```

**Analysis.** Reconstruct each target distribution and compute one built-in value by hand before calling either implementation a bug. Would a 37,000-word vocabulary shrink the disagreement? (Work out the built-in target's correct-class probability for $V = 37{,}000$.)

**What would change your mind.** If the two smoothing columns agreed within `1e-6` at every confidence, the convention would not matter for loss values and the hypothesis would be wrong. If the exclude-correct loss kept *falling* from 0.9 to 0.99, the 🧠 answer would be wrong; check first that padding did not silently remove the example.

**What this does not show.** These are fixed, hand-made distributions; nothing is trained. The experiment shows that the two conventions give different loss *values* and that both penalize confidence past their target. It does not show which convention trains a better model, and it says nothing about accuracy, calibration or BLEU.

### 🛠 Build: the artefact

Keep an objective-convention table under `work/chapters/ch10/mine/`: the driver writes `raw.txt`, `results.json` and `environment.json` (with source hashes) there. Write `results.md` yourself: your filled table, then one paragraph that names the target distribution each smoothing column scores and says which loss you would report as an *evaluation* number (and why not the training loss). Add your `abstract.md` in the same folder and your log at `work/chapters/ch10/log.md`. Compare with the author's reference files directly in `runs/research/reference/ch10/` (`results.md`, `abstract.md`); do not copy them. Your `results.md` must be your own paragraph.

**Done when** this prints `ok`: your own run has all three confidence rows, shows the smoothed loss rising from 0.9 to 0.99 and the two conventions disagreeing at every row, your `results.md` names both conventions, your abstract exists, and your log holds a scored prediction (the last `grep` rejects the unedited template line). On a fresh clone `work/chapters/ch10/mine/` does not exist, so it fails.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch10/mine/results.json')); assert [x['p_correct'] for x in r] == [0.7, 0.9, 0.99] and r[2]['exclude_correct_nats'] > r[1]['exclude_correct_nats'] and all(abs(x['builtin_nats'] - x['exclude_correct_nats']) > 1e-6 for x in r)" \
  && grep -qi "exclude" work/chapters/ch10/mine/results.md && grep -qi "built" work/chapters/ch10/mine/results.md \
  && test -s work/chapters/ch10/mine/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch10/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "when confidence costs you" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Under label smoothing, raising the correct-word probability from 0.9 to 0.99 ____ the loss, and two implementations that both say ε = 0.1 ____."
- *Why (40 s):* "A smoothed target gives the wrong words some probability, so pushing them toward zero ____. The exclude-correct target is ____; PyTorch's built-in target is ____."
- *Evidence (40 s):* "From my run: exclude-correct ____ → ____ nats, built-in ____ → ____, plain ____ → ____; the two smoothing columns differed by ____ to ____ nats."
- *Caveat (20 s):* "These are fixed distributions over four words, with no training, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw both four-class target distributions as bar charts, mark where each smoothed loss is lowest, and label separately the loss you would use to *evaluate* a model. Revisit it tomorrow and next week; `code/research/anki_export.py` turns it into a flashcard (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own in `work/chapters/ch10/mine/abstract.md` from *your* numbers first, then compare with the author's model abstract (also in `runs/research/reference/ch10/abstract.md`):

> We evaluated confidence under three cross-entropy objectives using the tutorial’s four-class example on CPU in float64. Raising the correct-class probability from 0.9 to 0.99 reduced plain cross-entropy from 0.105361 to 0.0100503 nats, but increased exclude-correct smoothed cross-entropy from 0.434944 to 0.579424 nats. PyTorch’s built-in smoothing produced different losses because it distributes smoothing mass over all classes, including the correct class. These measurements demonstrate an objective-dependent reversal in the ranking of fixed predictions. They do not establish improved accuracy, calibration or translation quality after training. The result is consistent with minimizing cross-entropy at the target distribution rather than maximizing confidence without limit. A useful follow-up would hold initialization, data and optimizer fixed while comparing training objectives, then score both models with the same unsmoothed evaluation loss. Recording the target convention is necessary before comparing loss values across implementations or interpreting a nonzero training-loss plateau. This distinction makes debugging comparisons more interpretable.

(Notice what a reviewer would flag in it: "demonstrate" is strong for one hand-made example, and the last sentence adds nothing. Do better in yours.)

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Two labs report training losses of 1.9 and 2.1 for the same model, both 'with label smoothing 0.1'. Can you conclude the first lab's model is better?"* Answer aloud before reading on. *(A good answer says no: each lab may use a different smoothing convention, so their training losses score different targets and have different floors, as your built-in and exclude-correct columns show. The fair comparison scores both models on the same held-out data with one fixed, unsmoothed evaluation loss (or BLEU), and names the convention whenever a training loss is reported.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- “Why not compare the smallest reported training losses?” *Different targets define different objectives and floors; score both predictions under one evaluation distribution.*
- “What would establish a calibration benefit?” *A held-out reliability analysis with bin counts and repeated training seeds, not this confidence sweep.*

### 📓 Act: the researcher's log

Create `work/chapters/ch10/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 10, training and inference
Date (include timezone):
Question:    Does more confidence on the correct word always lower the loss? Do two "label smoothing 0.1" implementations agree?
Prediction:  (🧠) plain loss 0.9→0.99: up / down: __ ; smoothed loss: up / down: __
             (🔬) built-in vs exclude-correct agree within 1e-6: yes / no: __ ; built-in lowest at: __
Setup:       code/research/experiments/ch10_smoothing.py --out work/chapters/ch10/mine; CPU, OMP_NUM_THREADS=4; float64; nothing random
Result:      plain __ → __; exclude-correct __ → __; built-in __, __, __ (reference: 0.105361 → 0.0100503; 0.434944 → 0.579424; 0.502618, 0.352548, 0.43708)
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output. Replace the template line with one word and a reason: "hit" if both 🧠 directions were right (plain down, smoothed up) *and* you predicted the implementations disagree; "near" if the 🧠 directions were right but you expected the implementations to agree; "miss" if either 🧠 direction was wrong. Keep the decision record and any protocol amendments. At the monthly [mentor review](../MENTOR.md), use this entry as evidence for your five-skill self-score.

**Open questions this chapter leaves** (pick one for "Next"):

- When can a better smoothed training loss come with a worse perplexity? ([Chapter 16](16_probability_and_information_theory.md), which splits the smoothed loss into entropy plus KL)
- Does smoothing improve a translation reproduction under matched tuning and several seeds? ([Chapter 23](23_reproducing_the_paper.md))
- Which convention do real open-source training codebases use, and do their papers report it? ([Chapter 45](45_reading_real_code.md), reading real code)

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch10/log.md ABSTRACT=work/chapters/ch10/mine/abstract.md \
  RESULTS=work/chapters/ch10/mine/results.md RAW=work/chapters/ch10/mine/raw.txt > work/chapters/ch10/mine/critique_prompt.txt
```

Read the critique, wait at least an hour, then save it (with the model and date) under "Critique received" and write three lines under "My response": **agree** / **disagree, with evidence** / **next step**. Then make the highest-leverage revision.

## ✅ Check yourself

1. Why can the decoder be trained on all positions at once but must generate one token at a time? *(In training the whole true target is known, so it is fed in shifted right and the causal mask keeps each position from seeing later ones; one parallel pass computes every position's prediction. In generation the input at step $t+1$ is the model's own output at step $t$, which does not exist until step $t$ has run.)*
2. With $\epsilon=0.1$ and $V=4$, what's the smoothed target for correct class 2? *([0.033, 0.033, 0.9, 0.033])*
3. Compute the peak learning rate for $d_\text{model}=1024$, warmup 4000. *($(1024\cdot4000)^{-0.5}\approx4.9\times10^{-4}$)*
4. Give two reasons for warmup. *(Adam's second-moment estimate $v_t$ rests on very few gradients at the start, so early steps can be badly scaled; and post-LN Transformers have large gradients near the output at initialization, so a full-size early step can push the model into a region it never recovers from.)*
5. Why does beam search need a length penalty? *(Every extra token adds a negative log-probability to the score, so the raw sum prefers hypotheses that stop early. Dividing by $lp(Y)$ removes most of that bias.)*
6. What does a KV cache store, and why is that valid only with a causal mask? *(The keys and values of every past position, in every layer and head. With a causal mask, position $i$'s keys and values depend only on tokens $1..i$, so appending new tokens never changes them. Without the mask, earlier positions would attend to the new token, their hidden states would change, and the cached keys and values of every layer above the first would be stale.)*
7. Why is BLEU computed at corpus level? *(A single sentence often has no matching 4-gram, so its geometric mean is 0. Summing n-gram counts and lengths over thousands of sentences gives stable precisions and a meaningful brevity penalty.)*

## Sources

All URLs were opened on 2026-12-08. The paper was read in arXiv version 7 (HTML and PDF). Library behaviour was read in the PyTorch 2.15 pages and confirmed with PyTorch 2.15.0 here where marked “run”. The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_10_training.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani and 7 co-authors, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7: <https://arxiv.org/html/1706.03762v7>). Table 3: dev perplexity 4.92, rows (D) 24.6 and 25.3 against 25.8, and the caption on per-wordpiece perplexities (§10.2, §10.3, §10.6, §10.9); §5.4, label smoothing 0.1 and “This hurts perplexity …” (§10.3); §5.3, Adam's values and Eq. 3 with 4000 warmup steps (§10.4, §10.5); §5.4 and §6.3, residual dropout and the one mention of attention dropout (§10.6); §6.1, checkpoint averaging at 10-minute intervals, beam size 4, α = 0.6, input length + 50 (§10.6, §10.8); §5.1, batching (§10.7); Table 2, 27.3 BLEU for the base model (§10.11). Accessed 2026-12-08.
2. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision”, 2015, <https://arxiv.org/abs/1512.00567>, §7 (label smoothing, against a model that “becomes too confident”; their target is (1 − ε)δ + ε·u(k) with u(k) = 1/K, which puts part of ε on the correct class, the same convention as PyTorch's; 🧠, §10.3). Accessed 2026-12-08.
3. The authors' code: *tensor2tensor*, <https://github.com/tensorflow/tensor2tensor>. [`layers/common_layers.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/common_layers.py): `low_confidence = (1.0 - confidence) / to_float(vocab_size - 1)`, the exclude-correct convention of §10.3. [`models/transformer.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py): `attention_dropout` and `relu_dropout` exist as settings (§10.6); `learning_rate_decay_scheme = "noam"` (§10.5). Accessed 2026-12-08.
4. *PyTorch 2.15 documentation*, PyTorch Foundation. [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html): with `label_smoothing` “the targets become a mixture of the original ground truth and a uniform distribution”; `ignore_index` (§10.2, §10.3; run: the targets 0.925 and 0.025 at four classes). [`Adam`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html) and [`LambdaLR`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LambdaLR.html) (§10.4, §10.5). [Automatic Mixed Precision](https://docs.pytorch.org/docs/2.15/amp.html): `torch.autocast` with `torch.bfloat16` (§10.11). Accessed 2026-12-08.
5. D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980>, Algorithm 1 (the update with bias correction; defaults β₁ = 0.9, β₂ = 0.999; §10.4), and I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization”, ICLR 2019, <https://arxiv.org/abs/1711.05101> (AdamW; §10.4). Accessed 2026-12-08.
6. T. B. Brown and 30 co-authors, “Language Models are Few-Shot Learners”, 2020, <https://arxiv.org/abs/2005.14165>, Appendix B (β₂ = 0.95; cosine decay “down to 10% of its value”), and H. Touvron and 13 co-authors, “LLaMA: Open and Efficient Foundation Language Models”, 2023, <https://arxiv.org/abs/2302.13971> (AdamW, β₂ = 0.95, final learning rate 10% of the maximum; §10.4, §10.5). Accessed 2026-12-08.
7. R. Xiong and 9 co-authors, “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745> (why post-LN needs warmup; §10.5). Accessed 2026-12-08.
8. Y. Wu and 30 co-authors, “Google's Neural Machine Translation System”, 2016, <https://arxiv.org/abs/1609.08144>, Eq. 14 (the length penalty lp(Y) = (5 + |Y|)^α / (5 + 1)^α and why un-normalized beam search favours short outputs; §10.8). Accessed 2026-12-08.
9. A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, “The Curious Case of Neural Text Degeneration”, ICLR 2020, <https://arxiv.org/abs/1904.09751> (maximization gives text that is “bland, incoherent, or gets stuck in repetitive loops”; top-k; nucleus sampling from “the smallest set” whose probability mass reaches p; §10.8). Accessed 2026-12-08.
10. K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, “BLEU: a Method for Automatic Evaluation of Machine Translation”, ACL 2002, <https://aclanthology.org/P02-1040.pdf> (the geometric mean of modified precisions, N = 4 with uniform weights, the brevity penalty e^(1−r/c), computed over a test corpus; §10.9), and M. Post, “A Call for Clarity in Reporting BLEU Scores”, WMT 2018, <https://arxiv.org/abs/1804.08771> (sacreBLEU; §10.9, §10.11). Accessed 2026-12-08.
11. Hugging Face, dataset card [`wmt/wmt14`](https://huggingface.co/datasets/wmt/wmt14) (the `de-en` subset; the older name `wmt14` redirects to it; §10.11). Accessed 2026-12-08.

**Secondary sources to expand with**

- R. Müller, S. Kornblith and G. Hinton, “When Does Label Smoothing Help?”, NeurIPS 2019, <https://arxiv.org/abs/1906.02629>: what smoothing does to calibration and to the learned representations.
- D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: textbook treatment of beam search, sampling and BLEU.
- Hugging Face, *Generation strategies*, <https://huggingface.co/docs/transformers/generation_strategies>: greedy, beam and sampling decoding as implemented in a production library.
- A. Rush and others, *The Annotated Transformer*, <https://nlp.seas.harvard.edu/annotated-transformer/>: the same optimizer, schedule and label smoothing in runnable code.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), <https://www.deeplearningbook.org/>: the optimization chapter for momentum, adaptive methods and learning-rate schedules.

**Unverified claims**

- The origin of the name “Noam” (§10.5): tensor2tensor names the schedule `noam`, but no page opened says whom it honours. Labelled (unverified) in the text.
- “Production LLM serving relies on” KV caching (§10.8): no survey was opened for it as a universal claim. Labelled (unverified) in the text.
- “β₂ of 0.95–0.98” for modern LLMs (§10.4): 0.95 was confirmed for GPT-3 and LLaMA, and 0.98 for RoBERTa (<https://arxiv.org/abs/1907.11692>); “typically” was not checked beyond these.
- “≈ 3K per GPU” (§10.7): the chapter's division of 25,000 by 8. The paper does not say how a batch was split across GPUs.
- Checkpoint averaging “sits in a flatter, better-generalizing spot” (§10.6): the chapter calls it a common interpretation; no source was opened.
- “Without warmup, post-LN Transformers often diverge” (§10.5): Xiong et al. report unstable training and worse results without warmup; “often diverge” is the chapter's wording.
- Greedy and beam search as described in §10.8, temperature, and the complexity counts for KV caching: standard material and the chapter's own arithmetic; no page-level source was opened.
- “Far more throughput than the paper's P100s” for a modern GPU (§10.11): not checked. The paper's own figure for a P100 is 9.5 TFLOPS.

Next: [Chapter 11: Using Transformers in practice →](11_using_transformers_in_practice.md)
