# Chapter 12: After the paper: how the Transformer evolved

> **Level:** 301–401.
> **Goal:** Connect the 2017 design to today's LLMs: the history, what changed in the architecture and why, and how scaling turned a translation model into general-purpose AI.
> **Code:** `code/07_modern_blocks.py` implements RMSNorm, SwiGLU, RoPE, grouped-query attention and online-softmax (FlashAttention's core idea), each with a self-check. · notebook: [notebooks/nb12_after_the_paper.ipynb](../notebooks/nb12_after_the_paper.ipynb)

---

## 12.1 A short history

| Year | Milestone | What it added |
|---|---|---|
| 2017 | **Attention Is All You Need** | the architecture; SOTA translation |
| 2018 | **GPT** (OpenAI) | decoder-only; *generative pre-training* on unlabeled text, then fine-tune |
| 2018 | **BERT** (Google) | encoder-only; *masked* language modeling; dominated NLP benchmarks |
| 2019 | **GPT-2** (1.5B) | pre-LN; showed zero-shot abilities emerging from scale |
| 2019 | **T5** | "every task is text-to-text"; encoder–decoder; relative position biases |
| 2020 | **Scaling laws** (Kaplan et al.) | loss falls as a smooth power law in parameters, data and compute |
| 2020 | **GPT-3** (175B) | in-context (few-shot) learning from prompts alone (the induction-head mechanism behind in-context copying is measured in Chapter 20.8) |
| 2020 | **Vision Transformer (ViT)** | images as sequences of 16×16 patches; Transformers beyond text |
| 2020–21 | **AlphaFold 2** | attention-based architecture for protein structure |
| 2021 | **RoPE**, **ALiBi** | better position handling, length extrapolation |
| 2021 | **Switch Transformer**, **LoRA** | mixture-of-experts at scale; cheap fine-tuning (Chapter 17) |
| 2022 | **Chinchilla** | compute-optimal training: ~20 tokens per parameter |
| 2022 | **FlashAttention** | exact attention, much faster, with $O(n)$ memory |
| 2022 | **InstructGPT → ChatGPT** | instruction tuning + RLHF turns an LM into an assistant |
| 2023 | **Llama**, **Mistral/Mixtral**, GPT-4, Claude | the "modern recipe" (below); open-weight models; MoE |
| 2024– | long context (100K–1M+ tokens), multimodality, reasoning models trained with RL | |

The core block, attention + FFN + residuals + normalization, is still the 2017 design.

---

### 🧠 Think: the question behind this chapter

Attention's usual code builds the whole table of scores (every query against every key, Chapter 6) and stores it before taking the softmax. For long inputs that table is huge. In 2022 [Dao and colleagues](../paper/explainers/dao_flashattention_2205.14135.md) asked: **can you get exactly the same attention output without ever storing that table?** Many earlier attempts had saved memory by *approximating* attention. FlashAttention instead keeps the operation and only changes the order of the arithmetic: it walks over the keys a block ("chunk") at a time and keeps running totals for the softmax (§12.8 shows how). You can test the "same output" claim yourself in a few lines of code.

Predict two things. (1) When the chunked method and the ordinary method compute the same attention row in 32-bit floats, is the largest difference between their outputs exactly 0, tiny but nonzero (below 0.00001), or larger? (2) If every score is multiplied by 100 (much sharper softmax), does that difference get bigger, smaller or stay the same?

Prediction: ____ (write it in your log before continuing)

## 12.2 Three ways to pre-train

Once the architecture existed, the key question was what task to train it on, with no human labels, on all the text on the internet.

| Objective | Model | Example |
|---|---|---|
| **Causal LM**: predict the next token | GPT (decoder-only) | "The cat sat on the" → "mat" |
| **Masked LM**: predict hidden tokens using both sides | BERT (encoder-only) | "The cat [MASK] on the mat" → "sat" |
| **Span corruption / denoising** | T5, BART (encoder–decoder) | "The cat <X> mat" → "<X> sat on the" |

Causal LM won for general-purpose models. It's the simplest, every token is a training signal, and generation comes for free. **The modern LLM is a decoder-only Transformer trained on next-token prediction**, the same task as `code/03_train_tiny_gpt.py`, scaled up roughly a million times in data and parameters.

---

## 12.3 The modern recipe vs. the 2017 paper

| Component | 2017 paper | Typical modern LLM (Llama-style) | Why |
|---|---|---|---|
| Structure | encoder–decoder | **decoder-only** | simplest; one objective; generation built in |
| Norm placement | post-LN | **pre-norm** | stable deep training, less warmup sensitivity |
| Norm type | LayerNorm | **RMSNorm** | cheaper, equally good |
| FFN | ReLU, $d_\text{ff}=4d$ | **SwiGLU** (gated), $d_\text{ff}\approx\frac83 d$ | better quality per parameter |
| Positions | sinusoidal, added to input | **RoPE**, rotates $q$ and $k$ | relative positions exactly; better long context |
| Attention heads | MHA | **GQA** (grouped-query) | smaller KV cache → faster, cheaper inference |
| Attention kernel | naive | **FlashAttention** | same math, far less memory traffic |
| Biases | yes | usually **none** | simpler; no loss in quality |
| Dropout | 0.1 | often **0** during pre-training | huge data means little overfitting |
| Optimizer / LR | Adam + inverse-sqrt | **AdamW** + warmup + cosine decay, grad clipping | Chapter 18 (values for GPT-3/Llama in 18.11) |
| Precision | fp32 (presumably; the paper does not say) | **bf16** mixed precision | 2× memory/speed (Chapter 18.9) |
| Context length | ~100 tokens (unverified: the paper states no limit) | **8K–1M tokens** | |
| Size | 65M / 213M params | billions to hundreds of billions; MoE | scaling laws |

Each is explained below. `code/07_modern_blocks.py` assembles them into a `ModernBlock`, and Chapter 19 is a lab where you build every row of this table from scratch, with a checkpoint test per component.

---

## 12.4 Pre-norm and RMSNorm

**Pre-norm** moves normalization to the input of each sub-layer: $x + F(\text{Norm}(x))$, plus one final norm before the output layer. The residual path is now a clean identity from input to output, so gradients flow unimpeded (Chapter 8.10). You implemented this as lab challenge 5.

**RMSNorm** drops LayerNorm's mean subtraction and bias:
$$\text{RMSNorm}(x)=\frac{x}{\sqrt{\frac1d\sum_i x_i^2+\epsilon}}\odot g$$
It's slightly cheaper and works just as well in practice.

## 12.5 SwiGLU feed-forward

$$\text{FFN}_\text{SwiGLU}(x)=\big(\text{SiLU}(xW_1)\odot xW_3\big)W_2,\qquad \text{SiLU}(z)=z\cdot\sigma(z)$$
Here $x$ is a row vector, $W_1,W_3\in\mathbb R^{d\times d_\text{ff}}$ and $W_2\in\mathbb R^{d_\text{ff}\times d}$.
One branch ($xW_3$) carries content; the other ($\text{SiLU}(xW_1)$) acts as a smooth, learned **gate** that decides how much passes. Since there are three matrices instead of two, $d_\text{ff}\approx\frac83d$ keeps the parameter count equal to a $4d$ ReLU FFN (the demo prints 2,096,640 vs 2,097,152). [Shazeer (2020)](https://arxiv.org/abs/2002.05202) found that the gated variants gave the best pre-training perplexities and better results on many downstream tasks.

## 12.6 RoPE: rotary position embeddings

Instead of adding a position vector to the input, **rotate** each query and key, pair of dimensions by pair, by an angle proportional to its position: the same frequencies $\theta_i=10000^{-2i/d}$ as the paper's sinusoids. Because rotations compose, $(R_m q)\cdot(R_n k)=q\cdot R_{n-m}k$:

> **The attention score depends only on the relative distance $n-m$.**

The demo verifies it: score(pos 3, pos 7) = score(pos 10, pos 14) = −16.29802. Proof: Chapter 17.4. It's a direct descendant of the paper's observation that "$PE_{pos+k}$ is a linear function of $PE_{pos}$" (Chapter 8.7), applied where it matters: inside the dot product. Variants (position interpolation, NTK scaling, YaRN) stretch the frequencies to extend context length after training.

## 12.7 Multi-query and grouped-query attention

During generation, the KV cache (Chapter 10.8) stores $K$ and $V$ for every layer, head and past token. For long contexts it can exceed the model's own weights in size. **Multi-query attention** (Shazeer, 2019) shares one $K,V$ head across all query heads; **grouped-query attention** (2023) is the compromise: e.g. 8 query heads share 2 KV heads, giving a 4× smaller cache with little quality loss.

## 12.8 FlashAttention: same math, smarter memory

Naive attention writes the full $n\times n$ score matrix to GPU main memory (HBM), reads it back for softmax, writes again, reads again for $\times V$. For long sequences this **memory traffic**, not arithmetic, is the bottleneck. FlashAttention (Dao et al., 2022) processes $K,V$ in **tiles** that fit in fast on-chip memory, computing softmax **online** with a running max and sum, rescaling partial results as new tiles arrive:
$$m\leftarrow\max(m, \max s_\text{tile}),\quad \ell\leftarrow \ell\,e^{m_\text{old}-m}+\textstyle\sum e^{s_\text{tile}-m},\quad \text{acc}\leftarrow\text{acc}\,e^{m_\text{old}-m}+e^{s_\text{tile}-m}V_\text{tile}$$
The result is **exact** (not an approximation; `online_softmax_attention` in the demo matches the ordinary computation to float rounding, `torch.allclose` with `atol=1e-5`), the $n\times n$ matrix is never stored ($O(n)$ memory), and it runs several times faster. "Exact" is a strong word for floating-point code, and it is the claim the 🧠 question tests: the same operator, summed in a different order, can differ in the last bits. The 🔬 experiment at the end of this chapter measures by how much, across chunk sizes, seeds and a sharpened score scale, against a tolerance fixed in advance. Chapter 15.13 counts the cached arrays of a Transformer block and shows which one FlashAttention avoids. In PyTorch, `F.scaled_dot_product_attention` uses such kernels automatically on supported GPUs.

## 12.9 Efficient and long-context attention

The $O(n^2)$ cost (Chapter 8.13) prompted many alternatives:
- **Sparse / local attention** (Longformer, BigBird, Mistral's sliding window): each token attends to a window plus a few global tokens. That's the paper's own "restricted self-attention" idea from Table 1.
- **Linear attention** (Performer, etc.): replace $\exp(q\cdot k)$ with a kernel $\phi(q)\cdot\phi(k)$, giving $O(n)$ (Chapter 8.9).
- **State-space models / recurrent hybrids** (Mamba, RWKV): bring back recurrence with parallel training. Several recent models mix SSM and attention layers.

In practice, exact attention with FlashAttention + GQA + RoPE scaling remains the default for most frontier models. Chapter 25 implements and measures each of these: the tiled FlashAttention forward and backward, sliding-window and linear attention, PI/NTK/YaRN context extension, a Mamba-style selective SSM, and speculative decoding.

## 12.10 Mixture of Experts (MoE)

Replace each FFN with $E$ expert FFNs and a small **router** that sends each token to its top-$k$ experts (often $k=1$ or $2$). FFN parameters grow $E$-fold (attention and embeddings are shared, so Mixtral 8×7B has about 47B parameters, not 56B), but compute per token depends on $k$, not $E$, so it stays about constant as $E$ grows. Examples: Switch Transformer, Mixtral 8×7B, and several frontier models. It extends the "FFN as memory" view (Chapter 8.11): more memory, same compute.

[Chapter 35 §§35.2](35_reasoning_agents_rag_moe.md#352-mixture-of-experts-the-ffn-as-a-memory-you-can-enlarge-for-free)–35.6 implements a mixture-of-experts layer, its load balancing and sparse upcycling, and measures them.

## 12.11 Scaling laws

Kaplan et al. (2020) found test loss falls as a **power law** in model size $N$, data $D$ and compute $C$, $L(N)\approx (N_c/N)^{\alpha_N}$, smoothly across many orders of magnitude, with architecture details mattering much less than scale. Chinchilla (Hoffmann et al., 2022) refined the compute-optimal balance to roughly **20 training tokens per parameter**, with $C\approx6ND$ (Chapter 8.14). This is a compute-budget heuristic under that study’s assumptions, not a universal data requirement. Chinchilla's fitted loss also has an irreducible term $E$ that no amount of scale removes; its usual interpretation as the entropy of text is in Chapter 16.6.

The paper's Table 3 row (C) ("bigger models are better") was the first glimpse.

Read §12.11 as a research question with evidence. The question: *for a fixed compute budget, how should you split it between a bigger model and more training tokens?* Kaplan et al. answered "mostly a bigger model"; Chinchilla's evidence was a new fit over more than 400 training runs (70M to over 16B parameters, 5 to 500 billion tokens), and a 70B model trained on 1.4 trillion tokens that beat the 280B Gopher at about the same compute. That rules out "grow parameters much faster than data" for that setting; it does not show the ratio holds for other data, architectures or for models trained far past compute-optimal to be cheap at inference ([explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md)).

## 12.12 From language model to assistant

A pre-trained LM continues text; it doesn't follow instructions. Turning it into an assistant takes:
1. **Supervised fine-tuning (SFT)** on examples of instructions and good responses.
2. **Preference optimization**: RLHF (train a reward model on human comparisons, optimize with RL), or simpler methods like DPO, or AI-feedback approaches such as Constitutional AI.
3. Increasingly, **reinforcement learning on verifiable tasks** (math, code) to train extended step-by-step reasoning.

[Chapter 35 §§35.9](35_reasoning_agents_rag_moe.md#359-reasoning-by-prompting-chain-of-thought-and-self-consistency)–35.12 covers what came next: chain of thought, ReAct agents and RL for reasoning.

The network underneath is still the decoder-only Transformer you built. Chapter 24 turns this section into a runnable pipeline on the lab GPT (SFT with loss masking, a reward model, RLHF/GRPO, DPO, RLVR) and measures what goes wrong when the reward is a proxy.

## 12.13 Beyond text

The Transformer is a general **set/sequence processor**: anything you can cut into tokens works.
- **Images:** ViT splits an image into 16×16 patches, linearly embeds each, and adds positions. It's then a standard encoder.
- **Audio:** Whisper converts audio spectrograms to token-like frames, followed by an encoder–decoder.
- **Multimodal LLMs:** image/audio encoders produce tokens that are fed into a decoder-only LM alongside text.
- **Science:** proteins (AlphaFold 2's attention-based Evoformer), chemistry, weather, genomics.
- **Decision-making:** robotics policies, game agents.

Chapter 26 builds each of these in miniature (a ViT on MNIST, CLIP zero-shot, a Whisper-shaped encoder–decoder, a LLaVA-style vision-language model) from this tutorial's own encoder and GPT. The authors anticipated this in their conclusion: "We plan to extend the Transformer to problems involving input and output modalities other than text and to investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video."

---

### 🔬 Do: an experiment, end to end

**Research move: an equivalence test across a grid, with a stress condition and a tolerance fixed in advance.** "Same answer" is never literally checked; you choose a tolerance before running, sweep every setting that could break the equivalence (here chunk size), add a condition designed to stress the trickiest step (here very large scores, which force the running maximum to be rescaled), and repeat over seeds.

- **Hypothesis.** The online recurrence agrees with stable materialized attention (the ordinary max-subtracted softmax that stores the whole score row) within `1e-5` for every chunk size, scale and seed.
- **Prediction.** You wrote it in the 🧠 block; do not change it now.
- **Design.** Reuse `online_softmax_attention` in `code/07_modern_blocks.py`. Hold a query of width 16, 37 keys and values of width 8 fixed within each comparison. Sweep chunks 1, 5 and 37 at query multipliers 1 and 100, using seeds 0, 1 and 2 in float32 (18 rows). The dense stable softmax is the matched baseline; multiplying the query by 100 stresses the running-maximum rescaling. This computes one attention row, not a GPU kernel benchmark.
- **Metric.** Maximum absolute difference from the baseline output (`max_abs_error`), not rounded printed equality.
- **Variance source.** Seeds 0, 1 and 2 redraw the query, keys and values; report the largest error across all 18 rows, and look at how it moves with the seed.

From the repository root (CPU; no downloads; under a second). The `mine/` folder keeps your run apart from the author's reference files, which sit directly in `runs/research/reference/ch12/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch12_online_softmax.py --out work/chapters/ch12/mine
```

Fill this table from *your* output before reading the reference (one row per seed, scale and chunk; 18 rows):

| seed | score_scale | chunk | max_abs_error | below 1e-5? |
| --- | --- | --- | --- | --- |
| 0 | 1 | 1 | | |
| … | | | | |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch12/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch12; smoke=False
seed | score_scale | chunk | max_abs_error
0 | 1 | 1 | 1.78814e-07
0 | 1 | 5 | 1.49012e-07
0 | 1 | 37 | 1.04308e-07
0 | 100 | 1 | 0
0 | 100 | 5 | 0
0 | 100 | 37 | 0
1 | 1 | 1 | 1.78814e-07
1 | 1 | 5 | 1.19209e-07
1 | 1 | 37 | 1.19209e-07
1 | 100 | 1 | 0
1 | 100 | 5 | 0
1 | 100 | 37 | 0
2 | 1 | 1 | 5.96046e-08
2 | 1 | 5 | 5.96046e-08
2 | 1 | 37 | 3.53903e-08
2 | 100 | 1 | 0
2 | 100 | 5 | 0
2 | 100 | 37 | 0
```

**Analysis.** Why can changing summation order produce a tiny error without changing the mathematical operator? Why do the saturated rows (scale 100) agree *exactly*? (Hint: at scale 100 one score dominates, so the softmax is essentially one-hot and both methods return that one value row.) Does that make scale 100 a strong stress test or a weak one?

**What would change your mind.** A reproducible error above `1e-5` on any row, or a non-finite output, would challenge the implementation; inspect tile boundaries and rescaling first. If the errors grew steadily with the number of chunks, the recurrence would be accumulating rounding in a way the hypothesis does not allow for.

**What this does not show.** Numerical agreement says nothing about speed or memory traffic: this is a Python loop on a CPU, so it does not reproduce FlashAttention's fused on-chip execution, and no CPU timing here is evidence of a speedup. It tests one query row and the forward pass only; gradients are untested, and so are adversarial score patterns (a later tile whose maximum is much larger than everything before it).

### 🛠 Build: the artefact

Keep a chunk-and-scale error table with a diagram of the running maximum, denominator and numerator under `work/chapters/ch12/mine/`: the driver writes `raw.txt`, `results.json` and `environment.json` (with source hashes) there. Write `results.md` yourself: your filled table, the largest error across all 18 rows, and a short description of your diagram that names the running maximum, the denominator and the numerator (or embed a photo of it). Add your `abstract.md` in the same folder and your log at `work/chapters/ch12/log.md`. Compare with the author's reference files directly in `runs/research/reference/ch12/`; do not copy them.

**Done when** this prints `ok`: all 18 rows of your own run are finite and below `1e-5`, your `results.md` describes the running maximum, your abstract exists, and your log holds a scored prediction (the last `grep` rejects the unedited template line). On a fresh clone `work/chapters/ch12/mine/` does not exist, so it fails. The command cannot check that you present no CPU timing as a FlashAttention speedup; check that yourself.

```bash
.venv/bin/python -c "import json, math; r=json.load(open('work/chapters/ch12/mine/results.json')); assert len(r) == 18 and all(math.isfinite(x['max_abs_error']) and x['max_abs_error'] < 1e-5 for x in r)" \
  && grep -qi "running max" work/chapters/ch12/mine/results.md \
  && test -s work/chapters/ch12/mine/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch12/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "same math, different order" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Computing softmax attention a chunk at a time gave the same output as the ordinary method to within ____, for every chunk size I tried."
- *Why (40 s):* "The online method keeps a running maximum and two running sums. When a later chunk has a bigger maximum, it ____ both sums, so old and new exponentials ____."
- *Evidence (40 s):* "Across 18 runs (3 seeds × 2 scales × 3 chunk sizes) the largest difference was ____; with scores ×100 it was ____."
- *Caveat (20 s):* "Numerical equivalence on a CPU does not measure ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** walk through a later tile whose maximum exceeds the old maximum; write the update for $m$, $\ell$ and acc, and explain why both accumulated sums must be rescaled. Revisit it tomorrow and next week; `code/research/anki_export.py` turns it into a flashcard (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own in `work/chapters/ch12/mine/abstract.md` from *your* numbers first, then compare with the author's model abstract (also in `runs/research/reference/ch12/abstract.md`):

> We evaluated the tutorial’s online-softmax attention against a materialized stable-softmax baseline on CPU. Each comparison used one query, 37 keys, query width 16 and value width 8. Across three seeds, chunk sizes 1, 5 and 37, and query multipliers 1 and 100, the largest absolute output difference was 1.78814e-07. All measured outputs were finite. The strongly scaled queries produced zero measured difference in this sweep, whereas ordinary scores exposed small summation-order effects. These observations support numerical agreement for the tested float32 inputs and tile boundaries. They neither prove correctness for every input nor demonstrate the memory-traffic or throughput gains of a fused GPU implementation. The recurrence retains a running maximum and rescales previous partial sums, which explains why changing tiles can preserve the operator. Further validation should test more adversarial score patterns and gradients before measuring a hardware implementation with synchronized timing and an explicit memory budget. Backward remains untested.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your scale-100 rows show zero error. Isn't that your strongest evidence that the rescaling works?"* Answer aloud before reading on. *(A good answer says no, it is the weakest: at scale 100 one score dominates, the softmax is effectively one-hot, and both methods return the same single value row whether or not the rescaling is right. A stress test that a broken implementation would also pass is not a stress test. The answer then designs a sharper one: put the largest score in the *last* chunk, so every earlier partial sum must be rescaled, and check the error there.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- “Why not report the Python loop’s speed as FlashAttention performance?” *It does not reproduce fused on-chip execution or GPU memory traffic.*
- “What breaks a recurrence that passes random tests?” *A later tile with a much larger maximum can expose missing rescaling; underflow and backward errors need separate checks.*

### 📓 Act: the researcher's log

Create `work/chapters/ch12/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 12, after the paper
Date (include timezone):
Question:    Does computing attention a chunk at a time change its output? Does multiplying the scores by 100 make the difference bigger or smaller?
Prediction:  (🧠) largest difference: exactly 0 / below 1e-5 / larger: __ ; at scale 100: bigger / smaller / same: __
Setup:       code/research/experiments/ch12_online_softmax.py --out work/chapters/ch12/mine; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; chunks 1, 5, 37; scales 1, 100; float32
Result:      largest difference __ (scale 1), __ (scale 100) (reference: 1.78814e-07; 0)
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output. Replace the template line with one word and a reason: "hit" if you said *below 1e-5 but not exactly zero* at scale 1 and *smaller* at scale 100; "near" if the first half was right but you expected large scores to make the difference bigger (a reasonable guess that the measurement refutes); "miss" if you expected a difference above `1e-5`. Keep the decision record and any protocol amendments. At the monthly [mentor review](../MENTOR.md), use this entry as evidence for your five-skill self-score.

**Open questions this chapter leaves** (pick one for "Next"):

- How can the backward pass avoid storing the full attention matrix? ([Chapter 15](15_backprop_by_hand.md), then [Chapter 25](25_efficient_attention_and_ssms.md)'s tiled backward)
- When does an exact tiled implementation actually win on real shapes and a real GPU? ([Chapter 25](25_efficient_attention_and_ssms.md); [Chapter 32](32_profiling_and_optimization.md) for timing it properly)
- Does the 20-tokens-per-parameter rule of §12.11 hold for small models like the ones in this book? ([Chapter 22](22_scaling_and_systems.md); [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch12/log.md ABSTRACT=work/chapters/ch12/mine/abstract.md \
  RESULTS=work/chapters/ch12/mine/results.md RAW=work/chapters/ch12/mine/raw.txt > work/chapters/ch12/mine/critique_prompt.txt
```

Read the critique, wait at least an hour, then save it (with the model and date) under "Critique received" and write three lines under "My response": **agree** / **disagree, with evidence** / **next step**. Then make the highest-leverage revision.

## ✅ Check yourself

1. Why did decoder-only models become dominant? *(One simple objective, next-token prediction, gives a training signal at every token of unlabeled text; generation comes built in; and any task can be phrased as text to continue, so one model covers many tasks.)*
2. Write RMSNorm. How does it differ from LayerNorm? *($x/\sqrt{\frac1d\sum_i x_i^2+\epsilon}\odot g$. It skips LayerNorm's mean subtraction and has no bias $\beta$, so it rescales but does not re-center.)*
3. Why does RoPE make attention scores depend only on relative position? *(Rotations are orthogonal and compose by adding angles: $(R_mq)\cdot(R_nk)=q^\top R_m^\top R_nk=q^\top R_{n-m}k$, so only the offset $n-m$ appears.)*
4. What does GQA reduce, and why does that matter for long-context inference? *(The number of key/value heads, and so the KV cache, by the factor $H/H_{kv}$. At long context the cache can outgrow the weights, and every generated token must read all of it, so a smaller cache means more sequences in memory and faster steps.)*
5. Is FlashAttention an approximation? What problem does it actually solve? *(No: it computes the same attention, up to float rounding. It solves memory traffic: by working in tiles with an online softmax it never writes the $n\times n$ score matrix to GPU main memory, so extra memory is $O(n)$ and the kernel runs faster.)*
6. Roughly how many tokens should a compute-optimal 7B model be trained on? *(~140B)*

## Sources

All URLs were opened on 2026-12-08. Each row of the history table and each “after the paper” claim was compared with the paper that introduced it (arXiv abstract page and PDF text). The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_12_after_paper.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani and 7 co-authors, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7: <https://arxiv.org/html/1706.03762v7>). The 2017 column of §12.3 (post-LN, ReLU with d_ff = 4d, sinusoids, dropout 0.1, Adam with the inverse-square-root schedule, 65 and 213 × 10⁶ parameters); Table 1's restricted self-attention (§12.9); Table 3 rows (C) (§12.11); the closing quotation from §7 (§12.13). Accessed 2026-12-08.
2. A. Radford, K. Narasimhan, T. Salimans and I. Sutskever, “Improving Language Understanding by Generative Pre-Training”, OpenAI, 2018, <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf> (a “12-layer decoder-only transformer”; generative pre-training, then fine-tuning), dated by OpenAI's post of June 11, 2018, <https://openai.com/index/language-unsupervised/> (§12.1, §12.2). Accessed 2026-12-08.
3. J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT”, 2018, <https://arxiv.org/abs/1810.04805> (masked language model; state of the art on eleven tasks; §12.1, §12.2). Accessed 2026-12-08.
4. A. Radford and 5 co-authors, “Language Models are Unsupervised Multitask Learners” (GPT-2), OpenAI, 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf> (1542M parameters; layer normalization “moved to the input of each sub-block”; zero-shot results; §12.1, §12.4). Accessed 2026-12-08.
5. C. Raffel and 8 co-authors, “Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer” (T5), *JMLR* 21, 2020, <https://arxiv.org/abs/1910.10683> (text-to-text; encoder–decoder; relative position embeddings; span corruption with sentinel tokens), and M. Lewis and 7 co-authors, “BART”, 2019, <https://arxiv.org/abs/1910.13461> (a denoising autoencoder) (§12.1, §12.2). Accessed 2026-12-08.
6. J. Kaplan and 9 co-authors, “Scaling Laws for Neural Language Models”, 2020, <https://arxiv.org/abs/2001.08361> (L(N) = (N_c/N)^α_N; “depends strongly on scale, weakly on model shape”; C ≈ 6NBS; N ∝ C^0.73; §12.1, §12.11). Accessed 2026-12-08.
7. T. B. Brown and 30 co-authors, “Language Models are Few-Shot Learners” (GPT-3), 2020, <https://arxiv.org/abs/2005.14165> (175 billion parameters; few-shot learning; pre-normalization as in GPT-2; §12.1, §12.3). Accessed 2026-12-08.
8. A. Dosovitskiy and 11 co-authors, “An Image is Worth 16x16 Words” (ViT), 2020, <https://arxiv.org/abs/2010.11929> (patches, linear embeddings, position embeddings, “a standard Transformer encoder”; §12.1, §12.13). Accessed 2026-12-08.
9. J. Jumper and others, “Highly accurate protein structure prediction with AlphaFold”, *Nature* 596, 2021, pp. 583–589, <https://www.nature.com/articles/s41586-021-03819-2> (entered in CASP14 in May–July 2020; published 15 July 2021; the Evoformer's attention-based components; §12.1, §12.13). Accessed 2026-12-08.
10. J. Su and 5 co-authors, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, 2021, <https://arxiv.org/abs/2104.09864> (θ_i = 10000^(−2(i−1)/d), “following Vaswani et al.”; the relative-position property; §12.1, §12.3, §12.6), and O. Press, N. A. Smith and M. Lewis, “Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation” (ALiBi), 2021, <https://arxiv.org/abs/2108.12409> (§12.1). Accessed 2026-12-08.
11. W. Fedus, B. Zoph and N. Shazeer, “Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity”, 2021, <https://arxiv.org/abs/2101.03961> (routing each token to a single expert, k = 1; §12.1, §12.10), and E. J. Hu and 7 co-authors, “LoRA”, 2021, <https://arxiv.org/abs/2106.09685> (§12.1). Accessed 2026-12-08.
12. J. Hoffmann and 21 co-authors, “Training Compute-Optimal Large Language Models” (Chinchilla), 2022, <https://arxiv.org/abs/2203.15556> (over 400 models, 70 million to over 16 billion parameters, 5 to 500 billion tokens; Chinchilla, 70 billion parameters and 1.4 trillion tokens, against the 280-billion Gopher at the same compute; FLOPs ≈ 6ND; the fitted loss E + A/N^α + B/D^β; §12.1, §12.11). The “20 tokens per parameter” figure is 1.4 trillion ÷ 70 billion; the paper does not state it as a rule. Accessed 2026-12-08.
13. T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, 2022, <https://arxiv.org/abs/2205.14135> (exact; tiling between GPU high-bandwidth memory and on-chip SRAM; memory “linear in sequence length”; up to 7.6× faster on the attention computation for GPT-2, 15% to 3× end to end; 🧠, §12.1, §12.3, §12.8), and *PyTorch 2.15 documentation: `scaled_dot_product_attention`*, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html> (FlashAttention-2 is one of three implementations, chosen automatically; §12.8). Accessed 2026-12-08.
14. L. Ouyang and 19 co-authors, “Training language models to follow instructions with human feedback” (InstructGPT), 2022, <https://arxiv.org/abs/2203.02155> (supervised fine-tuning, a reward model, then PPO), and OpenAI, “Introducing ChatGPT”, November 30, 2022, <https://openai.com/blog/chatgpt> (“a sibling model to InstructGPT”, trained with RLHF) (§12.1, §12.12). Accessed 2026-12-08.
15. H. Touvron and 13 co-authors, “LLaMA: Open and Efficient Foundation Language Models”, 2023, <https://arxiv.org/abs/2302.13971> (pre-normalization with RMSNorm, SwiGLU with dimension ⅔·4d, rotary embeddings, AdamW with a cosine schedule and gradient clipping at 1.0), and its code, [`llama/model.py`](https://github.com/meta-llama/llama/blob/main/llama/model.py) (`bias=False` on the linear layers), and H. Touvron and 67 co-authors, “Llama 2”, 2023, <https://arxiv.org/abs/2307.09288> (grouped-query attention for the larger models) (§12.1, §12.3). Accessed 2026-12-08.
16. A. Q. Jiang and 17 co-authors, “Mistral 7B”, 2023, <https://arxiv.org/abs/2310.06825> (grouped-query and sliding-window attention; §12.1, §12.9); A. Q. Jiang and 25 co-authors, “Mixtral of Experts”, 2024, <https://arxiv.org/abs/2401.04088> (8 experts, 2 chosen per token; “47B parameters, but only uses 13B active parameters”; §12.10), announced by Mistral AI on December 11, 2023, <https://mistral.ai/news/mixtral-of-experts/> (§12.1). Accessed 2026-12-08.
17. OpenAI, “GPT-4 Technical Report”, March 2023, <https://arxiv.org/abs/2303.08774>, and Anthropic, “Introducing Claude”, March 14, 2023, <https://www.anthropic.com/news/introducing-claude> (the 2023 row of §12.1). Accessed 2026-12-08.
18. B. Zhang and R. Sennrich, “Root Mean Square Layer Normalization”, NeurIPS 2019, <https://arxiv.org/abs/1910.07467> (ā_i = a_i / RMS(a) · g_i; “comparable performance against LayerNorm but reduces the running time by 7%∼64%”; §12.3, §12.4), and R. Xiong and 9 co-authors, “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745> (pre-LN; §12.3, §12.4). Accessed 2026-12-08.
19. N. Shazeer, “GLU Variants Improve Transformer”, 2020, <https://arxiv.org/abs/2002.05202> (FFN_SwiGLU(x) = (Swish₁(xW) ⊗ xV)W₂; the hidden size reduced “by a factor of ⅔”; “the GEGLU and SwiGLU variants produce the best perplexities”; §12.3, §12.5). Accessed 2026-12-08.
20. N. Shazeer, “Fast Transformer Decoding: One Write-Head is All You Need”, 2019, <https://arxiv.org/abs/1911.02150> (multi-query attention: “the keys and values are shared across all of the different attention heads”), and J. Ainslie and 5 co-authors, “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”, EMNLP 2023, <https://arxiv.org/abs/2305.13245> (an intermediate number of key-value heads) (§12.3, §12.7). Accessed 2026-12-08.
21. Long-context and efficient attention (§12.6, §12.9): S. Chen and 3 co-authors, “Extending Context Window of Large Language Models via Positional Interpolation”, 2023, <https://arxiv.org/abs/2306.15595>; B. Peng and 3 co-authors, “YaRN”, 2023, <https://arxiv.org/abs/2309.00071> (which also describes “NTK-aware” interpolation); I. Beltagy, M. E. Peters and A. Cohan, “Longformer”, 2020, <https://arxiv.org/abs/2004.05150>; M. Zaheer and 10 co-authors, “Big Bird”, 2020, <https://arxiv.org/abs/2007.14062>; K. Choromanski and 12 co-authors, “Rethinking Attention with Performers”, 2020, <https://arxiv.org/abs/2009.14794>; A. Gu and T. Dao, “Mamba”, 2023, <https://arxiv.org/abs/2312.00752>; B. Peng and 33 co-authors, “RWKV”, 2023, <https://arxiv.org/abs/2305.13048>; O. Lieber and 21 co-authors, “Jamba: A Hybrid Transformer-Mamba Language Model”, 2024, <https://arxiv.org/abs/2403.19887>. Accessed 2026-12-08.
22. From language model to assistant, and after (§12.1, §12.12): R. Rafailov and 5 co-authors, “Direct Preference Optimization”, 2023, <https://arxiv.org/abs/2305.18290>; Y. Bai and 50 co-authors, “Constitutional AI: Harmlessness from AI Feedback”, 2022, <https://arxiv.org/abs/2212.08073>; DeepSeek-AI, “DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning”, 2025, <https://arxiv.org/abs/2501.12948>; DeepSeek-AI, “DeepSeek-V3 Technical Report”, 2024, <https://arxiv.org/abs/2412.19437> (a mixture-of-experts model, 671B parameters with 37B active per token; §12.10); Gemini Team, “Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context”, 2024, <https://arxiv.org/abs/2403.05530> (§12.1, §12.3). Accessed 2026-12-08.
23. A. Radford and 5 co-authors, “Robust Speech Recognition via Large-Scale Weak Supervision” (Whisper), 2022, <https://arxiv.org/abs/2212.04356> (an 80-channel log-Mel spectrogram into an encoder–decoder Transformer; §12.13). Accessed 2026-12-08.

**Secondary sources to expand with**

- T. Lin, Y. Wang, X. Liu and X. Qiu, “A Survey of Transformers”, 2021, <https://arxiv.org/abs/2106.04554>: a taxonomy of the changes to attention, position encoding, normalization and the feed-forward network.
- Y. Tay, M. Dehghani, D. Bahri and D. Metzler, “Efficient Transformers: A Survey”, 2020 (revised 2022), <https://arxiv.org/abs/2009.06732>: the sparse, low-rank and kernel alternatives of §12.9 side by side.
- L. Weng, “The Transformer Family Version 2.0”, 2023, <https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/>: a long, well-referenced blog survey of the same developments.
- Stanford CS336, *Language Modeling from Scratch*, <https://stanford-cs336.github.io/spring2025/>: a course that builds the modern recipe of §12.3 in assignments.
- The reference implementation of FlashAttention, <https://github.com/Dao-AILab/flash-attention>: the code behind §12.8.
- D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: textbook chapters on large language models, pretraining and fine-tuning.

**Unverified claims**

- “Context length ~100 tokens” for the 2017 paper (§12.3): the paper states no limit. Labelled (unverified) in the text.
- “Biases: yes” for the 2017 paper (§12.3): Eq. 2 has biases in the feed-forward network; the paper does not say whether the attention projections have them. “Usually none” for modern models was confirmed only in LLaMA's code.
- “Dropout often 0 during pre-training” and “bf16 mixed precision” for modern models (§12.3): no model paper opened states either.
- “Causal LM won for general-purpose models” and “roughly a million times in data and parameters” (§12.2): the chapter's own summary and estimate.
- The KV cache “can exceed the model's own weights in size” (§12.7): not sourced. It follows from the cache's size formula for long enough contexts; the evidence file works one example.
- “Runs several times faster” (§12.8): the paper reports up to 7.6× on the attention computation alone and 15% to 3× for whole training runs, so “several times” holds for the kernel, not for every model.
- “In practice, exact attention with FlashAttention + GQA + RoPE scaling remains the default for most frontier models” (§12.9) and “several frontier models” using mixtures of experts (§12.10): frontier models mostly do not publish architectures. Confirmed examples: LLaMA and Mistral 7B (the first claim), Mixtral and DeepSeek-V3 (the second).
- “8K–1M tokens” context lengths and “billions to hundreds of billions” of parameters (§12.3): ranges, checked only against examples (Mixtral 32k; Gemini 1.5 up to millions of tokens; DeepSeek-V3 671B).
- Mistral's sliding window has no global tokens; “a window plus a few global tokens” (§12.9) describes Longformer and BigBird.
- AlphaFold 2's first author list was read from the Nature page; “chemistry, weather, genomics” and “robotics policies, game agents” (§12.13) were not sourced.

Next: [Chapter 13: Exercises, glossary, references →](13_exercises_glossary_references.md)
