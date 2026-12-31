# Chapter 7: The Transformer architecture, walked through the paper

> **Level:** 201–301.
> **Goal:** Understand every box in the paper's Figure 1, why it's there, and how data flows through it with exact shapes. Keep `paper/attention_is_all_you_need_1706.03762.pdf` open alongside (PDFs are not stored in git; in a fresh clone, download it from <https://arxiv.org/abs/1706.03762>, or read the tracked text version `paper/attention_is_all_you_need.txt`). Section numbers (§) refer to the paper.
> **Code:** `code/transformer.py` · notebook: [notebooks/nb07_transformer_architecture.ipynb](../notebooks/nb07_transformer_architecture.ipynb)


### 🧠 Think: the question behind this chapter

An RNN (Chapter 5.5) knows word order because it reads words one after another. Self-attention compares every word with every other word at once, so where does the Transformer's encoder get word order from? The paper's answer is to add a "position vector" to each word's vector (§3.5 of the paper; §7.4 below; [paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)). We will test this on an untrained encoder by shuffling the input words in two ways: (a) shuffle the word vectors but leave the position vectors in their slots, so each word gets a new position; (b) shuffle each word vector together with its own position vector. To compare outputs fairly, we shuffle the original outputs the same way first, so we compare each word's output with that same word's output.

Predict: which shuffle changes the words' outputs more, (a) or (b)?

Prediction: ____ (write it in your log before continuing)


---

## 7.1 The whole machine on one page

```
                         INPUTS (source)                         OUTPUTS (target, shifted right)
                  "The cat sat"  → token ids               "<bos> Die Katze saß" → token ids
                              │                                         │
                    ┌─────────▼─────────┐                     ┌─────────▼─────────┐
                    │ Input Embedding   │ ×√d_model           │ Output Embedding  │ ×√d_model
                    └─────────┬─────────┘                     └─────────┬─────────┘
          Positional ────────(+)                    Positional ────────(+)
           Encoding           │ dropout              Encoding           │ dropout
                    ┌─────────▼──────────────┐                ┌─────────▼──────────────┐
                    │  ENCODER LAYER  (×N=6) │                │  DECODER LAYER  (×N=6) │
                    │ ┌────────────────────┐ │                │ ┌────────────────────┐ │
                    │ │ Multi-Head         │ │                │ │ MASKED Multi-Head  │ │
                    │ │ Self-Attention     │ │                │ │ Self-Attention     │ │
                    │ └─────────┬──────────┘ │                │ └─────────┬──────────┘ │
                    │      Add & Norm        │                │      Add & Norm        │
                    │ ┌─────────▼──────────┐ │                │ ┌─────────▼──────────┐ │
                    │ │ Feed Forward       │ │     memory     │ │ Multi-Head CROSS-  │ │
                    │ │ (512→2048→512)     │ │  ┌───────────► │ │ Attention (Q: dec, │ │
                    │ └─────────┬──────────┘ │  │  (K and V)  │ │ K,V: encoder)      │ │
                    │      Add & Norm        │  │             │ └─────────┬──────────┘ │
                    └─────────┬──────────────┘  │             │      Add & Norm        │
                              │                 │             │ ┌─────────▼──────────┐ │
                              └─────────────────┘             │ │ Feed Forward       │ │
                       encoder output "memory"                │ └─────────┬──────────┘ │
                       (one 512-vector per source token)      │      Add & Norm        │
                                                              └─────────┬──────────────┘
                                                                ┌───────▼───────┐
                                                                │    Linear     │ 512 → 37000
                                                                └───────┬───────┘
                                                                ┌───────▼───────┐
                                                                │    Softmax    │
                                                                └───────┬───────┘
                                                          probabilities of the next token
```

Two stacks of 6 identical layers. The encoder reads the source once; the decoder generates the target one token at a time, consulting the encoder's output through cross-attention in **every** decoder layer.

---

## 7.2 The hyperparameters (Table 3, "base" and "big")

| Symbol | Meaning | Base | Big |
|---|---|---|---|
| $N$ | layers in each of encoder and decoder | 6 | 6 |
| $d_\text{model}$ | vector size everywhere between sub-layers | 512 | 1024 |
| $d_\text{ff}$ | inner size of the feed-forward network | 2048 | 4096 |
| $h$ | attention heads | 8 | 16 |
| $d_k = d_v$ | per-head size ($d_\text{model}/h$) | 64 | 64 |
| $P_\text{drop}$ | dropout rate | 0.1 | 0.3 (0.1 for EN-FR) |
| $\epsilon_{ls}$ | label smoothing | 0.1 | 0.1 |
| params | total learned numbers | 65M | 213M |
| training | steps / time on 8 P100 GPUs | 100K / 12 h | 300K / 3.5 days |

A key design choice: **every sub-layer outputs a vector of size $d_\text{model}=512$** (§3.1). That uniform width is what allows residual connections ($x$ + sublayer($x$) needs matching shapes) and lets you stack layers like Lego.

---

## 7.3 Step 1: Embeddings (§3.4)

Source token IDs (shape $B\times S$) go through a learned embedding table ($V\times512$) and come out as vectors ($B\times S\times512$). Same for the target.

**Two details people often miss:**

1. **Scaling by $\sqrt{d_\text{model}}$.** "In the embedding layers, we multiply those weights by $\sqrt{d_\text{model}}$" (= 22.6). In this implementation’s initialization rationale (not an explanation supplied by the paper), embedding weights start small (std ≈ $1/\sqrt{512}$ ≈ 0.044). The positional encodings have values in $[-1,1]$. Without scaling, position information would swamp the word identity. Scaling brings embeddings to roughly unit size, comparable to the positional signal.

2. **Weight tying / sharing.** "We share the same weight matrix between the two embedding layers and the pre-softmax linear transformation." One $37000\times512$ matrix serves three roles:
   - source embedding (lookup by ID),
   - target embedding (lookup by ID),
   - output layer: scores = decoder output $\times E^\top$, i.e. the **dot product of the final vector with every word's embedding**. The most similar word gets the highest score.

   This saves ~38M parameters (two extra 18.9M matrices) and tends to improve quality. Sharing all three matrices requires aligned source/target token IDs, as in the shared EN–DE BPE vocabulary; target/output tying alone does not require a shared source vocabulary. Chapter 14.8 tabulates how $V$ changes the parameter count with and without tying.

---

## 7.4 Step 2: Positional encoding (§3.5)

Self-attention is **order-blind**. Shuffle the input words and each output just shuffles the same way (proved in Chapter 8; tested by `test_self_attention_without_positions_is_permutation_equivariant`). So we **add** a position-dependent vector to each embedding:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right)\qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right)$$

**How to read it:** $pos$ = position in the sentence (0, 1, 2, …). Dimensions come in pairs $(2i, 2i+1)$ for $i = 0,\dots,255$. Pair $i$ is a sine/cosine wave with **wavelength** $2\pi\cdot10000^{2i/512}$:
- pair 0: wavelength $2\pi \approx 6.3$ positions (changes fast),
- pair 255: wavelength $2\pi\cdot10000^{510/512} \approx 60{,}600$ positions (barely changes), just under the limit $10000\cdot2\pi$.

**Analogy: a clock.** The second hand changes fast, the minute hand slower, the hour hand slowest. Reading all hands together tells you the exact time. Here 256 "hands" at geometrically spaced speeds give every position a unique fingerprint.

![positional encoding](figures/positional_encoding.png)

**Why sines and cosines?** The authors "hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$." Concretely, shifting by $k$ positions is a **rotation** of each (sin, cos) pair, the same rotation for every $pos$ (proof in Chapter 8). A layer that's a linear map can therefore learn "look 3 words back" in a position-independent way.

**Learned alternative:** Table 3 row (E) replaced this with learned position embeddings (a trainable table, one vector per position): 25.7 BLEU vs 25.8, "nearly identical." They kept sinusoids because they "may allow the model to extrapolate to sequence lengths longer than the ones encountered during training."

Read row (E) as the answer to a research question: *does it matter which kind of position vector you use?* The measurement is one dev-set BLEU per design, 25.7 against 25.8. It rules out a large difference on this task; with one run per row and no spread reported, it cannot rule out a small one in either direction, and the extrapolation reason was a hypothesis the paper did not test. The 🔬 experiment at the end of this chapter asks the more basic question, whether position vectors matter at all, in a form you can run in seconds.

After adding, dropout ($P_\text{drop}=0.1$) is applied to the sum (§5.4).

---

## 7.5 Step 3: The encoder layer (§3.1), ×6

Each encoder layer has **two sub-layers**, each wrapped as `LayerNorm(x + Dropout(Sublayer(x)))`:

```
x ──┬──► MultiHeadSelfAttention(x, x, x, src_mask) ──► Dropout ──(+)──► LayerNorm ──► x'
    └──────────────────────────────────────────────────────────────┘ (residual)

x'──┬──► FeedForward(x') ──► Dropout ──(+)──► LayerNorm ──► output
    └─────────────────────────────────────┘ (residual)
```

Shapes never change: ($B\times S\times512$) in, ($B\times S\times512$) out. That's why we can stack 6.

**Sub-layer 1: multi-head self-attention** (Chapter 6). Every source token gathers context from every other source token. The padding mask hides `<pad>` tokens.

**Sub-layer 2: position-wise feed-forward network** (§3.3):
$$\text{FFN}(x)=\max(0,\,xW_1+b_1)\,W_2+b_2,\qquad W_1\in\mathbb R^{512\times2048},\;W_2\in\mathbb R^{2048\times512}$$
"Position-wise" means it's applied to each token's vector **separately and identically**: the same weights for every position, no mixing across tokens. It expands to 2048 dims, applies ReLU, and compresses back to 512. ("Another way of describing this is as two convolutions with kernel size 1.") The FFN holds **2/3 of each encoder layer's parameters**. A popular interpretation: attention routes information, the FFN acts like a key-value memory that stores learned knowledge.

**Residual connections** (§3.1, citing ResNet) give gradients a direct path through all layers (Chapter 3.10b). **LayerNorm** keeps each token's vector at a stable scale (Chapter 3.10c).

After 6 layers, the encoder output, often called the **memory**, is a contextualized 512-vector for every source token.

---

## 7.6 Step 4: The decoder layer (§3.1), ×6

Each decoder layer has **three** sub-layers, each with residual + dropout + LayerNorm:

1. **Masked multi-head self-attention** over the target tokens so far. The causal mask ensures position $t$ only sees positions $\le t$.
2. **Multi-head cross-attention:** queries come from the decoder (output of sub-layer 1); keys and values come from the **encoder memory**. Every decoder layer gets its own cross-attention, so it can consult the source at every level of processing.
3. **Position-wise FFN**, same as the encoder's (with its own weights).

### "Outputs (shifted right)": teacher forcing
The decoder's input during training is the target sentence **shifted one position right**, with `<bos>` in front. The training label at each position is the next token:

| position | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| decoder **input** | `<bos>` | Die | Katze | saß |
| **target** to predict | Die | Katze | saß | `<eos>` |

Combined with the causal mask: at position 2 the decoder sees `<bos> Die Katze` and must predict `saß`. "This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position $i$ can depend only on the known outputs at positions less than $i$" (§3.1).

All positions are trained **in parallel in one forward pass**, which is a huge speedup over RNNs. Feeding the true previous tokens (not the model's own guesses) is called **teacher forcing**.

---

## 7.7 Step 5: Output projection and softmax (§3.4)

The final decoder vectors ($B\times T\times512$) are multiplied by the (shared) embedding matrix transposed, giving **logits** ($B\times T\times37000$), one score per vocabulary word at each position. Softmax converts them to probabilities of the next token. During training, the loss compares these with the true next tokens. During inference, we pick or sample from the distribution at the **last** position.

---

## 7.8 One complete trip, with shapes

Translate a batch of $B=2$ sentences, source length $S=10$, target length $T=9$, base model:

| Stage | Shape |
|---|---|
| source IDs | $2\times10$ |
| source embeddings ×√512 + PE, dropout | $2\times10\times512$ |
| → each encoder layer: Q, K, V projections | $2\times10\times512$ each |
| → split into heads | $2\times8\times10\times64$ |
| → scores $QK^\top/\sqrt{64}$ (+ pad mask) | $2\times8\times10\times10$ |
| → softmax · V | $2\times8\times10\times64$ |
| → merge heads, $W^O$ | $2\times10\times512$ |
| → add & norm, FFN ($2\times10\times2048$ inside), add & norm | $2\times10\times512$ |
| **encoder memory** (after 6 layers) | $2\times10\times512$ |
| target IDs (shifted right) | $2\times9$ |
| target embeddings + PE | $2\times9\times512$ |
| → masked self-attn scores | $2\times8\times\mathbf{9\times9}$ (lower-triangular) |
| → cross-attn scores (Q from target, K from source) | $2\times8\times\mathbf{9\times10}$ |
| decoder output (after 6 layers) | $2\times9\times512$ |
| logits | $2\times9\times37000$ |

Our implementation produces exactly this: `OMP_NUM_THREADS=4 .venv/bin/python code/transformer.py` prints `logits shape: (2, 7, 37000)` for a 7-token target.

---

## 7.9 Where do the 65 million parameters live?

(Derivation in Chapter 8. Counted with vocab 37,000.)

| Component | Parameters |
|---|---|
| Shared embedding / output matrix ($37000\times512$) | 18.9M |
| Encoder: 6 × (attention 1.05M + FFN 2.10M + norms) | 18.9M |
| Decoder: 6 × (self-attn 1.05M + cross-attn 1.05M + FFN 2.10M + norms) | 25.2M |
| **Total** | **63.1M** |

The paper reports 65M. A slightly larger actual BPE vocabulary ("about 37000") would account for the ~2M gap in every $d_\text{model}=512$ row of Table 3, but our big model counts 214M against the paper's 213M, which a vocabulary difference can't explain. Treat both paper figures as round numbers (Chapter 21.12 recomputes every row).

---

## 7.10 Training setup (§5) in brief

Details and math in Chapter 10.
- **Data:** WMT 2014 EN-DE (4.5M sentence pairs, BPE ~37K shared vocab); EN-FR (36M sentences, 32K word-pieces). Batches of ~25,000 source + 25,000 target tokens, grouped by similar length.
- **Hardware:** 8 NVIDIA P100 GPUs. Base: 0.4 s/step, 100K steps (12 h). Big: 1.0 s/step, 300K steps (3.5 days).
- **Optimizer:** Adam with $\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$.
- **Learning rate:** $d_\text{model}^{-0.5}\cdot\min(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5})$, warmup = 4000 steps.
- **Regularization:** dropout 0.1 on every sub-layer output and on embeddings+PE; label smoothing 0.1.
- **Inference:** beam search, beam size 4, length penalty $\alpha=0.6$; average the last 5 (base) or 20 (big) checkpoints.

---

## 7.11 Results (§6)

### Translation (Table 2)
| Model | EN-DE BLEU | EN-FR BLEU | Training cost (FLOPs) |
|---|---|---|---|
| GNMT + RL (Google's LSTM system) | 24.6 | 39.92 | 2.3·10¹⁹ / 1.4·10²⁰ |
| ConvS2S (Facebook's CNN) | 25.16 | 40.46 | 9.6·10¹⁸ / 1.5·10²⁰ |
| Best previous **ensembles** | 26.36 | 41.29 | up to 1.2·10²¹ |
| **Transformer (base)** | 27.3 | 38.1 | **3.3·10¹⁸** |
| **Transformer (big)** | **28.4** | **41.8** | 2.3·10¹⁹ |

**BLEU** measures n-gram overlap between machine and human translations (0–100; higher is better; +1–2 BLEU is a substantial gain). On EN-DE, even the **base** model beat all previous models *and ensembles*, at a fraction of their training cost, and the big model beat them by over 2 BLEU. On EN-FR, only the big model set a new single-model state of the art (the base model's 38.1 trails GNMT and ConvS2S).

> **A known inconsistency:** the abstract and Table 2 say 41.8 for EN-FR, while §6.1's text says 41.0. 41.8 is the figure usually cited. A paragraph-by-paragraph reading of the whole paper, with all such quirks, is Chapter 21.

### What matters? The ablations (Table 3), BLEU on the dev set
The *dev set* (development set) is a held-out set of sentences used to compare design choices, kept apart from both the training data and the final test set; for these EN-DE ablations it is newstest2013 (Table 3 caption).

| Change from base (25.8) | BLEU | Lesson |
|---|---|---|
| (A) 1 head (with $d_k=512$) | 24.9 | multiple heads matter |
| (A) 32 heads ($d_k=16$) | 25.4 | ...but not too many |
| (B) $d_k=16$ | 25.1 | key size matters: "determining compatibility is not easy" |
| (C) N=2 layers | 23.7 | depth matters |
| (C) $d_\text{model}=1024$ | 26.0 | bigger is better |
| (C) $d_\text{ff}=4096$ | 26.2 | bigger FFN helps |
| (D) no dropout | 24.6 | dropout is very important |
| (D) no label smoothing | 25.3 | label smoothing helps BLEU |
| (E) learned positions | 25.7 | ≈ sinusoids |
| **big** | **26.4** | |

"Bigger models are better" (row C) foreshadowed the scaling era of 2018–today.

Each row of Table 3 is an **ablation**: change one part, keep the rest, measure the cost. That is the research question "which parts of the design matter?" answered with evidence. Note what the table does not report: seeds or spread. Differences of a point or more (1 head, N=2, no dropout) are hard to explain away; differences of 0.1–0.4 BLEU, with no error bar, are not yet evidence of anything. Your 🔬 experiment reports three seeds per arm for exactly this reason.

### Generalization: English constituency parsing (Table 4)
(The appendix's attention figures are discussed, and their claims tested on a real model, in Chapter 20.1.) A 4-layer Transformer with almost no task-specific tuning reached 91.3 F1 trained on just the WSJ data (40K sentences) and 92.7 with semi-supervised data, "better results than all previously reported models with the exception of the Recurrent Neural Network Grammar." This suggested the architecture was general-purpose, not a translation trick.

---

## 7.12 One modern detail: post-LN vs pre-LN

The paper puts LayerNorm **after** the residual add ("post-LN"): `LayerNorm(x + Sublayer(x))`. [Later work](https://arxiv.org/abs/2002.04745) found that putting it **before** the sub-layer ("pre-LN"): `x + Sublayer(LayerNorm(x))`, plus one final LayerNorm, trains more stably for deep models and needs less careful warmup. GPT-2 and almost all modern LLMs use pre-LN. Our code supports both (`TransformerConfig(pre_norm=True)`). See Chapter 12.

---

### 🔬 Do: an experiment, end to end

**Research move: an intervention with two controls.** One arm changes the thing under test (which position each word sits in); one control removes positions entirely (the outputs must only reorder); one control shuffles everything together (the outputs must also only reorder, proving the shuffling and comparing code is clean). Only the first arm is allowed to show a difference.

Hypothesis: shuffling the words while the position vectors stay in their slots changes each word's output; shuffling words together with their position vectors only reorders the outputs. This chapter has no code file of its own; the script uses `code/transformer.py` (§7.8). It builds a small, untrained encoder: 2 layers, post-LN (§7.12), $d_\text{model}=16$, 4 heads, FFN width 32, vocabulary 13, dropout 0, computing in 64-bit decimals. For each random seed (0, 1, 2) it keeps the weights, five different token IDs and the shuffle order `[4,2,0,3,1]` the same in every *arm* (version of the test). The three arms: **no_positions** (no position vectors at all; §7.4 says the output should just reorder), **fixed_positions** (shuffle (a) from the 🧠 block) and **move_positions_too** (shuffle (b)). The *baseline* is the unshuffled input's output, shuffled by the same order before subtracting, so each word is compared with itself. The last arm is the *control*: it checks that shuffling by itself does not break anything. The metric, `max_equivariance_error`, is the biggest difference between the two outputs. (*Equivariance* means "shuffle the input, and the output shuffles the same way"; Chapter 8 proves it.)

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch07_position_intervention.py --out work/chapters/ch07
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 07; mode=reference
seed | arm | max_equivariance_error
0 | no_positions | 1.55431e-15
0 | fixed_positions | 1.03685
0 | move_positions_too | 1.33227e-15
1 | no_positions | 1.33227e-15
1 | fixed_positions | 0.743742
1 | move_positions_too | 1.33227e-15
2 | no_positions | 1.11022e-15
2 | fixed_positions | 1.09989
2 | move_positions_too | 9.99201e-16
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Compare the fixed-position numbers (about 1) with the two other arms (about 1e-15, rounding error). Why must the outputs be shuffled the same way before comparing? (The position table is first computed in 32-bit decimals and then converted with the model, but every arm uses the same table, so this does not bias the comparison.) The variance source is the seed (0, 1, 2), which changes the random weights; the spread across seeds of the fixed-position arm (0.74 to 1.10 in the reference run) is the error bar on "about 1", and the decision threshold you write before running is `1e-3` for "changed" against `1e-12` for "unchanged". What would change your mind: a difference of similar size in the move_positions_too arm; then you could not blame the fixed slot positions.

**What this does not show.** This untrained encoder shows that the outputs *can* depend on order; it does not show that a trained model uses order well, or which kind of position vector is best (that is Table 3 row (E)'s question, and Chapter 25's).

### 🛠 Build: the artefact

Keep a three-seed encoder intervention table and a diagram showing precisely what travels with each shuffled token under `work/chapters/ch07/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch07/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (the fixed-slot shuffle changes the outputs by more than `1e-3` for every seed, and both other shuffles stay below `1e-12`), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your diagram, which must show what travels with each word (its content) and what stays put (its slot); check that yourself.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch07/results.json'))['rows']; f=[x[2] for x in r if x[1] == 'fixed_positions']; c=[x[2] for x in r if x[1] != 'fixed_positions']; assert len(f) == 3 and min(f) > 1e-3 and max(c) < 1e-12" \
  && test -s work/chapters/ch07/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch07/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "where the encoder gets word order from" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Shuffling the words while the position vectors stay in their slots changes each word's output by about ____; moving each word together with its position vector ____."
- *Why (40 s):* "Without position vectors, shuffling the input only shuffles the output (§7.4). The position vector added to each word is what ____. If it moves with its word, ____."
- *Evidence (40 s):* "Over three seeds, the fixed-slot shuffle gave differences of ____, ____ and ____; the other two shuffles gave at most ____, which is rounding error."
- *Caveat (20 s):* "The encoder was untrained, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw five words with position vectors in five slots, then the three shuffles (no positions; words moved, positions left in their slots; words moved with their positions); mark under each whether the outputs only reorder or really change, and explain why "shuffle the words, then add the positions" differs from "add the positions, then shuffle". Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We test where the encoder's sensitivity to word order comes from. A two-layer post-LN encoder with width 16, four heads, no dropout and 64-bit decimals processes five different token IDs. Across three seeds, we compare shuffling words with no position vectors, shuffling words while the position vectors stay in their slots, and moving each position vector with its word. After lining up each word's output with its unshuffled output, the largest differences without positions were at most 1.55431e-15. Moving positions with the words also kept agreement, with differences at most 1.33227e-15. Keeping positions in their slots gave differences of 1.03685, 0.743742 and 1.09989. The two control shuffles point to position vectors tied to slots, not the shuffling itself, as the source of order sensitivity. The encoders were untrained, so this does not measure how well a trained model uses order; that needs a training comparison with matched data and budgets.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"The encoder was untrained, with random weights. Why should anyone care what random weights do with word order?"* Answer aloud before reading on. *(A good answer separates *can* from *does*: the experiment shows the architecture is able to tell orders apart from the very first step of training, and that this ability comes from the position vectors and nothing else (the two controls). Whether training puts that ability to good use needs a different experiment: train with and without positions on a task where order matters, such as reversing a sequence (Chapter 9's lab), and compare accuracy across seeds.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why isn't a nonzero difference enough evidence by itself?"* *(Comparing the wrong outputs, or leaving dropout on, would also make differences. The no-positions and move-together shuffles rule those out here.)*
- *"Does this prove every Transformer needs position vectors?"* *(No. A causal mask by itself already tells positions apart; this experiment looks only at an encoder with no mask.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch07/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 7, the Transformer architecture
Date (include timezone):
Question:    Which shuffle changes the words' outputs more: (a) words moved, position vectors left in their slots, or (b) each word moved together with its own position vector?
Prediction:  (🧠, written before reading on) (a) / (b) / about the same: __
Setup:       code/research/experiments/ch07_position_intervention.py --out work/chapters/ch07; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; untrained 2-layer encoder, 64-bit
Result:      fixed slots __, __, __; no positions and move-together at most __ (reference run: 1.03685, 0.743742, 1.09989; at most 1.55431e-15); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *(a)*, with (b) about zero, "near" if you said (a) but expected (b) to change the outputs noticeably too, "miss" for (b) or about the same. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- How do you prove that, without positions, shuffling the input only shuffles the output? ([Chapter 8.6](08_math_deep_dive.md))
- How can rotating vectors encode the distance between words instead? ([RoPE explainer](../paper/explainers/su_roformer_rope_2104.09864.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch07/log.md ABSTRACT=work/chapters/ch07/abstract.md \
  RESULTS=work/chapters/ch07/results.md RAW=work/chapters/ch07/raw.txt > work/chapters/ch07/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. Why must every sub-layer output exactly $d_\text{model}$ numbers? *(residual addition needs matching shapes; layers stack)*
2. What three roles does the shared embedding matrix play? *(source embedding, target embedding, output projection)*
3. Why multiply embeddings by $\sqrt{d_\text{model}}$? *(so word identity isn't drowned out by positional encodings)*
4. Name the decoder's three sub-layers and where each one's Q, K, V come from. *(masked self: all from decoder; cross: Q decoder, K/V encoder; FFN: none)*
5. What does "shifted right" mean, and why is it needed? *(decoder input = `<bos>` + target[:-1]; with the causal mask, position i predicts token i+1 seeing only earlier tokens)*
6. In a decoder with target length 9 and source length 10, what are the shapes of the self-attention and cross-attention weight matrices per head? *(9×9 and 9×10)*
7. From Table 3: what happens with 1 head? With no dropout? *(−0.9 BLEU; −1.2 BLEU)*

## Sources

All URLs were opened on 2026-12-08. The paper was read in arXiv version 7 (last revised 2 August 2023), both the HTML page and the PDF; every number, table entry, hyperparameter, equation and quotation this chapter attributes to it was compared with that text. The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_07_architecture.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, “Attention Is All You Need”, 31st Conference on Neural Information Processing Systems (NIPS 2017), <https://arxiv.org/abs/1706.03762> (v7: <https://arxiv.org/html/1706.03762v7>). Figure 1 and §3.1 (§7.1, §7.5, §7.6, §7.12); Table 3 (§7.2, §7.4, §7.11); §3.3 and Eq. 2 (§7.5); §3.4 (§7.3, §7.7); §3.5 (§7.4); §5.1 to §5.4 and Eq. 3 (§7.10); §6.1 and Table 2 (§7.10, §7.11); §6.2 (§7.11); §6.3 and Table 4 (§7.11). Accessed 2026-12-08.
2. The authors' code: *tensor2tensor*, TensorFlow authors, <https://github.com/tensorflow/tensor2tensor>, file [`models/transformer.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py) (`transformer_base_v1`: hidden size 512, shared embedding and softmax weights, warmup 4000, Adam β₂ 0.98 and ε 1e-9, label smoothing 0.1; it agrees with the paper's values in §7.2, §7.3 and §7.10). Accessed 2026-12-08.
3. D. Britz, A. Goldie, M.-T. Luong and Q. V. Le, “Massive Exploration of Neural Machine Translation Architectures”, 2017, <https://arxiv.org/abs/1703.03906> (the paper's reference [3] for its English–German data: shared byte-pair encoding with “32,000 merge operations for a final vocabulary size of approximately 37k”; §7.10). Accessed 2026-12-08.
4. R. Sennrich, B. Haddow and A. Birch, “Neural Machine Translation of Rare Words with Subword Units”, ACL 2016, <https://arxiv.org/abs/1508.07909> (byte-pair encoding for translation; §7.10). Accessed 2026-12-08.
5. Y. Wu and 30 co-authors, “Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation”, 2016, <https://arxiv.org/abs/1609.08144> (the GNMT row of Table 2 is a deep LSTM with 8 encoder and 8 decoder layers; wordpieces; the length penalty with α; §7.10, §7.11). Accessed 2026-12-08.
6. J. Gehring, M. Auli, D. Grangier, D. Yarats and Y. N. Dauphin, “Convolutional Sequence to Sequence Learning”, Facebook AI Research, 2017, <https://arxiv.org/abs/1705.03122> (the ConvS2S row of Table 2; the paper's reference for learned position embeddings; §7.4, §7.11). Accessed 2026-12-08.
7. K. He, X. Zhang, S. Ren and J. Sun, “Deep Residual Learning for Image Recognition”, 2015, <https://arxiv.org/abs/1512.03385>, and J. L. Ba, J. R. Kiros and G. E. Hinton, “Layer Normalization”, 2016, <https://arxiv.org/abs/1607.06450> (the paper's references for the residual connection and the normalization in §3.1; §7.5). Accessed 2026-12-08.
8. O. Press and L. Wolf, “Using the Output Embedding to Improve Language Models”, EACL 2017, <https://arxiv.org/abs/1608.05859> (the paper's reference for sharing the embedding and output matrices; tying “leads to an improvement” in their experiments; §7.3). Accessed 2026-12-08.
9. D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980>; C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision”, 2015, <https://arxiv.org/abs/1512.00567> (label smoothing); N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, “Dropout: A Simple Way to Prevent Neural Networks from Overfitting”, *JMLR* 15, 2014, pp. 1929–1958, <https://jmlr.org/papers/v15/srivastava14a.html> (the paper's references for §5.3 and §5.4; §7.10). Accessed 2026-12-08.
10. K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, “BLEU: a Method for Automatic Evaluation of Machine Translation”, ACL 2002, <https://aclanthology.org/P02-1040.pdf> (modified n-gram precision with a brevity penalty; §7.11). Accessed 2026-12-08.
11. R. Xiong and 9 co-authors, “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745> (post-LN has large gradients near the output at initialization and needs warmup; pre-LN trains without it; §7.12), and A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, “Language Models are Unsupervised Multitask Learners”, OpenAI, 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf> (“Layer normalization was moved to the input of each sub-block … and an additional layer normalization was added after the final self-attention block”; §7.12). Accessed 2026-12-08.
12. M. Geva, R. Schuster, J. Berant and O. Levy, “Transformer Feed-Forward Layers Are Key-Value Memories”, EMNLP 2021, <https://arxiv.org/abs/2012.14913> (the key-value reading of the feed-forward network; §7.5). Accessed 2026-12-08.

**Secondary sources to expand with**

- A. Rush and others, *The Annotated Transformer*, Harvard NLP, <https://nlp.seas.harvard.edu/annotated-transformer/>: the paper's text beside a working PyTorch implementation, section by section.
- J. Alammar, *The Illustrated Transformer*, <https://jalammar.github.io/illustrated-transformer/>: the same data flow as §7.8 in pictures.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, chapter “Attention Mechanisms and Transformers”, <https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html>: a textbook treatment with runnable code for every component.
- D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: textbook chapters on the Transformer, machine translation and BLEU.
- M. Phuong and M. Hutter, “Formal Algorithms for Transformers”, 2022, <https://arxiv.org/abs/2207.09238>: every part of the architecture as precise pseudocode.
- T. Lin, Y. Wang, X. Liu and X. Qiu, “A Survey of Transformers”, 2021, <https://arxiv.org/abs/2106.04554>: a map of the variants of each box in Figure 1.

**Unverified claims**

- The initialization reason for the √d_model scaling (§7.3): the paper gives no reason, and the chapter says so. The standard deviation 1/√512 is this repository's choice; tensor2tensor uses a different initializer.
- “+1–2 BLEU is a substantial gain” (§7.11): a field convention; no source was opened for it. Papineni et al. define BLEU on a 0 to 1 scale; the 0 to 100 scale is the usual way of reporting it.
- “A slightly larger actual BPE vocabulary would account for the ~2M gap” (§7.9): the chapter's own hypothesis. The paper gives only “about 37000” and 65 × 10⁶.
- “Almost all modern LLMs use pre-LN” (§7.12): confirmed for GPT-2, and in Chapter 12's sources for GPT-3 and LLaMA; “almost all” was not checked.
- Table 2's rows for other systems (§7.11) were compared with the paper's Table 2, not with each system's own paper.

Next: [Chapter 8: The math, advanced →](08_math_deep_dive.md)
