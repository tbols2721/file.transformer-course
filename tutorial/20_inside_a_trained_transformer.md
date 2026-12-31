# Chapter 20: Inside a trained Transformer: what the heads and layers actually compute

> **Level:** 301–401. Assumes Chapters 7, 8, 11.
> **Goal:** Open a real trained model (GPT-2 small) and the tutorial's own small models, and *measure* what individual attention heads, layers and FFN neurons do: find previous-token heads, attention sinks and induction heads, read the residual stream with the logit lens and linear probes, and test a "this head does X" hypothesis with ablations instead of trusting a pretty heatmap.
> **Code:** `code/13_interpretability.py` (every number and figure in this chapter; ~1–2 minutes on CPU) and `code/test_interpretability.py`. · notebook: [notebooks/nb20_interpretability.ipynb](../notebooks/nb20_interpretability.ipynb)

---

## 20.1 Why look inside?

A trained Transformer is 124 million numbers (GPT-2 small) that turn tokens into next-token probabilities. Nothing in training tells the heads what to do. Yet the authors of the paper already noticed that heads learn recognisable jobs. Their appendix, "Attention Visualizations" (pages 13–15 of the paper), shows three things, all from the **encoder self-attention in layer 5 of 6** of the trained translation model:

- **Figure 3, long-distance dependencies.** For the word "making" in "...making the registration or voting process more difficult", "many of the attention heads attend to a distant dependency of the verb 'making', completing the phrase 'making...more difficult'". Different colours are different heads. The head found the other half of a phrase several words away.
- **Figure 4, anaphora resolution.** *Anaphora* is when a word like "its" refers back to an earlier noun. In "The Law will never be perfect, but its application should be just...", two heads (5 and 6) attend from "its" to "Law"/"application". The caption says "the attentions are very sharp for this word".
- **Figure 5, sentence structure.** Two more heads whose behaviour "seems related to the structure of the sentence". The caption ends: "The heads clearly learned to perform different tasks."

Notice the hedges in the paper's own words: "apparently involved", "seems related". The authors drew pictures and made plausible readings. That is where this chapter starts, and the question we add is: **how would you check?**

The modern view (Chapter 8.8b and 8.10) gives us a vocabulary. Every sub-layer *reads* a vector from the **residual stream** (the running sum $x_0 + \sum_\ell F_\ell$) and *adds* its own contribution back. Each head's contribution is a separate term $A_i X W_i^V W_i^O$, so heads are independent writers to a shared channel. The FFN is a key–value memory (Chapter 8.11) that also writes into that channel. So "what does layer $L$ know?" is not philosophy: it is a question about a concrete vector you can extract, decode, probe and perturb. Elhage et al. (2021), ["A Mathematical Framework for Transformer Circuits"](https://transformer-circuits.pub/2021/framework/index.html), is the standard statement of this view; the tools below are the ones that paper and its successors use.

Everything in this chapter is **measured**. Where a sentence says "the head does X", it means "the measurement in the table was X", and the limits section (20.13) says what the measurement does not show.

### 🧠 Think: the question behind this chapter

Does a recognizable attention pattern identify a component the model needs? [Jain and Wallace](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md) challenged attention-based explanations; earlier visual readings often treated a sharp map as explanatory evidence. This chapter separates reading weights from intervening on the values written to the residual stream. Predict whether ablating the strongest previous-token head will increase held-out loss more than ablating a low-scoring head in the same layer.

Prediction: ____ (write it in your log before continuing)

---

## 20.2 Setup: getting attention weights and the residual stream out of GPT-2

GPT-2 small: 12 layers, 12 heads, $d_\text{model}=768$, $d_k=64$, vocabulary 50,257, pre-LN (Chapter 7.12), learned (not sinusoidal) position embeddings. Chapter 11 showed how to load it; two details matter here.

**Attention weights.** Fused attention kernels never build the $(T, T)$ matrix, so you must ask for the plain implementation:

```python
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()
out = model(ids, output_attentions=True)
A = torch.stack([a[0] for a in out.attentions])   # (L, H, T, T)
```

Row $i$ of `A[l, h]` is the softmax distribution of query $i$ over keys $j \le i$ (causal mask, Chapter 6.5). Each row sums to 1.

**Residual stream.** A **hook** is a function PyTorch calls every time a module runs, with that module's inputs or outputs. We register one on each of the 12 blocks and keep its output:

```python
captured = []
hooks = [blk.register_forward_hook(lambda m, i, o: captured.append(
             (o[0] if isinstance(o, tuple) else o)[0].detach()))      # (T, 768)
         for blk in model.transformer.h]
```

The `isinstance` check matters: older `transformers` releases return a tuple from each block, while 5.x returns the hidden-state tensor itself, and `o[0][0]` would then keep only the first token's vector.

Together with the input embeddings this gives 13 vectors per token, $x_0, \dots, x_{12}$, each `(T, 768)`. One trap: `transformers` also returns `output_hidden_states`, but its last entry **already has the final LayerNorm applied** (we checked: `ln_f(x_12)` equals it to $10^{-5}$, while the earlier entries equal the raw block outputs). The hook version gives the raw stream everywhere, which is what the logit lens needs.

**Knocking out a head.** From Chapter 8.8b, the output of multi-head attention is $\sum_i \text{head}_i W_i^O$, where $\text{head}_i$ occupies columns $64i \ldots 64i+63$ of the concatenated tensor that is fed to $W^O$ (`attn.c_proj` in GPT-2). A *pre-hook* on that module can overwrite head $i$'s 64 columns before the multiplication. That is the whole ablation machinery (20.6).

---

## 20.3 Tool 1: look at the pattern

The simplest tool is a heatmap of `A[l, h]` for one input. We feed a 26-token sentence that contains a repeat ("the Transformer ... the Transformer"):

> Attention is all you need. The Transformer is a model that relies entirely on attention, and the Transformer trains faster.

![Three GPT-2 heads on one sentence](figures/interp_gpt2_heads.png)

Three heads, chosen by the detectors of the next section:

- **L4H11** (layer 4, head 11) is a perfect sub-diagonal: every token attends to the one before it. A **previous-token head**.
- **L7H2** puts almost all of its weight on the first token, whatever the query. The only exception: the second "Trans" splits its weight between the first token (0.56) and "former" (0.43), the token that *followed* the first "Trans" (L7H2 turns out to be an induction head as well, 20.8). An **attention sink** head (defined below).
- **L5H5** mostly attends to the first token too, but at the second "Trans" it attends to "former", and at the second "former" to "is": the token that *followed* the earlier occurrence. That is an **induction head** (20.8), visible even on natural text.

A heatmap is a hypothesis generator, not a result. The next sections turn each visual impression into a number computed over many inputs, then into a causal test.

---

## 20.4 Tool 2: head-type detectors

A **detector** is a scalar per head that summarises one kind of pattern. Three are enough to classify most of GPT-2's heads.

### Previous-token score

$$\text{prev}(A)=\frac{1}{T-1}\sum_{i=1}^{T-1} A_{i,i-1}$$

the mean attention from each position to the one before it. **Worked example.** For $T=4$ and

$$A=\begin{pmatrix}1&0&0&0\\ 0.9&0.1&0&0\\ 0.1&0.8&0.1&0\\ 0&0.2&0.7&0.1\end{pmatrix}$$

the sub-diagonal is $(0.9, 0.8, 0.7)$ and $\text{prev}=0.8$. A head that spreads attention *uniformly* over the causal window gives position $t$ weight $1/(t+1)$ to each key, so its score is $\frac{1}{T-1}\sum_{t=1}^{T-1}\frac{1}{t+1}$; for $T=4$ that is $(1/2+1/3+1/4)/3=0.361$, and for $T=26$ it is $0.114$. Always compare with this baseline (`uniform_prev_baseline`).

### First-token (sink) score

$$\text{first}(A)=\frac{1}{T-1}\sum_{i=1}^{T-1} A_{i,0}$$

the mean attention to position 0. Softmax rows must sum to 1 even when a head has nothing useful to look at; trained models learn to dump the leftover weight on the first token, whose value vector then acts as a learned "no-op". This is the **attention sink** (Xiao et al., 2023, "Efficient Streaming Language Models with Attention Sinks"; the same behaviour on BERT's `[SEP]` is in Clark et al., 2019, "What Does BERT Look At?").

### Positional-vs-content score (shuffle test)

Does the pattern depend on *which* tokens are present, or only on *where* they are? Shuffle the tokens of the sentence (same length, same multiset of tokens), recompute attention, and take the Pearson correlation between the original and shuffled patterns over the causal entries, averaged over three shuffles. A purely positional head gives $\approx 1$; a content-driven head gives much less.

### What we measured

Running all three on the 26-token sentence:

```
previous-token score, top 5 heads:   L4H11 1.000   L2H2 0.569   L3H7 0.391   L3H2 0.390   L0H7 0.330
uniform-causal baseline for T=26:    0.114
first-token (sink) score:            mean over all 144 heads 0.556; 92 of 144 heads > 0.5
   per-layer mean: [0.14, 0.25, 0.29, 0.48, 0.52, 0.70, 0.66, 0.75, 0.70, 0.79, 0.79, 0.62]
   top 5: L7H2 0.976   L9H11 0.946   L6H9 0.945   L5H1 0.941   L10H8 0.939
positional score, top 5:             L4H11 1.000   L2H11 0.997   L1H3 0.995   L9H5 0.993   L6H2 0.993
positional score, bottom 5:          L0H8 0.536   L4H3 0.584   L3H2 0.597   L3H8 0.625   L11H11 0.639
```

![Head detector scores, 12 layers x 12 heads](figures/interp_head_scores.png)

Three observations, all from the table:

1. **One head is a previous-token head, exactly.** L4H11 scores 1.000 (the printed value; the raw number rounds to 1 at three decimals) and its shuffle-test correlation is also 1.000: it does not care what the tokens are. The runner-up (L2H2, 0.569) is half-hearted. Previous-token heads were reported in BERT by Clark et al. (2019) and in NMT by Voita et al. (2019), "Analyzing Multi-Head Self-Attention"; GPT-2's L4H11 is one of the two previous-token heads (2.2 and 4.11) that Wang et al. (2022) find in GPT-2 small.
2. **The sink is the default behaviour.** 92 of 144 heads send more than half their weight to the first token, and the per-layer mean rises from 0.14 in layer 0 to about 0.79 in layers 9–10. On this sentence the first token is "Att" (of "Attention"); it is not a special token. The sink is a *position*, not a *word*.
3. **Most heads are mostly positional.** Even the five least positional heads keep a correlation above 0.5 with their own shuffled pattern, largely because the sink column survives any shuffle. The shuffle test is a crude instrument; it separates the extremes.

---

## 20.5 Tool 3: the logit lens

The last two operations of GPT-2 are the final LayerNorm and the unembedding (the paper's "pre-softmax linear transformation", §3.4, tied to the input embedding). They map the final residual vector $x_{12}$ to logits. Nothing stops us from applying the *same* two operations to $x_d$ for every depth $d$:

$$\text{lens}_d = \text{LN}_f(x_d)\,W_U, \qquad d=0,\dots,12$$

and reading off the token the model "would predict" if it stopped at depth $d$. This is the **logit lens** ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)). It is meaningful because of the residual stream: every block only *adds* to $x$, so $x_d$ is already a partial version of $x_{12}$. (In a model without residual connections there would be no reason for an intermediate vector to be decodable by the output layer.) At $d=12$ the lens *is* the model: `test_logit_lens_last_layer_equals_model_logits` checks `allclose` to $10^{-4}$.

For the prompt "The Eiffel Tower is in the city of", top-1 prediction at each position and depth (row 0 = embeddings only, row $d$ = after block $d-1$):

```
depth    The     E      iff    el     Tower   is       in      the    city    of        P(' Paris') at "of"
  0    theless  E      iff    el     Tower   destro   mathemat destro city   destro    0.000
  1    \n       E      iff    el     Tower   not      the     same   scape  the       0.000
  2    the      Z      ness   ter    Tower   not      order   same   scape  the       0.000
  3    the      leg    ness   ter    Tower   now      order   same   scape  the       0.000
  4    the      leg    ness   stra   Tower   also     the     same   hall   the       0.000
  5    the      leg    ness   horn   Tower   also     front   same   scape  the       0.000
  6    the      FP     ler    Tower  Towers  also     the     same   scape  the       0.000
  7    the      FP     ler    Tower  Tower   also     front   midst  scape  East      0.001
  8    the      FP     ler    Tower  Tower   located  front   midst  centre Ing       0.003
  9    the      TS     ler    Tower  Tower   located  front   midst  centre Rome      0.025
 10    the      FP     el     Tower  tower   located  London  midst  centre London    0.248
 11    the      nerg   el     Tower  is      located  the     midst  's     Paris     0.183
 12    \n       -      el     Tower  is      a        the     middle centre Paris     0.070
```

Read the last column. At depth 0 the vector at "of" is just the embedding of "of" plus a position: the lens outputs junk ("destro"). Through depth 6 it predicts "the" — the generic continuation — and at depths 7–8 "East" and "Ing". At depth 9 a *city* appears ("Rome"), at depth 10 "London" with $P(\text{Paris})=0.248$, and only at depth 11 does "Paris" become top-1. The information "this is about the Eiffel Tower, which is in Paris" is assembled late; depth 9–11 is where this lens first ranks cities highly; the lens alone does not locate a causal write of the fact. Also note the column under "el": from depth 6 on, the lens at "el" already says "Tower"; the model has resolved the three-token word "E-iff-el" and knows what comes next.

Two cautions. First, the probability of "Paris" *falls* from 0.248 at depth 10 to 0.070 at the output: the final blocks spread probability over alternatives ("Paris" stays top-1). Second, the norm of the residual vector at the last position grows from 4.7 (depth 0) to 150 (depth 10) to 417 (depth 12); the final LayerNorm hides this, but it means the late blocks write large vectors and the lens at early depths is reading a very different scale. The logit lens is a window, not a measurement of what the model will do; the later "tuned lens" (Belrose et al., 2023) fits a small affine map per depth to fix this.

---

## 20.6 Tool 4: ablation

A pattern shows what a head *looks at*; it does not show that the head's output *matters*. To test that, change the head and measure the model's loss. Two versions:

- **Zero ablation:** replace $\text{head}_i$ (its 64-dimensional slice before $W^O$) with zeros. The head writes nothing.
- **Mean ablation:** replace $\text{head}_i$ at every position with its *mean over positions* on this input. The head still adds its average contribution, but no position-specific information.

**Worked example.** If a head's output on a 3-token input is $(1, 0), (3, 2), (2, 4)$, zero ablation makes all three $(0,0)$; mean ablation makes all three $(2, 2)$. The second is gentler: the downstream layers still see a vector of the usual size in the usual direction.

Mean ablation is usually the better control, and 20.9 shows why with numbers: zeroing a head puts the residual stream in a state the model never saw in training, and loss can rise for reasons that have nothing to do with the head's job. The more careful version, **activation patching** (Wang et al., 2022, who call their version "path patching"; Meng et al., 2022, "causal tracing", patch in the other direction, restoring clean states into a corrupted run), copies the head's output from a *different* input (a "corrupted" prompt) instead of zero or mean; the code's `ablate_heads` context manager is the place to add it.

```python
with ablate_heads(model, [(5, 5), (7, 10)], mode="mean"):
    loss_without = sequence_loss(model, ids)
```

`test_ablating_a_head_changes_outputs_and_restores_afterwards` checks that the hook changes the logits and is cleanly removed.

---

## 20.7 Tool 5: probing

A **probe** is a small classifier trained to predict a property of the token from the residual vector at depth $d$. If a *linear* probe reads the property with high accuracy, the property is linearly present in the stream at that depth. We use logistic regression (a single linear layer followed by a sigmoid/softmax, trained with cross-entropy: the one-layer case of Chapter 3) fitted with L-BFGS (a quasi-Newton optimizer: it builds an approximation of second-order curvature, and is fast for small convex problems), classes balanced so chance is 50%, 30% of examples held out, over 3,152 tokens of the paper's text plus one short English passage. Three properties:

| property | balanced examples | needs context? |
|---|---|---|
| current token is a number ("17", "0", "2048") | 288 | no: it is the token itself |
| **previous** token is a number | 290 | yes: one token to the left |
| **previous** token starts a word (has a leading space in GPT-2's BPE) | 1,790 | yes |

![Probe accuracy by depth](figures/interp_probe.png)

```
depth:                     0    1    2    3    4    5    6    7    8    9   10   11   12
current token is a number  1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 0.99 0.99 0.98
PREVIOUS token is a number 0.75 0.87 0.93 0.95 0.99 0.99 0.99 1.00 0.99 0.97 0.91 0.91 0.87
PREVIOUS token starts word 0.66 0.79 0.79 0.89 0.92 0.93 0.91 0.91 0.85 0.82 0.79 0.77 0.74
```

What this says:

- The current token's identity is readable everywhere (1.00 at depth 0, where the stream *is* the embedding), fading only slightly in the last layers.
- Information about the *previous* token is not there at depth 0 beyond what the current token correlates with (0.75: a "." or "%" is itself evidence that a number came before, a classic probing confound), rises through layers 1–3, and is essentially complete (0.99) from depth 4. Depth 4 is the stream *entering* layer 4, so this is *before* L4H11, the previous-token head, has written: earlier heads (L2H2, L3H7, L3H2 in 20.4) already carry most of it (20.9 returns to this). Then it *decays*: by depth 12 the stream is being reorganised to predict the next token, and "what was one token back" is no longer kept in a linearly readable form (0.87, 0.74).

Probes have their own pitfalls: a strong probe can find structure the model never uses, and accuracy depends on how the examples were balanced. Hewitt & Liang (2019) propose control tasks and Belinkov (2022) surveys the method. Treat a probe as "is it there?", not "is it used?". For "is it used?", ablate.

---

## 20.8 Induction heads: a two-head circuit for copying

**Simple version.** Suppose the text so far contains "... Mr Dursley ... Mr", and the model must guess the next token. A good guess is "Dursley": the last time "Mr" appeared, "Dursley" followed. To do this a head at the second "Mr" must attend to the token *after* the earlier "Mr" and copy it to the output. One head cannot do that by itself: its query is "Mr" and the key it needs belongs to "Dursley", which has nothing to do with "Mr". The fix is a **two-layer circuit** (Elhage et al., 2021; Olsson et al., 2022, "In-context Learning and Induction Heads"):

1. In an early layer, a **previous-token head** writes "the token before me was *Mr*" into the residual stream at "Dursley".
2. In a later layer, an **induction head** at the second "Mr" uses a query that says "find a position whose *previous token* was Mr". That matches the key at "Dursley" (which now carries "previous = Mr"). It attends there and copies "Dursley" into the output, raising its logit.

So an induction head attends from position $t$ to the position just after the earlier occurrence of the current token, and its output says "predict that token". Olsson et al. (2022) give evidence, which they call preliminary and indirect, that it is the mechanism behind a large part of **in-context learning**: using what is in the prompt, not what was in the training data.

**Worked example.** Take period $P=3$ and the sequence `A B C A B C` (positions 0–5). At position 3 (the second "A"), the earlier "A" was at position 0 and the token after it is at position 1 ("B"). So the induction target of position $t$ is $t - P + 1$: $3\to1$, $4\to2$, $5\to3$. The **induction score** is the mean attention over the second repeat to those targets:

$$\text{ind}(A)=\frac{1}{P}\sum_{t=T-P}^{T-1} A_{t,\;t-P+1}$$

For a head that puts weight 1 on exactly those keys the score is 1.0; for uniform attention over $T$ keys it is $1/T$ (`test_induction_score_is_one_on_perfect_pattern_and_near_zero_on_uniform`).

### The repeated-random-tokens test

The clean experiment: draw 50 random token ids (fixed seed), concatenate the sequence with itself, prepend `<|endoftext|>`, and measure the per-token loss. In the first copy nothing is predictable. In the second copy a model with the circuit can predict every token by looking back exactly 50 positions.

```
random sequence of 50 tokens, repeated once
  mean loss, first copy : 12.792 nats   (uniform guess over 50,257 tokens: 10.825)
  mean loss, second copy:  0.406 nats
  three more seeds (first, second): (14.14, 0.37)  (13.15, 0.50)  (13.62, 0.95)
```

The first copy is *worse* than uniform guessing: the model confidently predicts English, and random tokens are not English. The second copy costs 0.41 nats per token, $e^{-0.41}\approx 0.66$ geometric mean probability on the right token, for tokens the model has never seen in this order. The figure's right panel shows the drop at position 51.

![Induction scores and the repeat test](figures/interp_induction.png)

### Which heads do it?

The induction score for all 144 heads on the same input (period 50):

```
L5H5 0.941   L7H10 0.938   L6H9 0.926   L5H1 0.918   L7H2 0.877   L10H1 0.536   L9H6 0.499   L9H9 0.497
median over all 144 heads: 0.005
previous-token score of L4H11 on the same input: 0.995
```

Five heads above 0.87, a tail of three around 0.5 (layers 9–10), and everything else near zero. There are no induction heads in layers 0–4: the circuit needs a previous-token head *below* it, and L4H11 (0.995 here) is in layer 4. Note that three of the top five induction heads, L7H2, L6H9 and L5H1, were also among the strongest *sink* heads on natural text (20.4): when there is no earlier copy to find, they park on the first token. The same head, two behaviours, selected by the input.

This answers the first open question Chapter 1 left (why greedy decoding loops): see [Chapter 1, 📓 Act](01_the_big_picture.md#-act-the-researchers-log).

---

## 20.9 Does removing them break copying? The ablation table

Hypothesis: "the top induction heads are what makes the second copy cheap." Measurement: mean loss on the first and second copy, after ablating subsets of heads.

| ablated | first copy | second copy |
|---|---|---|
| nothing | 12.792 | **0.406** |
| top-1 induction head (zero / mean) | 12.910 / 12.739 | 0.542 / 0.433 |
| top-2 (zero / mean) | 12.962 / 12.715 | 0.494 / 0.415 |
| top-3 (zero / mean) | 13.200 / 12.615 | 0.590 / 0.462 |
| top-5 (zero / mean) | 15.902 / 12.661 | **4.969 / 4.464** |
| top-8 (zero / mean) | 16.289 / 12.382 | 7.558 / 6.279 |
| L5H5 alone (mean) | 12.739 | 0.433 |
| L7H10 alone (mean) | 12.771 | 0.397 |
| L6H9 alone (mean) | 12.649 | 0.424 |
| L5H1 alone (mean) | 12.790 | 0.749 |
| L7H2 alone (mean) | 12.713 | 0.403 |
| previous-token head L4H11 (zero / mean) | 12.815 / 12.676 | 0.402 / 0.511 |
| L4H11 + top-5 induction heads (mean) | 12.527 | 7.220 |
| control: 5 random heads with score < 0.05, L1H10 L4H7 L1H7 L1H1 L4H5 (zero / mean) | 12.720 / 12.897 | 0.868 / 0.478 |

What the numbers show, and do not show:

1. **The heads matter as a group.** Mean-ablating the top five raises the second-copy loss from 0.41 to 4.46 nats; the top eight, to 6.28, about half-way back to the first-copy level (12.38 under the same ablation). Copying is badly damaged, though not gone. The first-copy loss barely moves under mean ablation (12.79 → 12.66), so this is specific to the repeat, not general damage.
2. **No single head matters much.** Removing any one of the top five alone costs at most 0.34 nats (L5H1), and the other four cost under 0.03 each. Removing the top three together costs only 0.06 (mean). Then removing five costs 4.1. The heads back each other up: with one gone, the others still find the copy. Wang et al. (2022), "Interpretability in the Wild", found the same thing in another GPT-2 circuit and call the heads that take over **backup heads** ("Backup Name Mover Heads" in the paper), and it is the main reason single-head ablations under-state how important a *type* of head is.
3. **Zero ablation is a blunt instrument.** The control row, five heads with induction score below 0.05, *zeroed*, raises the second-copy loss to 0.868: more than zeroing the top three induction heads (0.590). Those control heads are in layers 1 and 4; zeroing early heads disturbs everything downstream. With mean ablation the same control costs 0.07 nats (0.478), and the induction heads' effect stands out. Always run the control.
4. **The previous-token head is redundant on this input.** Mean-ablating L4H11 alone costs 0.1 nats (0.511), far less than the circuit story might suggest. Other heads also carry "what was one token back" (L2H2, L3H7, L3H2 in 20.4, and the probe reached 0.95 at depth 3 and 0.99 at depth 4, both before L4H11 writes), so the induction heads still find their keys. Adding L4H11 to the top-5 ablation does push the loss further (4.46 → 7.22), consistent with it feeding the circuit, but we cannot call it necessary. **This is an honest negative result:** the clean two-head story from the literature is a description of the *minimal* circuit, and GPT-2 has more than the minimum.
5. **On ordinary text the effect is small.** Loss over 128 tokens of the paper's text: intact 3.916, top-5 induction heads mean-ablated 3.935, control 3.959. A 128-token window of prose has few exact repeats, so there is little for the circuit to do; it is a tool the model uses when the input calls for it.

**What this table answers, in research terms.** The 🧠 question was whether a recognizable attention pattern identifies a component the model needs. For GPT-2's induction heads, this intervention gives a split answer: the detector picks out a *group* that matters (removing five costs about 4 nats on the second copy), but no single high-scoring head is necessary, and the zeroed low-score control shows that the ablation method itself can cost more than a selected head. That rules out "one high-scoring head carries the function" on this input. It does not rule out selection effects, because the table does not separate the inputs used to choose heads from the inputs used to test them. The 🔬 Do block adds that separation.

---

## 20.10 The same tools on the reversal Transformer

Chapter 9 Step 12 showed the anti-diagonal cross-attention of the digit-reversal model on a single example. The script retrains that model (`code/02_train_reverse_task.py`'s config, 1,000 steps, 15 s, 94.9% exact match on 256 fresh inputs) and computes head statistics over a batch of 256 random inputs of random length. For the encoder: mean attention to the *last* real digit, to the token itself, and to the previous token. For the decoder: the **anti-diagonal score** (output step $k$ attending to input position $n-1-k$, where $n$ is the input length), and self-attention to self and to `<bos>`.

| layer, head | enc: last | enc: self | enc: prev | | dec: anti | dec: self | dec: bos |
|---|---|---|---|---|---|---|---|
| L0 H0–H3 | 0.17 0.18 0.17 0.18 | 0.14 0.15 0.13 0.21 | 0.14 0.13 0.15 0.12 | | 0.45 0.15 0.51 **0.75** | 0.36 0.37 0.37 0.69 | 0.35 0.39 0.38 0.33 |
| L1 H0–H3 | 0.21 0.26 0.26 0.26 | 0.14 0.16 0.13 0.14 | 0.14 0.13 0.13 0.15 | | **0.91 0.91 0.90 0.92** | 0.25 0.29 0.28 0.42 | 0.36 0.44 0.30 0.35 |

![Reversal model heads on input 1 2 3 4 5 6](figures/interp_reverse_heads.png)

- **Cross-attention, layer 1: all four heads are anti-diagonal (0.90–0.92).** The alignment is not in one specialised head; every head in the last layer learned it. In layer 0 only H3 is strongly anti-diagonal (0.75) and H1 hardly at all (0.15). On the example input the figure shows the clean anti-diagonal in all four layer-1 heads, with the step that predicts `<eos>` (step 7) looking back at input 1 or spread out.
- **Encoder heads are diffuse.** Inputs are 3–10 digits, so uniform attention gives roughly 0.10–0.33 per key. Layer-0 scores for "last", "self" and "prev" are all in that band: no encoder head is a previous-token head or a self head. Layer 1 leans slightly towards the *last* digit (0.21–0.26 against 0.17–0.18 in layer 0; 0.26–0.30 on the six-digit example). A plausible reading is that the length of the input, which the decoder needs to know where to start, is signalled by the last position; we did not ablate to test this, so it stays a reading.
- **Decoder self-attention** puts 0.30–0.44 on `<bos>` in both layers. That looks like a mild attention sink, but it is only a little above the uniform baseline for these short sequences (0.10–0.33), so we would not call it one with confidence; the small char GPTs of 20.11 and Chapter 19 Step 10 show no sink at all. L0H3 is the closest thing to a self head (0.69).

The task is simple and the model is small, so the picture is simple: the work is done by cross-attention, and it is done redundantly.

---

## 20.11 The same tools on the tiny char GPT

Does a previous-token head form in about a minute of training? The script retrains `code/03_train_tiny_gpt.py`'s `TinyGPT` (4 layers, 4 heads, $d_\text{model}=128$) on the paper's characters for 500 steps with a 64-character context (40 s, train loss 2.69 → 2.24), then measures the detectors on 32 validation windows.

```
previous-token score (rows = layers 0-3, cols = heads 0-3):
  layer 0: 0.33 0.28 0.29 0.30
  layer 1: 0.13 0.15 0.11 0.13
  layer 2: 0.10 0.15 0.12 0.11
  layer 3: 0.09 0.14 0.14 0.08
  uniform-causal baseline for T=64: 0.059
  first-token score, per-layer mean: [0.03, 0.04, 0.04, 0.03]
  L0H0 mean attention at offset 0..7 (query positions >= 8): 0.11 0.31 0.18 0.11 0.09 0.06 0.03 0.02
  repeated random characters (period 20): loss first copy 7.245, second copy 7.196 (uniform = 4.644)
  max induction score over heads: 0.080
```

![Tiny GPT previous-token scores](figures/interp_tinygpt.png)

The answer is "partly, not clearly":

- All four layer-0 heads put about 0.3 of their weight on the previous character, five times the uniform baseline (0.059) but nowhere near L4H11's 1.0. The offset profile of L0H0 shows the shape: the previous character gets 0.31, two back 0.18, three back 0.11, decaying smoothly. These are **local-window** heads, not exact previous-token heads. For character-level English that makes sense: the last few letters predict the next one, and one letter alone is a poor key.
- Layers 1–3 are near baseline. No sink forms (first-token scores 0.03–0.04): after 500 steps with sinusoidal positions and dropout 0.2, the model has not developed one (Chapter 19's RoPE model, trained 300 steps, shows none either: Step 10).
- **No induction heads.** On 20 random characters repeated, the second copy is barely cheaper than the first (7.20 vs 7.25 nats; both worse than uniform, because random characters are not English), and the best induction score is 0.08. Olsson et al. (2022) report that induction heads appear abruptly after a certain amount of training (a "phase change"); this model is well before it. If you want to see it happen, raise `steps` in `train_tiny_gpt` and re-measure; we did not, to keep the chapter under the time budget, so whether *this* model would get there is **(unverified)**.

This tiny char GPT, trained for fewer updates, is the model of the 🔬 Do block. The score table above is a *reading*: layer-0 heads attend to the previous character about five times more than the uniform baseline. It does not say the model *uses* that attention. Whether removing the highest-scoring head costs more held-out loss than removing a low-scoring one is the 🔬 question, and the reading cannot answer it.

---

## 20.12 What FFNs store: one neuron

Chapter 8.11 wrote the FFN as $\sum_m \text{ReLU}(x\cdot k_m + b_m)\,v_m$: 3,072 keys per layer in GPT-2 (GELU instead of ReLU), each gating a value vector. Geva et al. (2021), "Transformer Feed-Forward Layers Are Key-Value Memories", looked at which inputs make each key fire and found many human-readable patterns. We can do the same: hook the input of `mlp.c_proj` (the post-activation vector, one number per key) over the 3,152 tokens, then list the contexts that most activate a chosen neuron.

How we chose it, so you can judge the selection: in layer 3 we kept neurons that fire ($>1.0$) on between 0.2% and 3% of tokens, sorted by maximum activation, and printed the top five; neuron 548 was the one whose top contexts had an obvious common feature. The others (1751, 2682, 285, 170) did not, to our eye, and we did not look further. One neuron out of 36,864 chosen this way is an *example*, not a statistic.

Layer 3, neuron 548 (max 4.35; fires on 1.5% of tokens). Top-12 contexts, the firing token in brackets:

```
 4.35  ' 3.2.[3]'            3.73  ':1706.[0]'              3.23  ' 2. 3.[3]'
 4.13  ' 3.2.[2]'            3.53  '1706.0[37]'             3.17  ' . k 3.[2]'
 3.87  ' 2048. 3.[4]'        3.39  ' temperature was 21.[5]' 3.16  ' score of 41.[8]'
 3.76  ' 3.2.[1]'            3.35  ' model achieves 28.[4]'  3.15  ' training for 3.[5]'
```

Every one is a digit token immediately after a period. Over all tokens: mean activation 2.15 on the 35 digits-after-a-period, 0.04 on the other 110 digit tokens, −0.03 on non-digits. On the English sentence we added ("The temperature was 21.5 degrees at 9.30 ...", "version 2.0", "4.99", "3.14159", "2017", "Chapter 7"), it fires on `5` of 21.5 (3.39), `30` of 9.30 (3.12), `0` of 2.0 (2.60), `99` of 4.99 (3.06), `14` of 3.14 (2.89) and stays near zero on " 21", " 2017", " 7", " 100". So the measured description is: **"digit that continues a decimal number or a section number"**, on this text.

Caveats, all flagged as interpretation rather than measurement:

- We only looked at what makes it *fire*, not at what its value vector $v_m$ *does*. Geva et al. (2021) also project $v_m$ through the unembedding (a logit lens for one neuron); that is a one-line extension.
- A neuron can be **polysemantic**: respond to several unrelated things (Elhage et al., 2022, "Toy Models of Superposition" argue the model packs more features than it has neurons, **superposition**, so single neurons are rarely clean). Neuron 548 looked clean on 3,152 tokens; a different text could show a second trigger we never saw.
- The selection rule (sparse and strong) favours clean neurons. Most neurons in the printed top-5 did not have an obvious reading.

---

## 20.13 Limits: what these tools do not tell you

**Attention weights are not explanations.** Jain & Wallace (2019), "Attention is not Explanation", showed on text classification, question answering and natural language inference tasks (mostly with BiLSTM encoders, not Transformers) that you can often find very different attention distributions that give the same prediction, and that attention weights correlate poorly with gradient-based importance. Wiegreffe & Pinter (2019), "Attention is not not Explanation", replied that the test was too strong (the adversarial weights were not produced by a trained model) and proposed better ones. The practical lesson for this chapter: a heatmap says *where* a head looks, which is a fact about $A$, not about the output. The value vectors can be tiny; $W^O$ can cancel; another head can do the same thing. Only an intervention (20.6, 20.9) speaks to importance, and even then with the caveats of backup heads and off-distribution damage. The same point applies to probes: a property can be readable and unused.

**Faithfulness.** An explanation is faithful if it reflects what the model actually computed (Jacovi & Goldberg, 2020). The lens, the probe and the heatmap are all *descriptions* of intermediate states; the ablation is the only test here that connects a component to the loss, and it tests necessity, not sufficiency.

**Sparse autoencoders (current research, 2023–).** Because neurons are polysemantic, recent work learns a much wider dictionary of directions in the residual stream (or, in Bricken et al., in one MLP layer's activations), trained so that each token's vector is a *sparse* sum of them (Cunningham et al., 2023; Bricken et al., 2023, ["Towards Monosemanticity"](https://transformer-circuits.pub/2023/monosemantic-features/index.html); Templeton et al., 2024, ["Scaling Monosemanticity"](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), on a production model). Many of the learned directions ("features") are far more monosemantic than neurons, and they can be steered by adding the direction to the stream. How complete and how faithful these dictionaries are is open; treat anything you read about "features" as a research interpretation, in the same sense as the hedges in the paper's appendix.

---

## 20.14 What you can do now

With `code/13_interpretability.py` you have, in one file, every tool used in this chapter: `get_attentions`, the three detectors, `residual_stream` and `logit_lens`, `ablate_heads`, `linear_probe`, and `top_contexts`. They work on any Hugging Face GPT-2-style model and, with the attribute names changed, on the tutorial's own `Transformer` and `TinyGPT`. The workflow is always the same:

1. Look (heatmap) to form a hypothesis.
2. Measure (detector or probe) over many inputs to see whether it holds in general.
3. Intervene (ablation, patching) with a control to see whether it matters.
4. Write down what you observed, separately from what you think it means.

---

### 🔬 Do: an experiment, end to end

**Research move: a causal intervention against a control, with selection and testing on disjoint data, then a seed-spread check.** A detector score is an observation; ablation is an intervention. Choosing the head on one set of windows and measuring loss on another keeps the test from rewarding a pattern fitted to the test windows.

**Hypothesis:** detector rank predicts functional importance. **Prediction:** the one you wrote in 🧠: will ablating the strongest previous-token head raise held-out loss more than ablating the lowest-scoring head in the same layer? Add a threshold before running, for example "selected delta exceeds control delta by at least 0.01 nats in both ablation modes", and write both in `work/chapters/ch20/log.md`.

**Design.** Reuse `train_tiny_gpt`, `tiny_gpt_attentions` and `prev_token_score` from `13_interpretability.py`; train its character GPT for 150 updates, batch 8, context 32, seed 0. Select the maximum previous-token score on validation positions 0–511; choose the minimum in that layer as a control. Evaluate next-token loss on separate positions 1024–2047. At the input to `w_o`, replace the selected head's 32 channels with zero or its per-sequence mean. Keep every other weight fixed and verify that the loss restores after removing each hook. This uses the chapter's small trained model, not downloaded GPT-2.

**Metric:** `delta_nats`, the ablated minus intact held-out loss in nats per character, for each head and mode; `intact_nats` is the baseline every row shares. **Error bar and variance source:** the driver trains one model (seed 0), so its four rows have no spread at all. Measure the training-seed spread yourself by retraining with seeds 1 and 2 (second command). Each seed may select a different head; record which. Report, per mode, how many of the three seeds have selected delta above control delta.

**[run here]** on your CPU (about 3 s per seed; no downloads, no GPU). Author evidence for seed 0 lives in `runs/research/reference/ch20/reference/`; your runs go to `my_run/` and `my_run_seed1/`, `my_run_seed2/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch20_head_intervention.py --out work/chapters/ch20/my_run
for s in 1 2; do OMP_NUM_THREADS=4 .venv/bin/python -c "
import sys; sys.path.insert(0, 'code/research/experiments')
import rt3_common as c, ch20_head_intervention as d
m = c.module('13_interpretability'); f = m.train_tiny_gpt
m.train_tiny_gpt = lambda **k: f(**{**k, 'seed': $s})   # same driver, different training seed
d.main(['--out', 'work/chapters/ch20/my_run_seed$s'])"; done
```

Reference output **[run here]**: x86 CPU, four threads, seed 0; complete rows, not a selected best seed (`runs/research/reference/ch20/reference/raw.txt`). There is no author reference for seeds 1 and 2; your rows are the first.

```text
arm | head | mode | prev | intact_nats | ablated_nats | delta_nats
selected | L1H3 | zero | 0.134457 | 2.953973 | 2.953311 | -0.000662
selected | L1H3 | mean | 0.134457 | 2.953973 | 2.951137 | -0.002836
control | L1H2 | zero | 0.092368 | 2.953973 | 2.954566 | 0.000593
control | L1H2 | mean | 0.092368 | 2.953973 | 2.954799 | 0.000826
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full tables and manifests beside your filled table; `--smoke` is a code check, not reference evidence. Compare each ablated loss with the intact baseline, then selected versus control within ablation mode and seed. Does the sign support the prediction? A low-scoring control is not matched for output norm; name that residual confound.

**What would change your mind:** if, across your three seeds, the selected head's delta is *not* larger than the control's in at least two seeds per mode, then detector rank does not predict necessity for this model, and your prediction (if it said otherwise) is refuted. The seed-0 rows already point that way on these windows; the other seeds tell you whether that is stable or a property of one training run. **What this does not show:** that the selected head is useless or harmful in general. Deltas of a few thousandths of a nat on 1,024 positions may sit inside evaluation noise, and redundancy (other heads covering for the ablated one, as in §20.9) can hide a head's role.

### 🛠 Build: the artefact

Keep a head-selection and intervention audit with separate calibration and evaluation ranges in `work/chapters/ch20/my_run/`: the driver outputs for all three seeds, `results.md` (a twelve-row table across seeds, the selected head for each seed, the count of seeds supporting the prediction per mode, and a paragraph that distinguishes a detector score from a causal loss change) and `abstract.md`. Link the driver rather than copying the model code. Compare with `runs/research/reference/ch20/reference/`; it is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch20/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own runs, write-up and scored log):

```bash
d=work/chapters/ch20; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "
import json
for run in ('my_run', 'my_run_seed1', 'my_run_seed2'):
    r = json.load(open('$d/' + run + '/results.json'))
    assert len(r) == 4 and len({x['intact_nats'] for x in r}) == 1
    assert all(abs(x['ablated_nats'] - x['intact_nats'] - x['delta_nats']) < 2e-6 for x in r)" \
  && grep -qi 'detector' $d/my_run/results.md && grep -qi 'causal' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** three-seed result, filling this skeleton: **claim**: "in a 150-update character GPT, ablating the head with the highest previous-token score raised held-out loss more than ablating the lowest-scoring head in ___ of 3 seeds (zero) and ___ of 3 (mean)." **Why**: a detector measures where attention goes; ablation measures what the rest of the model loses when that head's output is removed. **Evidence**: your per-seed deltas, with the intact baseline. **Caveat**: tiny deltas, one evaluation range, an unmatched control, and possible redundancy.

**Whiteboard, from memory:** draw the head-output slice immediately before the output projection, and indicate where a replacement affects the residual stream. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch20/my_run/abstract.md` from your three seeds. The author's paper-voice abstract below covers seed 0 only; use it for structure, not text:

We tested whether a previous-token attention detector identified a necessary component in a briefly trained character Transformer. Selection used calibration windows distinct from the loss-evaluation windows. The selected head, L1H3, scored 0.134457 and the same-layer control scored 0.092368. Intact loss was 2.953973 nats per character. Zero and mean replacement of the selected head changed loss by minus 0.000662 and minus 0.002836 nats; corresponding control changes were plus 0.000593 and plus 0.000826. Thus the selected pattern did not imply a positive ablation cost in this experiment. These small differences concern one model seed and one document tail, with heads unmatched for output magnitude. The result rejects the stated necessity prediction on these windows while leaving redundancy and task dependence unresolved. A useful next intervention would compare matched-output controls across independent evaluation texts. Repeated evaluations should preserve the selection rule, report every intervention, and quantify variation before assigning a stable functional role.

- “Why select the head on different windows?” *Selecting and testing on the same examples would reward a pattern tailored to those examples; disjoint windows reduce that problem.*
- “Does a negative loss delta mean the head is harmful?” *Only this intervention improved this evaluation slightly. Redundancy, distribution shift and finite evaluation prevent a general conclusion.*

**The senior-researcher follow-up question:** “Your control is the lowest-scoring head in the same layer. Why should anyone accept it as a control?” *A good answer admits it is matched on layer only. An ablation's cost depends heavily on how much a head writes into the residual stream, so a fair control is matched on output norm (or is a set of random heads with similar norms). It also says that several controls give a distribution to compare the selected head against, and that both ablation modes should agree before you trust the sign (§20.9 shows zero ablation of low-score heads can cost more than removing a selected one).*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch20/log.md`: date/timezone; question above; prediction and threshold recorded before execution; setup (command, hashes, seeds, controls); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against your three seeds. Keep the template's `Prediction score` line and start the answer with one word: **hit** if your direction held in at least two of three seeds in both modes (and your threshold was met); **near** if it held in one mode but not the other, or the direction held but the size missed your threshold; **miss** if the selected head cost no more than the control in most seeds and modes while you predicted it would. A miss here is a real finding about detectors, not a failure on your part; record what you expected the score to mean.

Open questions (real ones; the chapter does not settle them):

- [Would groups of backup heads alter this conclusion?](../paper/explainers/wang_interpretability_in_the_wild_ioi_2211.00593.md)
- [Can a controlled probe predict which readable information is used?](../paper/explainers/hewitt_liang_control_tasks_probes_1909.03368.md)
- [Does a previous-token head become necessary once the model trains long enough to form induction heads?](../paper/explainers/olsson_induction_heads_2209.11895.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch20/log.md ABSTRACT=work/chapters/ch20/my_run/abstract.md RESULTS=work/chapters/ch20/my_run/results.md RAW=work/chapters/ch20/my_run/raw.txt > work/chapters/ch20/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch20/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. The previous-token score of a head is 0.25 on a 30-token input. Is that a previous-token head? *(Not clearly. The uniform-causal baseline for $T=30$ is $\frac{1}{29}\sum_{t=1}^{29}\frac{1}{t+1}\approx 0.10$, so 0.25 is above chance, but L4H11 scores 1.00. Look at the offset profile: a local-window head (like the tiny GPT's layer 0) also scores 0.25–0.33.)*
2. Why can a single attention head not implement "copy the token that followed the previous occurrence of the current token"? *(Its query comes from the current token, but the key it needs belongs to a different token whose identity is unrelated. A previous-token head in an earlier layer must first write "my predecessor was X" into each position's residual stream; then a later head can match on that.)*
3. In the repeat test, why was GPT-2's loss on the first copy (12.8 nats) *higher* than uniform guessing (10.8)? *(The model puts its probability on likely English continuations; random tokens are unlikely under English, so they get less than $1/50257$ each.)*
4. Mean-ablating the top-3 induction heads cost 0.06 nats; the top-5 cost 4.1. What does that tell you about per-head ablation as evidence? *(Heads are redundant; backup heads take over when one is removed. A single-head ablation can under-state the importance of a head type. Ablate the group and compare to a control group.)*
5. Why is zero ablation a worse control than mean ablation? *(Zeroing a head produces a residual stream the model never saw during training; the loss rises for off-distribution reasons. In our table, zeroing five unrelated heads cost 0.46 nats, more than zeroing the top-3 induction heads; the same heads mean-ablated cost 0.07.)*
6. The logit lens at depth 10 gave $P(\text{Paris})=0.248$ but the model's output gives 0.070. Did the model "unlearn" the answer in layers 11–12? *(No. Top-1 is still Paris; the last blocks spread probability over alternatives. The lens applies the final LayerNorm and unembedding to a vector that later blocks will still change; the residual norm grows from 150 to 417 over those blocks. It is a window into a partial state, not a prediction of the output.)*
7. A linear probe reads "previous token is a number" at 0.75 accuracy from the depth-0 stream, which contains only the current token's embedding and its position. How? *(Correlation: tokens like "." or "%" tend to follow numbers, so the current token is itself evidence. Probes exploit any correlation; that is why the question "is it there?" must be separated from "is it used?".)*
8. What does Figure 4 of the paper claim, and what would you measure to support or weaken it? *(That two layer-5 encoder heads are "apparently involved in anaphora resolution": "its" attends sharply to "Law"/"application". To test: compute, over many sentences with pronouns, the mean attention from the pronoun to its antecedent for those heads versus others (a detector), and ablate the heads on a task that needs the antecedent, e.g. translation of a gendered pronoun, with a control group of heads.)*

## Sources

All URLs were opened on 2026-12-08; the table of claims, pages and supporting phrases is in sources_checked_20_inside_trained.md (local/historical artifact omitted). The chapter's own measurements (every table and figure from `code/13_interpretability.py`) are the repository's results and were not re-checked here. Library behaviour was also confirmed by running `transformers` 5.27.0 and PyTorch 2.15.0 on the laptop.

**Primary sources**

1. A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017, <https://arxiv.org/abs/1706.03762>: the appendix "Attention Visualizations" on pages 13–15, the captions of Figures 3, 4 and 5 and the quoted hedges; the "pre-softmax linear transformation" of §3.4 (20.1, 20.5, Check yourself 8).
2. N. Elhage et al., "A Mathematical Framework for Transformer Circuits", Transformer Circuits Thread, 22 December 2021, <https://transformer-circuits.pub/2021/framework/index.html>: layers read from and write to the residual stream, heads as "independently additive" terms, induction heads built by composition with a previous-token head (20.1, 20.8).
3. S. Jain and B. C. Wallace, "Attention is not Explanation", NAACL 2019, <https://arxiv.org/abs/1902.10186>: the tasks, the weak correlation with gradient measures, the adversarial attention distributions (20.1, 20.13).
4. S. Wiegreffe and Y. Pinter, "Attention is not not Explanation", EMNLP 2019, <https://arxiv.org/abs/1908.04626>: the reply and its four alternative tests (20.13).
5. A. Radford et al., "Language Models are Unsupervised Multitask Learners", OpenAI, 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>: 12 layers and $d_\text{model}=768$ for the smallest model, layer normalization moved to the input of each sub-block plus one after the final block, vocabulary 50,257. The paper's table says 117M parameters; the [model card](https://huggingface.co/openai-community/gpt2) says 124M, and counting the loaded weights gives 124,439,808 (20.1, 20.2).
6. OpenAI, `gpt-2` reference code, [src/model.py](https://github.com/openai/gpt-2/blob/master/src/model.py): the learned position table `wpe`, `norm(x, 'ln_1')` before attention, the 4× wide MLP with `gelu`, the final `ln_f` (20.2, 20.12).
7. Hugging Face, *Transformers* documentation, [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2) (v5.27.0): the `GPT2Config` defaults (50257, 768, 12, 12, `gelu_new`), "absolute position embeddings", `attentions` as "weights after the attention softmax", `hidden_states` as embeddings plus one per layer, the language-modelling head "with weights tied to the input embeddings". The tuple returned by a block in older releases is in the [v4.40.0 source](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/gpt2/modeling_gpt2.py) (20.2, 20.5).
8. PyTorch 2.15 documentation, [torch.nn.Module](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html): `register_forward_hook` ("called every time after forward() has computed an output") and `register_forward_pre_hook` ("The hook can modify the input") (20.2, 20.6). [torch.optim.LBFGS](https://docs.pytorch.org/docs/2.15/generated/torch.optim.LBFGS.html) is the optimizer the probe uses; SciPy's [minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) and [L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html) pages describe BFGS as a quasi-Newton method and the limited-memory version as keeping an approximation of the Hessian (20.7).
9. G. Xiao et al., "Efficient Streaming Language Models with Attention Sinks", ICLR 2024 (arXiv September 2023), <https://arxiv.org/abs/2309.17453>: the softmax must sum to one, so models "dump unnecessary attention values" on initial tokens, by position and not by meaning (20.4).
10. K. Clark et al., "What Does BERT Look At? An Analysis of BERT's Attention", BlackboxNLP 2019, <https://arxiv.org/abs/1906.04341>: attention to `[SEP]` as "a sort of no-op"; four heads that put more than 50% of their attention on the previous token (20.4).
11. E. Voita et al., "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned", ACL 2019, <https://arxiv.org/abs/1905.09418>: "positional" heads that attend to relative position −1 or +1 in translation encoders (20.4).
12. nostalgebraist, "interpreting GPT: the logit lens", LessWrong, 31 August 2020, <https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens> (20.5).
13. N. Belrose et al., "Eliciting Latent Predictions from Transformers with the Tuned Lens", 2023, <https://arxiv.org/abs/2303.08112>: one trained affine map per block; the logit lens found unreliable (20.5).
14. K. Wang et al., "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small", 2022, <https://arxiv.org/abs/2211.00593>: previous-token heads 2.2 and 4.11, induction heads 5.5 and 6.9, mean ablation preferred to zero ablation, path patching, Backup Name Mover Heads (20.4, 20.6, 20.9).
15. K. Meng et al., "Locating and Editing Factual Associations in GPT", NeurIPS 2022, <https://arxiv.org/abs/2202.05262>: causal tracing with clean, corrupted and corrupted-with-restoration runs (20.6).
16. J. Hewitt and P. Liang, "Designing and Interpreting Probes with Control Tasks", EMNLP 2019, <https://arxiv.org/abs/1909.03368>, and Y. Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances", *Computational Linguistics* 48(1), March 2022, pp. 207–219, <https://aclanthology.org/2022.cl-1.7/> (20.7).
17. C. Olsson et al., "In-context Learning and Induction Heads", Transformer Circuits Thread, 8 March 2022, <https://arxiv.org/abs/2209.11895>: the definition of an induction head (prefix matching and copying), the repeated-random-tokens test, the phase change early in training, and the hedged claim about in-context learning (20.8, 20.11).
18. M. Geva et al., "Transformer Feed-Forward Layers Are Key-Value Memories", EMNLP 2021, <https://arxiv.org/abs/2012.14913>: keys that fire on human-interpretable input patterns; values that induce a distribution over the output vocabulary (20.1, 20.12).
19. N. Elhage et al., "Toy Models of Superposition", Transformer Circuits Thread, 14 September 2022, <https://arxiv.org/abs/2209.10652>: polysemantic neurons; models that "represent more features than they have dimensions" (20.12).
20. A. Jacovi and Y. Goldberg, "Towards Faithfully Interpretable NLP Systems: How should we define and evaluate faithfulness?", ACL 2020, <https://arxiv.org/abs/2004.03685> (20.13).
21. H. Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models", 2023, <https://arxiv.org/abs/2309.08600> (residual streams of Pythia models); T. Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning", Transformer Circuits Thread, 4 October 2023, <https://transformer-circuits.pub/2023/monosemantic-features/index.html> (the MLP layer of a one-layer model); A. Templeton et al., "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet", Transformer Circuits Thread, 21 May 2024, <https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html> (the middle-layer residual stream of a production model; steering with features) (20.13).

**Secondary sources to expand with**

- J. Ferrando, G. Sarti, A. Bisazza and M. R. Costa-jussà, "A Primer on the Inner Workings of Transformer-based Language Models", 2024, <https://arxiv.org/abs/2405.00208>: a technical introduction to the current interpretation techniques for decoder-only models, and an overview of the known internal mechanisms.
- L. Bereska and E. Gavves, "Mechanistic Interpretability for AI Safety: A Review", TMLR, 2024, <https://arxiv.org/abs/2404.14082>: a survey of features, superposition, circuits and the causal methods behind 20.6, 20.9 and 20.13.
- A. Rogers, O. Kovaleva and A. Rumshisky, "A Primer in BERTology: What We Know About How BERT Works", TACL, 2020, <https://arxiv.org/abs/2002.12327>: a survey of over 150 studies of BERT, including the attention-head and probing work that 20.4 and 20.7 draw on.
- The program's own explainers in `paper/explainers/`, one page per paper, for sources 1, 3, 4, 5, 9, 10, 11 and 13 to 19, and for Cunningham et al. in source 21.

**Unverified claims**

- "The standard statement of this view" for Elhage et al. (20.1): a judgment about the field; no source was sought.
- The first token's value vector "acts as a learned no-op" (20.4): Xiao et al. support the dumping of attention on initial tokens and Clark et al. use "no-op" for BERT's `[SEP]`; neither measures the value vector in GPT-2, and this chapter does not either.
- "Zeroing a head puts the residual stream in a state the model never saw in training" (20.6, 20.9): Wang et al. say only that zero "is an arbitrary value" and that zero ablation gave "noisy results in practice"; the stronger wording is this chapter's reading of its own control row.
- Wiegreffe and Pinter's reply summarized as "the test was too strong" (20.13): their own wording is that the setup leaves "an implausibly large amount of freedom" because the adversarial weights are found per instance and not by a trained model; the parenthesis in 20.13 says the second half.
- "In a model without residual connections there would be no reason for an intermediate vector to be decodable by the output layer" (20.5): an argument, not a cited result.
- Which positions "its" attends to in Figure 4 (20.1): read from the figure itself ("Law" and "application"); the caption does not name them.

Next: [Chapter 21: The annotated paper: "Attention Is All You Need", read line by line →](21_the_annotated_paper.md)
