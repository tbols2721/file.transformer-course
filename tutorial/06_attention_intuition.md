# Chapter 6: Attention, intuitively and by hand

> **Level:** 201. Uses Chapters 2 (dot product, matmul, softmax) and 5 (why attention).
> **Goal:** Understand queries, keys and values deeply enough to compute self-attention **with a pencil**, then see masking and multi-head attention.
> **Code:** `code/01_attention_numpy.py` prints every intermediate matrix. · notebook: [notebooks/nb06_attention_by_hand.ipynb](../notebooks/nb06_attention_by_hand.ipynb)


### 🧠 Think: the question behind this chapter

In this chapter each word's new vector is built as a weighted average of other words' "content" vectors, called *values* (§6.1–6.3). The weights are the *attention weights*. People often say a big weight "explains" what a word used; we will test something smaller and checkable. If you hold the weights fixed and change one word's value, does the output change by exactly (weight × change)? And if the weight is forced to zero, does nothing get through? The Transformer paper ([paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md), §3.2) separates the part that decides the weights (queries and keys) from the part that is passed along (values), which is what makes this test possible.

Read §6.3 and §6.5 first if the words are new, then predict. In §6.3's example, add 10 to the first entry of word 3's value. With the "no looking ahead" mask of §6.5 switched on, how much does the first entry of word 1's output change? And a second one, harder: with the mask switched *off*, which output moves more, word 1's or word 2's?

Prediction: ____ (write it in your log before continuing)

Prediction 2 (mask off, word 1 or word 2 moves more): ____


---

## 6.1 The analogy: a soft dictionary lookup

A Python dictionary is a **hard lookup**:
```python
library = {"cats": "book about cats", "dogs": "book about dogs", "cars": "book about cars"}
library["cats"]    # exact key match → you get exactly one value
```

Attention is a **soft lookup**:
1. You come with a **query** ("I want something about *kittens*").
2. Every item has a **key** (its label) and a **value** (its content).
3. Compare your query with **every** key to get a similarity score. "kittens" vs "cats" is high, vs "dogs" medium, vs "cars" low.
4. Turn scores into weights with softmax: say 0.80 / 0.15 / 0.05.
5. Return a **blend of all values**: 80% cat book + 15% dog book + 5% car book.

Nothing is ever an exact match, and everything contributes a little. Because every step is smooth (dot products, softmax, weighted sums), we can **differentiate through it and learn** what queries and keys should look like. That's the whole trick.

The paper's definition (§3.2) says the same thing formally:

> "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key."

---

## 6.2 Where do queries, keys and values come from?

In **self-attention**, all three come from the **same** input: the current vector of every token. Each token's vector $x_i$ is multiplied by three different learned matrices:

$$\mathbf{q}_i = x_i W^Q \qquad \mathbf{k}_i = x_i W^K \qquad \mathbf{v}_i = x_i W^V$$

Or for all tokens at once, stacking them as rows of $X$ ($n\times d_\text{model}$):

$$Q = XW^Q,\quad K = XW^K,\quad V = XW^V$$

| | Question it answers | Analogy |
|---|---|---|
| **Query** $\mathbf q_i$ | "What am I looking for?" | the search you type |
| **Key** $\mathbf k_j$ | "What do I contain / what can I be matched on?" | the label on a library shelf |
| **Value** $\mathbf v_j$ | "If you attend to me, what information do I hand over?" | the book's contents |

**Why three separate matrices instead of just using $x$ directly?**
- Relationships are **asymmetric**. "it" should look for nouns, but nouns don't need to look for "it." With separate $W^Q$ and $W^K$, the score $\mathbf q_i\cdot\mathbf k_j$ needn't equal $\mathbf q_j\cdot\mathbf k_i$.
- What makes a word **findable** (key) can differ from what it should **pass along** (value). A word might be found because it's a noun, but pass along *which* noun it is.
- The projections can be **smaller** ($d_k = 64$ vs $d_\text{model}=512$), focusing each head on one aspect.

All three matrices start random and are **learned by backprop**. Nobody tells the model "make 'it' look for nouns." It discovers whatever scoring rules reduce the loss.

---

## 6.3 Worked example: self-attention by hand

Three tokens, $d_\text{model}=4$, $d_k=d_v=2$. Get a pencil, or at least follow each number.

### Step 0: inputs and weights
Token vectors (rows of $X$, shape $3\times4$) and learned projection matrices (shape $4\times2$):

$$X=\begin{bmatrix}1&0&1&0\\0&1&0&1\\1&1&0&0\end{bmatrix}
\quad W^Q=\begin{bmatrix}1&0\\0&1\\1&0\\0&0\end{bmatrix}
\quad W^K=\begin{bmatrix}0&1\\1&0\\0&0\\1&0\end{bmatrix}
\quad W^V=\begin{bmatrix}1&0\\0&1\\0&0\\0&1\end{bmatrix}$$

### Step 1: project to Q, K, V (each $3\times4 \cdot 4\times2 = 3\times2$)
Row 1 of $Q$: $[1,0,1,0]\,W^Q = [1\cdot1+0+1\cdot1+0,\; 0+0+0+0] = [2, 0]$. Doing every row:

$$Q=\begin{bmatrix}2&0\\0&1\\1&1\end{bmatrix}\qquad K=\begin{bmatrix}0&1\\2&0\\1&1\end{bmatrix}\qquad V=\begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix}$$

### Step 2: scores $S = QK^\top$ ($3\times2\cdot2\times3 = 3\times3$)
$S_{ij} = \mathbf q_i\cdot\mathbf k_j$. For example $S_{12} = [2,0]\cdot[2,0] = 4$ and $S_{21}=[0,1]\cdot[0,1]=1$.

$$S=\begin{bmatrix}0&4&2\\1&0&1\\1&2&2\end{bmatrix}\qquad\text{(row = who is asking, column = who is being asked about)}$$

### Step 3: scale by $1/\sqrt{d_k} = 1/\sqrt2 \approx 0.707$
$$S/\sqrt2=\begin{bmatrix}0&2.828&1.414\\0.707&0&0.707\\0.707&1.414&1.414\end{bmatrix}$$

### Step 4: softmax each row
Row 1: $e^{0}=1$, $e^{2.828}=16.92$, $e^{1.414}=4.11$; total $22.03$. Weights: $1/22.03=0.045$, $16.92/22.03=0.768$, $4.11/22.03=0.187$.

$$A=\text{softmax}(S/\sqrt2)=\begin{bmatrix}0.045&\mathbf{0.768}&0.187\\0.401&0.198&0.401\\0.198&0.401&0.401\end{bmatrix}$$

Each row sums to 1. **Token 1 pays 77% of its attention to token 2.** Token 2 splits between tokens 1 and 3.

### Step 5: weighted sum of values, $A V$ ($3\times3\cdot3\times2 = 3\times2$)
Row 1: $0.045\cdot[1,0] + 0.768\cdot[0,2] + 0.187\cdot[1,1] = [0.232,\,1.723]$.

$$\text{Output}=AV=\begin{bmatrix}0.232&1.723\\0.802&0.797\\0.599&1.203\end{bmatrix}$$

**Interpretation.** Each token's new vector is a blend of the values of the tokens it found relevant. Token 1's output is dominated by token 2's value $[0,2]$, because that's who it attended to.

That's all of Eq. (1) from the paper. In a real model, $d_\text{model}=512$, $d_k=64$, and the $W$ matrices hold learned decimals, but the computation is identical.

```python
import numpy as np
X  = np.array([[1,0,1,0],[0,1,0,1],[1,1,0,0]], float)
WQ = np.array([[1,0],[0,1],[1,0],[0,0]], float)
WK = np.array([[0,1],[1,0],[0,0],[1,0]], float)
WV = np.array([[1,0],[0,1],[0,0],[0,1]], float)
Q, K, V = X @ WQ, X @ WK, X @ WV
S = Q @ K.T / np.sqrt(2)
S = S - S.max(axis=1, keepdims=True)  # shift each row for stable exponentials
A = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
print(A.round(3)); print((A @ V).round(3))
```

---

## 6.4 Three places attention is used in the Transformer

The same function, wired three different ways (paper §3.2.3):

| Name | Queries from | Keys & values from | Mask | Purpose |
|---|---|---|---|---|
| **Encoder self-attention** | source tokens | source tokens | padding only | each source word gathers context from the whole source sentence |
| **Decoder masked self-attention** | target tokens | target tokens | padding + **causal** | each target word gathers context from earlier target words only |
| **Encoder–decoder (cross) attention** | target tokens (decoder) | source tokens (encoder output) | source padding | each target word looks up relevant source words: the "alignment" of Chapter 5.8 |

Cross-attention is a direct descendant of Bahdanau attention: the decoder asks, the encoder answers.

Note that in cross-attention, $Q$ has $T$ rows (target length) and $K,V$ have $S$ rows (source length), so the score matrix is $T\times S$, not square. Nothing else changes.

---

## 6.5 Masking: forbidding certain looks

### The causal ("look-ahead") mask
During training, the decoder receives the **entire** correct target sentence at once (for parallelism, Chapter 10), and must predict token $t+1$ at every position $t$. If position 2 could attend to position 3, it could simply **copy the answer**. So we forbid looking right:

> "We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections." (paper §3.2.3)

Applying it to our example (★ = set to $-\infty$ before softmax):

$$\begin{bmatrix}0&★&★\\0.707&0&★\\0.707&1.414&1.414\end{bmatrix}\xrightarrow{\text{softmax}}\begin{bmatrix}1&0&0\\0.670&0.330&0\\0.198&0.401&0.401\end{bmatrix}$$

Token 1 can only see itself, so it gets weight 1. Token 2 sees tokens 1–2. Token 3 sees everything. The weights above the diagonal are **exactly 0** because $e^{-\infty}=0$.

That is the paper's claim, and it is the claim the 🧠 question puts to the test. "The weight is zero" is a statement about one matrix; "no information from token 3 reaches token 1" is a statement about the outputs. The 🔬 experiment measures the second: change token 3's value and check whether any earlier output moves at all, with an unmasked arm run through the same code to prove the change *would* show up if it could.

### The padding mask
Batches contain sentences of different lengths, padded with `<pad>`. No token should attend to padding, so the key positions holding `<pad>` are masked to $-\infty$ in every row. (The padded *query* rows produce garbage outputs, but those positions are ignored by the loss, so it doesn't matter.)

In the decoder, both masks are combined with a logical AND. These examples assume right padding and a real first token, so real query rows have an allowed key. An all-−∞ row gives undefined softmax/NaNs; a finite all-masked row is uniform unless explicitly zeroed. The Chapter 9 lab defines all-masked outputs as zero.

---

## 6.6 Multi-head attention: several conversations at once

One attention computation produces **one** set of weights per token: a single opinion about "who's relevant." But language has many simultaneous relationships. For the word "sat" in "The cat sat on the mat":
- *who* sat? → "cat" (subject)
- sat *where*? → "mat"
- what's nearby? → "cat", "on" (local context)

A single softmax has to average those into one distribution. The paper: "With a single attention head, averaging inhibits this."

**Solution:** run $h$ attention operations in parallel, each with its **own** smaller $W^Q_i, W^K_i, W^V_i$, so each head can specialize. Then concatenate the results and mix them with one more matrix $W^O$:

For self-attention, every head starts from the same input $X$, not from the already-projected $Q$, $K$ and $V$ in §6.2:

$$\text{MultiHead}(X)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O,\qquad \text{head}_i=\text{Attention}(XW_i^Q,\;XW_i^K,\;XW_i^V)$$

Read this aloud: "Multi-head of X is the concatenation of heads one through h, times W superscript O. Head i is attention of X times W sub i superscript Q, X times W sub i superscript K, and X times W sub i superscript V." The superscripts name the query, key, value and output matrices; they are not powers.

$X$ has shape $n\times d_\text{model}$. Each $W_i^Q$ and $W_i^K$ has shape $d_\text{model}\times d_k$; $W_i^V$ has shape $d_\text{model}\times d_v$. Thus each head's queries and keys have shape $n\times d_k$, its values have shape $n\times d_v$, its attention weights have shape $n\times n$, and its output has shape $n\times d_v$. For example, with three tokens, four input features and two features per head, the input matrix (3×4) times each projection matrix (4×2) produces per-head Q/K/V (3×2), then attention weights (3×3) and a head output (3×2). Read "3×4" as "three by four". This projects $X$ once for each role in each head; it does not project §6.3's worked $Q$ again.

With the paper's numbers: $h=8$ heads, each with $d_k=d_v=512/8=64$.

```
x (n×512) ─┬─► head 1: project to 64 ─► attention ─► n×64 ─┐
           ├─► head 2: project to 64 ─► attention ─► n×64 ─┤
           │   ...                                         ├─► concat (n×512) ─► W^O (512×512) ─► n×512
           └─► head 8: project to 64 ─► attention ─► n×64 ─┘
```

**Cost:** 8 heads × 64 dims = 512, the same total size as one big head. So multi-head attention costs about the same as single-head attention with full dimensionality (paper §3.2.2). You get 8 different "views" for roughly the same price.

**Does it help?** The paper's Table 3 rows (A) tested this: 1 head scored 24.9 BLEU, 8 heads 25.8, 16 heads 25.8, and 32 heads 25.4. Several heads are clearly better than one, but too many (each too small) starts to hurt.

**Implementation trick** (Chapter 4.4): for each of the query, key and value projections, instead of 8 separate 512×64 matrices, use one 512×512 matrix. **Reshape** its output from (n, 512) to (n, 8, 64), then **transpose** the token and head axes to get (8, n, 64). Each head keeps its corresponding feature slice for every token. For a small check with n=3, h=2 and d_k=2, projected rows `[0,1,2,3]`, `[4,5,6,7]`, `[8,9,10,11]` give head 0 rows `[0,1]`, `[4,5]`, `[8,9]` and head 1 rows `[2,3]`, `[6,7]`, `[10,11]`. A direct reshape to (2, 3, 2) would put `[2,3]` in head 0's second token row, which is wrong. `split_heads` in `code/01_attention_numpy.py` performs the reshape and transpose; `test_multihead_equals_separate_heads` in `code/test_transformer.py` checks the equivalence numerically.

The paper's appendix shows heads that learned interpretable jobs: one resolves "its" to the noun it refers to; others follow sentence structure.

---

## 6.7 Attention communicates; the feed-forward network computes

Notice what attention does **not** do: the output for token $i$ is a weighted average of value vectors, so it **moves information between tokens**, but it's mostly linear in the values. Each Transformer layer therefore pairs attention with a **position-wise feed-forward network** (Chapter 7), applied to every token independently:

| Sub-layer | Role | Mixes across tokens? |
|---|---|---|
| Multi-head attention | **communication**: gather information from other tokens | yes |
| Feed-forward network | **computation**: process what was gathered, per token | no |

Stack 6 of these layers and information can hop, combine, and be transformed repeatedly. (One caution: attention weights sum to 1, but they are not probabilities *about the data*; Chapter 16.11.)

---

## 6.8 Run the demo

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_attention_numpy.py
```
It prints, step by step:
1. A 3-word example ("the cat sat") with scores, softmax weights (rows summing to 1), and outputs. This uses *different* Q/K/V than §6.3, chosen to be readable; for §6.3's exact numbers (0.045 / 0.768 / 0.187), run the snippet at the end of §6.3.
2. **Why $\sqrt{d_k}$:** measured variance of $q\cdot k$ grows like $d_k$ (≈4, 65, 510 for $d_k$=4, 64, 512), and without scaling softmax becomes nearly one-hot (avg max weight 0.955 at $d_k=512$) with a much smaller gradient. The last column, `||J||`, is that gradient's size: $J$ is softmax's *Jacobian*, the table of how much each output weight moves when each score moves (Chapter 8.3 derives it). Read it as "how strongly the scores can still learn"; smaller means weaker learning signal. This is the measurement behind a research question the paper answers in one footnote: *why divide by $\sqrt{d_k}$?* The growing variance and the shrinking `||J||` rule out "large $d_k$ is harmless"; they do not show that $\sqrt{d_k}$ is the *best* divisor, only that some rescaling is needed (Chapter 8.2 derives why this one is natural).
3. The causal mask with exact zeros above the diagonal.
4. Multi-head attention with two heads showing different patterns.
5. Positional encodings (preview of Chapter 7).

![toy attention](figures/attention_toy.png)

---

### 🔬 Do: an experiment, end to end

**Research move: a targeted intervention with the confounder held fixed, plus a positive control.** Change only the value (not the word's input vector, which would also change its query and key), and run an unmasked arm where the change *must* get through. A blocking test that never shows a change in its open arm proves nothing.

Hypothesis: with queries and keys held fixed, changing one value changes each output by (that value's attention weight) × (the change); where the mask sets the weight to zero, nothing gets through. The script reuses `scaled_dot_product_attention` from `code/01_attention_numpy.py` with §6.3's exact Q, K and V (not the different demo vectors the file prints). The one change it makes is adding 10 to `V[2,0]` (Python counts from 0, so this is the first entry of token 3's value). It runs this twice, once with no mask (*open*) and once with §6.5's causal mask (*causal*); in each *arm*, the output with the unchanged V is the *baseline* we compare against. Numbers are 64-bit decimals; nothing is random, so there is no seed. It reports `A_0_2` (how much token 1 attends to token 3), `delta_O_0_0` (how much the first entry of token 1's output changed), `earlier_max_delta` (the biggest change in the outputs of tokens 1 and 2, the tokens before token 3), and `routing_error` (the biggest disagreement with the prediction `delta O[:,0] = 10 * A[:,2]`).

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch06_value_intervention.py --out work/chapters/ch06
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 06; mode=reference
mask | A_0_2 | delta_O_0_0 | earlier_max_delta | routing_error
open | 0.186694 | 1.86694 | 4.01112 | 2.22045e-16
causal | 0 | 0 | 0 | 0
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Why is `earlier_max_delta` different from `delta_O_0_0`? Look at the first two rows of A in §6.3, not just their largest entries. Keeping Q and K fixed matters: if we changed token 3's input vector instead, its key would change too, so the weights and the content would change together and we could not tell which caused what. The metrics are `delta_O_0_0`, `earlier_max_delta` and `routing_error`. Nothing is random, so the only variation is rounding in 64-bit decimals (about 1e-15); the threshold you write before running is `1e-12`. What would change your mind: any change in tokens 1–2 with the causal mask on, or a `routing_error` far above rounding size (about 1e-15).

**What this does not show.** Even a perfect result here only checks the arithmetic of this one small example; it does not tell you what a trained model's attention "means", and it does not test a whole decoder (residual paths, several layers), only one attention operation.

### 🛠 Build: the artefact

Keep a paired value-intervention table and an annotated three-token attention graph with the forbidden edges crossed out under `work/chapters/ch06/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch06/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (with the mask the earlier words do not change at all, without it they do, and both disagreements with weight × change are below `1e-12`), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your three-word attention drawing with the forbidden arrows crossed out; check that yourself.

```bash
.venv/bin/python -c "import json; r={x[0]: x for x in json.load(open('work/chapters/ch06/results.json'))['rows']}; assert r['causal'][3] == 0 and r['open'][3] > 0 and max(r['open'][4], r['causal'][4]) < 1e-12" \
  && test -s work/chapters/ch06/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch06/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "how a value reaches an output" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "With the attention weights held fixed, changing one word's value changes each output by exactly ____; where the mask makes the weight zero, ____ gets through."
- *Why (40 s):* "Each output is a weighted average of the values (§6.1). Change one value by 10, and an output changes by ____. The mask of §6.5 sets the weight on later words to ____, because $e^{-\infty}=0$."
- *Evidence (40 s):* "Without the mask, word 1 gave word 3 weight ____, and its output changed by ____; the biggest change among words 1 and 2 was ____. With the mask: ____. The disagreement with weight × change was ____."
- *Caveat (20 s):* "This checks the arithmetic of one small, untrained example, so it does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** hold the attention weights A fixed and show that changing V by `delta V` changes the output by `delta O = A delta V`; label the row that asks (the word whose output changes) and the column that supplies the changed value. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We measure what happens when one value changes in the chapter's three-word attention example. Queries and keys stay fixed while the first entry of word 3's value increases by ten. Without a mask, word 1 gave that value weight 0.186694, and the first entry of its output changed by 1.86694. The biggest change across words 1 and 2 was 4.01112. With the causal mask, that weight and both earlier words' changes were zero. The biggest disagreement with the prediction weight × change was 2.22045e-16 without the mask and zero with it. For these fixed weights, a value reaches an output only through its weight, and the mask blocks what it should. This does not show that attention weights explain a trained model's decisions: changing a word's input vector would also change its query and key. Testing that needs weight changes kept apart from content changes, and a measured prediction.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your masked arm changed by exactly zero. How do you know the experiment could have detected a leak at all?"* Answer aloud before reading on. *(A good answer points to the open arm: the same code, the same change of 10, and word 1's output moved by 1.86694, exactly weight × change. A test that shows a change when the path is open and none when it is blocked has demonstrated it can see a leak. Then it names what the test cannot see: leaks through other routes in a full decoder (several layers, residual paths), which the Chapter 9 lab's causality check tests on a whole model by changing target token 3 and watching positions 0–2.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not change the word's input vector instead?"* *(That changes its query, key and value at once, so you could no longer say the effect came through the value alone.)*
- *"Does zero change here prove the whole decoder never looks ahead?"* *(No. Test the full decoder by changing a later word and checking that no earlier output moves; every path through it must respect the mask.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch06/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 6, attention, intuitively
Date (include timezone):
Question:    In §6.3's example, with the "no looking ahead" mask on, how much does the first entry of word 1's output change when word 3's value goes up by 10?
Prediction:  (🧠, written before reading on) change: __   Prediction 2 (mask off, which moves more): word 1 / word 2: __
Setup:       code/research/experiments/ch06_value_intervention.py --out work/chapters/ch06; CPU, OMP_NUM_THREADS=4; §6.3's Q, K, V; nothing random, so no seed
Result:      no mask: weight __, change __; with mask: weight __, change __ (reference run: 0.186694, 1.86694; 0, 0); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *exactly zero*, "near" if you said very small but not zero, "miss" otherwise. Score Prediction 2 separately against your `earlier_max_delta` (word 2's change) and `delta_O_0_0` (word 1's): hit or miss, with the row of §6.3's weights that explains it. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- When do attention weights mislead as explanations of what a model did? ([Jain and Wallace explainer](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md))
- What happens when you make changes like this inside a trained model? ([Chapter 20](20_inside_a_trained_transformer.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch06/log.md ABSTRACT=work/chapters/ch06/abstract.md \
  RESULTS=work/chapters/ch06/results.md RAW=work/chapters/ch06/raw.txt > work/chapters/ch06/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. In one sentence each: what are a query, a key and a value? *(what I'm looking for; what I can be found by; what I hand over)*
2. If $Q$ is $5\times64$ and $K$ is $7\times64$, what shape is $QK^\top$? What situation is this? *(5×7; cross-attention with target length 5, source length 7)*
3. Compute softmax of $[0, \ln 3]$. *($[1/4, 3/4]$)*
4. What would happen during training if the decoder had no causal mask? *(it would copy the next token, learning nothing useful, then fail at generation time)*
5. Why are attention weights above the diagonal *exactly* zero, not just small? *($e^{-\infty}=0$)*
6. With $d_\text{model}=512$ and $h=8$, what's $d_k$? Why does multi-head cost about the same as single-head? *(64; total width is still 512)*
7. Which sub-layer moves information between tokens and which processes it per token? *(attention; FFN)*

<a id="sources"></a>
## Sources

All URLs were opened on 2026-12-08. Every external claim in this chapter is about the paper and was checked against `paper/attention_is_all_you_need.txt` (arXiv 1706.03762v7). The worked numbers, the demo output and the 🔬 results are this repository's own records. The claim-by-claim table is in `runs/review_20261208/cite-a/sources_checked_06_attention.md` (local/historical artifact omitted).

**Primary sources**

1. Vaswani et al., "Attention Is All You Need", NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7). §3.2: the definition of an attention function, quoted in §6.1. §3.2.1: scaled dot-product attention and the reason for $\sqrt{d_k}$ (§6.2, §6.8). §3.2.2: $h = 8$, $d_k = d_v = d_\text{model}/h = 64$, and a total cost "similar to that of single-head attention with full dimensionality" (§6.6). §3.2.3: the three uses of attention and the masking quote (§6.4, §6.5). Table 3, rows (A): 24.9, 25.8, 25.8 and 25.4 BLEU for 1, 8, 16 and 32 heads (§6.6). Figures 4 and 5 in the appendix: heads "apparently involved in anaphora resolution" for the word "its", and heads whose behaviour "seems related to the structure of the sentence" (§6.6). Accessed 2026-12-08.
2. A local run on 2026-12-08 (PyTorch 2.15.0+cpu, NumPy 2.5.4) **[run here]**: softmax of a row that is all $-\infty$ returns NaN in both libraries, and a row of equal finite scores returns a uniform row (§6.5). No documentation page was found that states this; the commands and outputs are in the evidence file.

**Secondary sources to expand with**

- Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft, <https://web.stanford.edu/~jurafsky/slp3/>: the chapter "Transformers and Pretraining".
- Harvard NLP, "The Annotated Transformer", <https://nlp.seas.harvard.edu/annotated-transformer/>: the same attention function in code.
- Chapter 8 of this book for the derivations; Chapter 20 for what attention weights do and do not explain in a trained model.

**Unverified claims**

- "People often say a big weight explains what a word used" (chapter opening): no source was opened for this description of common usage. The published debate on whether attention weights explain model behaviour was not looked up today.

Next: [Chapter 7: The Transformer architecture, walked through the paper →](07_transformer_architecture.md)
