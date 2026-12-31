# GLU Variants Improve Transformer
**Noam Shazeer, 2020** · arXiv 2002.05202 · `paper/02_architecture/shazeer_glu_variants_swiglu_2002.05202.pdf`
**Read this when you reach:** Chapter 12 (understand the modern feed-forward layer) · **Difficulty:** 2/5 · **Time:** ~8 min

## The problem (what was broken before)
The original Transformer's feed-forward network expands each token vector, applies ReLU, then projects it back. ReLU sets negative values to zero. This is a useful baseline, but the choice of activation is not sacred. The paper asks whether a different feed-forward computation improves quality at comparable parameter count and computation.

A **feed-forward network**, or FFN, processes each token independently with the same weights. Attention mixes information between tokens; the FFN changes the representation of each token after that mixing. This distinction matters because SwiGLU changes the FFN, not the attention mechanism.

## The key idea, in plain words
Compute two projections of the same input and multiply their features together. Pass one projection through a smooth activation first. The resulting **gate** controls how much of the other projection passes through, feature by feature.

A **gated linear unit**, or GLU, traditionally uses a sigmoid gate between zero and one. SwiGLU uses Swish instead. Its gate can be negative and is not restricted to one. Think “learned multiplication between two feature paths,” rather than a literal on/off switch.

## The method, step by step
The paper's bias-free version is:

\[
\operatorname{Swish}_1(z)=z\sigma(z),\qquad
\operatorname{FFN}_{\text{SwiGLU}}(x)
=\bigl(\operatorname{Swish}_1(xW)\otimes xV\bigr)W_2.
\]

- \(x\): one token's input row vector, width \(d_{\text{model}}\).
- \(W,V\): separate learned projections from input width to hidden width \(d_{ff}\).
- \(W_2\): projection from hidden width back to input width.
- \(z\): an activation input, applied independently to each feature.
- \(\sigma(z)=1/(1+e^{-z})\): sigmoid.
- \(\otimes\): elementwise multiplication, called `*` in Python.
- \(\operatorname{Swish}_1\): Swish with its multiplier fixed to one; the tutorial calls this SiLU.

The paper's \(V\) here is an FFN weight matrix. It is not the attention value tensor that the tutorial also calls \(V\). In the tutorial, these paths are commonly named `w1` and `w3`, with `w2` projecting the product back.

For a teaching example, suppose the projected vectors are \(xW=(0,1)\) and \(xV=(3,2)\), and let \(W_2\) be the identity. Swish returns approximately \((0,0.7311)\), so their product is approximately \((0,1.4622)\). These rounded values are a hand calculation, not a result from the paper. Changing the second path changes the result even when the activated path stays fixed.

```python
# All three linear layers omit biases, as in this paper.
a = w1(x)
b = w3(x)
y = w2(torch.nn.functional.silu(a) * b)
```

There is a crucial accounting step. An ordinary bias-free FFN has two large matrices. SwiGLU has three. To keep the comparison fair, reduce the hidden width to two-thirds of the ordinary FFN's width. The extracted PDF displays the divisor fraction awkwardly; the surrounding matrix counts establish the intended comparison. Algebraically, two matrices each contribute input-width times hidden-width parameters, while three contribute three times that product.

As a toy parameter-count calculation, take input width three and an ordinary hidden width six. Its two matrices have thirty-six entries altogether. A gated width of four gives three matrices with twelve entries each, also thirty-six. This arithmetic is explanatory, not an experimental model in the paper. Equal parameter count also makes a better starting point for comparing the tutorial's two FFN choices.

## What they showed (numbers)
Table 1 reports held-out **log-perplexity**, the logarithm of perplexity on the denoising pretraining objective. Lower is better. At **524,288** training steps, ReLU scores **1.677**, GELU **1.679**, GEGLU **1.633**, and SwiGLU **1.636**. GEGLU is another gate variant, using the GELU activation instead of Swish.

After fine-tuning, Table 3 reports SuperGLUE averages of **72.76** for ReLU and **74.56** for SwiGLU. Table 2's GLUE averages are **83.80** and **84.36**; ReGLU is higher there at **84.67**. These benchmark suites combine several language-understanding tasks, so one average is not a universal measure of model capability.

The most useful ablation includes ungated Swish: its pretraining log-perplexity is **1.683**. Merely swapping ReLU for Swish does not explain SwiGLU's improvement in this setup. The paper uses no dropout during pretraining and warns that downstream results are noisy. It does not supply a theory proving why the gates work better.

## Why it matters and what came after
[T5](raffel_t5_1910.10683.md) supplies the text-to-text training setup. [RMSNorm](zhang_sennrich_rmsnorm_1910.07467.md) is another independent block change. [LLaMA](touvron_llama_2302.13971.md) places SwiGLU in a later decoder recipe. Read these as separate design choices that can be combined, not as one inseparable algorithm.

## Where it shows up in this tutorial
[Chapter 12.5](../../tutorial/12_after_the_paper.md) introduces the gate. Chapter 19, Step 4 implements `SwiGLU` in `code/lab_gpt/my_gpt.py`. `code/07_modern_blocks.py` provides the smaller example. Check its hidden width before comparing parameter counts with an ordinary FFN.

## How to read the paper
Read Equations 2, 5, and 6, then Table 1 and the conclusion. Inspect the downstream tables afterward. Compute a two-feature gate by hand and count the three matrix sizes. Skip individual benchmark abbreviations on the first pass; focus on what is held constant.

## Common misreadings
SwiGLU is not simply SiLU replacing ReLU. Its gate is not bounded between zero and one. It does not mix token positions. The paper does not claim SwiGLU wins every downstream task or explain its success with a proved mechanism.

## ✅ Check yourself (3 questions, answers in italics)
1. Why shrink hidden width? *A gated FFN has three matrices rather than two.*
2. Is the FFN's V an attention value tensor? *No; it is a separate projection matrix.*
3. What does the ungated Swish comparison show? *The activation replacement alone does not recover the gated model's result in this experiment.*
