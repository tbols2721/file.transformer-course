# On Layer Normalization in the Transformer Architecture
**Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu, 2020** · arXiv 2002.04745 · `paper/02_architecture/xiong_on_layer_normalization_2002.04745.pdf`
**Read this when you reach:** Chapter 18 (understand warmup and where normalization belongs) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
The original Transformer normalizes a token after adding each sublayer's output back to its input. This arrangement is called **post-layer normalization**, or Post-LN. Layer normalization rescales a token's feature vector using its mean and variance. A **residual connection** is the addition that lets the original input travel through the block.

Training this arrangement often needs **warmup**: begin with a small learning rate, then increase it gradually. Without warmup, a learning rate that eventually works can cause unstable early updates. Why should moving a normalization operation change that? This paper connects the architecture to the size of gradients at initialization, before learning has started.

## The key idea, in plain words
Put normalization on the branch that computes a change, before the sublayer. Keep the direct residual route outside it. This is **pre-layer normalization**, or Pre-LN. The authors analyze a simplified randomly initialized Transformer and find better behaved gradients in this arrangement.

Their tool is **mean field theory**: reason about average behavior across random initial weights rather than following every individual neuron. This explains a tendency under assumptions; it is not a promise that every possible pre-norm model trains safely at any learning rate.

## The method, step by step
First isolate one residual sublayer. Its input is a token vector, and its function may be attention or a feed-forward network. Compare these two placements:

\[
\text{Post-LN: }y=\operatorname{LN}(x+F(x)),\qquad
\text{Pre-LN: }y=x+F(\operatorname{LN}(x)).
\]

- \(x\): input feature vector, with tutorial width \(d_{\text{model}}\).
- \(F\): the attention or feed-forward sublayer, including its learned parameters.
- \(\operatorname{LN}\): layer normalization, with learned scale and offset.
- \(y\): output passed to the next sublayer.

A Pre-LN stack also needs the final normalization shown in the paper's architecture before its output prediction. Moving internal normalizations does not mean deleting all output normalization.

For a hand calculation, use a deliberately simplified scalar branch \(F(u)=au\), and temporarily treat its normalized input \(u\) as fixed. Pre-LN gives \(y=x+au\). If \(x=2\), \(a=3\), and \(u=1\), then \(y=5\) and the direct route contributes a derivative of one with respect to \(x\). This is a teaching example, not the paper's experiment or a valid scalar LayerNorm implementation. With a real vector, the branch contributes another derivative, but that direct route remains.

Next the paper follows gradients backward through a simplified stack. In Post-LN, parameters close to the output can receive large gradients at initialization. A large initial learning rate therefore produces large parameter changes. Pre-LN changes their scale and depth dependence. Finally the authors train translation and BERT models to check whether the predicted difference matters in practice. **BERT** is a Transformer encoder trained to predict hidden text tokens.

In code, the distinction is visible in a single expression:

```python
# Each expression describes one residual sublayer.
post = norm(x + sublayer(x))
pre = x + sublayer(norm(x))
```

Do not compare these after feeding different weights or batches. To investigate placement itself, hold the task, dimensions, initialization procedure, and optimizer fixed, then inspect gradients immediately after the first backward pass.

## What they showed (numbers)
Section 3.2 reports that the Post-LN model trained with Adam without warmup reaches only **8.45 BLEU** on IWSLT14 German-to-English, compared with **around 34 BLEU** with warmup. BLEU measures overlap between a translation and reference translations; higher is better, and tokenization affects comparability.

The main experimental results are curves in Figure 4, rather than a single headline results table. Table 1 compares architecture operations. Section 4 reports that Pre-LN without warmup reaches comparable translation results while converging faster. The important ablation changes normalization placement and warmup behavior. Do not turn this into a claim that Pre-LN beats Post-LN's final accuracy everywhere. Some plotted labels extract as control characters, so this explainer uses the readable prose rather than guessing exact curve coordinates.

## Why it matters and what came after
The paper supplies a reason to examine gradient flow when choosing a block layout. [Layer normalization](https://arxiv.org/pdf/1607.06450) supplies the normalization operation. [RMSNorm](zhang_sennrich_rmsnorm_1910.07467.md) changes that operation; placement and normalization formula are separate decisions. [LLaMA](touvron_llama_2302.13971.md) shows a later model family using a modern block recipe.

## Where it shows up in this tutorial
[Chapter 18.5](../../tutorial/18_optimization_deep_dive.md), “Pre-LN versus post-LN,” examines gradients at initialization in `code/12_optimization_experiments.py`. Chapter 12.4 introduces the layout. Chapter 19, Step 5 implements a pre-norm `Block` in `code/lab_gpt/my_gpt.py`. The tutorial's small experiment illustrates the mechanism; it is not a reproduction of the paper's full translation study.

## How to read the paper
Read Figure 1 and Table 1 before the theory. Then read the abstract, Section 3.2, Figure 4, and Section 5. On a first pass, skip the probability bounds and appendix proofs. Compute the derivative along the identity route of one Pre-LN sublayer by hand; then locate the additional derivative contributed by its branch.

## Common misreadings
Warmup is not proved unnecessary for every pre-norm training run. The theory concerns initialization under a simplified model. Pre-LN was already proposed elsewhere; this paper analyzes it and tests the warmup implications. “Large gradients near the output” is more precise than saying that all gradients explode.

## ✅ Check yourself (3 questions, answers in italics)
1. What moves between Post-LN and Pre-LN? *Normalization moves from after the residual addition to before the branch sublayer.*
2. Why can a good eventual learning rate fail initially? *Initialization can produce gradients whose scale makes the first updates too large.*
3. Does RMSNorm automatically imply Pre-LN? *No. The normalization formula and its placement are independent choices.*
