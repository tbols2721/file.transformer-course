# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
**Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh, 2022** · arXiv 2210.17323 · `paper/05_efficiency_and_systems/frantar_gptq_2210.17323.pdf`
**Read this when you reach:** Chapter 22 (compress weights while compensating for rounding error) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

A large pretrained model's weights may exceed one GPU's memory even before allocating its attention cache. Quantization stores a real-valued weight using one of a limited set of representable values. Fewer bits reduce weight memory, but careless rounding can damage predictions.

Post-training quantization means doing this after ordinary training, without retraining the full model. A simple baseline rounds each weight to its nearest grid value independently. That ignores which input channels matter and how errors from different weights interact. GPTQ seeks a more accurate compression procedure that remains feasible for very large models.

## The key idea, in plain words

Quantize one weight column at a time and adjust the remaining unquantized weights to compensate for the new error. Choose compensation to preserve the layer's outputs on a small calibration set, example inputs collected for the compression procedure.

The method uses second-order information: curvature of a squared reconstruction-error objective. A Hessian is the matrix of second derivatives describing that curvature. Here its structure is unusually simple because a linear layer's output is linear in its weights. GPTQ exploits that simplicity rather than constructing the Hessian of the entire language-model training loss.

## The method, step by step

The paper's layerwise objective is
\[
\widehat W=\arg\min_{\widehat W}\|WX-\widehat WX\|_F^2,\qquad H=2XX^\top.
\]

- \(W\): original layer weights; \(\widehat W\): weights constrained to the quantization grid.
- \(X\): calibration inputs, with input features in rows and examples in columns.
- \(\|\cdot\|_F^2\): sum of squared matrix entries.
- \(\arg\min\): choose the weights giving the smallest objective.
- \(H\): Hessian for one output row's reconstruction problem.

The tutorial's PyTorch linear layers store weights as output-by-input matrices, consistent with this \(WX\) orientation. This applies to attention projections and feed-forward projections; it does not replace the attention equation itself.

For a row \(w\), quantizing coordinate \(q\) leads to the background compensation rule
\[
\delta=-\frac{w_q-\operatorname{quant}(w_q)}{[H^{-1}]_{qq}}[H^{-1}]_{:,q}.
\]

- \(q\): weight-coordinate index, not an attention query.
- \(\operatorname{quant}\): rounding to the chosen representable level.
- \(\delta\): correction vector for the row.
- \(H^{-1}\): inverse curvature matrix over remaining weights; bracket subscripts select its entry or column.

A **toy illustration** has layer output \(0.6x_1+0.4x_2\) and calibration inputs where \(x_1\) and \(x_2\) move together. Rounding the first weight to one can be partly offset by changing the second from 0.4 to zero: the sum of coefficients stays one. If the channels were independent, that compensation would not preserve all outputs. Perfectly identical channels give singular curvature, so practical damping, adding a small diagonal term, is required. This example explains correlation rather than claiming the raw inverse exists in that special case.

GPTQ fixes a shared processing order across rows, batches updates to avoid inefficient small operations, and uses a Cholesky factorization for numerical stability. Cholesky expresses a positive-definite matrix through a triangular factor, avoiding repeated fragile inverse updates. Grouping assigns separate quantization scales to small weight groups. None of these steps requires backpropagating the original model loss to retrain every weight.

## What they showed (numbers)

Table 3 gives OPT-175B WikiText2 perplexity: full precision 8.34, four-bit round-to-nearest (RTN) 10.54, and four-bit GPTQ 8.37. Three-bit RTN collapses to 7.3e3, while GPTQ reaches 8.68. Lower perplexity means better average token prediction.

Table 5's grouping comparison improves three-bit GPTQ to 8.45 with groups of 128 or 1024 on that metric. Group metadata has a storage cost, so this is an accuracy-storage tradeoff, not free recovery.

Table 6 reports batch-one OPT-175B generation of length 128: FP16 on five 80GB A100s takes 230 ms/token, versus three-bit GPTQ on one A100 at 71 ms/token, a 3.24× speedup. The device count differs because the compressed model fits differently. Table 2 reports 4.2 hours to quantize OPT-175B. The speedup also depends on the custom dequantizing matrix-vector kernel, not solely on replacing a tensor dtype.

## Why it matters and what came after

[AWQ](lin_awq_2306.00978.md) protects important activation channels through scaling instead of sequential compensation. [QLoRA](dettmers_qlora_2305.14314.md) combines a quantized base with trainable small adapters. [Pope's inference analysis](pope_efficiently_scaling_inference_2211.05102.md) explains why reducing weight bytes can speed small-batch decoding.

Quantization changes numerical model behavior, unlike exact speculative sampling. A useful deployment comparison therefore measures both quality and runtime at the actual precision and hardware.

## Where it shows up in this tutorial

[Chapter 22.11](../../tutorial/22_scaling_and_systems.md#2211-inference-systems) describes GPTQ's columnwise compensation. `code/15_systems_memory_and_flops.py` demonstrates simple quantization; it does not implement GPTQ's curvature factorization. Use that baseline to understand why lower-bit storage alone and accurate compression are different tasks.

## How to read the paper

Read Section 3's reconstruction objective and Section 4's modifications, then Tables 3, 5, and 6. Leave detailed kernel implementation until later. Compute the output error for a two-weight row on correlated and independent calibration inputs. Observe why the best correction depends on the inputs.

## Common misreadings

GPTQ's Hessian is not the whole model's training-loss Hessian. Weight-only quantization leaves activations at higher precision. A three-bit model still needs scales, embeddings, runtime storage, and a cache. Smaller files do not ensure faster inference without kernels that use the compressed representation efficiently.

## ✅ Check yourself (3 questions, answers in italics)

1. What does calibration preserve? *Layer outputs on representative inputs.*
2. Why update unquantized weights? *To compensate for error introduced by earlier rounding.*
3. Does four-bit storage guarantee identical predictions? *No; evaluate the resulting approximation.*
