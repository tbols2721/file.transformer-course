# Mamba: Linear-Time Sequence Modeling with Selective State Spaces
**Albert Gu, Tri Dao, 2023** · arXiv 2312.00752 · `paper/05_efficiency_and_systems/gu_dao_mamba_2312.00752.pdf`
**Read this when you reach:** Chapter 25 (make recurrent memory depend on token content) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

A fixed state-space layer applies the same update rule at every sequence position. It can model long signals efficiently but cannot directly decide that this token deserves storage while the next token should be ignored. The authors identify this content dependence as important for language and other discrete data.

Attention can choose what to read based on the current query, but stores a growing token history. Mamba aims to combine content-sensitive processing with a fixed-size recurrent state. Its problem is not merely reducing attention's memory allocation: it proposes a different sequence model and must demonstrate that the model learns useful predictions.

## The key idea, in plain words

Make selected state-space parameters functions of the input. A token can affect how much history remains, how new information enters memory, and how that memory is read. The authors call this selection.

Input-dependent parameters remove the fixed convolution used by S4. Mamba therefore uses a parallel scan, a way to combine recurrent updates in groups, and a GPU-aware implementation that avoids writing enormous intermediate state tensors to memory. The architecture surrounds this selective layer with projections, a local convolution, and gating rather than ordinary attention and separate Transformer feed-forward blocks.

## The method, step by step

For each channel, the central recurrence is
\[
h_t=\bar A_t h_{t-1}+\bar B_t x_t,\qquad y_t=C_t h_t,
\qquad \bar A_t=\exp(\Delta_t A).
\]

- \(t\): token position; \(x_t\): input to the state-space layer.
- \(h_t\): hidden memory, not the tutorial's attention-head count \(h\).
- \(A\): learned diagonal continuous transition parameter.
- \(\Delta_t\): positive, input-dependent step size.
- \(\bar A_t,\bar B_t\): discretized transition and input parameters.
- \(B_t,C_t\): input-dependent write and read parameters; \(y_t\): output.
- A bar marks a discrete parameter, not a mean.

The paper's zero-order-hold formula defines \(\bar B_t\) from \(\Delta_t,A,B_t\). A larger step can reduce retained history when the diagonal entries of \(A\) are negative. Selection is learned through ordinary backpropagation; no hand-written token rules say what to forget.

A **toy recurrence** uses a scalar state. Let one update have retained-history coefficient one-half and injected value two, followed by coefficient one-quarter and injected value three. From zero, states are two then three-and-a-half. These coefficients illustrate the discretized recurrence; they are not reported model hyperparameters.

To parallelize, represent an update as \((a,b)\), meaning \(h\mapsto ah+b\). Two updates combine as
\[
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\ a_2b_1+b_2).
\]

- \(a\): state multiplier; \(b\): injected input after discretization.
- \(\circ\): applying the right-hand update first, then the left-hand update.

Composition is associative: grouping consecutive updates differently preserves the result. That permits a scan rather than a purely serial training loop. In the toy case, the combined update is \((1/8,7/2)\), giving the same final state.

The real kernel fuses discretization, scan, and state readout. Fusion means performing operations together without storing every intermediate in large memory. Backward recomputes selected intermediates. During generation, each layer retains its fixed-size recurrent state instead of an ever-growing attention cache.

## What they showed (numbers)

Table 3 compares pretrained language models. Mamba-2.8B gets Pile validation perplexity 6.22 versus Pythia-2.8B's 6.73, using the same tokenizer family and dataset for that comparison. Its average accuracy across the listed tasks is 63.3 versus 59.1. GPT-J-6B's listed average is 63.0, but tokenizer differences prevent treating every perplexity column as directly comparable.

The important ablation is Table 7. With no selective parameters, perplexity is 10.93. Selecting only the step size gives 9.81; selecting step size, input parameter, and readout together gives 8.71. Table 6 similarly separates the surrounding block design from the selective inner layer.

The abstract's 5× inference-throughput claim belongs to the paper's benchmark setup. Its million-length experiments include other modalities; this is not evidence that the released language model perfectly retrieves arbitrary text over that length.

## Why it matters and what came after

[S4](gu_s4_2111.00396.md) is the main prerequisite; [FlashAttention](dao_flashattention_2205.14135.md) explains the related memory-traffic and recomputation principles. [Jamba](lieber_jamba_2403.19887.md) combines selective state-space layers with attention and experts.

A fixed state offers predictable generation storage but is still a learned summary. The tutorial's retrieval experiments are useful for discovering what such a summary preserves at small scale. Their results should not be substituted for the paper's larger training runs.

## Where it shows up in this tutorial

[Chapter 25.9](../../tutorial/25_efficient_attention_and_ssms.md#259-state-space-models-ii-selection-mamba-and-the-parallel-scan) implements `selective_scan`, `scan_parallel`, and `MambaBlock` in `code/17_efficient_attention.py`. Chapter 25.10 measures a simplified mixer comparison. The educational PyTorch implementation lacks Mamba's fused GPU kernel and should not be expected to reproduce its throughput.

## How to read the paper

Read Figure 2's selection tasks, Algorithms 1–2, Figure 3, and Tables 6–7. Then read the language table. Skip specialized kernel details initially. Compose two scalar updates by hand; seeing the unchanged result is the best entry to parallel scan.

## Common misreadings

Selection does not mean sparse routing to experts. The state-space layer changes with the input, so one fixed convolution no longer represents it. Constant state size does not ensure perfect lossless memory. Linear sequence cost does not guarantee a small Python implementation is faster than optimized attention.

## ✅ Check yourself (3 questions, answers in italics)

1. Which restriction does selection remove? *Fixed dynamics and read/write parameters across all tokens.*
2. Why can a scan parallelize the recurrence? *Affine-update composition is associative.*
3. Why is Jamba still interested in attention? *A hybrid can retain direct token retrieval alongside recurrent summaries.*
