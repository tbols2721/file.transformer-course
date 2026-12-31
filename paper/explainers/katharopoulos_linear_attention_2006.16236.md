# Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention
**Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret, 2020** · arXiv 2006.16236 · `paper/05_efficiency_and_systems/katharopoulos_linear_attention_2006.16236.pdf`
**Read this when you reach:** Chapter 25 (derive a fixed-size recurrent attention state) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A cached Transformer still reads a growing collection of past keys and values when generating each new token. Its per-token attention work increases with context length. During training, a dense token-by-token attention matrix also costs quadratic memory and compute.

The authors ask whether attention can instead be summarized in a state whose size does not grow with the sequence. Such a state would enable fast autoregressive prediction: generating the next item using only items already generated. The challenge is to choose a similarity function that permits this summary without explicitly constructing every query-key pair.

## The key idea, in plain words

Replace the softmax similarity with a dot product of nonnegative feature vectors, then change the order of multiplication. A feature map transforms a query or key before comparing it. A kernel is the resulting similarity function.

Instead of computing “each query against every key, then weight values,” first summarize “each key paired with its value,” then query that summary. Associativity of matrix multiplication makes the two orders equal for this new kernel. It does not turn the original softmax into an exactly equivalent finite-state computation.

## The method, step by step

The paper writes its output as \(V'_i\). Its central rearrangement is
\[
V'_i=\frac{\phi(Q_i)^\top\sum_j\phi(K_j)V_j^\top}
{\phi(Q_i)^\top\sum_j\phi(K_j)},\qquad
\phi(x)=\operatorname{elu}(x)+1.
\]

- \(Q_i,K_j,V_j\): query, key, and value at positions \(i,j\), here treated as column vectors.
- \(\phi\): feature map, applied to each coordinate.
- ELU: exponential linear unit; it returns \(x\) for nonnegative \(x\), and \(e^x-1\) for negative \(x\).
- \(V'_i\): output; it corresponds to the tutorial's attention output \(o_i\).
- \(\top\): transpose. The numerator is a value-width vector.

For causal attention, sum only through the current position. The recurrent implementation is
\[
S_i=S_{i-1}+\phi(K_i)V_i^\top,\quad
Z_i=Z_{i-1}+\phi(K_i),\quad
V'_i=\frac{\phi(Q_i)^\top S_i}{\phi(Q_i)^\top Z_i}.
\]

- \(S_i\): feature-by-value matrix summarizing the prefix.
- \(Z_i\): feature-vector normalizer; both states start at zero.
- \(i-1\): previous step. A fresh sequence needs a fresh state.

The paper uses \(N\) for sequence length, \(D\) for query/key width, \(M\) for value width, and \(C\) for feature width. The tutorial's \(d_k\) corresponds to \(D\), not \(N\). Fixed widths give work linear in sequence length; they do not mean free computation as width increases.

A **toy feature-space example** uses key features \((1,0)\) and \((0,1)\), values two and six, and query feature \((1,3)\). Then \(S=(2,6)^\top\), \(Z=(1,1)^\top\), numerator twenty, denominator four, and output five. Zero coordinates here simplify the algebra; actual ELU-plus-one features are strictly positive for finite real inputs. The example describes the kernel computation rather than inputs to ELU.

During generation, update the states once and never append a token-sized cache. During training, the paper derives cumulative-sum gradient formulas that avoid storing a separate full matrix state at every position. A naive implementation that saves all prefix states can lose that memory advantage.

## What they showed (numbers)

Table 1's MNIST image-generation comparison reports 142.8 images/s for linear attention versus 0.45 for softmax, with bits per dimension 0.644 versus 0.621. Bits per dimension measure average prediction loss in base-two units; lower is better.

Table 2 reports CIFAR-10 generation at 17.85 images/s versus 0.004, while bits per dimension are 3.40 versus 3.47. Training was limited to one week, and the linear model completed more epochs. This is not an equal-update quality comparison.

The important baseline check is Appendix Tables 4–5: a stateful softmax implementation caches prior computation and substantially narrows the enormous headline gap. The paper still finds linear generation faster. Read those controls before treating the abstract's thousands-fold result as a comparison against an optimized modern cached decoder.

## Why it matters and what came after

[FlashAttention](dao_flashattention_2205.14135.md) keeps softmax but changes execution. [S4](gu_s4_2111.00396.md) and [Mamba](gu_dao_mamba_2312.00752.md) also summarize prefixes with fixed-size states. The shared theme is recurrent computation; their state updates and expressive behavior differ.

A fixed summary can be efficient while making individual past-item retrieval difficult. That is a useful hypothesis (my inference) to test with the tutorial's copying experiment, rather than a claim that every recurrent summary fails every retrieval task.

## Where it shows up in this tutorial

[Chapter 25.6](../../tutorial/25_efficient_attention_and_ssms.md#256-linear-attention-the-kernel-view-and-the-rnn-hiding-inside) derives this recurrence. `linear_attention_parallel`, `linear_attention_recurrent`, and `LinearAttention` in `code/17_efficient_attention.py` implement it; Chapter 25.10 compares sequence mixers. The code adds numerical safeguards, so distinguish those engineering choices from the symbolic formula.

## How to read the paper

Read Sections 3.2–3.4, Tables 1–2, then Appendix C's stateful baselines. Skip the full gradient derivation first. Compute the tiny numerator and denominator two ways: explicit pairwise weights and the summary state. They should agree for the chosen kernel.

## Common misreadings

“Transformers are RNNs” refers to the reformulated linear-attention computation. The ELU feature map does not exactly reproduce exponential softmax similarity. Constant generation state does not mean constant total model-training memory. Omitting the denominator changes the function.

## ✅ Check yourself (3 questions, answers in italics)

1. What makes reassociation possible? *Similarity factors into query and key features.*
2. What grows with sequence length during generation? *The step count, not the fixed state size.*
3. Why read the stateful baseline appendix? *It separates cache reuse from the kernel change.*
