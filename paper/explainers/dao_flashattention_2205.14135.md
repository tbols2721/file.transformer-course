# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
**Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré, 2022** · arXiv 2205.14135 · `paper/05_efficiency_and_systems/dao_flashattention_2205.14135.pdf`
**Read this when you reach:** Chapter 25 (follow tiled softmax and its backward pass) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Ordinary attention forms a score matrix and a probability matrix with a row and column for every token. Increasing sequence length therefore grows these intermediates quadratically. Even when they fit, writing them to GPU memory and reading them again takes time.

IO means input/output traffic: here, bytes moved between memory levels. The paper distinguishes high-bandwidth memory (HBM), the large GPU memory, from SRAM, the much smaller fast storage on the chip. Counting arithmetic operations alone misses this movement. An algorithm with fewer multiplications can still be slower if it moves more bytes or uses the hardware poorly.

## The key idea, in plain words

Compute attention in tiles, small rectangular pieces that fit on the chip. Consume each score tile immediately instead of saving the whole matrix. Maintain a running softmax summary so the final answer includes every permitted key.

This changes the evaluation order, not the dense attention definition. During backward, recreate the required probabilities from saved queries and keys. Recomputing costs arithmetic, but avoids storing and rereading a large intermediate. The paper also presents a separate block-sparse extension that omits selected tiles; that extension changes the attention pattern.

## The method, step by step

For one head, compute the familiar result:
\[
O=\operatorname{softmax}(QK^\top/\sqrt{d_k})V.
\]

- \(Q,K,V\): query, key, and value matrices.
- \(d_k\): query/key width per head; the paper uses \(d\) for head width and \(N\) for sequence length.
- \(O\): output matrix; softmax normalizes each row.
- \(\top\): transpose. With \(h\) heads, this calculation runs per head, rather than using \(d_{\text{model}}\) as the scale.

For each query row, keep a maximum, denominator, and weighted value sum. A convenient unnormalized form of the paper's online update is:
\[
m'=\max(m,\max_j s_j),\quad
\ell'=e^{m-m'}\ell+\sum_j e^{s_j-m'},\quad
u'=e^{m-m'}u+\sum_j e^{s_j-m'}v_j.
\]

- \(s_j\): score for key \(j\) in the new tile, already scaled and masked.
- \(v_j\): its value vector.
- \(m,\ell,u\): previous maximum, denominator, and unnormalized output numerator.
- Primes denote updated values; finish with \(o=u/\ell\).

Initialize an empty summary with \(m=-\infty\), \(\ell=0\), and \(u=0\), treating the first tile directly. For a **toy row**, scores are zero and \(\log 2\), with scalar values two and five. After the first key the summary is \((0,1,2)\). The second raises the maximum to \(\log 2\), giving \(\ell'=1/2+1\) and \(u'=1+5\). The output is four, exactly the weighted average with probabilities one-third and two-thirds.

Backward saves the output and row normalization statistics, then regenerates score/probability tiles. A causal mask, which prevents reading future tokens, is applied inside those tiles.

## What they showed (numbers)

Table 1 trains BERT-large to the same 72.0% masked-word accuracy on eight A100 GPUs: NVIDIA MLPerf takes 20.0 ± 1.5 minutes; FlashAttention takes 17.4 ± 1.4.

Table 2 gives GPT-2-small training times of 9.5 days for HuggingFace, 4.7 for Megatron-LM, and 2.7 for FlashAttention, all at perplexity 18.2. Perplexity is the exponential of average token prediction loss; lower is better. These are complete training comparisons, not isolated-kernel timings.

The useful variant comparison is dense versus block-sparse FlashAttention in Section 4. Table 3 reports average Long-Range-Arena accuracy 59.8 and 2.4× speedup for dense, versus 59.6 and 2.8× for block-sparse; the baseline averages 59.3. Dense remains quadratic in arithmetic; sparse runtime improves by skipping blocks. Figure 3 and Appendix E separate kernel time and memory. Do not assign the sparse variant's complexity to dense FlashAttention.

## Why it matters and what came after

[FlashAttention-2](dao_flashattention2_2307.08691.md) improves work distribution; [FlashAttention-3](shah_flashattention3_2407.08608.md) targets newer GPU features. [Activation checkpointing](chen_activation_checkpointing_1604.06174.md) supplies the broader recomputation idea. [Linear attention](katharopoulos_linear_attention_2006.16236.md) instead changes the similarity function.

The practical lesson is to measure memory traffic alongside arithmetic. Exactness means the mathematical function is unchanged, while floating-point summation order can still change tiny numerical details.

## Where it shows up in this tutorial

[Chapter 25.2–25.4](../../tutorial/25_efficient_attention_and_ssms.md#252-flashattention-part-1-the-forward-pass-on-tiles) implements `flash_forward`, `flash_backward`, and `FlashAttentionFunction` in `code/17_efficient_attention.py`. These are educational tiled routines. Chapter 32.9 uses optimized dispatched attention in `code/nvidia/ch32_common.py`; the Python tile loops are not the production GPU kernel.

## How to read the paper

Start with Figure 1, Section 3.1, and Algorithm 1. Read Tables 1–2 before the detailed runtime appendix. Leave IO lower-bound proofs until you understand the running maximum. Compute one two-tile softmax row by hand and check it against a full softmax.

## Common misreadings

Linear auxiliary memory does not mean linear arithmetic. Independent softmaxes for each tile cannot simply be averaged. Faster attention kernels do not imply the same speedup for the whole training step. The Path-256 result uses the block-sparse extension, while Path-X uses dense FlashAttention.

## ✅ Check yourself (3 questions, answers in italics)

1. Why rescale old sums when the maximum rises? *They must use the same exponential reference as the new tile.*
2. Which large matrix is avoided? *The complete token-by-token probability matrix, as well as stored scores.*
3. Is dense FlashAttention an attention approximation? *No; it evaluates the same attention function.*
