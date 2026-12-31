# RoFormer: Enhanced Transformer with Rotary Position Embedding
**Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu, 2021; saved revision 2023** · arXiv 2104.09864 · `paper/02_architecture/su_roformer_rope_2104.09864.pdf`
**Read this when you reach:** Chapter 17 (derive how rotations encode relative position) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
Attention scores depend on query–key dot products. Without position information, the model cannot tell whether the same token appeared earlier or later merely from its content representation. The original Transformer adds sinusoidal vectors to token embeddings. Other designs add learned position vectors or relative-position terms to attention scores.

The authors want position information directly inside the query–key comparison. In particular, a comparison should express the distance between positions while remaining compatible with efficient attention implementations. Their proposed model is RoFormer; its position mechanism is **rotary position embedding**, abbreviated RoPE.

## The key idea, in plain words
Rotate each pair of query features and each pair of key features by an angle determined by the token's position. Apply the same frequency to matching query and key pairs. Comparing the rotated vectors then introduces the difference between their angles, hence the difference between their positions.

A rotation changes direction while preserving length. RoPE therefore supplies position through orientation rather than by adding a position vector to the input. Several feature pairs rotate at different frequencies, allowing the head to represent more than one distance scale.

## The method, step by step
For one feature pair and its frequency, write:

\[
R(m\theta)=\begin{pmatrix}\cos(m\theta)&-\sin(m\theta)\\
\sin(m\theta)&\cos(m\theta)\end{pmatrix},\qquad
(R(m\theta)q)^\top R(n\theta)k=q^\top R((n-m)\theta)k.
\]

- \(R\): two-dimensional rotation matrix.
- \(m,n\): query and key token positions.
- \(\theta\): angle advanced per token for this feature pair.
- \(q,k\): projected query and key vectors restricted to the pair.
- \(\top\): transpose, turning the left vector into a row for the dot product.
- \(n-m\): relative position, the key position minus the query position.

The full paper uses a block-diagonal matrix, placing independent rotations on successive pairs. Its frequency choice is \(\theta_i=10000^{-2(i-1)/d}\), where \(i\) counts pairs starting at one and \(d\) is the rotated vector width. In the tutorial this width is a head's \(d_k\), not automatically the full \(d_{\text{model}}\). A **frequency** here means radians of rotation per token.

First compute the usual linear projections into \(Q,K,V\). Rotate query and key pairs using their positions. Form scaled dot-product attention from the rotated queries and keys. The standard softmax version leaves values unrotated. The paper also discusses a linear-attention adaptation, which needs its own treatment rather than blindly copying the softmax formula.

Teaching example: use \(q=k=(1,0)\) and choose an illustrative frequency of a quarter-turn per position. At equal positions their dot product is one; one position apart it is zero; two apart it is minus one. Shift both positions forward together and those results remain unchanged. The quarter-turn is for arithmetic practice, not the paper's frequency schedule.

```python
# One paired representation; c/s match the position and pair frequency.
a, b = pair[..., 0], pair[..., 1]
rotated = torch.stack((a * c - b * s, a * s + b * c), dim=-1)
```

Feature layout matters. Some implementations pair adjacent entries, while others pair halves of the vector. Both can express rotations if used consistently, but checkpoint weights expect their particular layout. During cached generation, the new query and key also need the correct position; accidentally restarting the position counter changes their relation to cached keys.

## What they showed (numbers)
Table 1 reports WMT14 English-to-German BLEU of **27.3** for Transformer-base and **27.5** for RoFormer. This supports a modest improvement in that experiment, not a dramatic translation breakthrough.

Table 5's Chinese legal-case similarity experiment reports test accuracy of **67.77%** for BERT-512, **68.10%** for WoBERT-512, **68.29%** for RoFormer-512, and **69.79%** for RoFormer-1024. The suffix denotes maximum input cut-off length. The length comparison is useful but changes available input, so it does not isolate positional encoding alone.

Table 2 is mixed: MRPC rises from **88.9** to **89.5**, while SST-2 falls from **93.5** to **90.7**. These are different task metrics; MRPC uses F1 and SST-2 accuracy. The important comparison for a learner is that relative-position structure is mathematically exact, while empirical quality gains depend on the task. Section 4.5.5 explicitly acknowledges incomplete explanations for faster convergence and long-text behavior.

## Why it matters and what came after
[ALiBi](press_alibi_2108.12409.md) supplies relative distance through score penalties instead of rotations. [YaRN](peng_yarn_2309.00071.md) modifies RoPE frequencies and attention scaling to extend context. [LLaMA](touvron_llama_2302.13971.md) shows a later RoPE-based decoder. RoPE's relative-position identity does not itself prove generalization to arbitrarily long contexts.

## Where it shows up in this tutorial
[Chapter 17.4](../../tutorial/17_linear_algebra_deeper.md), “Orthogonal matrices, rotations, and why RoPE works,” proves the rotation identity. Chapter 12.6 introduces RoPE, and Chapter 19, Step 2 implements `rope_cache` and `apply_rope` in `code/lab_gpt/my_gpt.py`. `code/test_lora.py` checks that shifting both positions equally preserves the score.

## How to read the paper
Read Section 3.2's rotation construction and relative-position identity, then Tables 1 and 5 and the limitations. Skip the long-distance bound and linear-attention derivation initially. Multiply two small rotation matrices by hand to obtain the difference-angle identity.

## Common misreadings
Relative-position structure is not an unlimited-context guarantee. Individual pair scores can oscillate; they do not monotonically decrease at every distance. RoFormer is a model proposal; RoPE is its positional mechanism. A saved later revision can contain results absent from the original release.

## ✅ Check yourself (3 questions, answers in italics)
1. Which vectors are rotated in standard softmax RoPE? *Queries and keys.*
2. What happens if both positions shift equally? *Their difference and the corresponding dot product stay unchanged for fixed content vectors.*
3. Why can longer contexts still fail? *The model encounters positional relationships outside its training distribution.*
