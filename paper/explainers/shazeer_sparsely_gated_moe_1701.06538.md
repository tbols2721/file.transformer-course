# Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
**Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean, 2017** · arXiv 1701.06538 · `paper/08_mixture_of_experts/shazeer_sparsely_gated_moe_1701.06538.pdf`
**Read this when you reach:** Chapter 12 (why more parameters need not mean proportionally more token computation) · **Difficulty:** 3/5 · **Time:** ~9 min

## The problem (what was broken before)

A **dense** network uses its full set of layers for each example. Making its feed-forward layers larger increases both stored weights and arithmetic. **Conditional computation** means choosing which parts run for each input. It offers another route: store many subnetworks but run only a few.

The difficulty is practical. If different examples choose different subnetworks, GPUs receive small scattered batches. Sending inputs between devices also costs time. If the gate chooses the same subnetworks repeatedly, some become overloaded while others barely learn.

The authors solve these problems well enough to demonstrate large gains in language modeling and translation. Their tested architectures use **LSTMs**, recurrent networks that pass a state through text positions. This paper does not introduce a Transformer MoE architecture.

## The key idea, in plain words

Build a bank of separate feed-forward networks called experts. A small learned router chooses a handful for each input vector and gives them combination weights. Experts with zero weight are never evaluated for that input.

The expert bank can become much larger without increasing how many experts each example uses. The paper couples this sparse routing with noise, balancing losses, and a distributed batching scheme. Sparsity means actual skipped computation, not simply small numerical weights.

## The method, step by step

First, create experts with the same input and output shape but independent parameters. Next, use the input to compute router scores. During training, add learned amounts of random noise to these scores. Keep only the largest scores, apply softmax, and compute the selected experts. Finally, add their weighted outputs.

The central layer equation is the paper's equation (1):

\[
y=\sum_{i=1}^{n}G(x)_i E_i(x).
\]

- \(x\): one input representation, later a token vector of width \(d_{\text{model}}\) in a Transformer.
- \(y\): the layer's output vector, with the same output shape across experts.
- \(n\): total number of experts.
- \(i\): expert index.
- \(E_i\): expert \(i\)'s feed-forward network.
- \(G(x)_i\): its router weight, zero for unselected experts.

Equations (3) and (4) define the noisy gate:

\[
G(x)=\operatorname{Softmax}(\operatorname{KeepTopK}(H(x),k)),\qquad
H(x)_i=(xW_g)_i+\epsilon_i\operatorname{Softplus}((xW_{\text{noise}})_i).
\]

- \(H(x)_i\): the noisy score for expert \(i\).
- \(W_g\): learned weights producing ordinary router scores.
- \(W_{\text{noise}}\): learned weights controlling the noise scale.
- \(\epsilon_i\): a standard normal random sample, with mean zero and variance one.
- \(\operatorname{Softplus}(z)=\log(1+e^z)\): a positive-valued function used for that scale.
- \(k\): the number of experts retained.
- \(\operatorname{KeepTopK}\): retains the largest \(k\) scores and replaces others with negative infinity.
- \(\operatorname{Softmax}\): converts retained scores into weights summing to one; negative infinity gives weight zero.

For a constructed example, omit noise and use four scores \((\log3,0,-1,-2)\), keeping two. Their weights are \((3/4,1/4,0,0)\). If the selected experts return \((2,0)\) and \((0,4)\), the output is \((1.5,1)\). The last two experts do no work. These values illustrate the equation; they are not a reported experiment.

An implementation sketch is:

```python
scores = x @ W_gate
values, ids = topk(scores, k)
weights = softmax(values)
y = sum(w * experts[i](../README.md) for w, i in zip(weights, ids))
```

This omits training noise and balancing. For a batch, group tokens by expert before matrix multiplication; looping over individual tokens would waste accelerator throughput. The paper combines batches from different devices at the expert layer, while distributing experts across devices.

Two auxiliary losses discourage imbalance. **Importance** is the total gate weight received by an expert. **Load** estimates how many examples select it. Equal importance does not necessarily mean equal token counts. The noise enables a smooth load estimate whose gradients can train the router.

Attention's \(Q,K,V,h,d_k\) are not router variables. In a later Transformer, each expert can use the familiar FFN hidden width \(d_{\text{ff}}\); the router operates on the token representation independently of attention.

## What they showed (numbers)

Table 1 compares language models on the One Billion Word benchmark. **Perplexity** is the exponentiated average negative log probability; lower is better.

| Model | Test perplexity after ten epochs | Forward ops per timestep |
|---|---:|---:|
| Best published comparison | 34.7 | 151 million |
| Low-budget MoE | 34.1 | 8.9 million |
| Medium-budget MoE | 31.3 | 33.8 million |
| High-budget MoE | 28.0 | 142.7 million |

These operation counts exclude the output softmax layer. The baseline's 30.6 perplexity after 100 epochs is a separate training-budget comparison, not the value the ten-epoch low-budget model beats.

The most useful ablation is Appendix A, Table 6. Without importance or load losses, perplexity is 39.8 and the maximum-to-mean estimated load ratio is 17.80. With both coefficients set to 0.1, perplexity is 35.6 and that ratio is 1.14. Balancing affects both learning and how badly one expert can bottleneck the hardware.

Translation Table 3 reports English–German BLEU 26.03 versus GNMT's 24.91. **BLEU** measures translation overlap with reference translations. Treat those scores as results under the paper's evaluation setup.

## Why it matters and what came after

[Jacobs's adaptive mixtures](jacobs_adaptive_mixtures_local_experts_web.md) supply the older learning idea. [GShard](lepikhin_gshard_2006.16668.md) moves sparse experts into distributed Transformers. [Switch](fedus_switch_transformers_2101.03961.md) simplifies routing to one expert, and [Mixtral](jiang_mixtral_of_experts_2401.04088.md) demonstrates an open model with two selected experts per layer.

## Where it shows up in this tutorial

[Chapter 12.10](../../tutorial/12_after_the_paper.md#1210-mixture-of-experts-moe) introduces modern MoE. Chapter 21.4 explicitly identifies this paper as the conditional-computation reference in the Transformer introduction; Chapter 21.12 discusses the translation baseline. `MoEFFN` in `code/19_moe_rag_agents.py` implements the sparse weighted-sum idea, using later SwiGLU experts and Switch-style balancing rather than the full noisy gate here. Its planned Chapter 35 labels currently lack a matching Markdown chapter.

## How to read the paper

Read Figure 1, Section 2, and Table 1 first. Then read Section 3 for the batching problem and Appendix A's Table 6 for balancing. Leave the largest hierarchical configurations and full benchmark appendices for later. Compute the four-score routing example and verify the unselected experts' weights are exactly zero.

## Common misreadings

Total parameters still consume memory. Sparse compute does not eliminate router or communication costs. A nonzero softmax weight, however tiny, does not skip an expert unless routing explicitly masks it. Also, a top-one softmax over only one retained score becomes constant; Switch uses a different weighting rule to preserve router gradients.

## ✅ Check yourself (3 questions, answers in italics)

1. What makes this layer computationally sparse? *It does not evaluate experts whose gate weights are zero.*
2. Why balance both importance and load? *Weight totals and example counts measure different kinds of imbalance.*
3. Was the original experiment Transformer-based? *No. Its main models place MoE layers among LSTM layers.*
