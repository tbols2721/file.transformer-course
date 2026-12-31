# Mixtral of Experts
**Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, and colleagues, 2024** · arXiv 2401.04088 · `paper/08_mixture_of_experts/jiang_mixtral_of_experts_2401.04088.pdf`
**Read this when you reach:** Chapter 12 (a concrete open model using sparse expert FFNs) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)

Scaling a dense language model gives it more stored parameters, but also increases the parameters used for each token. A **sparse mixture of experts**, or SMoE, stores several alternative FFNs and chooses only a few for each token. Mixtral asks how well this can work in an openly released decoder language model.

The practical distinction is between **total parameters**, all weights stored in the model, and **active parameters**, those used for a token. Sparse routing can reduce arithmetic relative to a larger dense model while still requiring substantial memory. This distinction is especially useful when planning what to run on the DGX Spark.

## The key idea, in plain words

Keep the shared Transformer machinery and replace each FFN with eight expert FFNs. For every token at every layer, choose two experts and add their weighted answers. The chosen pair can change across tokens and across layers.

“8×7B” is the model's name, not eight complete seven-billion-parameter language models. Attention and other shared components are stored once per layer. The abstract reports about 47 billion total parameters and 13 billion active parameters per token.

## The method, step by step

First, use a decoder-only Transformer related to Mistral 7B. A **decoder-only** language model predicts the next token while attending to preceding context. Mixtral supports dense attention over its stated context window rather than simply inheriting every attention detail of Mistral.

Second, create eight independently parameterized expert FFNs per layer. Each expert uses **SwiGLU**, a feed-forward function in which one projected branch is multiplied by a smoothly gated branch before the output projection. Chapter 12.5 introduces that function. The experts operate on token vectors; they do not attend to other tokens themselves.

Third, apply the paper's router:

\[
G(x)=\operatorname{Softmax}(\operatorname{TopK}(xW_g)),\qquad
y=\sum_{i=0}^{n-1}G(x)_i E_i(x),\quad K=2.
\]

- \(x\): a token's current hidden vector, width \(d_{\text{model}}\).
- \(W_g\): learned matrix mapping that vector to expert logits.
- \(n\): total experts in the layer, eight for this model.
- \(i\): expert index, counted from zero in the paper.
- \(K\): number of experts retained.
- \(\operatorname{TopK}\): keeps the largest \(K\) logits and masks others with negative infinity.
- \(G(x)_i\): expert \(i\)'s resulting weight; retained weights sum to one.
- \(E_i(x)\): expert \(i\)'s SwiGLU output.
- \(y\): combined expert-layer output, before the surrounding residual addition.

For a constructed example, the two winning scores are \(\log 3\) and zero; every other score is smaller. Their weights become 0.75 and 0.25. If the experts return (4, 2) and (0, −2), the combined output is (3, 1). Six other experts are skipped. Unlike Switch's top-one rule, this softmax is normalized over the selected logits.

In batched code, group tokens selecting each expert, compute its matrix operations, and scatter-add the weighted outputs into the original token order. **Scatter-add** places contributions at specified output indices and adds when several contributions share an index. This prevents overwriting one expert's answer with another.

Table 1's architecture maps directly to tutorial notation: `dim` is \(d_{\text{model}}=4096\), `hidden_dim` is expert \(d_{\text{ff}}=14336\), `n_heads` is \(h=32\), and `head_dim` is \(d_k=128\). There are eight key/value heads. **Grouped-query attention** shares \(K,V\) heads among several \(Q\) heads. The expert router is separate from those attention projections.

Finally, the authors release both a base model and an instruction-following version. **Supervised fine-tuning** trains on example prompts and desired answers. **Direct preference optimization**, DPO, adjusts a model using preferred versus rejected answers. Those steps concern the instruction model, not the raw base-model benchmark rows.

## What they showed (numbers)

Table 2 compares base models using the authors' evaluation pipeline:

| Benchmark | Llama 2 70B | Mistral 7B | Mixtral 8×7B |
|---|---:|---:|---:|
| MMLU | 69.9% | 62.5% | 70.6% |
| HumanEval | 29.3% | 26.2% | 40.2% |
| MBPP | 49.8% | 50.2% | 60.7% |
| MATH | 13.8% | 12.7% | 28.4% |
| GSM8K | 69.6% | 50.0% | 74.4% |

**MMLU** tests multiple-choice subject knowledge. **HumanEval** and **MBPP** test generated code. **MATH** and **GSM8K** test mathematical problem solving. The math settings here include multiple sampled answers and majority selection as described before Table 2; they are not interchangeable with Table 3's different prompting settings.

The model does not win every Table 2 column: HellaSwag is 84.4% versus Llama 2 70B's 85.4%, and WinoGrande is 77.2% versus 80.4%. Read “matches or outperforms” with the actual rows in view.

This short report does not provide a controlled router-component ablation. Its most useful diagnostic is Section 5: expert assignments show no obvious topic specialization across several datasets, while token syntax and nearby positions show patterns. That observation challenges the appealing idea of one “math expert” and another “biology expert.” It is an analysis, not proof of a causal mechanism.

## Why it matters and what came after

[Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) supplies the router lineage. [GLaM](du_glam_2112.06905.md) supplies a large sparse language-model comparison. [Mistral 7B](https://arxiv.org/pdf/2310.06825) supplies the architectural background. [DeepSeek-V3](deepseek_v3_2412.19437.md) later uses finer-grained routed experts and shared experts. Mixtral makes this branch of architectures inspectable through released model weights.

## Where it shows up in this tutorial

[Chapter 12.10](../../tutorial/12_after_the_paper.md#1210-mixture-of-experts-moe) names Mixtral 8×7B; Chapter 12.7 explains grouped-query attention. `MoEFFN.route` and `MoEFFN.forward` in `code/19_moe_rag_agents.py` demonstrate selected-logit softmax and weighted scatter-add. The script's planned Chapter 35.2–35.5 labels currently have no Markdown counterpart. Chapter 22.10 discusses the distributed expert implementation beyond this local demonstration.

## How to read the paper

Start with Figure 1, Section 2.1, and Tables 1 and 2. Read the evaluation settings before comparing percentages. Then read Section 5 and the routing pictures. Leave multilingual and instruction-model comparisons for a second pass. Compute the weighted expert output above and explain why the model name does not imply eight complete models.

## Common misreadings

Active parameter count is not memory footprint. Lower active count alone does not guarantee a specific wall-clock speedup. Routing can change at every layer. Experts are not necessarily named topic specialists. Also, an instruction-model human evaluation cannot be substituted for a base-model coding score.

## ✅ Check yourself (3 questions, answers in italics)

1. How many expert FFNs process a token at one layer? *Two of the eight, combined with learned weights.*
2. Why is total storage below eight complete Mistral models? *Attention and other non-expert components are shared.*
3. What did the routing analysis fail to find? *Obvious expert specialization by document topic.*
