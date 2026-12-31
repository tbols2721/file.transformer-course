# Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
**William Fedus, Barret Zoph, Noam Shazeer, 2021** · arXiv 2101.03961 · `paper/08_mixture_of_experts/fedus_switch_transformers_2101.03961.pdf`
**Read this when you reach:** Chapter 12 (the simplest sparse Transformer router) · **Difficulty:** 3/5 · **Time:** ~9 min

Version note: the first preprint appeared in 2021; the supplied PDF is the 2022 Journal of Machine Learning Research version.

## The problem (what was broken before)

Sparse mixtures can store many expert networks while evaluating only a few per token. Yet their routing, communication, and training instability complicate implementation. **Training instability** means optimization behaves unreliably, for example diverging instead of reducing the prediction loss.

A natural simplification is to send each token to just one expert. Earlier work suggested multiple selected experts were needed to learn useful routing. Switch tests that assumption and identifies a weighting rule that still allows gradients to reach the router.

## The key idea, in plain words

Choose the expert with the highest router probability. Compute only its answer, but multiply that answer by its probability from the full softmax over all experts.

The multiplication matters. If you first discard every other expert and apply softmax to the one remaining score, its weight becomes exactly one. That constant carries no useful gradient through the weight. Switch keeps the selected expert's original probability, so its contribution still changes smoothly when router scores change.

## The method, step by step

Start with T5, an encoder–decoder Transformer pretrained to recover removed spans of text. Replace selected FFNs with expert banks. An **expert** is one FFN with its own weights, not a full language model. For each token, compute router logits, normalize them, select an expert, and scale its output:

\[
p_i(x)=\frac{\exp(h_i(x))}{\sum_{j=1}^{N}\exp(h_j(x))},\qquad
i^*=\arg\max_i p_i(x),\qquad y=p_{i^*}(x)E_{i^*}(x).
\]

- \(x\): a token representation, width \(d_{\text{model}}\) in tutorial notation.
- \(h(x)=W_r x\): router logits, or unnormalized scores.
- \(W_r\): the learned router matrix, using the paper's column-vector convention.
- \(N\): number of experts; \(i,j\) index them.
- \(p_i(x)\): expert \(i\)'s full-softmax probability.
- \(i^*\): the selected expert index; \(\arg\max\) returns the maximizing index.
- \(E_i(x)\): expert \(i\)'s output; its inner FFN width maps to \(d_{\text{ff}}\).
- \(y\): the Switch-layer output.

For a constructed example, router probabilities are (0.6, 0.3, 0.1). If the first expert returns (2, −1), the Switch output is (1.2, −0.6). It is not (2, −1). The discrete choice itself is not smoothly differentiable; the selected probability supplies the router's differentiable path. Attention's \(Q,K,V,h,d_k\) are separate quantities; this equation's \(h(x)\) means router logits, not head count.

Next, enforce expert capacity, meaning a fixed number of token slots per expert. The paper multiplies the average tokens per expert by a **capacity factor**, an adjustable allowance for uneven routing. Overflowed assignments skip this expert computation, while the surrounding residual path remains available.

Finally, add the balancing loss:

\[
L_{\text{balance}}=\alpha N\sum_i f_iP_i,\qquad
f_i=\frac1T\sum_{x\in B}\mathbf1\{\arg\max p(x)=i\},\quad
P_i=\frac1T\sum_{x\in B}p_i(x).
\]

- \(L_{\text{balance}}\): auxiliary loss added to the prediction objective.
- \(\alpha\): its strength.
- \(B\): batch of token representations; \(T\) is its token count.
- \(f_i\): fraction of tokens choosing expert \(i\).
- \(P_i\): average probability assigned to it.
- \(\mathbf1\): indicator, one when its condition is true and zero otherwise.
- \(N,i,x,p_i\): as defined above.

For a balanced constructed batch, both fractions and average probabilities are uniform, giving loss \(\alpha\). Gradients flow through \(P_i\); the hard counts \(f_i\) do not become differentiable merely because they appear in the loss.

Implementation also requires numerical care. **Selective precision** means doing sensitive router calculations in float32 while using bfloat16, a lower-precision floating-point format, elsewhere. The paper additionally reduces initialization scale and increases expert dropout during fine-tuning. **Dropout** randomly masks activations during training to discourage overfitting.

## What they showed (numbers)

Table 1 compares models on identical TPUv3 hardware using 32 cores. Its quality metric is negative natural-log perplexity, so a less negative value is better.

| Model | Capacity factor | Quality after 100k steps | Hours to quality threshold |
|---|---:|---:|---:|
| T5-Base | — | −1.731 | Not achieved in reported run |
| T5-Large | — | −1.550 | 131.1 |
| MoE-Base | 1.0 | −1.572 | 80.1 |
| Switch-Base | 1.0 | −1.561 | 62.8 |

The threshold is −1.50, reached after further training by applicable models. The table's MoE and Switch variants use 128 experts at alternating FFNs. Switch-Base's throughput at capacity factor 1.0 is 1000 examples per second, versus 860 for MoE-Base. This is a measured implementation comparison, not a universal speed ratio.

The most important stability ablation is Table 2. Full float32 yields quality −1.718 and speed 1160 examples per second. Full bfloat16 diverges, with reported quality −3.780. Selective precision reaches −1.716 at 1390 examples per second, the speed of the unstable bfloat16 run. These are early-training results for a different 32-expert setting, not the Table 1 experiment.

## Why it matters and what came after

[Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) supplies the layer idea; [GShard](lepikhin_gshard_2006.16668.md) shows distributed Transformer experts. Switch makes a useful implementation starting point. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) uses two experts rather than one, and [DeepSeek-V3](deepseek_v3_2412.19437.md) changes how global load balance is controlled. There is no rule that every later model must use top-one routing.

## Where it shows up in this tutorial

[Chapter 12.10](../../tutorial/12_after_the_paper.md#1210-mixture-of-experts-moe) names Switch, and Chapter 13 lists the reference. `MoEFFN.route` and `balance_loss` in `code/19_moe_rag_agents.py` implement the full-softmax top-one weight and balancing expression. The script labels its demonstration as planned Chapter 35.2–35.5; the corresponding chapter file is absent. Chapter 22.10 explains the distributed expert setting beyond this local code.

## How to read the paper

Read Section 2.1 and Figure 2 for routing, then the capacity discussion and equations (4)–(6). Read Tables 1 and 2 before the trillion-parameter configurations. Skip distillation and distributed pseudocode initially. Compute the selected expert's scaled output and compare it with a one-element softmax.

## Common misreadings

Top-one routing does not mean an unweighted expert output. Total weights still occupy memory. Higher throughput alone does not measure time to a target quality. The discrete routing decision is not differentiated like an ordinary matrix multiplication. Selective precision also does not mean every operation uses bfloat16.

## ✅ Check yourself (3 questions, answers in italics)

1. Why keep the full-softmax probability? *It supplies a nonconstant scale through which the router receives gradients.*
2. Which balancing quantity is differentiable? *The average probability \(P_i\), rather than the hard assignment fraction \(f_i\).* 
3. Does one activated expert make the stored expert bank small? *No. It reduces activated computation, not total parameter storage.*
