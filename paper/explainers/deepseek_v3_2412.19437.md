# DeepSeek-V3 Technical Report
**DeepSeek-AI, 2024** · arXiv 2412.19437 · `paper/08_mixture_of_experts/deepseek_v3_2412.19437.pdf`
**Read this when you reach:** Chapter 22 (a complete sparse-model training system, after simpler MoE papers) · **Difficulty:** 5/5 · **Time:** ~11 min

Version note: this explainer follows the supplied February 2025 revision of the December 2024 report.

## The problem (what was broken before)

Sparse experts reduce activated arithmetic, but large models still face uneven expert loads, expensive token exchanges, and memory limits. **Load imbalance** means some experts receive much more work than others. Traditional balancing adds a penalty to the prediction objective; a penalty that is too strong can interfere with learning good predictions.

DeepSeek-V3 also tackles attention-cache size, low-precision arithmetic, and how much training information each token provides. These are separate problems. The report describes a combined architecture and training system, so its final benchmark results cannot identify one component as the sole cause of improvement.

## The key idea, in plain words

Use many small routed experts plus a shared expert that every token visits. Adjust expert-selection biases to keep workloads balanced. Keep those biases out of the output combination weights.

Alongside this, compress attention's cached state, train with carefully controlled low precision, and ask the training model to predict additional future tokens. The central distinction is between a mechanism selecting where work goes and a mechanism weighting the answer it produces.

## The method, step by step

First, build the expert layer. A **shared expert** processes every token. A **routed expert** processes only selected tokens. The report uses one shared expert and 256 routed experts per MoE layer, selecting eight routed experts per token. The first three Transformer layers keep dense FFNs; later layers use MoE.

Equation (12) includes the residual connection:

\[
h'_t=u_t+\sum_{i=1}^{N_s}\operatorname{FFN}^{(s)}_i(u_t)
+\sum_{i=1}^{N_r}g_{i,t}\operatorname{FFN}^{(r)}_i(u_t).
\]

- \(t\): token position.
- \(u_t\): FFN input vector, width \(d_{\text{model}}\).
- \(h'_t\): output after the residual addition; it is not attention head count \(h\).
- \(N_s,N_r\): counts of shared and routed experts.
- \(i\): expert index within the relevant sum.
- \(\operatorname{FFN}^{(s)}_i,\operatorname{FFN}^{(r)}_i\): shared and routed feed-forward networks.
- \(g_{i,t}\): routed expert's combination weight, zero when unselected.

Second, score routed experts using a **sigmoid**, the function mapping a real number to a value between zero and one. Apply the bias only for selection:

\[
s_{i,t}=\operatorname{sigmoid}(u_t^\top e_i),\quad
\mathcal T_t=\operatorname{TopKIndices}(s_{i,t}+b_i,K_r),\quad
g_{i,t}=\begin{cases}
s_{i,t}/\sum_{j\in\mathcal T_t}s_{j,t},&i\in\mathcal T_t,\\
0,&\text{otherwise}.
\end{cases}
\]

- \(s_{i,t}\): token-to-expert affinity score, measuring router preference.
- \(e_i\): learned expert centroid vector, used in the dot product.
- \(\top\): transpose, making that dot product explicit.
- \(b_i\): selection bias for expert \(i\).
- \(K_r\): selected routed-expert count.
- \(\mathcal T_t\): selected expert indices; `TopKIndices` restates the selection in equation (16).
- \(j\): selected-expert index in the normalization denominator.
- Other symbols retain their definitions above.

For a constructed two-expert example, affinities are (0.6, 0.5), biases are (−0.2, 0), and only one expert is selected. The second expert wins because its selection score is 0.5 versus 0.4. Its output weight is one because normalization uses only its original affinity. The bias changes selection, not the answer's scale.

Third, monitor counts after a training step. Decrease an overloaded expert's bias and increase an underloaded expert's bias by the chosen update speed. This is a control update based on observed workload rather than a gradient from the balancing objective. Despite the name **auxiliary-loss-free balancing**, the report also retains a small sequence-wise auxiliary loss to discourage extreme imbalance within individual sequences.

Fourth, address the rest of the training system. **Multi-head latent attention**, MLA, compresses key/value information into a smaller learned representation. A **latent representation** is an internal vector learned from data. MLA reconstructs attention information and handles rotary position information separately, reducing what generation must cache. It changes attention's \(Q,K,V\), unlike expert routing, which changes FFNs.

**Multi-token prediction**, MTP, adds modules that predict further future tokens sequentially during training. Those modules can be discarded for ordinary inference. **FP8** stores floating-point values in eight bits; the report uses scaling and higher-precision parts to control numerical error. Neither idea means the entire model uses only one precision or that ordinary generation must emit several tokens at once.

## What they showed (numbers)

The abstract reports 671 billion total parameters, 37 billion activated per token, and 14.8 trillion training tokens. Table 3 compares base models under the authors' shared evaluation framework:

| Benchmark | Qwen2.5 72B Base | Llama-3.1 405B Base | DeepSeek-V3 Base |
|---|---:|---:|---:|
| MMLU, five-shot exact match | 85.0 | 84.4 | 87.1 |
| HumanEval, zero-shot pass@1 | 53.0 | 54.9 | 65.2 |
| MATH, four-shot exact match | 54.4 | 49.0 | 61.6 |

**Exact match** requires the answer to match the evaluation target. **Pass@1** measures success of a single generated answer under the benchmark's tests. MMLU tests subject knowledge, HumanEval tests code, and MATH tests mathematics. These are base-model values, distinct from the post-trained chat results in Table 6.

The balancing ablation in Table 5 is particularly relevant. At the large experimental scale, auxiliary-loss-free balancing improves HumanEval from 40.2 to 46.3 and GSM8K from 70.7 to 74.5, while MMLU falls from 68.3 to 67.2. This supports a useful tradeoff, not improvement on every task. Those ablation models are smaller than the final model.

Table 4 independently tests MTP: large-scale HumanEval rises from 44.5 to 53.7 with the same reported inference parameter counts. The report's full official training cost is 2.788 million H800 GPU-hours. Its $5.576 million estimate assumes $2 per GPU-hour and explicitly excludes earlier research and ablation costs. That estimate is not the organization's entire development bill.

## Why it matters and what came after

[Switch](fedus_switch_transformers_2101.03961.md) makes the older balancing loss explicit. [GShard](lepikhin_gshard_2006.16668.md) explains why expert distribution and communication matter. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) gives a smaller open sparse architecture to learn first. [DeepSeek-R1](guo_deepseek_r1_2501.12948.md) extends this family into reasoning post-training; the supplied V3 revision also discusses distilling reasoning behavior from R1 models.

## Where it shows up in this tutorial

No existing chapter names V3. It belongs after Chapter 12.10 and [Chapter 22.10](../../tutorial/22_scaling_and_systems.md#2210-beyond-data-parallelism-zerofsdp-tensor-pipeline-expert). `MoEFFN.update_bias` in `code/19_moe_rag_agents.py` demonstrates workload-based bias adjustment and shared experts. Its router adds bias to logits, whereas V3 adds it to sigmoid affinities; the code illustrates the principle rather than reproducing V3 exactly. It also lacks MLA, MTP, and the distributed FP8 system. The planned Chapter 35 file is absent.

## How to read the paper

Read the abstract, Section 2.1.2, and Tables 3–5 first. Read the MLA and MTP subsections next. Save pipeline scheduling, communication kernels, and FP8 scaling details for a second pass. Compute how a selection bias can change the winning expert without entering its combination weight.

## Common misreadings

“Auxiliary-loss-free” does not mean there is no auxiliary loss anywhere. Total and active parameters are different. The cost estimate excludes research costs. Biases affect selection rather than output weighting. Finally, the local tutorial demonstration does not implement this complete training system.

## ✅ Check yourself (3 questions, answers in italics)

1. What runs for every token in an MoE layer? *The shared expert, plus the selected routed experts.*
2. Where does the balancing bias enter? *The expert-selection score, not the normalized output weight.*
3. Must the MTP modules run during ordinary inference? *No. The paper's ablation discards them for inference.*
