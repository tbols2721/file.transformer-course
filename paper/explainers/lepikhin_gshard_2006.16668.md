# GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding
**Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, Zhifeng Chen, 2020** · arXiv 2006.16668 · `paper/08_mixture_of_experts/lepikhin_gshard_2006.16668.pdf`
**Read this when you reach:** Chapter 22 (how expert layers are distributed across accelerators) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

An expert bank can store many weights while evaluating only a few experts per token. But a giant bank still needs somewhere to store its parameters and a way to deliver tokens to the right expert. Hand-writing a different parallel program for every model layout becomes difficult.

**Sharding** means splitting a tensor or computation across devices. An **accelerator** is hardware designed to run numerical operations quickly, such as a GPU or the paper's TPU. GShard tackles both the model design and the software needed to shard it. Its motivating task is translating many languages into English with one shared model.

## The key idea, in plain words

Write the model as tensor operations, annotate which dimensions should be split or replicated, and let a compiler generate distributed execution. A **compiler** transforms a program into a form the hardware can execute. GShard extends XLA, a compiler for numerical computation.

The demonstration model replaces alternating Transformer FFNs with sparse expert layers. Shared attention layers are replicated, while different devices hold different experts. A token's representation travels to its selected expert and the result travels back. The mathematical layer and the distributed implementation are two linked contributions.

## The method, step by step

First, start with an encoder–decoder Transformer. Preserve the attention blocks and substitute expert banks for every other feed-forward layer in both stacks. Each expert is the familiar two-matrix ReLU network:

\[
\operatorname{FFN}_e(x_s)=w_e^o\operatorname{ReLU}(w_e^i x_s),\qquad
y_s=\sum_{e=1}^{E}G_{s,e}\operatorname{FFN}_e(x_s).
\]

- \(s\): a token position within the routed collection.
- \(x_s\): its input vector; its width maps to tutorial \(d_{\text{model}}\).
- \(e\): expert index; \(E\) is the total expert count.
- \(w_e^i\): expert input projection, mapping to hidden width \(d_{\text{ff}}\).
- \(w_e^o\): expert output projection, mapping back to \(d_{\text{model}}\).
- \(\operatorname{ReLU}\): replaces negative coordinates with zero.
- \(G_{s,e}\): sparse gate weight for token \(s\) and expert \(e\).
- \(y_s\): expert-layer output for token \(s\).

At most two experts receive a token. The gate begins with softmax scores and selected weights, but dispatch also respects capacity limits and a randomized second-choice rule. **Capacity** is the maximum number of token slots allocated to an expert. Thus “top-two” does not guarantee two completed expert evaluations for every token.

Second, split the batch into local groups so gates can run in parallel. The paper gives each group the capacity:

\[
C=\frac{2N}{GE}.
\]

- \(C\): per-expert capacity within a group, before implementation rounding.
- \(N\): total batch token count.
- \(G\): number of token groups, not the gate-weight matrix \(G_{s,e}\).
- \(E\): number of experts, as above.
- The factor two allows for two assignments per token.

For a constructed example, use sixteen tokens, two groups, and four experts. Each group has eight tokens and each expert has four slots in that group. Routing too many tokens to one expert can overflow it even while another has spare slots. If both selected experts overflow, that token's expert output is zero; the residual connection still carries its representation onward. This capacity is a memory bound, not proof that the gate distributes tokens uniformly.

Third, add an auxiliary balancing loss. An **auxiliary loss** is an extra training objective alongside the prediction loss. GShard combines observed expert counts with average router probabilities, allowing gradients through the probabilities despite discrete expert selection.

Fourth, annotate tensor layouts. **SPMD**, single program multiple data, means each device executes the same program on its own tensor shard. The compiler inserts operations such as **all-to-all**, which exchanges different pieces among devices, and **all-reduce**, which combines values and distributes the result. Attention's \(Q,K,V,h,d_k\) retain their usual roles; they are not the expert gate.

## What they showed (numbers)

The abstract reports a model beyond 600 billion parameters translating from 100 languages into English. Table 3 compares the following configurations:

| Model | TPU cores | Training days | Average BLEU |
|---|---:|---:|---:|
| MoE, 2048 experts, 36 layers | 2048 | 4.0 | 44.3 |
| MoE, 2048 experts, 12 layers | 2048 | 1.4 | 41.3 |
| MoE, 512 experts, 36 layers | 512 | 11.0 | 43.7 |
| Dense Transformer, 96 layers | 2048 | ~42 | 36.9 |

**BLEU** evaluates overlap between generated translations and reference translations; higher is better under a fixed evaluation setup. The first model consumes 22.4 TPU core-years in Table 3, versus approximately 235.5 for the dense comparison. A **core-year** is device-core count multiplied by elapsed time in years; it is not a year of wall-clock time.

The most informative architecture comparison is keeping 2048 experts while changing depth: the deeper model improves BLEU but takes longer to train. This is a scaling comparison rather than a perfectly isolated ablation, because training settings and budgets must also be checked. Another practical finding in the paper is that adding capacity benefits multilingual quality while runtime and communication still matter. No table here establishes an identical speedup on a DGX Spark.

## Why it matters and what came after

[Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) introduced the sparse layer and batching concerns. GShard made a distributed Transformer demonstration and automated partitioning central to the story. [Switch](fedus_switch_transformers_2101.03961.md) simplifies routing; [GLaM](du_glam_2112.06905.md) studies sparse decoder language models; [DeepSeek-V3](deepseek_v3_2412.19437.md) later couples expert routing with substantial training-system engineering.

## Where it shows up in this tutorial

The chapters do not name GShard directly. Its natural home is [Chapter 22.10, Beyond data parallelism](../../tutorial/22_scaling_and_systems.md#2210-beyond-data-parallelism-zerofsdp-tensor-pipeline-expert), which describes expert parallelism and all-to-all exchanges. Chapter 12.10 supplies the MoE prerequisite.

`MoEFFN.forward` in `code/19_moe_rag_agents.py` includes a capacity mechanism and residual-compatible zero outputs. It is a local educational implementation, not GShard's compiler or distributed dispatcher. `code/train_gpu.py` illustrates other parallel training mechanisms. The planned Chapter 35 script has no matching Markdown chapter yet.

## How to read the paper

Begin with Figure 3 and Section 2 to locate the changed FFNs. Read Algorithm 1 for dispatch and capacity, then Table 3 for the actual tradeoff. Figure 2 helps distinguish distributed programming styles. Skip compiler details and individual partitioned-operator benchmarks initially. Compute the local capacity example and trace an overflowing token through its residual connection.

## Common misreadings

GShard is more than a routing formula: it is also a partitioning system. Sparse activation does not remove parameter storage. A capacity limit does not replace a balancing objective. TPU core-years and training days are different metrics. Finally, an overflowed token still participates in the surrounding model.

## ✅ Check yourself (3 questions, answers in italics)

1. Which Transformer sublayer is replaced? *Alternating feed-forward sublayers, not attention.*
2. Why group tokens before routing? *It lets dispatch decisions run in parallel with bounded local expert capacity.*
3. Does the compiler make communication disappear? *No. It generates the communication needed for the chosen tensor layout.*
