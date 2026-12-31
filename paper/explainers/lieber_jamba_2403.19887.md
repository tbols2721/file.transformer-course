# Jamba: A Hybrid Transformer-Mamba Language Model
**Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avshalom Manevich, Nir Ratner, Noam Rozen, Erez Schwartz, Mor Zusman, Yoav Shoham, 2024** · arXiv 2403.19887 · `paper/05_efficiency_and_systems/lieber_jamba_2403.19887.pdf`
**Read this when you reach:** Chapter 25 (combine attention, recurrent memory, and experts) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

Attention reads individual earlier tokens well but carries a growing key/value cache. Mamba uses a compact recurrent memory, reducing that cost, but its summary need not preserve every detail equally well. Choosing only one type of layer forces a particular quality-efficiency tradeoff.

Jamba asks whether a large language model can mix these approaches. It also uses a mixture of experts (MoE): several alternative feed-forward networks, of which only a few process each token. Experts increase the model's available parameters while limiting the arithmetic used on any one token. A beginner should separate this capacity choice from the attention-versus-memory choice.

## The key idea, in plain words

Use many Mamba layers, occasional attention layers, and expert feed-forward modules in some layers. Each component has a distinct job: recurrent sequence mixing, direct attention across token positions, or additional learned transformations chosen by routing.

The released model is therefore a hybrid, not an attention-free Mamba model. Sparse expert activation also does not remove storage for inactive experts: their weights still need to be available. Jamba's architecture exposes choices such as the layer ratio and expert frequency, so the paper studies several combinations before presenting the larger model.

## The method, step by step

After sequence mixing, an expert layer can be understood as the following routed weighted sum, a compact rendering of the paper's MoE description:
\[
f(x)=\sum_{e\in\operatorname{TopK}(r(x))}g_e(x)E_e(x).
\]

- \(x\): current token representation with residual-stream width \(d_{\text{model}}\).
- \(r(x)\): router scores that choose experts.
- \(\operatorname{TopK}\): the selected highest-scoring experts.
- \(E_e\): expert \(e\), a learned feed-forward network; its hidden width plays the tutorial's \(d_{\text{ff}}\) role.
- \(g_e\): mixture coefficient for the selected expert.
- \(f(x)\): combined expert output. Routing acts across experts, whereas attention acts across positions.

A **toy routing example** selects two experts whose scalar outputs are two and six, with normalized mixture coefficients one-quarter and three-quarters. Their combined output is five. Only those selected expert computations contribute to this token, although every expert's parameters remain part of the model.

The actual configuration uses four blocks of eight layers. The attention-to-Mamba ratio is 1:7. Every other layer uses MoE, with sixteen experts and two selected per token. Attention uses grouped-query attention, which shares key/value heads among groups of query heads and reduces the key/value cache.

This gives two different parameter counts: total parameters include all experts, while active parameters count the subset used for one token. Neither count alone determines memory during a long-context request. A useful cache accounting identity is
\[
M_{KV}=2L_a T H_{KV}d_k b.
\]

- \(M_{KV}\): attention-cache bytes for one sequence.
- \(L_a\): number of attention layers; \(T\): cached token count.
- \(H_{KV}\): number of key/value heads; \(d_k\): head width; \(b\): bytes per stored scalar.
- The factor two counts keys and values.

This is explanatory accounting, not a replacement for measuring all runtime memory. Mamba state, expert weights, temporary tensors, and allocator overhead add other terms. Reducing attention-layer count reduces the cache term while preserving some full-context attention.

## What they showed (numbers)

Table 1 lists Jamba with 52B total parameters, 12B active parameters, and 4GB of attention KV cache for a 256K context in 16-bit storage. Mixtral has 46.7B total, 12.9B active, and 32GB under that table's accounting. These are cache comparisons, not claims that every baseline supports that context successfully.

Table 2 shows mixed quality results: Jamba's HellaSwag is 87.1 versus Mixtral 86.7, but MMLU is 67.4 versus 70.6. They should not be summarized as Jamba winning every task.

The important controlled ablation is Table 4: the 1.3B hybrid, without MoE, scores HellaSwag 65.1 at both 1:3 and 1:7 layer ratios, versus attention-only 62.4 and Mamba-only 62.6. This supports the hybrid independently of extra experts. Section 3 specifies int8 weights for the single-80GB-GPU fit; Section 7 reports fitting 140K-token texts, which is different from the model's maximum supported context.

## Why it matters and what came after

[Mamba](gu_dao_mamba_2312.00752.md) explains selective recurrence; [S4](gu_s4_2111.00396.md) explains its ancestry. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) supplies the expert-model comparison, and [GQA](ainslie_gqa_2305.13245.md) explains key/value-head sharing.

The hybrid demonstrates that sequence-layer choice and expert capacity can be adjusted independently. The evidence supports particular tested ratios, not a universal law that every model should use the same mixture.

## Where it shows up in this tutorial

[Chapter 25.10](../../tutorial/25_efficient_attention_and_ssms.md#2510-attention-vs-selective-ssm-vs-linear-attention-measured) mentions Jamba after the copying comparison. `build_model` and `MambaBlock` in `code/17_efficient_attention.py` supply mixer experiments but do not build the released hybrid or its router. Chapter 12's MoE discussion provides the other prerequisite.

## How to read the paper

Read the architecture figure, Section 3's configuration, Table 1, then Section 6's no-MoE ablations. Read Table 2 column by column. Skip throughput implementation details initially. Compute a two-expert weighted output and separately count attention cache storage.

## Common misreadings

Active parameters are not the complete weight-storage requirement. A supported context limit is not a promise that it fits at every batch and precision. The model includes attention. Its good benchmark average does not imply it beats every baseline on every task.

## ✅ Check yourself (3 questions, answers in italics)

1. Why retain occasional attention layers? *They provide direct context access alongside recurrent summaries.*
2. Do inactive expert weights disappear? *No; sparse activation saves computation, not all weight storage.*
3. What does the no-MoE ablation isolate? *The benefit of combining sequence-layer types.*
