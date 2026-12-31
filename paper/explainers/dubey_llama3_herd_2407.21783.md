# The Llama 3 Herd of Models
**Llama Team, AI @ Meta (Abhimanyu Dubey et al. in contributor list), 2024** · arXiv 2407.21783 · `paper/03_pretraining_and_scaling/dubey_llama3_herd_2407.21783.pdf`
**Read this when you reach:** Chapter 14 (see how tokenizer choices connect to a complete training recipe) · **Difficulty:** 4 · **Time:** ~10 min

## The problem (what was broken before)

Competitive assistants require many coordinated choices: data filtering, tokenization, capacity, distributed training, context extension and post-training. A list of block components does not explain how those choices fit together or how to test them without leaking benchmark answers into training.

This report documents an entire model-development effort. Although its title says Llama 3, it explicitly states that the reported results are for the **Llama 3.1** models. That distinction prevents readers from assigning later capabilities and scores to the earlier release.

## The key idea, in plain words

Scale a comparatively conventional dense decoder while investing heavily in data and a staged training process. First teach broad language continuation; then extend context; then adapt the model to instructions, preferences, reasoning and tools.

The report favors a coordinated recipe rather than an exotic replacement for attention. Its conclusion says high-quality data, scale and simplicity worked well in the authors' experiments. That is their practical finding, not proof that architectural innovation never helps.

## The method, step by step

Prepare and filter a large text mixture, remove duplicates, and manage benchmark contamination. **Deduplication** removes repeated or near-repeated material. **Contamination** means evaluation content appears in training, making an apparent generalization result harder to interpret. The report keeps benchmark prevention a separate data-team responsibility.

Use a byte-level BPE tokenizer with expanded multilingual coverage. Section 3.2 describes a **128K** vocabulary formed from **100K** existing tokens and **28K** additions. The tutorial's more exact tokenizer entry count should not be substituted as if it were the report's printed number.

Pretrain a causal dense Transformer with grouped-query attention, RMSNorm, SwiGLU and rotary positions. The flagship has **405B** parameters and sees **15.6T** tokens. Table 3 lists **126** layers, hidden width **16,384**, **128** query heads and **8** KV heads for that model.

The underlying pretraining objective remains:

\[
\mathcal L_{\mathrm{pre}}=-\sum_t\log p_\theta(x_t\mid x_{<t}).
\]

- $x_t$: the target token at position $t$.
- $x_{<t}$: previous tokens available through causal attention.
- $p_\theta$: next-token probabilities from parameters $\theta$.
- $\mathcal L_{\mathrm{pre}}$: summed pretraining cross-entropy; this is a compact restatement of the training objective.

The equation looks small because data processing, scheduling and distributed execution surround it. **Distributed training** splits work across processors; it does not change which next token is the target.

Then extend training context and perform SFT on prompt-response demonstrations. Use rejection sampling to select favorable generated responses and **direct preference optimization**, or DPO, to learn from preferred versus rejected responses relative to a reference model. DPO is a preference-based training objective, distinct from Llama 2's PPO policy updates. The report also adds targeted data for tools, code and long documents.

A worked calculation from Table 3: **128** query heads sharing **8** KV heads means **16** query heads per KV group. The number of stored KV heads is therefore much smaller than the number of query heads. This does not make the model's weights sixteen times smaller; it concerns a specific attention-state memory cost.

For coding, $d_\text{model}$ determines hidden-vector width; GQA determines $Q,K,V$ projection shapes separately. Larger vocabulary changes the embedding and output matrices, while longer context mainly affects activation and cache costs.

## What they showed (numbers)

Table 2 reports fine-tuned Llama 3.1-405B at **87.3** on five-shot MMLU, against **83.6** for the 70B member and **69.4** for 8B. Its zero-shot HumanEval score is **89.0**, against **80.5** and **72.6**, respectively. GPT-4o's corresponding listed values are **88.7** for zero-shot chain-of-thought MMLU and **90.2** for HumanEval; do not compare that MMLU number directly with a differently prompted row. The same zero-shot CoT row gives Llama 405B **88.6**.

For context adaptation, Section 4.3.4 says mixing **0.1%** synthetic long-context data with short-context data worked best in its ablations. That is a recipe-specific mixture, not a universal percentage. The reported evaluation combines pretraining and post-training gains, so the final scores cannot isolate a single architectural component.

Table 3 also documents capacity and tokenizer conventions. Use those alongside the results: a headline answer score alone hides substantial training and inference costs.

## Why it matters and what came after

[Llama 2](touvron_llama2_2307.09288.md) gives the preceding architecture and chat pipeline. [Chinchilla](hoffmann_chinchilla_2203.15556.md) explains the fitted allocation background. [DPO](rafailov_dpo_2305.18290.md) explains the preference objective independently. [Qwen3](yang_qwen3_technical_report_2505.09388.md) is a later report with a different family and reasoning-mode design. Compare individual stages rather than treating all assistant training as one operation.

## Where it shows up in this tutorial

[Chapter 14.5 and 14.8](../../tutorial/14_tokenization_from_scratch.md) cite the Llama 3 vocabulary to explain byte-level tokenization and vocabulary size. `code/08_bpe_from_scratch.py` supplies the small tokenizer experiment. Chapter 19's `code/lab_gpt/my_gpt.py` implements related decoder components, and Chapter 22.10 surveys distributed methods. None reproduces the report's complete data or post-training pipeline.

## How to read the paper

Read the introduction's model-version statement, Tables 1–3 and Section 3.2 first. Next follow data preparation, context extension and Section 4's post-training phases. Read the conclusion and contamination evaluation before the multimodal extensions. Save speech and vision details for Chapter 26.

Compute query heads per KV group by hand, then list which reported scores belong to base models versus fine-tuned models. This catches both architecture and evaluation misunderstandings.

## Common misreadings

The title's “Llama 3” does not make every result an April-release result; the report specifies Llama 3.1. Expanded tokenization is not extra reasoning depth. A context-extension recipe is not a guarantee that every long-document question is answered correctly. Finally, reported approximate vocabulary size and exact tokenizer entry count are different reporting conventions.

## ✅ Check yourself (3 questions, answers in italics)

1. Which release do the reported results describe? *The paper explicitly says Llama 3.1.*
2. How many query heads share a KV head in the flagship? *Sixteen, from 128 divided by 8.*
3. Are final assistant scores pure pretraining measurements? *No; the models have also undergone post-training.*
