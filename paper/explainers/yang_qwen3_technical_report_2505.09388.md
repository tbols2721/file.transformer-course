# Qwen3 Technical Report
**Qwen Team (An Yang et al. in contributor list), 2025** · arXiv 2505.09388 · `paper/03_pretraining_and_scaling/yang_qwen3_technical_report_2505.09388.pdf`
**Read this when you reach:** Chapter 11 (understand model families and inference-time reasoning budgets) · **Difficulty:** 4 · **Time:** ~10 min

## The problem (what was broken before)

A model tuned for lengthy reasoning may waste time on simple requests, while a fast chat model may underperform on problems needing intermediate steps. Deployers also need models of different sizes, so retraining every small model through a costly full pipeline is unattractive.

Qwen3 describes a family with both dense and mixture-of-experts models, and with controllable thinking and non-thinking behavior. This is a snapshot of the report's release and evaluations, not a claim about whichever Qwen version happens to be newest when you read it.

## The key idea, in plain words

Teach one model to support both direct answers and a reasoning phase before the answer. A **thinking budget** limits how many tokens the reasoning phase can generate. This is **inference-time compute**: work spent while answering, after training has finished.

For larger models, follow a multi-stage post-training pipeline. For smaller models, use **distillation**, teaching a student from a stronger teacher's outputs or probability distributions. In mixture-of-experts models, only selected feed-forward experts run for a given token, reducing active computation relative to total stored parameters.

## The method, step by step

Pretrain on a curated mixture described as roughly **36T** tokens spanning **119** languages and dialects. The report uses staged pretraining to build general knowledge, emphasize math and code, and extend context. Synthetic math and code data and text extracted from documents are parts of its data construction.

Dense models use GQA, rotary positions, RMSNorm and SwiGLU. **QK-Norm** normalizes query and key representations to help stable attention training. MoE models, short for **mixture of experts**, route tokens among **128** experts with **8** activated per token, and omit shared experts in this design. An expert is a separately parameterized feed-forward branch; it is not a separate complete language model.

A schematic expression of routed feed-forward computation is:

\[
F(x)=\sum_{e\in\mathcal A(x)}w_e(x)\,E_e(x).
\]

- $x$: hidden vector for one token.
- $e$: an expert index.
- $\mathcal A(x)$: experts selected for that token.
- $E_e$: expert feed-forward transformation.
- $w_e(x)$: routing weight for a selected expert.
- $F(x)$: combined feed-forward output.

This is explanatory MoE notation, not a claim that the report supplies this exact numbered equation. Attention still uses tutorial $Q,K,V$; routing changes the feed-forward computation around them. A **load-balancing loss** discourages pathological expert-use imbalance across training batches.

The four post-training stages are long-chain-of-thought cold start, reasoning reinforcement learning, thinking-mode fusion and general reinforcement learning. **Cold start** supplies verified reasoning demonstrations to initialize the behavior. Reinforcement learning then improves responses using rewards. Fusion uses supervised examples of both modes; the later stage addresses broader tasks. The small-model distillation path is an alternative to independently repeating all four stages.

For a worked calculation from the architecture tables, **8** activated experts out of **128** means the selected expert fraction is **one sixteenth**. This does not mean one sixteenth of all parameters runs: attention, embeddings and other shared computations still participate. The flagship name **235B-A22B** denotes total versus activated parameter counts, not two alternative model sizes.

At inference, the template selects the mode. When the reasoning phase reaches its chosen budget, the method inserts a stop-thinking instruction and proceeds to an answer. Increasing the budget changes generated context and runtime, not model weights. The generated reasoning text is observable output; it should not automatically be treated as a faithful transcript of internal computation.

## What they showed (numbers)

Table 3 compares base models. Qwen3-235B-A22B-Base scores **87.81** on MMLU against DeepSeek-V3-Base's **87.19**, and **71.84** on MATH against **62.62**. The same table lists **235B** total and **22B** active parameters for Qwen3, compared with DeepSeek's **671B** and **37B**. These counts do not by themselves determine speed on a particular device.

Table 11 compares reasoning models after post-training. Qwen3's AIME'24 is **85.7**, against DeepSeek-R1's **79.8**, and AIME'25 is **81.5** against **70.0**. AIME consists of competition-math problems. Keep these results separate from the base-model table and its prompt settings.

The important budget experiment is Figure 2: performance improves across the tested reasoning budgets. The discussion treats further extension beyond **32K** output length as future exploration, not a demonstrated result. The report also says student distillation uses **one tenth** the GPU hours of its four-stage alternative; this is a comparison within its pipeline, not a universal cost ratio.

## Why it matters and what came after

[Llama 3](dubey_llama3_herd_2407.21783.md) supplies a dense-family training comparison. [Textbooks Are All You Need](gunasekar_textbooks_are_all_you_need_2306.11644.md) explains teacher-generated educational data on a smaller code task. [DeepSeek-R1](guo_deepseek_r1_2501.12948.md) provides a reasoning-training comparison. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) helps isolate the expert-routing idea from mode control and reasoning objectives.

## Where it shows up in this tutorial

[Chapter 11.1 and 11.7](../../tutorial/11_using_transformers_in_practice.md) place Qwen among decoder families and discuss choosing models; they do not substantively explain this report's Qwen3 training pipeline. `code/04_use_pretrained.py` provides related loading and generation patterns. Chapter 12.10–12.12 is the natural location for MoE and assistant-training context, while Chapter 22.11 discusses inference cost.

## How to read the paper

Read the abstract, architecture Tables 1–2 and Figure 1's pipeline first. Compare base Table 3 with post-trained Table 11 before following mode fusion and Figure 2's budget study. Save the many per-size benchmark tables until you know whether you need a dense or routed model.

By hand, distinguish total experts, activated experts, total parameters and active parameters. Then describe which resource changes when you increase the thinking budget. These are four different capacity or runtime quantities.

## Common misreadings

Thinking mode is a trained output behavior, not a guarantee of correct reasoning. Fewer activated parameters do not mean proportionally less storage. The report does not demonstrate every possible future budget length. Finally, dense, base, thinking and non-thinking results should not be combined into one undifferentiated headline score.

## ✅ Check yourself (3 questions, answers in italics)

1. What changes when the thinking budget grows? *The allowed reasoning-token computation during inference; the weights stay fixed.*
2. Does selecting one sixteenth of experts activate one sixteenth of all model parameters? *No; shared parts remain active too.*
3. Why separate Tables 3 and 11? *One evaluates base models; the other evaluates post-trained reasoning models.*
