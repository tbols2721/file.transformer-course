# Llama 2: Open Foundation and Fine-Tuned Chat Models
**Hugo Touvron, Louis Martin, Kevin Stone et al., 2023** · arXiv 2307.09288 · `paper/03_pretraining_and_scaling/touvron_llama2_2307.09288.pdf`
**Read this when you reach:** Chapter 22 (connect pretrained weights, cache costs and chat adaptation) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

A pretrained language model predicts continuations, but it does not automatically follow instructions consistently or preserve a requested style over a conversation. Meanwhile, longer prompts increase the memory needed to store past attention keys and values.

Llama 2 addresses both deployment and behavior. Its base models extend the first LLaMA recipe; Llama 2-Chat adds training on demonstrations and human preferences. Keep these stages separate when reading the report: a base-model academic benchmark is not evidence about the chat model's behavior, and a human preference comparison is not a language-model loss measurement.

## The key idea, in plain words

Improve pretraining, then explicitly teach the model how to respond. **Supervised fine-tuning**, or SFT, trains on prompt-response examples. **Reinforcement learning from human feedback**, or RLHF, uses judgments about which response is preferred to steer later training.

Llama 2 also adopts **grouped-query attention**, or GQA, in the larger models. Several query heads share each key/value head. This keeps more query diversity than fully shared multi-query attention while reducing the KV cache relative to ordinary multi-head attention.

## The method, step by step

Pretrain with the familiar causal decoder using RMSNorm, SwiGLU and rotary positions. Table 1 increases context from Llama 1's **2k** tokens to **4k**, and training to **2.0T** tokens. A context is the token history available in one model input. The **34B** and **70B** rows use GQA; **7B** and **13B** do not.

Next perform SFT on dialogue demonstrations. Collect human comparisons between alternative responses, and train separate reward models for helpfulness and safety. A **reward model** scores a prompt-response pair with a learned scalar, a single number. The basic ranking loss is:

\[
L_{\mathrm{ranking}}=-\log\sigma\big(r_\theta(x,y_c)-r_\theta(x,y_r)\big).
\]

- $x$: prompt and conversation context.
- $y_c$: the chosen, preferred response.
- $y_r$: the rejected response.
- $r_\theta$: reward model with parameters $\theta$.
- $\sigma$: logistic sigmoid, converting a score difference to a probability.
- $L_{\mathrm{ranking}}$: negative log probability of the observed preference.

The report also adds a preference-strength margin to this expression. A margin demands a larger score gap for a stronger human preference. Do not confuse this reward-model loss with the next-token loss of the response-generating model.

An illustrative check, not a paper measurement: equal reward scores make the sigmoid probability one half. Increasing the chosen response's score relative to the rejected one lowers the loss. Absolute score shifts cancel; the difference is what identifies the preference.

Use **rejection sampling** to generate several candidate responses, score them and train on selected high-scoring responses. Also apply **proximal policy optimization**, or PPO, a reinforcement-learning update that controls how much the response policy changes. The policy is the model's conditional distribution over responses. The report iterates data collection, reward modeling and model improvement rather than treating human feedback as a one-time finishing step.

Finally, **Ghost Attention** constructs training conversations to help retain an initial instruction across turns. It is a data-training technique for instruction persistence, not an extra kind of matrix attention. In the tutorial notation, $Q$ still supplies queries and shared $K,V$ still supply matching and content vectors.

## What they showed (numbers)

Table 3 reports MMLU of **68.9** for Llama 2-70B against **63.4** for Llama 1-65B; at the nominal 13B size, the values are **54.8** against **46.9**. The table's code column averages HumanEval and MBPP pass@1: Llama 2-70B reaches **37.5**, against **30.7** for Llama 1-65B. Pass@1 measures success of a single generated code answer under the benchmark's test procedure.

These comparisons combine changes in data and training, and the larger pair also differs in size. They do not isolate GQA as the source of the quality gain.

The architectural ablations in Appendix A.2.1 compare multi-head, multi-query and grouped-query choices for efficiency and quality. The Ghost Attention comparison is particularly useful for the chat story: instruction-following persistence changes after targeted conversation training. Neither experiment establishes unlimited context or perfect instruction retention.

## Why it matters and what came after

[LLaMA](touvron_llama_2302.13971.md) explains the base decoder. [GQA](ainslie_gqa_2305.13245.md) isolates shared-head design. [InstructGPT](ouyang_instructgpt_2203.02155.md) supplies the earlier preference-training pipeline. [Llama 3](dubey_llama3_herd_2407.21783.md) later describes a different post-training mixture. These links separate architecture improvements from the objectives used to teach assistant behavior.

## Where it shows up in this tutorial

[Chapter 22.4](../../tutorial/22_scaling_and_systems.md) explains KV-cache memory using `code/15_systems_memory_and_flops.py`. Chapter 19 Step 3 implements GQA and caching in `code/lab_gpt/my_gpt.py`. Chapter 12.12 outlines adaptation from LM to assistant. These implement or discuss pieces of Llama 2, not its full human-feedback collection and PPO pipeline.

## How to read the paper

Start with Table 1 and Section 2, then read Section 3's SFT, preference data and reward-model descriptions. Follow the ranking equation before the RLHF iterations. Inspect the architectural appendix and Ghost Attention comparison once the two distinct problems are clear. Save the exhaustive safety benchmark inventory for a later pass.

Compute what the ranking loss does when both scores are equal, then explain which model receives that gradient. That distinguishes reward-model training from training the assistant itself.

## Common misreadings

Not every Llama 2 model uses GQA. Base and Chat are different checkpoints with different objectives. Human preference wins do not mean factual correctness on every response. “Open” in the title also does not mean the release has no license conditions; the report's own release context matters.

## ✅ Check yourself (3 questions, answers in italics)

1. What does a reward model predict? *A score used to rank responses for a prompt.*
2. Which sizes use GQA in Table 1? *The 34B and 70B rows.*
3. Is Ghost Attention a new attention kernel? *No; it is a conversation-training technique for retaining instructions.*
