# Toolformer: Language Models Can Teach Themselves to Use Tools
**Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom, 2023** · arXiv 2302.04761 · `paper/04_post_training_and_reasoning/schick_toolformer_2302.04761.pdf`
**Read this when you reach:** Chapter 24 (learning when to call a tool) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Language models often struggle with arithmetic and factual lookup, even though a calculator or search system can perform those jobs reliably. Giving a model access to tools does not automatically teach it when to use one, what arguments to supply, or how to incorporate the result.

A fully hand-labeled dataset of tool calls would be expensive. Each example needs a suitable call location, tool name, inputs, and expected result. The authors seek a way to construct much of that training data automatically from ordinary text.

An application programming interface (API) is a programmatic way to request a tool operation. Toolformer learns textual representations of API calls, while a surrounding program executes those calls.

## The key idea, in plain words

Let the model propose calls inside existing text. Execute the calls. Keep only those whose returned information makes the original continuation easier to predict. Then fine-tune the model on the text augmented with useful calls and results.

The filter uses the model's familiar next-token prediction loss. If a calculator result helps predict the following arithmetic statement, that call becomes a training example. This is self-supervised learning: the existing text supplies the target, rather than a person labeling every proposed call.

## The method, step by step

Write a few demonstrations for each supported tool. Prompt a pretrained language model to suggest positions and arguments for calls in a text corpus. Sample candidate calls, execute them, and compare continuation losses with and without the returned information.

The paper defines a weighted continuation loss and a filtering condition:

\[
L_i(z)=-\sum_{j=i}^{n}w_{j-i}\log p_M(x_j\mid z,x_{1:j-1}),
\]
\[
L_i^- =\min\{L_i(\varepsilon),L_i(e(c_i,\varepsilon))\},\quad
L_i^+=L_i(e(c_i,r_i)),\quad L_i^- -L_i^+\geq\tau_f.
\]

- \(x_1,\ldots,x_n\): original text tokens; \(i\): proposed call position.
- \(j\): continuation token position; \(w_{j-i}\): weighting emphasizing relevant future tokens.
- \(M\): language model; \(p_M\): its next-token probability.
- \(z\): prefix containing the information being tested.
- \(c_i\): API call; \(r_i\): returned result, not an RL reward.
- \(e(c,r)\): textual encoding of call and result using tool delimiters.
- \(\varepsilon\): empty sequence, not PPO's clipping width.
- \(L_i^-\): best comparison loss without returned information.
- \(L_i^+\): loss with both call and result.
- \(\tau_f\): minimum improvement needed to retain a call.
- \(\log\): natural logarithm; \(\min\): smaller of the two control losses.

Why compare with a call that has no result? The wording of the call can already hint at the answer. The filter seeks additional benefit from the returned information, rather than rewarding that hint alone.

For an illustrative calculation, suppose continuation loss is 2.0 without a call, 1.8 with a call but no result, and 1.1 with its result. Then \(L_i^-=1.8\), and the reduction is 0.7. A threshold of 0.5 keeps the example. If the result only lowers loss to 1.6, the reduction is 0.2 and the example is rejected. These are teaching values, not reported measurements.

Merge retained calls into the original training text and fine-tune with standard language-model cross-entropy. The model learns call placement, arguments, and later use of results. At inference, generation pauses at a recognized call, the host executes it, and generation resumes with the result appended.

```python
no_result = min(loss(text), loss(text, call=call))
with_result = loss(text, call=call, result=execute(call))
if no_result - with_result >= threshold:
    augmented_data.append(insert_call_and_result(text, call))
```

This summarizes the filter; real code must preserve the paper's weighting and prefix conventions. The study uses a calculator, question-answering system, Wikipedia search, translation, and a calendar. It does not teach arbitrary program execution from scratch. Standard Transformer \(Q,K,V\) operate on augmented tokens as usual.

## What they showed (numbers)

Table 4 measures accuracy on arithmetic benchmarks:

| Model | ASDiv | SVAMP | MAWPS |
|---|---:|---:|---:|
| GPT-J | 7.5 | 5.2 | 9.9 |
| Toolformer, tools disabled | 14.8 | 6.3 | 15.0 |
| Toolformer | 40.4 | 29.4 | 44.0 |
| GPT-3 175B | 14.0 | 10.0 | 19.8 |

These are percentages. The introduction describes its GPT-J-based model as 6.7B parameters. The comparison shows substantial calculator-enabled gains, not universal superiority over GPT-3. Table 5 and its caption explicitly say question-answering performance falls short of GPT-3.

The disabled-tools ablation matters most: training on augmented text helps somewhat, but executing tools accounts for much of the arithmetic improvement. Table 9 also varies how readily decoding permits calls. On T-REx, moving from ordinary greedy call selection to a more permissive setting changes both call frequency and accuracy. Evaluation depends partly on this decoding policy, not just learned weights.

## Why it matters and what came after

[ReAct](yao_react_2210.03629.md) demonstrates interleaved reasoning and actions through prompted trajectories. [RAG](lewis_rag_2005.11401.md) combines retrieval and generation without this call-filtering recipe. [GPT-3](brown_gpt3_2005.14165.md) supplies the larger comparison model and few-shot prompting context.

Toolformer shows how existing prediction loss can select useful outside information. That criterion still has limits: helping predict corpus text is not identical to being useful for every user request.

## Where it shows up in this tutorial

The README and targeted tutorial search show no named Toolformer section. It belongs after [Chapter 24.3](../../tutorial/24_post_training.md), where generated tool examples could be understood as another SFT dataset. `code/16_post_training.py` teaches supervised loss masking, but does not construct Toolformer data or execute its APIs. A tool dispatcher would be an additional implementation.

## How to read the paper

Read Figure 2, Section 2's filtering equations, Table 4, and Section 5's tool-use analyses. Then read the limitations in Section 7. Leave full tool prompts and dataset construction settings until reproduction. Compute the three-loss example by hand and explain why the minimum control is needed.

## Common misreadings

“Teach themselves” still includes human-designed tools and example prompts. The method is not reinforcement learning. A generated call is not executed inside attention. More calls do not automatically mean better task performance, and calls that reduce prediction loss can still be inappropriate elsewhere.

## ✅ Check yourself (3 questions, answers in italics)

1. What automatically supplies a training target? *The original text continuation.*
2. Why test the call without its result? *To isolate the added value of returned information.*
3. Why keep the disabled-tools baseline? *It separates learning from augmented text from gains due to actual execution.*
