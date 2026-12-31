# ReAct: Synergizing Reasoning and Acting in Language Models
**Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao, 2022** · arXiv 2210.03629 · ICLR 2023 · `paper/04_post_training_and_reasoning/yao_react_2210.03629.pdf`
**Read this when you reach:** Chapter 24 (extending generated reasoning to tool use) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A language model can generate a convincing explanation while relying on a mistaken fact. Once that fact enters the explanation, later reasoning may amplify the error. Purely internal reasoning provides no new evidence about whether the premise was correct.

A model can also produce actions without writing a plan, but then lose track of its goal or repeat unhelpful actions. An interactive task requires responding to changing observations: searching a page, checking what a search returned, and deciding what to do next.

The authors investigate combining reasoning and action within one continuing language-model interaction. Their tasks include question answering, checking claims, and acting in simulated household and shopping environments.

## The key idea, in plain words

Alternate thoughts, actions, and observations. A thought describes what information or subgoal is needed. An action calls an external operation. An observation is the actual result returned by that operation. The model reads the result before deciding its next step.

An agent here means a language model wrapped in a program that executes its chosen actions. The model does not search Wikipedia merely by printing a search command: a host program must carry it out and return the result.

## The method, step by step

Provide worked interaction examples in the prompt. Each shows reasoning text and actions appropriate to the task. The model then produces a thought or an action for the new problem. The host recognizes an action, executes it, and appends an observation. Repeat until the model finishes or the interaction budget is exhausted.

For question answering, actions include searching Wikipedia, looking up text within a page, and submitting a final answer. For a household task, actions can inspect locations or move objects. Action vocabularies and observations depend on the environment.

Section 2 expands an environment's action space to include language thoughts. A compact view of that formulation is:

\[
\hat{\mathcal A}=\mathcal A\cup\mathcal L,\qquad
\hat a_t\sim\pi_\theta(\cdot\mid c_t),\qquad
c_{t+1}=[c_t,\hat a_t,o_{t+1}].
\]

- \(\mathcal A\): external actions available in the environment.
- \(\mathcal L\): language thoughts that can be added to the interaction context.
- \(\hat{\mathcal A}\): expanded action space; \(\cup\): union of the two sets.
- \(\hat a_t\): chosen thought or external action at interaction step \(t\).
- \(\pi_\theta\): model's generation policy with weights \(\theta\).
- \(c_t\): accumulated context, including the task, demonstrations, and prior interaction.
- \(o_{t+1}\): returned observation for an external action; thoughts do not change the external environment.
- Brackets: append text to context; \(\sim\): sample from the distribution.

The context-update line is an explanatory notation for the loop, not a newly proposed training loss. Thoughts change what the model can condition on; actions can change what it knows or what the environment contains.

For an illustrative small task, suppose a product must cost at most 20 units and be blue. A search returns a blue item costing 24 and a red item costing 18. Neither satisfies both constraints. A useful next thought identifies the unsatisfied conditions, then requests another search. Simply selecting the cheaper item would meet only half the request. These example prices are invented for arithmetic illustration, not paper results.

```python
context = demonstrations + task
for step in range(max_steps):
    thought_or_action = generate_next(model, context)
    context += thought_or_action
    if is_finish(thought_or_action):
        return parse_answer(thought_or_action)
    if is_external_action(thought_or_action):
        observation = execute(parse_action(thought_or_action))
        context += format_observation(observation)
```

This sketch needs parsers and task-specific tools. The model's own statement “the search found X” is not a substitute for a tool-returned observation. The Transformer continues using ordinary attention over the growing text context; no extra \(Q,K,V\) module performs the external action.

## What they showed (numbers)

The layout extraction garbles some table cells, but Section 4 explicitly states the Table 3 headline values. On ALFWorld, a simulated household-task benchmark, the **best ReAct trial succeeds on 71%**, versus **45% for the best Act trial** and **37% for BUTLER**, an imitation-learning baseline. Act removes thoughts but retains actions. These are best-trial comparisons, not an average across all trials.

The same paragraph states that the worst ReAct trial is 48%, still above the best Act trial. Across six controlled trials, the relative gain over Act ranges from 33% to 90%, averaging 62%. Relative gains are not percentage-point differences.

For WebShop, Section 4 reports a **10 percentage-point** improvement over the prior best success rate, matching the abstract's stated absolute gain. The prose supplies these numbers clearly, so no table cells are guessed.

The most useful ablation compares flexible reasoning with an Inner-Monologue-style prompt that mainly reports external status. ReAct's overall success is **71 versus 53**. Goal decomposition and decisions about where to search matter beyond merely restating observations. Question-answering comparisons also show that retrieval has failure modes; ReAct is not uniformly superior to every reasoning baseline.

## Why it matters and what came after

[Chain-of-thought prompting](wei_chain_of_thought_2201.11903.md) supplies the reasoning-only predecessor. [RAG](lewis_rag_2005.11401.md) combines retrieval with generation through a different architecture and training objective. [Toolformer](schick_toolformer_2302.04761.md) trains API-call behavior from automatically filtered examples.

These papers offer distinct ways to bring outside information into generation. An iterative ReAct interaction can revise its next action after feedback; the original RAG formulation marginalizes retrieved passages during answer generation.

## Where it shows up in this tutorial

There is no dedicated ReAct implementation or named citation in the tutorial search. It belongs after [Chapter 24](../../tutorial/24_post_training.md), extending the generated-policy view to actions and observations. `code/16_post_training.py` provides generation and scoring machinery, but no ReAct environment loop. Chapter 12.12 supplies the assistant context.

## How to read the paper

Read Figure 1, Section 2, one Wikipedia interaction, and Section 4's results. Then compare Tables 3–4 and the Act and ReAct-IM ablations. Leave long prompt appendices until you implement a parser. By hand, trace one thought–action–observation cycle and mark which facts came from the tool.

## Common misreadings

ReAct is not simply “write a longer explanation.” Tool execution belongs to the surrounding program. Visible thoughts can be wrong, and retrieved evidence can be irrelevant. Best-trial success rates should not be described as typical or guaranteed performance.

## ✅ Check yourself (3 questions, answers in italics)

1. Who executes a printed search action? *The host program, using the specified tool.*
2. What distinguishes a thought from an observation? *A thought is model-generated; an observation comes from the environment.*
3. What does the Act ablation remove? *Reasoning text, while retaining actions and their observations.*
