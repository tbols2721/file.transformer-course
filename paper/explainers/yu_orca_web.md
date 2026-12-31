# Orca: A Distributed Serving System for Transformer-Based Generative Models
**Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun, 2022** · OSDI 2022 · `paper/05_efficiency_and_systems/yu_orca_web.pdf`
**Read this when you reach:** Chapter 22 (keep a serving batch useful as requests arrive and finish) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

A generative model runs many iterations for one request. Different requests finish after different numbers of output tokens. A serving system that chooses a batch once and runs it until every request finishes makes short requests wait and blocks new arrivals behind long ones.

This is a scheduling problem, not primarily a model-quality problem. Scheduling chooses which ready requests get hardware time next. Throughput counts completed work per unit time; latency measures each request's wait and processing time. Improving one without making the other unacceptable requires thinking about arrivals, output lengths, and cache capacity together.

## The key idea, in plain words

Choose the batch again after each generation iteration. Finished requests leave immediately; waiting requests can enter the next iteration. This is iteration-level scheduling, often called continuous batching in the tutorial.

The execution engine must support this flexibility. Requests can be at different token positions and have different history lengths. Orca uses selective batching: combine operations that naturally share shapes, while handling each request's attention history separately. The shared weight matrices can then serve many ready tokens during the same round of parameter loading.

## The method, step by step

The key mathematical observation is that tokenwise linear layers can batch across requests:
\[
\begin{bmatrix}x_1^\top\\x_2^\top\\\vdots\\x_B^\top\end{bmatrix}W
=
\begin{bmatrix}x_1^\top W\\x_2^\top W\\\vdots\\x_B^\top W\end{bmatrix}.
\]

- \(x_i\): current token representation from request \(i\).
- \(B\): number of ready token rows selected for this execution.
- \(W\): shared learned linear weight matrix.
- \(\top\): transpose; stacking puts vectors into matrix rows.

This is an explanatory rendering of selective batching, rather than a numbered theorem from the paper. The rows need the same feature width, but their requests need not have the same sequence length. Attention differs because each row accesses its own key/value history. Keep those histories separate and combine the tokenwise projection and feed-forward operations.

A **toy schedule** starts with requests A and B. A needs one more output token; B needs three. Request C arrives and needs two. After the first iteration, A can finish and C can enter; the second iteration serves B and C. The third finishes both. A fixed batch would leave C waiting until B completes before serving C. This illustrates wasted opportunities, not a measured paper result.

A conceptual scheduler looks like:

```python
while active or waiting:
    active = remove_finished(active)
    active = admit_while_memory_fits(active, waiting)
    next_tokens = run_one_iteration(active)
    update_requests(active, next_tokens)
```

The helper names describe policy, not Orca's exact source code. Admission must account for key/value-cache slots and maximum batch size. The paper's actual scheduler also manages distributed worker availability and request ordering.

Orca combines intra-layer parallelism, splitting tensor computation within a layer, and inter-layer parallelism, placing different layers on different devices. The scheduler sends control information describing which requests to execute. Distinguish those small CPU-facing control messages from the large GPU tensors that flow between workers. Reducing control overhead matters when every output token requires another scheduling decision.

The model's autoregressive dependence remains intact: each request still uses its own earlier output. Continuous batching changes which independent requests share an iteration, not the token order inside one request.

## What they showed (numbers)

The main throughput/latency evidence is Figure 10; Table 1 lists model configurations. Section 6 reports a GPT-3-175B comparison at median normalized latency 190 ms: FasterTransformer completes 0.185 requests/s and Orca 6.81 requests/s, a 36.9× improvement. Normalized latency divides request latency by generated-token count. It is not the total latency of every answer.

The synthesized trace draws input lengths from 32–512 and maximum generated lengths from 1–128. Variable lengths are central to the scheduling benefit, so the headline must retain that workload context.

The important isolation study is Figure 9: it compares execution engines without the scheduling component. Figure 10 then measures the complete serving system. These are not a neat on/off ablation of every mechanism, but they help separate engine batching from request scheduling. The paper notes an exception for the 101B model at low load and cautions that arbitrarily increasing batch size can hurt latency.

## Why it matters and what came after

[PagedAttention](kwon_vllm_pagedattention_2309.06180.md) addresses cache waste that still limits batch admission. [Pope's inference analysis](pope_efficiently_scaling_inference_2211.05102.md) explains weight reuse and distributed layouts. [GPipe](huang_gpipe_1811.06965.md) teaches pipeline parallelism in training, a related but different scheduling problem.

The follow-on lesson is that efficient kernels need an interface flexible enough to accept useful work. A fast engine with an inflexible request-level API can still leave the server underused.

## Where it shows up in this tutorial

[Chapter 22.11](../../tutorial/22_scaling_and_systems.md#2211-inference-systems) introduces continuous batching by naming Orca. `code/nvidia/bench_inference.py`, used in Chapter 32.12, measures fixed-batch generation and is a useful baseline, but it does not implement arrival-driven Orca scheduling. Chapter 33 discusses serving frameworks that expose these production capabilities.

## How to read the paper

Read Figure 1 and Section 3's two design ideas first. Then read Figures 9–10, checking whether a curve measures the engine or the whole service. Skip detailed distributed-controller code initially. Draw a timeline for three requests of different lengths and mark the earliest possible admission of each.

## Common misreadings

Continuous batching does not parallelize dependent tokens of one answer. It need not pad every history to the longest request. The 36.9× result is a specific workload and latency comparison, not a universal single-request speedup. Orca's paper is about serving, not the later unrelated language model sharing its name.

## ✅ Check yourself (3 questions, answers in italics)

1. When can a new request join? *At an iteration boundary when policy and resources permit.*
2. Why batch linear layers selectively? *Their current token rows share feature shapes despite different histories.*
3. What stays sequential? *The dependent generated tokens within each request.*
