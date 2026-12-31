# GLaM: Efficient Scaling of Language Models with Mixture-of-Experts
**Nan Du, Yanping Huang, Andrew M. Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, and colleagues, 2021** · arXiv 2112.06905 · `paper/08_mixture_of_experts/du_glam_2112.06905.pdf`
**Read this when you reach:** Chapter 22 (separating parameter capacity, arithmetic, and energy) · **Difficulty:** 3/5 · **Time:** ~9 min

Version note: the supplied PDF is the 2022 revision of the 2021 preprint.

## The problem (what was broken before)

Large language models can improve when given more parameters and training data. But in a **dense** model, the same layers run for every token, so expanding capacity also expands arithmetic and training cost. The authors investigate whether a large sparse model can offer better language-task performance at lower active computation.

Their focus is **in-context learning**: place instructions or demonstrations inside the input and obtain an answer without updating model weights. **Zero-shot** uses no worked demonstrations; **one-shot** uses one; **few-shot** uses several. These are evaluation settings, not separate training algorithms.

## The key idea, in plain words

Use a decoder-only Transformer with alternating ordinary and mixture-of-experts layers. Each expert layer has many FFNs, but each token uses only two. The stored model can therefore be much larger than the part activated for a token.

GLaM also uses a filtered data mixture. That matters when interpreting its comparison with GPT-3: architecture, training data, hardware, and other choices differ. The paper supports a complete-system result, not the claim that routing alone explains every improvement.

## The method, step by step

First, build a causal decoder, meaning attention can access only earlier positions and the current position. Train it on next-token prediction. This is the familiar cross-entropy setup from the tutorial.

Second, replace alternating feed-forward layers with expert banks. A router converts each token representation into expert scores and chooses two experts. The paper describes their combination as a weighted average. The following selected-probability normalization is a teaching interpretation of that description (my inference); the report does not spell out this exact equation:

\[
y=\sum_{i\in\mathcal T(x)}g_i(x)E_i(x),\qquad
g_i(x)=\frac{p_i(x)}{\sum_{j\in\mathcal T(x)}p_j(x)}.
\]

- \(x\): the token vector entering the expert layer.
- \(y\): its output vector.
- \(E_i\): expert FFN \(i\), with independent weights.
- \(p_i(x)\): router softmax probability for expert \(i\).
- \(\mathcal T(x)\): the selected pair of expert indices.
- \(g_i(x)\): combination weight after normalization over that pair.
- \(i,j\): expert indices; the displayed notation restates the paper's prose rather than copying a numbered equation.

For a constructed example, router probabilities are (0.5, 0.3, 0.15, 0.05). Selecting the first two gives weights 0.625 and 0.375. If their outputs are (4, 0) and (0, 8), the mixture returns (2.5, 3). The other experts are not evaluated. The choice depends on the hidden representation at that layer, so a later layer may send the same token to different experts.

Third, train the gate along with the experts and shared layers. The paper adds an auxiliary balancing loss to encourage even expert use. An **auxiliary loss** is an extra penalty alongside the language-model objective. This helps avoid a few experts receiving most of the batch and becoming computational bottlenecks.

Fourth, distribute the computation. **Expert parallelism** places different experts on different devices. **Model parallelism** can also split an individual large expert or shared tensor across devices. GLaM's largest experts do not fit the assumption that every expert must reside entirely on one accelerator.

The parameter distinction can be summarized as a bookkeeping relation:

\[
P_{\text{total}}=P_{\text{shared}}+E P_{\text{expert}},\qquad
P_{\text{active}}\approx P_{\text{shared}}+2P_{\text{expert}}.
\]

- \(P_{\text{total}}\): all stored model parameters.
- \(P_{\text{active}}\): parameters activated for one token.
- \(P_{\text{shared}}\): non-expert weights, including attention and router weights for this accounting.
- \(E\): experts per replaced layer.
- \(P_{\text{expert}}\): one expert's parameter count summed across corresponding expert layers.
- The approximation omits implementation-specific accounting; it is an explanatory relation, not the paper's numbered formula.

In Table 4, \(M\) maps to tutorial \(d_{\text{model}}\), \(H\) to expert hidden width \(d_{\text{ff}}\), \(n_{\text{heads}}\) to \(h\), and \(d_{\text{head}}\) to \(d_k\). Attention still constructs \(Q,K,V\); routing selects FFNs rather than attention heads.

## What they showed (numbers)

The largest model has 1.2 trillion total parameters and 96.6 billion activated parameters, as reported in Table 4. Table 1 summarizes comparison with GPT-3:

| Metric | GPT-3 | GLaM |
|---|---:|---:|
| Inference FLOPs per token, billions | 350 | 180 |
| Training energy, MWh | 1287 | 456 |
| Average zero-shot score | 56.9 | 62.7 |
| Average one-shot score | 61.6 | 65.5 |
| Average few-shot score | 65.2 | 68.1 |

**FLOPs** count floating-point arithmetic operations. **MWh**, megawatt-hours, measures energy, not parameter count or elapsed time. The table reports 48.6% fewer inference FLOPs and 64.6% less training energy. Those are the paper's estimates for these systems, not a prediction for your hardware.

The evaluation covers 29 tasks, split into language-understanding and language-generation groups. Task averages do not mean GLaM wins every individual benchmark.

The ablation that matters most for interpretation is Section 6.2's data-quality comparison. At the 1.7B/64E scale, the authors replace filtered webpages with unfiltered webpages while keeping mixture proportions and training hyperparameters fixed. Figure 3(c)–(d) shows that filtering helps downstream performance. No exact figure coordinate is quoted here because extracted plot labels do not provide a reliable numeric difference. This makes data quality part of the explanation, alongside sparsity.

## Why it matters and what came after

[GShard](lepikhin_gshard_2006.16668.md) establishes sparse distributed Transformers; [Switch](fedus_switch_transformers_2101.03961.md) explores top-one routing. GLaM demonstrates large decoder-language-model results with two experts per token. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) later offers open weights with a related sparse FFN structure. For the dense model being compared, consult [GPT-3](brown_gpt3_2005.14165.md).

## Where it shows up in this tutorial

The existing chapters do not name GLaM. It belongs after Chapter 12.10 and alongside [Chapter 22.5, Compute](../../tutorial/22_scaling_and_systems.md#225-compute-flops-per-token-mfu-and-how-long-will-this-take), with Chapter 22.10 supplying expert parallelism. `ffn_flops_per_token` and `count_params` in `code/19_moe_rag_agents.py` illustrate the active-versus-total distinction. That script's timeline includes GLaM, but its planned Chapter 35 Markdown file is absent.

## How to read the paper

Start with Table 1, the architecture description, and Table 4. Then read Section 6.2 before attributing gains to architecture. Consult the per-task appendix when an aggregate score seems surprising. Skip the full training-system details initially. Normalize the selected pair of probabilities in the worked example by hand.

## Common misreadings

The trillion-parameter number is not the activated parameter count. Less energy does not necessarily mean the same fraction less wall-clock time. Two experts per token does not mean the whole model contains two experts. Finally, the GPT-3 comparison does not isolate MoE while holding data and hardware constant.

## ✅ Check yourself (3 questions, answers in italics)

1. What stays fixed when expert count grows at fixed routing count? *The number of evaluated experts per token, though overhead can still change.*
2. Why report energy separately from FLOPs? *Energy also depends on hardware and execution efficiency.*
3. What does the data ablation warn against? *Attributing all downstream improvements to expert routing.*
