# Chapter 35: After the paper II: reasoning, agents, retrieval, and mixture-of-experts

> **Level:** 301–401. Assumes Chapters 11 (Hugging Face, prompting), 12 (the modern recipe; §12.10 named MoE in one paragraph), 19 (the lab GPT whose FFN we replace), 22 (FLOPs, MFU, expert parallelism in §22.10) and 24 (SFT, RLHF, GRPO, verifiable rewards).
> **Goal:** Understand the four lines of work that turned next-token predictors into the systems of 2023–2025, and implement the core of each at small scale: a mixture-of-experts layer with routing and load balancing (and sparse upcycling from a dense checkpoint); a retrieval-augmented generation pipeline over this tutorial's own paper library; chain-of-thought, self-consistency and a ReAct agent with tools; and RL with verifiable rewards on a task where the model learns to "show its work". Then read three big-picture papers (PaLM, phi-1, the Platonic Representation Hypothesis) and Qwen3 with the vocabulary to judge them.
> **Code:** `code/19_moe_rag_agents.py` (every number and figure below; 452 s on 4 CPU threads once the retrieval index is cached, about 5 minutes more the first time; `--quick` for a shorter smoke run; `--stage {moe,upcycle,rag,react,r1,platonic,timeline,all}`) and `code/test_moe_rag_agents.py`. · notebook: [notebooks/nb35_reasoning_agents_rag_moe.ipynb](../notebooks/nb35_reasoning_agents_rag_moe.ipynb)

---

## 35.1 Four lines of work, one timeline

Chapter 12 ended in 2023 with the "modern recipe" and one paragraph each on mixture-of-experts and assistant training. This chapter is about what the 2020–2025 papers in `paper/` did on top of that recipe. They fall on four lines:

![timeline](figures/after_paper_timeline.png)

| Line | Problem it attacks | What it changed about how we train or use models | Key papers (file in `paper/`) |
|---|---|---|---|
| **Mixture-of-experts** | parameters cost compute: a bigger FFN means more FLOPs per token | the FFN becomes $E$ experts and a router; parameters grow $E$-fold, FLOPs per token do not; a balancing loss (or a bias) keeps experts busy; experts are sharded across devices (§22.10) | `shazeer_sparsely_gated_moe`, `lepikhin_gshard`, `fedus_switch_transformers`, `du_glam`, `komatsuzaki_sparse_upcycling`, `jiang_mixtral_of_experts`, `deepseek_v3` |
| **Retrieval** | parametric memory is fixed at training time, lossy and unattributable | prepend retrieved passages to the prompt; the "memory" becomes an index you can inspect, swap and cite | `lewis_rag` |
| **Prompting and acting** | the model answers in one breath and cannot act | ask for intermediate steps; sample and vote; interleave thoughts with tool calls; teach the model to insert calls | `wei_chain_of_thought`, `yao_react`, `schick_toolformer` |
| **RL for reasoning** | long step-by-step solutions are hard to supervise | reinforce whole responses against a checker (GRPO, Chapter 24.8); length and self-checking emerge; distil the result into small models; let the user switch "thinking" on and off | `shao_deepseekmath_grpo`, `guo_deepseek_r1`, `yang_qwen3_technical_report` |

Three further papers are not a line but a lens: PaLM (how a 540B dense run is orchestrated), *Textbooks Are All You Need* (data quality against scale) and *The Platonic Representation Hypothesis* (why different models end up with similar representations). They close the chapter.

Everything measured here runs on a CPU in minutes, so the measurements are about mechanisms, not about reproducing frontier numbers. Where a paper's result depends on scale, the chapter says so and quotes the paper.

---

### 🧠 Think: the question behind this chapter

Does balancing expert traffic also improve language modeling? Fedus, Zoph and Shazeer addressed conditional computation and routing stability in [Switch Transformers](../paper/explainers/fedus_switch_transformers_2101.03961.md). The tempting prior is that using more experts must improve quality. The chapter separates active capacity, traffic distribution and validation loss; your experiment asks whether their improvements actually coincide at this small training budget. Traffic distribution is also a systems quantity: when experts live on different devices (Chapter 22.10's expert parallelism), the largest share of tokens any one expert receives is the load on the busiest device; a share of 0.25 with four experts is perfect balance, and 0.5 means one device does twice its fair share.

Prediction: ____ (write it in your log before continuing): with the Switch balance loss (coefficient 0.01) versus none, over three paired seeds, (a) the mean paired change in validation loss = ___ nats (sign and size); (b) the number of seeds, out of three, in which the balanced model's largest routed share falls below 0.5 = ___.

## 35.2 Mixture-of-experts: the FFN as a memory you can enlarge for free

### Simple version
Chapter 8.11 read the feed-forward network as a key–value memory: $W_1$'s rows are keys that a token's vector is matched against, $W_2$'s columns are values that get added to the residual stream. A bigger FFN is a bigger memory, but every token pays for the whole memory: the FFN is $\frac{2}{3}$ of the matmul FLOPs of a block (Chapter 8.14).

A mixture-of-experts (MoE) layer keeps $E$ separate FFNs ("experts") and a tiny **router** that looks at each token and sends it to one or two of them. Each token still pays for one or two FFNs; the layer as a whole holds $E$ of them. Memory grows $E$-fold, compute per token does not. [Shazeer et al. (2017)](https://arxiv.org/abs/1701.06538) put it as "conditional computation, where parts of the network are active on a per-example basis" and reported "greater than 1000x improvements in model capacity with only minor losses in computational efficiency" (`paper/08_mixture_of_experts/shazeer_sparsely_gated_moe_1701.06538.pdf`, abstract, p. 1), with experts between LSTM layers; GShard, Switch and everything after put them in the Transformer's FFN slot.

### Formal version
For a token $x \in \mathbb{R}^{d}$ and experts $\text{FFN}_1,\dots,\text{FFN}_E$:
$$\ell = x W_g \in \mathbb{R}^{E},\qquad p = \text{softmax}(\ell),\qquad y = \sum_{i \in \text{TopK}(\ell)} g_i\,\text{FFN}_i(x).$$
$W_g \in \mathbb{R}^{d\times E}$ is the router (Shazeer's "softmax gating", eq. 2, p. 4 of the 2017 paper: $G_\sigma(x)=\text{Softmax}(x\cdot W_g)$). Two conventions for the weights $g_i$ are in use:

- **Top-1, Switch style** ([Fedus, Zoph and Shazeer 2021](https://arxiv.org/abs/2101.03961)): one expert, $g_{i^*} = p_{i^*}$. The output is scaled by the router's probability so that the router receives a gradient.
- **Top-$k$, Mixtral style** ([Jiang et al. 2024](https://arxiv.org/abs/2401.04088)): $g = \text{Softmax}(\text{TopK}(\ell))$, a softmax over the $k$ selected logits only, so the $k$ weights sum to 1 (`paper/08_mixture_of_experts/jiang_mixtral_of_experts_2401.04088.pdf`, §2.1, p. 2: "$G(x) := \text{Softmax}(\text{TopK}(x \cdot W_g))$", with $(\text{TopK}(\ell))_i = -\infty$ outside the top $k$).

Experts whose weight is zero are **not computed**: that is the whole point, and it is why the forward pass is a gather, a per-expert matmul and a scatter-add rather than one big matmul.

### Worked example (from `worked_examples()`)
One token, $E=4$, router logits $xW_g = [1.0, 0.2, -0.5, 0.3]$:

```
p = softmax        = [0.461, 0.2072, 0.1029, 0.2289]  (sum 1.0000)
top-1 (Switch): expert 0, gate = p_max = 0.4610; output = 0.4610 * FFN_0(x)
top-2 (Mixtral): experts [0, 3], weights softmax([1.0, 0.3]) = [0.6682, 0.3318] (sum 1.0000); the other two experts are not computed
```

Check the top-2 weights by hand: $e^{1.0}/(e^{1.0}+e^{0.3}) = 2.718/(2.718+1.350) = 0.668$.

### The implementation: a drop-in for the lab GPT's `SwiGLU`
`MoEFFN` in `code/19_moe_rag_agents.py` has the same signature as the Chapter 19 `SwiGLU` from the block's point of view (`(B, T, d) -> (B, T, d)`), so `block.ffn = MoEFFN(...)` is the only change to the model. The forward pass:

```python
def forward(self, x):
    B, T, D = x.shape
    h = x.reshape(-1, D)                                          # (N, D), N = B*T tokens
    logits, probs, idx, w = self.route(h)                         # (N, E), (N, E), (N, k), (N, k)
    out = torch.zeros_like(h)                                     # (N, D)
    for e, expert in enumerate(self.experts):
        rows, slot = (idx == e).nonzero(as_tuple=True)            # which tokens chose e, and as which choice
        if rows.numel() == 0:
            continue
        if cap is not None and rows.numel() > cap:                # capacity: token dropping, in batch order
            rows, slot = rows[:cap], slot[:cap]
        out.index_add_(0, rows, w[rows, slot][:, None] * expert(h[rows]))   # (n_e, D) scaled outputs
    for expert in self.shared:
        out = out + expert(h)                                     # shared experts (DeepSeek-V3): every token
    ...                                                           # statistics and auxiliary losses, §35.3
    return out.view(B, T, D)
```

`route()` implements both weight conventions: `w = probs.gather(-1, idx)` for $k=1$ and `logits.gather(-1, idx).softmax(-1)` for $k\ge2$. `test_moe_with_one_expert_equals_dense` checks that with $E=1$ the layer *is* the SwiGLU (the softmax over one logit is exactly 1), and `test_topk_routing_selects_k_experts_and_weights_sum_to_one` checks the two conventions.

### Why compute per token stays constant
Count parameters a token *uses*. With $d=128$, $d_\text{ff}=352$ (the lab GPT), one SwiGLU has $3\cdot128\cdot352 = 135{,}168$ parameters. Four experts of that size plus a $128\times4$ router hold $540{,}672 + 512$ parameters per layer, but a top-1 token touches $135{,}168 + 512$ of them. The script's `count_params(model, active=True)` subtracts the $(E-k)$ unused experts per layer, and `ffn_flops_per_token` counts $2\times$ the active FFN weights (one multiply-add per weight, Chapter 8.14):

```
model                                                          total    active FFN FLOPs/tok
dense (d_ff=352)                                             750,592   750,592     1,081,344
MoE E=4 top-1, d_ff=352  [= active]                        2,374,656   752,640     1,085,440
MoE E=4 top-2, d_ff=176  [= active]                        1,293,312   752,640     1,085,440
MoE E=4 top-1, d_ff=88   [= total]                           752,640   347,136       274,432
MoE E=4 top-2, d_ff=88   [= total]                           752,640   482,304       544,768
```

The first MoE has 3.2× the parameters of the dense model and the same FLOPs per token (the extra 2,048 active parameters are the four routers). This is what "47B parameters, 13B active" means for Mixtral (`jiang_mixtral_of_experts`, abstract, p. 1) and "671B total parameters with 37B activated for each token" for [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (`paper/08_mixture_of_experts/deepseek_v3_2412.19437.pdf`, abstract, p. 1). Two honest footnotes: the gather/scatter and the per-expert loop have real overhead (our top-1 MoE run took 16 s against 14 s for the dense one despite equal FLOPs, because four small matmuls and a gather/scatter replace one big matmul), and at serving time the *memory* cost is the total, not the active, count: Mixtral's authors note that "the memory costs for serving Mixtral are proportional to its sparse parameter count, 47B" (p. 4).

---

## 35.3 Load balancing: why routers collapse, and three fixes

### The problem
Nothing in the router's gradient asks it to use every expert. The gradient flows through $g_{i^*}=p_{i^*}$: an expert that happens to be slightly better at the start gets more tokens, gets more gradient, gets better, gets more tokens. Shazeer et al. called this the "self-reinforcing" tendency toward "the same few experts" (p. 5); DeepSeek-V3 calls it "routing collapse" (p. 9). With expert parallelism (§22.10) collapse is also a systems failure: one device does all the work. That is why this chapter measures routing with a systems number, `max frac` below, the largest share of tokens any expert receives: it is the busiest device's load.

### Fix 1: the Switch auxiliary loss, derived
Switch Transformers (`paper/08_mixture_of_experts/fedus_switch_transformers_2101.03961.pdf`, §2.2, p. 7, eqs. 4–6) add, per MoE layer, for $N$ experts and a batch of $T$ tokens,
$$\mathcal{L}_\text{aux} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i, \qquad f_i = \frac{1}{T}\sum_{x} \mathbf{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T}\sum_{x} p_i(x).$$
$f_i$ is the fraction of tokens dispatched to expert $i$ (an argmax: not differentiable), $P_i$ the average router probability of expert $i$ (differentiable). The paper says the loss "is minimized under a uniform distribution" and that the factor $N$ keeps it "constant as the number of experts varies since under uniform routing $\sum_i f_i P_i = \sum_i \frac1N\cdot\frac1N = \frac1N$" (p. 8); $\alpha = 10^{-2}$ "balanced load quickly without interfering with training loss" (p. 8).

*Why uniform is the minimum.* Only $P$ carries gradient, and $\partial\mathcal{L}_\text{aux}/\partial P_i = \alpha N f_i$: the router's probability of expert $i$ is pushed down in proportion to how many tokens $i$ already receives, and since $P$ is a mean of softmaxes, pushing the popular experts down pushes the others up. At a fixed point the pushes are equal, which is $f$ uniform. For the value: a trained router is nearly one-hot per token, so $P \approx f$ and
$$N \sum_i f_i^2 = N\Big(\tfrac1N + \sum_i (f_i - \tfrac1N)^2\Big) = 1 + N\,\|f - \mathbf{u}\|^2 \ \ge\ 1,$$
with equality exactly at the uniform vector $\mathbf{u}$ (expand $\sum_i (f_i-\frac1N)^2 = \sum f_i^2 - \frac2N\sum f_i + \frac1N = \sum f_i^2 - \frac1N$). So for confident routers the loss is $\alpha$ times "1 plus $N$ times the squared imbalance". The script's examples with $\alpha = 1$:

```
uniform first choices, uniform P   f = [0.25, 0.25, 0.25, 0.25]  P = [0.25, 0.25, 0.25, 0.25]  E*sum f_i P_i = 1.0000
all four tokens to expert 0        f = [1.0, 0.0, 0.0, 0.0]  P = [0.711, 0.096, 0.096, 0.096]  E*sum f_i P_i = 2.8449
confident, 3 of 4 to expert 0      f = [0.75, 0.25, 0.0, 0.0]  P = [0.745, 0.25, 0.002, 0.002]  E*sum f_i P_i = 2.4852
```

Check the last row: $1 + 4\,(0.5^2 + 0 + 0.25^2 + 0.25^2) = 1 + 4\cdot 0.375 = 2.5$, close to 2.4852 (the router is not perfectly one-hot). One caveat the paper does not state: for an *unconfident* router $P$ can put mass on experts that $f$ never selects, and then $N\sum f_iP_i$ can dip below 1 (take $f=(0.6,0.4,0)$ with every token's probability split between its chosen expert and the unused third one). The loss is not a strict lower bound of 1 for all $(f,P)$ (uniform $f$ gives exactly 1 for any $P$, so this unconfident pair scores lower); it is minimized at uniform $f$ for confident routers ($P\approx f$), the regime training pushes toward, and `test_balance_loss_is_one_under_uniform_routing_and_larger_when_collapsed` checks the uniform value, the collapsed value $N\max p$, and twenty confident random routers.

### Fix 2: expert capacity and token dropping
Each expert gets a fixed buffer per batch (Switch eq. 3, p. 7):
$$\text{expert capacity} = \frac{\text{tokens per batch}}{\text{number of experts}} \times \text{capacity factor}.$$
"If too many tokens are routed to an expert (referred to later as dropped tokens), computation is skipped and the token representation is passed directly to the next layer through the residual connection" (p. 7). [GShard](https://arxiv.org/abs/2006.16668) introduced the mechanism (`paper/08_mixture_of_experts/lepikhin_gshard_2006.16668.pdf`, §2.2, p. 6: an overflowed token's gate "degenerates into a zero vector"). Our `capacity_factor` argument does the same: `cap = ceil(capacity_factor * N*k/E)`, extra tokens' outputs stay zero. With 64 tokens, 4 experts and factor 1.25 the capacity is 20; an expert that receives 24 drops 4 (`worked_examples()`). Switch's Table 1 (p. 9) shows the trade: at capacity factor 1.0 Switch-Base ran at 1000 examples/s against 860 at 2.0, with quality $-1.561$ vs $-1.554$ negative log-perplexity. Fixed buffers matter on TPUs/GPUs because shapes must be static; our CPU loop has no such need and defaults to no capacity limit, so no token is ever dropped in the measurements below.

### Fix 3: a router z-loss (ST-MoE)
Zoph et al. ([2022, *ST-MoE*](https://arxiv.org/abs/2202.08906), eq. 5; not in `paper/`) add $z\text{-loss} = \frac1T\sum_x \big(\log\sum_i e^{\ell_i(x)}\big)^2$, which keeps the router logits small and the softmax away from saturation; Switch already found that the router's softmax needs float32 ("selective precision", p. 9–10). `MoEFFN(z_alpha=...)` implements it; we did not need it at this scale **(described, not measured)**.

### Fix 4: auxiliary-loss-free balancing (DeepSeek-V3)
DeepSeek-V3's complaint is that "too large an auxiliary loss will impair the model performance" (p. 9). Its alternative (§2.1.2, eq. 16, p. 9): a per-expert bias $b_i$ that is added to the affinity scores *only for the top-$k$ decision*, never to the weights, and updated outside the gradient: "At the end of each step, we will decrease the bias term by $\gamma$ if its corresponding expert is overloaded, and increase it by $\gamma$ if its corresponding expert is underloaded." A small sequence-wise balance loss (eq. 17–20) remains as a backstop. `MoEFFN.update_bias(gamma)` does exactly this with `bias -= gamma * sign(fraction - 1/E)`, and `route()` adds the bias to the logits before `topk` but takes the weights from the unbiased probabilities.

### Shared and fine-grained experts
DeepSeek-V3's FFN output (eq. 12, p. 8) is $h'_t = u_t + \sum_{i=1}^{N_s}\text{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\text{FFN}^{(r)}_i(u_t)$: $N_s$ **shared** experts that every token passes through plus $N_r$ **routed** ones, with the routed gates computed by a sigmoid affinity normalized over the selected experts (eqs. 13–15). The configuration (§4.2, p. 22): "1 shared expert and 256 routed experts, where the intermediate hidden dimension of each expert is 2048. Among the routed experts, 8 experts will be activated for each token", each token sent "to at most 4 nodes". That is the fine-grained idea: many small experts and $k=8$ give $\binom{256}{8}$ combinations where Mixtral's 8-choose-2 gives 28. `MoEFFN(n_shared=...)` has the shared slot; the measurements below use $N_s=0$.

---

## 35.4 Measured: dense vs MoE at equal active and equal total parameters

The lab GPT ($d=128$, 4 layers, 4 heads, 2 KV heads, $d_\text{ff}=352$; 750,592 parameters with the 95-character vocabulary) is trained for 300 steps of $32\times64$ characters on 3M characters of the `paper/` library's text (pdftotext of the 113 PDFs, ASCII only; see §35.7 for the extraction), 614,400 tokens, less than one epoch. The single 2017 paper is too small for this experiment: 300 steps is 17 epochs of its 36k tokens and every model overfits (in a development run on it, the dense model's validation loss *rose* from 2.34 to 2.62 when training continued). The batches come from the script's own `get_batch`, which draws window starts from 0 to (text length) $-\,T-2$, the range these numbers were recorded with; Chapter 19's `train_gpt.get_batch` later added the last legal start, and that one extra start would change every seeded batch and so every number in §35.4, §35.6 and the experiment below. Seven runs, same seed, same batches:

```
   model                                                          total    active FFN FLOPs/tok    val max frac  wall
   dense (d_ff=352)                                             750,592   750,592     1,081,344  1.968      nan   14s
   MoE E=4 top-1, d_ff=352  [= active]                        2,374,656   752,640     1,085,440  2.090     0.35   16s
   MoE E=4 top-2, d_ff=176  [= active]                        1,293,312   752,640     1,085,440  2.002     0.37   16s
   MoE E=4 top-1, d_ff=88   [= total]                           752,640   347,136       274,432  2.247     0.31   10s
   MoE E=4 top-2, d_ff=88   [= total]                           752,640   482,304       544,768  2.049     0.32   12s
   MoE E=4 top-1, d_ff=352, alpha=0 (no balance loss)         2,374,656   752,640     1,085,440  2.069     0.80   16s
   MoE E=4 top-1, d_ff=352, alpha=0 + bias (aux-loss-free)    2,374,656   752,640     1,085,440  2.076     0.28   16s
```

![dense vs MoE, and routing with and without the balance loss](figures/moe_routing.png)

What to read off:

- **Equal active parameters, 300 steps: the dense model wins** (1.968 against 2.002 for top-2 and 2.090 for top-1). An MoE's extra parameters are only useful once the router has learned to use them and each expert has seen enough tokens; with 614k tokens spread over four experts, each expert saw a quarter of the data the dense FFN saw. This is the regime Switch's Table 1 is *not* about (there, models train for 100k steps on C4), and the sparse-upcycling paper's warning that "sparse models remain data-hungry" (abstract, p. 1) in one line. Top-2 with half-size experts beats top-1 with full-size ones here; Switch's Table 1 compared top-2 and top-1 with equal-size experts (so top-2 cost more FLOPs) and does not test this equal-FLOPs case. The paper's optimistic version of the small-scale question is "the improvements hold even with limited computational resources, using as few as two experts" (p. 4), which our 300-step dense-vs-MoE result does not reproduce.
- **Equal total parameters: the MoE is a smaller model per token and loses accordingly.** The top-1 model with $d_\text{ff}=88$ uses a quarter of the FFN FLOPs and is 0.28 nats worse; top-2 with $d_\text{ff}=88$ (half the FLOPs) is only 0.08 behind the dense model. Holding *total* parameters fixed is the wrong comparison for an MoE; holding *FLOPs* fixed and letting parameters grow is the comparison that motivates it.
- **Without the balance loss, routing collapses.** With $\alpha = 0$, layer 0 sends 80% of its tokens to expert 2 and layer 1 sends 67% to one expert and 0% to another; with $\alpha = 0.01$ no expert in any layer exceeds 37%. The collapse did not cost validation loss at this scale (2.069, slightly *better* than the balanced 2.090: the Switch paper's reason for the small $\alpha$ is exactly that the loss competes with the objective), but in layer 0 two experts receive 2–3% of the tokens and a third 15%, so most of that layer's expert parameters are dead weight, and on a multi-device system they would be idle devices.
- **The DeepSeek-V3 bias balances without a loss term.** With $\alpha = 0$ and $\gamma = 0.01$ bias updates, the maximum share is 0.28 (the most uniform routing of all seven runs) at a validation loss of 2.076, between the collapsed and the loss-balanced runs. The bias changes *which* expert a borderline token goes to without changing the weights multiplied into the output, which is the paper's argument for why it interferes less with the objective (p. 9).
- The right-hand panels of the figure are layers 0–3 of the two $\alpha$ runs: four nearly equal bands against one band that eats a layer.

The routing statistics are the fraction of routed slots each expert received over eight validation batches ("tokens/expert" per layer in the log). `max frac` is the largest share any expert has in any layer: 1/4 = 0.25 is perfect balance, 1.0 is total collapse.

**The question and what this table rules out.** The 🧠 question was whether balancing traffic also improves language modelling. On this run the answer is *no*: the balance loss cut the busiest expert's share from 0.80 to 0.35 while validation loss went from 2.069 to 2.090, slightly worse. That rules out "balanced routing implies better quality" as a rule at this budget. It cannot rule out the opposite at a longer budget, and it is one seed: the 🔬 Do block repeats the comparison over three paired seeds and finds the seeds disagree.

---

## 35.5 The papers at scale

| Paper (file) | Experts / routing | Scale | What it established (cited) |
|---|---|---|---|
| Shazeer et al. 2017, `shazeer_sparsely_gated_moe_1701.06538` | up to 131,072 experts; noisy top-$k$ gating; importance and load losses (§4, Appendix A) | MoE layers of "up to 137 billion parameters" between LSTM layers (p. 8) | conditional computation works at scale; the balancing problem and its soft-constraint fix (p. 5–6) |
| GShard 2020, `lepikhin_gshard_2006.16668` | top-2, expert capacity, random routing of the 2nd expert, auxiliary loss (§2.2, p. 6) | "beyond 600 billion parameters", trained "on 2048 TPU v3 accelerators in 4 days" (abstract) | MoE Transformers for 100-language translation with automatic sharding (expert parallelism, §22.10) |
| Switch 2021, `fedus_switch_transformers_2101.03961` | top-1, capacity factor, eq. 4 loss, selective fp32, scaled-down init (Table 3, p. 10) | "up to trillion parameter models" (abstract) | "up to 7x increases in pre-training speed with the same computational resources" (abstract); Table 1, p. 9: Switch-Base beats T5-Base per step and per hour, and MoE-Base on a speed–quality basis (per step only at capacity factors 1.0 and 1.25; at 2.0 MoE-Base is ahead, −1.547 vs −1.554) |
| GLaM 2021, `du_glam_2112.06905` | 64 experts, top-2 | 1.2T parameters | beats GPT-3 on average over 29 tasks "while using about half the FLOPs per token during inference and consuming about one third the energy for training" (Table 1, p. 1: 180 vs 350 GFLOPs/token, 456 vs 1287 MWh) |
| Sparse upcycling 2022, `komatsuzaki_sparse_upcycling_2212.05055` | experts are copies of the dense MLP, router random (Fig. 1, p. 3) | T5 Base/Large/XL, ViT B/L | upcycled models beat their dense parents "using only ~50% of the initial dense pretraining sunk cost" and beat MoE-from-scratch at "100% of the initial dense pretraining computation budget" (abstract); from-scratch catches up only "after about 120%" (Fig. 4 caption, p. 6) |
| Mixtral 2024, `jiang_mixtral_of_experts_2401.04088` | 8 SwiGLU experts, top-2, $y = \sum_i \text{Softmax}(\text{Top2}(xW_g))_i\cdot\text{SwiGLU}_i(x)$ (p. 3) | 47B total, 13B active, 32k context (abstract) | "outperforms or matches Llama 2 70B and GPT-3.5 across all evaluated benchmarks" (abstract) with "5x lower active parameters" (p. 4); routing is "more aligned with the syntax rather than the domain" (Fig. 8, p. 8) and consecutive tokens often share experts (Table 5, p. 8) |
| DeepSeek-V3 2024, `deepseek_v3_2412.19437` | 1 shared + 256 routed, 8 active, sigmoid gates, bias-based balancing, MTP | 671B total, 37B active, 14.8T tokens (abstract) | "2.788M H800 GPU hours for its full training" (abstract; Table 1, p. 5: $5.576M at $2/hour), FP8 training, no "irrecoverable loss spikes" (abstract) |

Mixtral's routing analysis deserves one more sentence because it answers the question everyone asks ("does expert 3 do biology?"): no. The authors "do not observe obvious patterns in the assignment of experts based on the topic", but find that in code "the indentation tokens are always assigned to the same experts" and that the fraction of consecutive tokens sharing their first-choice expert rises from 14.4%, near the random 12.5%, at the first layer to 23.6% and 25.3% at layers 15 and 31 for Wikipedia text (49.8–62.1% for "first or second choice", against a random 46%; Table 5, p. 8). Experts specialize by *form* and *position in the sequence*, not by subject. With $E=4$ on 3M characters we see the same absence of topic structure (the per-layer fractions above are flat), and nothing more; a specialization study needs a model that has something to specialize in.

[Chapter 57](57_nemotron.md) inspects a real 128-expert hybrid MoE (≈3.2B active of ≈31.6B parameters) and reuses this chapter's retriever and calculator against its local endpoint.

---

## 35.6 Sparse upcycling, measured

[Komatsuzaki et al.](https://arxiv.org/abs/2212.05055)'s recipe (Fig. 1 and §3, p. 3): take a trained dense checkpoint, keep everything, replace each MLP by $E$ *identical copies* of it plus a freshly initialized router, and continue training. The copies break symmetry through the router: different tokens go to different copies, the copies receive different gradients and drift apart. `upcycle(dense, E, k, noise_std)` does this for the lab GPT; with `noise_std=0` and top-2 routing (weights sum to 1) the upcycled model is *the same function* as the dense model, which `test_upcycled_moe_equals_dense_before_noise` checks and the script confirms on a validation batch:

```
upcycled (no noise) vs dense logits, max |diff| = 6.44e-06
```

We then continue the 300-step dense checkpoint in three ways for 300 more steps each, with Gaussian noise of std $10^{-3}$ on the expert copies (the trained FFN weights have std 0.021–0.031, so 3–5% noise):

```
   run                                                               val  wall  routing (layer 0)
   dense, continued 300 steps                                      1.746   13s  -
   upcycled MoE (E=4 top-2 d_ff=352), 300 steps                    1.714   23s  0.27 0.25 0.24 0.24
   MoE from scratch (same config), 300 steps                       1.942   23s  0.23 0.25 0.30 0.22
   MoE from scratch, 600 steps (= dense + upcycle budget)          1.697   47s  0.23 0.25 0.31 0.22
```

Three readings, in the paper's order. (1) **Upcycling beats continuing the dense model** on the same 300 extra steps: 1.714 against 1.746. The copies have diverged enough to be worth their routing (layer 0 is balanced at 0.24–0.27 without any special care, because identical experts give the router no reason to prefer one). (2) **Upcycling beats an MoE from scratch at equal extra steps by a wide margin**: 1.714 against 1.942, which is the abstract's claim that upcycled models "outperform sparse models trained from scratch on 100% of the initial dense pretraining computation budget" (here 300 steps, equal to the extra steps). (3) **Given the whole budget from the start, from-scratch MoE is best**: 600 steps of MoE reach 1.697. The paper's Figure 4 caption (p. 6) says the from-scratch model "only catches up to the language upcycled model after about 120% of the original dense checkpoint computation budget"; in our run the crossover is at or before 200%, and we did not search for the exact point. Upcycling is a way to spend a checkpoint you already have, not a free lunch.

The paper's framing is about *sunk cost*: the dense checkpoint already exists, so the right comparison for "should I upcycle?" is upcycled-for-$S_2$-steps against from-scratch-for-$S_2$-steps (row 2 vs row 3), and the right comparison for "is upcycling the cheapest way to an MoE of this quality?" is against from-scratch with the whole budget (row 4). The paper also reports that reusing the dense optimizer state helped for vision but they "did not, however, see any improvement" for language (§3.1, p. 4), and that it replaced half the MLP layers "based on our ablation in Section 4.2.2 and prevailing conventions" (p. 4); we replace all four, which is what Mixtral-style decoder models do.

---

## 35.7 Retrieval-augmented generation: a memory you can read

### Why parametric memory is not enough
A model's weights hold what it saw during training, compressed and unlabelled (Chapter 16 measured a language model as a compressor). That memory has three problems that no amount of scaling fixes: it stops at the training cut-off, it cannot say *where* a fact came from, and it stores facts the way it stores everything else, by gradient descent, so rare ones are fuzzy. The [RAG paper](https://arxiv.org/abs/2005.11401) (Lewis et al. 2020) states the case in its abstract: pre-trained models' "ability to access and precisely manipulate knowledge is still limited", and "providing provenance for their decisions and updating their world knowledge remain open research problems" (`paper/04_post_training_and_reasoning/lewis_rag_2005.11401.pdf`, p. 1).

### The original design (Lewis et al. 2020)
RAG = a **retriever** $p_\eta(z\mid x)$ over text passages and a **generator** $p_\theta(y\mid x, z)$. The retriever is DPR, a BERT-base bi-encoder with $p_\eta(z\mid x) \propto \exp(d(z)^\top q(x))$ (§2.2, p. 3), over "the December 2018 dump" of Wikipedia split "into disjoint 100-word chunks, to make a total of 21M documents" indexed with FAISS (§3, p. 4); finding the top-$K$ is "a Maximum Inner Product Search (MIPS) problem" (p. 3). The generator is BART-large, "a pre-trained seq2seq transformer with 400M parameters" (p. 3), which simply receives the passage concatenated to the input. Two ways to combine $K$ passages (§2.1, p. 3): **RAG-Sequence** marginalizes over one passage for the whole answer, $p(y\mid x)\approx\sum_{z\in\text{top-}K} p_\eta(z\mid x)\prod_i p_\theta(y_i\mid x,z,y_{<i})$; **RAG-Token** lets every token pick its own, $\prod_i\sum_z p_\eta(z\mid x)\,p_\theta(y_i\mid x,z,y_{<i})$. Only the query encoder and BART are fine-tuned; the document encoder and index stay fixed (p. 4). Results: 44.5 exact match on Natural Questions against 34.5 for the closed-book T5-11B (36.6 with salient span masking, T5-11B+SSM) and 41.5 for DPR's retrieve-and-extract (Table 1, p. 6). Their best demonstration of the point is index hot-swapping (p. 8): with questions of the form "Who is the President of Peru?", the same model "answers 70% correctly using the 2016 index for 2016 world leaders and 68% using the 2018 index for 2018 world leaders", and 12% / 4% with the indices crossed. Knowledge was updated by replacing a file.

### The modern pipeline
Almost nobody fine-tunes the generator today; the marginalization became "put the top-$k$ passages in the prompt":

```
documents ──chunk──▶ passages ──embed──▶ vectors ──index──▶ [vector store]
                                                                  │  top-k by cosine
query ──embed──▶ q ───────────────────────────────────────────────┘
                 │
                 ▼
"Answer using only these passages: [1]... [2]... [3]...  Question: ..." ──▶ LLM ──▶ answer with [citations]
```

Each arrow is a design choice: chunk size and overlap, the embedding model, exact or approximate nearest neighbours, $k$, whether to add a lexical retriever, whether to rerank, and how the prompt is worded. §35.8 builds the simplest version of each and measures what they do.

---

## 35.8 Build it: a retriever over this tutorial's own library

### Corpus and chunks
`extract_library()` runs `pdftotext -layout` on every PDF under `paper/` and caches the text under `~/.cache/tutorial_data/rag_index/text/` (nothing is written into the repository). `chunk_words()` cuts each text into windows of 120 words with an overlap of 24. 120 words rather than the 200–300 "tokens" you will read elsewhere, because the embedder reads at most 256 word pieces and technical PDF text tokenizes at about 1.5 word pieces per word (measured while developing: 200-word chunks exceeded 256 pieces 87% of the time, 120-word chunks 14%):

```
library: 114 PDFs, 113 with text (1,481,415 words), 0 newly extracted, 1 without extractable text: ['jacobs_adaptive_mixtures_local_experts_web']
chunks: 15,457 windows of 120 words (overlap 24); extraction+chunking 0s
embeddings: loaded (15457, 384) from /home/learner/.cache/tutorial_data/rag_index/minilm_index.npz
```

(The 1991 Jacobs et al. PDF is a scan with no text layer; it is the one document the index cannot see. The first build printed `embeddings: (15457, 384) computed in 271s (57 chunks/s); 2200 chunks longer than 256 word pieces were truncated`.)

### Dense embeddings
`MiniLMEmbedder` loads `sentence-transformers/all-MiniLM-L6-v2` (a 6-layer, 384-dimensional BERT distilled for sentence similarity, 22M parameters, about 90 MB; sizes unverified) through plain `transformers`, mean-pools the last hidden states over the non-padding tokens and L2-normalizes, so that cosine similarity is a dot product and the whole search is one matrix–vector product `self.emb @ q` over the $(15457, 384)$ matrix. No vector database is needed at this size; FAISS or an approximate index is what you add when the matrix no longer fits in memory or the query rate is high.

### A tiny BM25
Lexical retrieval scores a passage by the query words it contains, weighted by rarity. Okapi BM25 is the standard formula:
$$\text{score}(q,d) = \sum_{t\in q}\text{idf}(t)\,\frac{\text{tf}(t,d)\,(k_1+1)}{\text{tf}(t,d)+k_1\big(1-b+b\,|d|/\text{avgdl}\big)},\qquad \text{idf}(t)=\log\Big(1+\frac{N-n_t+0.5}{n_t+0.5}\Big),$$
with $k_1=1.5$, $b=0.75$ (this is the non-negative idf variant Lucene uses (unverified), and the one `class BM25` implements). The term-frequency fraction saturates (a word that appears ten times does not count ten times as much) and the length term penalizes long passages. `class BM25` builds posting lists and scores a query in a few milliseconds; `test_bm25_and_cosine_return_the_planted_passage_first` plants a passage in a five-document corpus and checks both retrievers find it.

### Hybrid search
`Retriever.hybrid` fuses the two ranked lists by **reciprocal rank fusion**: $\text{score}(d)=\sum_{\text{lists}} 1/(c+\text{rank}_d)$ with $c=60$. A passage ranked first by both gets $2/61$; one ranked first by one list and absent from the other gets $1/61$.

### Measured: recall on 20 questions
`RAG_QUERIES` is a hand-written list of 20 questions of the form "Which paper introduced X?", each labelled with the file the answer should come from. Recall@$k$ counts a hit when any of the top-$k$ chunks comes from that file:

```
   method            recall@1  recall@5
   BM25                  0.80      1.00
   MiniLM cosine         0.75      0.95
   hybrid (RRF)          0.80      0.95
```

![recall](figures/rag_recall.png)

Twenty questions is a small test set (one question is 5 points), so read the ranking as "all three are similar and none is perfect" rather than as a verdict on dense versus lexical retrieval. The misses are the instructive part:

```
     BM25           Which paper introduced rotary position embeddings (RoPE)?              -> press_alibi_2108.12409
     BM25           Which paper introduced the Switch Transformer with top-1 expert routin -> komatsuzaki_sparse_upcycling_2212.05055
     BM25           Which paper introduced Group Relative Policy Optimization (GRPO)?      -> guo_deepseek_r1_2501.12948
     BM25           Which paper introduced the Transformer architecture based solely on at -> touvron_deit_2012.12877
     MiniLM cosine  Which paper introduced rotary position embeddings (RoPE)?              -> peng_yarn_2309.00071
     MiniLM cosine  Which paper introduced Group Relative Policy Optimization (GRPO)?      -> guo_deepseek_r1_2501.12948
     MiniLM cosine  Which paper introduced FlashAttention, an IO-aware exact attention alg -> shah_flashattention3_2407.08608
     MiniLM cosine  Which paper introduced the Vision Transformer that splits an image int -> liu_swin_2103.14030
     MiniLM cosine  Which paper introduced the Transformer architecture based solely on at -> raffel_t5_1910.10683
     hybrid (RRF)   Which paper introduced the Switch Transformer with top-1 expert routin -> komatsuzaki_sparse_upcycling_2212.05055
     hybrid (RRF)   Which paper introduced Group Relative Policy Optimization (GRPO)?      -> guo_deepseek_r1_2501.12948
     hybrid (RRF)   Which paper introduced the Vision Transformer that splits an image int -> dubey_llama3_herd_2407.21783
     hybrid (RRF)   Which paper introduced the Transformer architecture based solely on at -> raffel_t5_1910.10683
```

Every miss is the same mistake: the retriever finds the paper that *talks about* X the most, not the one that *introduced* X. ALiBi's paper discusses rotary embeddings at length, YaRN's is entirely about them, the R1 paper restates GRPO, FlashAttention-3 restates FlashAttention, Swin and the Llama 3 report describe ViT-style patching, the upcycling paper describes Switch routing, and T5 and DeiT describe "the Transformer" more than the Transformer paper does. Passages do not know that they are the origin of an idea. Retrieval answers "where is this discussed?"; the question "which paper introduced it?" needs metadata (titles, years, citation graphs) or a reranker that reads the candidates. Note too that BM25 and MiniLM miss partly *different* questions (Switch for BM25; FlashAttention and ViT for MiniLM), which is why hybrids exist, and that at $k=5$ BM25 has the right paper in hand for all 20 questions and the other two methods for 19: the generator's job is then to pick it.

Here is the RoPE query in detail, with the first 90 characters of each passage (excerpt: the script prints the top 3 of each method; shown are each method's #1 and BM25's #2):

```
     BM25           #1 score 28.354  press_alibi_2108.12409                        'ability to extrapolate. 3 Published as a conference paper at ICLR 2022 Rotary Position Emb'
     BM25           #2 score 25.646  su_roformer_rope_2104.09864                   'sequence. In this paper, we first investigate various methods to integrate positional info'
     MiniLM cosine  #1 score  0.585  peng_yarn_2309.00071                          'method of the form Eq. 7, we only specify the functions g(m) and h(θd ). 2.2 A DDITIONAL N'
     hybrid (RRF)   #1 score  0.030  su_roformer_rope_2104.09864                   'previous works in Section (2). We then describe the rotary position encoding (RoPE) and st'
```

### Measured: generation with and without retrieval
The generator is Qwen3-0.6B (`Qwen/Qwen3-0.6B`, 596M parameters, downloaded on first use, about 1.2 GB (unverified); greedy decoding, "non-thinking" mode, §35.16), a small current instruction-tuned model that runs at about 10 tokens/s on 4 CPU threads. The prompt is the three hybrid-retrieved passages plus "Answer the question using only the passages below. Cite the passage number."

```
   Q: How many TPU v4 chips was PaLM trained on, and what model FLOPs utilization did it reach?
   retrieved (hybrid): chowdhery_palm_2204.02311, chowdhery_palm_2204.02311, chowdhery_palm_2204.02311
   no retrieval      (51 tokens, 5s): 'PaLM (Proximal Language Model) v4 is trained on **1000 TPU v4 chips**. It achieves **around 1200 million FLOPs** (Floating Point Operations per second) in total.'
   with retrieval    (45 tokens, 7s): 'The PaLM model was trained on 6144 TPU v4 chips, and it achieved a model FLOPs utilization of 57.8%. These numbers are derived from the passage [2].'

   Q: What is the capacity factor in a Switch Transformer?
   retrieved (hybrid): fedus_switch_transformers_2101.03961, fedus_switch_transformers_2101.03961, fedus_switch_transformers_2101.03961
   no retrieval      (64 tokens, 6s): 'The **capacity factor** is a measure of the efficiency of a power system, particularly in the context of **transformers**. ...'
   with retrieval    (63 tokens, 9s): 'The capacity factor in a Switch Transformer is 2.0. This is indicated in the passage as "capacity factor 2.0". The passage references this in the context of the MoE Transformer\'s capacity factor decreasing from 2.0 to 1.25, which slows down the model.'
```

Without retrieval the 0.6B model invents a name, a chip count and a unit, and for the second question answers about electrical transformers. With retrieval the first answer gets the chip count right and then reports 57.8%, which is PaLM's *hardware* FLOPs utilization; the model FLOPs utilization asked for is 46.2% (both numbers are in the same paragraph of the paper, p. 9, and in the passage). The second answer quotes a number from Table 1 instead of the definition in eq. 3. Retrieval fixed the hallucinations and left the comprehension errors: a grounded answer is not a correct answer, and a citation is a pointer to check, not a proof. With a larger generator both answers improve; the pipeline is the same.

### Variants you will meet
- **Chunking.** Smaller chunks retrieve precisely and lose context; larger ones carry context and dilute the embedding. Overlap avoids cutting a sentence in half. Sentence- or section-aware chunking, and "parent document" retrieval (embed small, return the enclosing section) are the usual refinements.
- **Reranking.** A cross-encoder that reads (query, passage) pairs jointly is slower than a bi-encoder but more accurate; use it on the top 20–50 of the cheap retriever. Our "introduced vs discussed" misses are exactly what a reranker with an instruction ("prefer the passage that proposes the method") fixes.
- **Hybrid.** Lexical retrieval is exact on names, numbers and code identifiers; dense retrieval handles paraphrase. RAG's own ablation found BM25 best on FEVER "perhaps since FEVER claims are heavily entity-centric" (p. 7).
- **Lost in the middle.** Liu et al. ([2023, *Lost in the Middle*](https://arxiv.org/abs/2307.03172), not in `paper/`) measured that language models use information at the beginning and end of a long prompt better than information in the middle; with many passages, put the best ones first or last, and do not assume a 100k-token window makes retrieval unnecessary. **(reported, not re-measured here)**
- **Evaluation.** Retrieval and generation fail differently; measure recall@$k$ of the retriever on labelled questions (as above) separately from the answer quality, or you will tune the wrong component.

---

## 35.9 Reasoning by prompting: chain of thought and self-consistency

### Chain of thought (Wei et al. 2022)
The observation: if the few-shot exemplars in a prompt show the *intermediate steps* ("Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11."), a large model writes steps for the new question too, and the answer at the end is more often right. With eight such exemplars, "PaLM 540B ... achieves state-of-the-art accuracy on the GSM8K benchmark of math word problems, surpassing even finetuned GPT-3 with a verifier" ([Wei et al. 2022](https://arxiv.org/abs/2201.11903), `paper/04_post_training_and_reasoning/wei_chain_of_thought_2201.11903.pdf`, abstract, p. 1); Table 2 (p. 21) gives the GSM8K numbers for PaLM 540B as 17.9% with standard prompting and 56.9% with chain-of-thought. The scale dependence is the paper's second finding: chain-of-thought "does not positively impact performance for small models, and only yields performance gains when used with models of ~100B parameters", and smaller models "produced fluent but illogical chains of thought, leading to lower performance than standard prompting" (p. 4). Why would writing steps help a next-token predictor? Each step is a short computation the model can do in one pass, and the written step becomes input for the next: the chain is a working memory that the residual stream does not have across a single forward pass.

### Zero-shot chain of thought (Kojima et al. 2022)
Kojima et al. ([*Large Language Models are Zero-Shot Reasoners*, 2022](https://arxiv.org/abs/2205.11916), not in `paper/`) showed that no exemplars are needed: appending "Let's think step by step" to the question makes large models write a chain, and a second prompt ("Therefore, the answer is") extracts the number. **(described; the exact figures are not re-verified here)** Today the instruction is built into the model (§35.16).

### Self-consistency (Wang et al. 2022)
A chain is sampled, so it can be wrong by chance. Wang et al. ([*Self-Consistency Improves Chain of Thought Reasoning in Language Models*, 2022](https://arxiv.org/abs/2203.11171), not in `paper/`) sample $N$ chains at temperature $T>0$ and take the **majority vote** of the final answers: chains that reach the same answer by different routes are more trustworthy than any single chain. ReAct's authors used it as a baseline ("CoT-SC"), sampling 21 chains at temperature 0.7, and it lifted PaLM-540B's HotpotQA exact match from 29.4 to 33.4 (`paper/04_post_training_and_reasoning/yao_react_2210.03629.pdf`, Table 1, p. 5). `majority_vote()` in the script is six lines; it is measured on our own RL-trained model in §35.12, where it lifts sampled accuracy from 26% to 43%.

### Measured on Qwen3-0.6B (a tiny sample)
Three word problems, three prompting modes, greedy decoding, answer = the last number in the response:

```
   direct         : 0/3 correct, 24 tokens per answer on average, 5s
   zero-shot CoT  : 2/3 correct, 138 tokens per answer on average, 30s
   Qwen3 thinking : 0/3 correct, 224 tokens per answer on average, 52s
```

The first problem under each mode:

```
   [direct] A box holds 12 pencils. Maya has 7 boxes and gives away 23 p...
      -> 'Maya has 12 pencils in the box. She gives away 23 pencils.  \nSo, the number'
      predicted 23 (true 61) WRONG
   [zero-shot CoT] A box holds 12 pencils. Maya has 7 boxes and gives away 23 p...
      -> 'We are given:\n\n- A box holds **12 pencils**.\n- Maya has **7 boxes**.\n- Maya gives **23 pencils**.\n\n---\n\n### Step 1: Find the total number of pencils Maya has\n\nEach box has 12 pencils, and she has 7 boxes.\n\n$$\n\\text{Total pencils} = 7 \\times 12 = 84\n$$\n\n---\n\n### Step 2: Subtract the number of pencils'
      predicted 61 (true 61) OK
   [Qwen3 thinking] A box holds 12 pencils. Maya has 7 boxes and gives away 23 p...
      -> "<think>\nOkay, let's see. So the problem says that a box holds 12 pencils. Maya has 7 boxes and gives away 23 pencils. The question is asking how many pencils she has left. Hmm, let me break this down step by step.\n\nFirst, I need to figure out how many pencils Maya originally had. The problem mention"
      predicted 70 (true 61) WRONG
```

Three problems is not a benchmark; it is a demonstration of the mechanism on a small instruct model that runs on a CPU in reasonable time. "Direct" fails because the model starts explaining anyway and is cut off at 24 tokens; the step-by-step answer gets the arithmetic right where the direct one does not; the thinking mode is cut off at our 224-token budget before it reaches an answer, and the extracted "answer" is then whatever number came last (0/3). That last row is not a failure of thinking but of the budget: at 10 tokens/s on a CPU we cannot afford the hundreds of tokens the chain needs, which is the practical reason Qwen3 ships a thinking budget (§35.16). Wei et al.'s caveat about small models applies at 0.6B, and so does Kojima's trick: the chain helps *this* model only because its post-training taught it to write one (§35.16).

---

## 35.10 Acting: ReAct and Toolformer

### ReAct (Yao et al. 2022)
In chain-of-thought the model "uses its own internal representations to generate thoughts and is not grounded in the external world", which "can lead to issues like fact hallucination and error propagation" ([Yao et al. 2022](https://arxiv.org/abs/2210.03629), `yao_react`, p. 2). ReAct interleaves **Thought**, **Action** and **Observation**: the model writes a thought, then an action in a fixed syntax, the environment executes it and appends the observation, and the model continues. For question answering the actions are "`search[entity]`, which returns the first 5 sentences from the corresponding entity wiki page", "`lookup[string]`, which would return the next sentence in the page containing string", and "`finish[answer]`" (§3.1, p. 4). On HotpotQA, ReAct alone (27.4 EM) did not beat chain-of-thought (29.4) or self-consistency (33.4), but the combination that backs off from one to the other reached 34.2 and 35.1 (Table 1, p. 5), and on the interactive benchmarks ALFWorld and WebShop ReAct "outperforms imitation and reinforcement learning methods by an absolute success rate of 34% and 10% respectively, while being prompted with only one or two in-context examples" (abstract). The two things ReAct contributed are the loop and the syntax; every "agent framework" since is this loop with more tools and a longer system prompt.

### Toolformer (Schick et al. 2023)
ReAct relies on in-context examples. Toolformer teaches the model to call tools from *its own* data: for a text, sample candidate API calls at candidate positions, execute them, and keep a call only if inserting its result reduces the model's loss on the following tokens by at least a threshold ("filter out all calls which do not reduce the loss $L_i$ over the next tokens", [Schick et al. 2023](https://arxiv.org/abs/2302.04761), `paper/04_post_training_and_reasoning/schick_toolformer_2302.04761.pdf`, Fig. 2, p. 2; §2, p. 3). Then fine-tune on the augmented text. Example from the paper's Figure 1 (p. 1): "Out of 1400 participants, 400 (or [Calculator(400 / 1400) → 0.29] 29%) passed the test." The tools were "a calculator, a Q&A system, a search engine, a translation system, and a calendar" (p. 1), the model GPT-J with 6.7B parameters (p. 2). The idea that survived is the criterion: a tool call is worth learning if it makes the *next tokens* more predictable. **(described, not implemented)**

### A minimal ReAct agent, built
`react(question, step_fn, tools)` is the loop: it keeps a transcript, asks the model (`step_fn`) for text up to the next `Action: tool[argument]` (a regular expression), runs the tool, appends `Observation: ...`, and stops at `finish[...]` or after `max_steps`. Two tools: `calculator[expr]`, an AST walk that evaluates `+ - * / ** % //` on numbers only (no `eval`, so `calculator["__import__('os')..."]` returns an error, `test_calculator_is_safe_and_correct`), and `lookup[query]`, the top passage of §35.8's hybrid retriever. Two "models" can drive it: `ScriptedLLM`, a stub that replays fixed steps (it shows the control flow and makes the loop testable: `test_react_loop_terminates_and_calls_the_calculator`), and Qwen3-0.6B with a system prompt that defines the tools and gives one worked trajectory, generating until it writes `Observation:` itself (which it must not; the environment writes observations).

With the stub, clearly labelled as such:

```
   Question: How many TPU v4 chips was PaLM trained on, and what is that number times 4?
   [step 1] Thought: I need the chip count from the PaLM paper.
              Action: lookup[how many TPU v4 chips was PaLM trained on]
              Observation: (chowdhery_palm_2204.02311) Table 22: Compute usage to train PaLM 8B and PaLM 540B to 780 billion tokens ...
   [step 2] Thought: PaLM used 6144 TPU v4 chips. Multiply by 4.
              Action: calculator[6144 * 4]
              Observation: 24576
   [step 3] Thought: Done.
              Action: finish[6144 chips; 6144 * 4 = 24576]
   -> answer after 3 steps: 6144 chips; 6144 * 4 = 24576
```

With Qwen3-0.6B driving (greedy, non-thinking mode):

```
   Question: How many TPU v4 chips was PaLM trained on, and what is that number times 4?
   [step 1] Thought: I need to find the number of TPU v4 chips PaLM was trained on and then multiply it by 4.  
              Action: lookup[TPU v4 chips in PaLM training]
              Observation: (chowdhery_palm_2204.02311) based on JAX (Bradbury et al., 2018) and T5X (Roberts et al., 2022) and all models are trained on TPU v4 Pods (Jouppi et al., 2020). PaLM 540B is trained over two TPU v4 Pods connected over data center network (DCN) using a combination of model and data parallelism (Xu et
   [step 2] Thought:Action: calculator[3072 * 4]
              Observation: 12288
   [step 3] Thought:Action: finish[TPU v4 chips: 3072; 3072 * 4 = 12288]
   -> answer after 3 steps (11s): TPU v4 chips: 3072; 3072 * 4 = 12288
   Question: Which paper introduced grouped-query attention, and how many KV heads does the Chapter-19 lab GPT use if 4 query heads share 2? Compute 4 / 2.
   [step 1] Thought: I need to compute 4 divided by 2.  
              Action: calculator[4 / 2]
              Observation: 2
   [step 2] Thought: I have computed 4 divided by 2.  
              Action: finish[2]
   -> answer after 2 steps (5s): 2
```

The 0.6B model follows the syntax (its actions parse, the loop terminates in 3 and 2 steps) and fails at the content. In the first question the retrieved passage says "two TPU v4 Pods" and the model answers 3072, the number of chips in one pod (which appears elsewhere in the paper, not in the observation): a plausible-looking number produced from memory where the observation did not contain one, with an empty Thought. In a development run with a differently chunked index the same question got "2204", a number lifted from the file name `2204.02311`. In the second question it skips the lookup entirely and answers the only part it can compute. ReAct's paper reports the related failure classes for PaLM-540B (§3.3 and Table 2, p. 6): non-informative search, 23% of ReAct's errors, which "derails the model reasoning and gives it a hard time to recover", and reasoning errors (47%), including loops that repeat earlier thoughts; hallucination was chain-of-thought's main failure mode (56%), not ReAct's. Its remedy was to back off to self-consistency when ReAct fails within a step budget. The loop, the parser, the tools and the transcript are the agent; the quality of the agent is the quality of the model that fills in the Thought lines.

---

## 35.11 RL for reasoning: what DeepSeek-R1 did

Chapter 24.8 implemented RL with verifiable rewards and GRPO on digit sorting and explained why it is the one post-training method that improved the true criterion. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (`paper/04_post_training_and_reasoning/guo_deepseek_r1_2501.12948.pdf`; the file is arXiv v2 of 4 January 2026, rewritten in the layout of the journal article, *Nature* 645, 633–638, 2025) is that recipe applied to a 671B base model with long outputs. What the paper reports, section by section:

**R1-Zero: RL from the base model, no SFT.** Starting from DeepSeek-V3-Base, "we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero" with "a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer" (p. 4). The template (Table 1, p. 3) is a single system line: "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within `<think>...</think>` and `<answer>...</answer>` tags". Rewards are rule-based (p. 3–4): an **accuracy reward** ("the model is required to provide the final answer in a specified format (e.g., within a box), enabling reliable rule-based verification"; for code, "a compiler") plus a **format reward** for using the think tags, "combined with the same weight". No neural reward model: "neural reward models are susceptible to reward hacking during large-scale reinforcement learning" (p. 4), the Chapter 24.6 lesson at scale. The optimizer is GRPO (eqs. 1–3, p. 3): clipped ratio, group-normalized advantage $A_i = (r_i - \text{mean}(r))/\text{std}(r)$, a KL term to a reference that is reset every 400 steps; learning rate $3\times10^{-6}$, KL coefficient 0.001, 16 samples per question, 32 questions per step, 10,400 steps, maximum length 32,768 tokens then 65,536 (p. 3).

**What emerged.** AIME 2024 pass@1 "shows a significant increase, jumping from an initial 15.6% to 77.9%" (p. 4), 86.7% with self-consistency voting (p. 5). Response length grew throughout training (Fig. 1b, p. 4): the model "progressively refines its reasoning, generating hundreds to thousands of tokens" (p. 5). And the "aha moment", Table 2 (p. 5), an intermediate checkpoint solving $\sqrt{a-\sqrt{a+x}}=x$: after a few lines of algebra the model writes "Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step to identify if the correct sum can be ...". The authors describe this as "a sudden increase in the use of the word 'wait' during reflections" (p. 5, Fig. 9b in the supplement). Nothing in the reward asked for reflection; the reward asked for correct boxed answers, and re-checking produced more of them. The journal version adds a sober note: the "vivid reasoning patterns primarily reflect DeepSeek-engineered heuristics, rather than indicating that the model has inherently acquired human-like intelligence" (Appendix B.3.2, p. 20) (unverified).

**What was wrong with R1-Zero, and what R1 added.** R1-Zero had "poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought" (p. 2). R1's pipeline (§3, p. 6; Fig. 2): (1) **cold-start SFT** on "thousands of cold-start data that exhibits a conversational, human-aligned thinking process", built by sampling R1-Zero at temperature 1.0, keeping correct and readable trajectories and having DeepSeek-V3 rewrite them (Appendix B.3.2, p. 21); (2) **reasoning RL** again, now with a **language-consistency reward**, "the proportion of target language words in the CoT" (eq. 7, p. 7); (3) **rejection sampling** on the RL model plus non-reasoning SFT data, about 600k reasoning and 200k other samples (p. 26); (4) a final RL stage for helpfulness and harmlessness. Table 3 (p. 9) tracks each stage: IF-Eval rises from 46.6 (R1-Zero) to 83.3 (R1) while AIME 2024 goes 77.9 → 59.0 (after the small cold start, "a partial degradation in reasoning performance") → 79.8.

**Distillation.** The 800k samples were used to fine-tune Qwen2.5 (1.5B–32B) and Llama (8B, 70B) bases "for 2–3 epochs" with no RL (Appendix B.4.3, p. 35). Table 15 (p. 61):

```
Model                              AIME 2024 pass@1   cons@64   MATH-500   GPQA Diamond   LiveCodeBench   CodeForces rating
GPT-4o-0513                               9.3           13.4      74.6         49.9            32.9              759
Claude-3.5-Sonnet-1022                   16.0           26.7      78.3         65.0            38.9              717
DeepSeek-R1-Distill-Qwen-1.5B            28.9           52.7      83.9         33.8            16.9              954
DeepSeek-R1-Distill-Qwen-7B              55.5           83.3      92.8         49.1            37.6             1189
DeepSeek-R1-Distill-Qwen-14B             69.7           80.0      93.9         59.1            53.1             1481
DeepSeek-R1-Distill-Qwen-32B             72.6           83.3      94.3         62.1            57.2             1691
DeepSeek-R1-Distill-Llama-8B             50.4           80.0      89.1         49.0            39.6             1205
DeepSeek-R1-Distill-Llama-70B            70.0           86.7      94.5         65.2            57.5             1633
```

The comparison the authors draw (Table 16, p. 61–62): a 32B model given "large-scale RL training" directly reached parity with QwQ-32B-Preview (47.0 AIME against QwQ's 50.0), while the distilled 32B reached 72.6. For a small model, learning from a large reasoner's traces beat doing RL itself.

**Cost, as stated.** Table 7 (p. 37; Appendix B.4.4, p. 35): R1-Zero 101K H800 GPU hours, SFT data creation 5K, R1 41K, total 147K hours, "$294K" at an assumed $2/hour, on top of the base model's 2.788M hours (`deepseek_v3`, Table 1, p. 5). These are the paper's figures for the final runs; the R1 paper does not price development runs, and DeepSeek-V3's own figure explicitly excludes "prior research and ablation experiments" (p. 5).

**What did not work** (Appendix G.2, p. 63): process reward models ("it is challenging to explicitly define a fine-grain step", and "once a model-based PRM is introduced, it inevitably leads to reward hacking") and Monte Carlo tree search over tokens.

**What is known and what is open.** Known from the paper: with a verifier, a strong base model and enough samples, RL alone produces long, self-checking chains and large gains on verifiable tasks, and those chains transfer by SFT. Open, and stated as limitations (§6, p. 10): "overthinking" on simple questions, language mixing outside English and Chinese, and the question the paper cannot answer, how much of the gain is the base model's latent ability being *selected* (Chapter 24.8's "sharpening of its own distribution") versus new ability being *learned*. The RL signal is one bit per response; what it can teach is bounded by what the base model can already sometimes do, which is why the recipe insists on pass@$k$ of the base and on hard but "learnable" questions (Qwen3 says the same, §35.16).

---

## 35.12 Measured: the Chapter 24 loop on two-digit addition

Chapter 24's `rl_train` is tied to its sorting prompts, so the script imports its pieces (`PT.pretrain`, `PT.sft`, `PT.generate_batch`, `PT.group_normalize`, `PT.completion_logprobs`, `PT.batch_from_samples`) and re-assembles the same loop around a new task. The design question was: can a 742k-parameter model show *anything* like "length grows and accuracy follows"? It can, if the task gives it a reason to write.

### The world
A synthetic web of 400,002 characters: 45% single-column digit facts in scratchpad notation (`8+3+1=12 .`, `5+4=9 .`), 25% two-digit sums in words (`51 plus 26 is 77 .`), and `larger of` / `minus` distractors. Two-digit numbers, so carries occur but the chains stay short. The base model is pre-trained for 500 steps (32 s), then SFT on 2,048 examples, half **direct** (`add 10 29` → `39`) and half with a **scratchpad**: columns least-significant first, with carries, then the answer after `=`:

```
   SFT examples: ('add 83 26', '3+6=9 8+2=10 = 109')  |  ('add 10 29', '39')
```

The checker reads the digits after the last `=` (R1's "boxed answer"); the reward is 1 for a correct answer plus 0.1 if the answer is a parsable integer (R1's format reward), so the group-normalized advantage still separates "wrong but well-formed" from "garbage". Why this corpus: in the first attempt the web contained only whole-number sums, and the model could not learn two- or three-digit addition at all in 500 steps (0% in its own phrasing); and because `+` and `=` did not occur in the web, the character tokenizer silently dropped them from the SFT targets, so the scratchpad never appeared. Both failures are instructive: a small model learns what its pre-training data decomposes for it, and a tokenizer that drops unknown characters fails without an error message.

### After SFT
```
   SFT (15s): greedy acc 0.355, scratchpad used 0.55, mean length 11.0 chars; T=1 samples acc 0.120, scratchpad 0.46
   SFT samples by style: scratchpad acc 0.274 (n=416), direct acc 0.018 (n=384)
```

The SFT model uses the scratchpad about half the time, as its data did, and the two styles differ by a factor of 15 in accuracy: 27.4% with a scratchpad, 1.8% without. The model *can* do column arithmetic (the digit facts are in its web) and *cannot* do two-digit addition in one step. The reward will see this difference; nobody tells the model which style to prefer.

### RL
300 steps of 8 prompts × 8 samples, $\beta = 0.05$, learning rate $5\times10^{-5}$ (log excerpt: the script prints every 25 steps):

```
   step   1  reward 0.288  acc 0.188  KL 0.00  len 10.8  scratchpad 0.45  (0s)
   step  25  reward 0.319  acc 0.219  KL 0.82  len 15.5  scratchpad 0.75  (2s)
   step  50  reward 0.406  acc 0.312  KL 0.98  len 17.6  scratchpad 0.86  (5s)
   step 100  reward 0.286  acc 0.188  KL 1.50  len 17.5  scratchpad 0.84  (10s)
   step 200  reward 0.394  acc 0.297  KL 1.68  len 18.6  scratchpad 0.98  (19s)
   step 300  reward 0.394  acc 0.297  KL 1.93  len 19.6  scratchpad 1.00  (29s)
   RLVR (300 steps, 29s): greedy acc 0.665 (SFT 0.355), T=1 acc 0.245 (SFT 0.120); scratchpad used 1.00 (SFT 0.55); mean length 18.4 chars (SFT 11.0); final KL 1.93 nats
      add 47 51      -> '7+1=8 4+5=9 = 98'  (true 98)
      add 75 95      -> '5+5=10 7+9+1=17 = 170'  (true 170)
      add 3 14       -> '2+4=6 0+1=1 = 15'  (true 17)
```

![reward, length and scratchpad fraction during RL](figures/r1_addition_rl.png)

Read the three panels together. The fraction of responses with a scratchpad goes from 0.45 to 0.86 in 50 steps and stays at 0.98–1.00 from step 200; the mean length goes from 11 to 18–20 tokens; the accuracy of the sampled answers rises with it (0.19 → 0.3, noisy at 64 samples per point), and the held-out greedy accuracy nearly doubles, 35.5% → 66.5%. This is R1-Zero's Figure 1 in miniature: the reward never mentioned length or style, but the only responses that earn the reward are the ones that show their work, so the policy learns to write them. It is also an honest miniature of the limits: the third example reads `3` as `2` and is confidently wrong at every step after that, and the single-sample accuracy at $T=1$ is only 24.5%, because the policy was sharpened toward a behaviour, not toward a computation it can do reliably.

### Self-consistency and distillation, measured
```
   self-consistency on the RL policy (T=1): single sample acc 0.260 -> majority of 8 0.430
   distillation: 355 correct teacher samples (of 512 prompts) -> SFT of a fresh copy of the base model (14s): greedy acc 0.500, scratchpad used 1.00 (the SFT model trained on 2048 human-written examples: 0.355)
```

Majority voting over 8 samples lifts the sampled accuracy from 26% to 43%, the Wang et al. effect. And R1's distillation step, in miniature: sample the RL policy 4 times on 512 new prompts, keep one correct response per prompt (355 of them), and SFT a *fresh copy of the base model* on those. The student scores 50.0% greedy, against 35.5% for the model that was fine-tuned on 2,048 human-written examples, because every teacher sample uses the scratchpad and the student copies the style. Fewer, better examples beat more, mixed ones; this is the mechanism behind Table 15 and behind phi-1's thesis in §35.14.

---

## 35.13 PaLM: the training-orchestration masterclass

[PaLM](https://arxiv.org/abs/2204.02311) (`paper/03_pretraining_and_scaling/chowdhery_palm_2204.02311.pdf`) is a 540-billion-parameter dense decoder trained on 780 billion tokens (p. 3) on "6144 TPU v4 chips using Pathways, a new ML system which enables highly efficient training across multiple TPU Pods" (abstract, p. 1). Its scientific results (few-shot state of the art, the chain-of-thought results of §35.9 were obtained on it) matter less for this chapter than its §4, which is the clearest public account of how such a run is organized. The architecture is Chapter 12's recipe, stated as choices with reasons (§2, p. 5–6): SwiGLU, "parallel layers" (attention and FFN computed from the same normalized input and summed, "roughly 15% faster training speed at large scales", with "no quality degradation at 62B scale"), multi-query attention, RoPE, shared input–output embeddings, "no biases ... in any of the dense kernels or layer norms" for stability.

**How the chips are used** (§4, p. 7–8). Each TPU v4 pod of 3072 chips holds "a full copy of the model parameters, with each weight tensor partitioned over 3072 chips using 12-way model parallelism and 256-way fully sharded data parallelism", the §22.10 combination of tensor parallelism and FSDP. The two pods run **two-way data parallelism at the pod level**: each computes gradients on half the batch, they exchange them ("each pair of hosts exchange approximately 1.3 GB of gradients in every training step that amounts to an aggregate burst of 81 Tbps across all hosts"), and apply identical updates. No pipeline parallelism, hence no bubble (§22.10).

**MFU** (§4.1, p. 9). PaLM introduced *model FLOPs utilization*, "the ratio of the observed throughput (tokens-per-second) relative to the theoretical maximum throughput of a system operating at peak FLOPs", the metric Chapter 22.5 uses. Table 3: GPT-3 21.3% on V100, Gopher 32.5% on 4096 TPU v3, Megatron-Turing NLG 30.2% on 2240 A100, PaLM 46.2% on 6144 TPU v4 (57.8% hardware FLOPs utilization, which counts the recomputation of activation checkpointing). PaLM's 46.2% is a dense model with no pipeline bubble and a compiler that overlaps communication; the number is the ceiling to compare your own §22.5 measurements against.

**The recipe details that matter** (§5, p. 10–11). Adafactor without factorization, "effectively equivalent to Adam with parameter scaling"; a batch that *grows* during training, 512 → 1024 → 2048 sequences of 2048 tokens (1M → 2M → 4M tokens) "because smaller batch sizes are more sample efficient earlier in training, while larger batch sizes are beneficial later" (p. 10; the gradient-noise argument of Chapter 18); and **bitwise determinism**: "the model is fully bitwise reproducible from any checkpoint", so a run restarted from step 15,000 reproduces step 17,000 exactly (p. 10). That property is what made the loss-spike fix possible: the largest model showed "spikes in the loss roughly 20 times during training, despite the fact that gradient clipping was enabled", and the mitigation was to restart "from a checkpoint roughly 100 steps before the spike started" and skip "roughly 200–500 data batches"; the same batches trained from a different checkpoint did not spike, so the spikes were "the combination of specific data batches with a particular model parameter state" (§5.1, p. 11). Chapter 18's divergence checklist is the small-scale version of this paragraph.

---

## 35.14 Textbooks Are All You Need: data quality against scale

[phi-1](https://arxiv.org/abs/2306.11644) (`paper/03_pretraining_and_scaling/gunasekar_textbooks_are_all_you_need_2306.11644.pdf`) is "a Transformer-based model with 1.3B parameters, trained for 4 days on 8 A100s, using a selection of 'textbook quality' data from the web (6B tokens) and synthetically generated textbooks and exercises with GPT-3.5 (1B tokens)", reaching "pass@1 accuracy 50.6% on HumanEval and 55.5% on MBPP" (abstract, p. 1). Table 1 (p. 2) puts that next to models trained on datasets 7–140× larger (52B to 1T tokens against phi-1's 7B): Codex-12B at 28.8% on 100B tokens, CodeGen-16.1B at 29.3% on 577B, GPT-3.5 at 47%, and only WizardCoder-16B (57.3%) and GPT-4 ahead. A 350M-parameter model from the same pipeline "still achieves 45%" (abstract).

The data (§2, p. 4): a filter over The Stack and StackOverflow that uses GPT-4 to label a sample of files for "educational value" and a random-forest classifier on embeddings to extend the labels (about 6B tokens); under 1B tokens of GPT-3.5-generated "textbooks"; and 180M tokens of generated exercises ("CodeExercises") for the fine-tuning stage. The pre-trained base, phi-1-base, "already achieves a competitive HumanEval performance of 29%" (p. 4); the small exercise fine-tune lifts it to 51% and, the authors argue (§3, p. 7–8), also improves abilities "not explicitly present in our CodeExercises dataset", which they attribute to the fine-tuning "reorganizing and consolidating the knowledge acquired during pretraining".

The claim is that "improving data quality can dramatically change the shape of the scaling laws" (p. 1–2), against Chapter 12.11's picture in which only $N$, $D$ and $C$ matter. Two reservations the paper itself raises. **Contamination**: HumanEval-like exercises generated by GPT-3.5 may resemble the test set, so §5 (p. 12) prunes the exercise set, removing files "similar" to HumanEval by n-gram overlap and by an embedding-plus-syntax similarity, "even after aggressively pruning more than 40% of the CodeExercises dataset ... the retrained phi-1 still outperforms StarCoder". The pruning is a strong decontamination but not a proof: the synthetic textbooks were written by a model that had itself seen the internet, and the benchmark is narrow (simple Python functions). **Scope**: the result is on code generation with an LLM as the data generator; whether synthetic "textbooks" transfer to open-ended language ability is what the later phi models and much of the industry were testing. The durable lesson is methodological and matches §35.12's distillation measurement: tokens are not interchangeable, and a filter or a generator that selects for *what you want the model to learn* can replace orders of magnitude of raw tokens for that skill.

---

## 35.15 The Platonic Representation Hypothesis, with a toy measurement

### The claim
[Huh, Cheung, Wang and Isola](https://arxiv.org/abs/2405.07987) (ICML 2024; `paper/03_pretraining_and_scaling/huh_platonic_representation_hypothesis_2405.07987.pdf`) argue that "representations in AI models, particularly deep networks, are converging" and that "as vision models and language models get larger, they measure distance between datapoints in a more and more alike way" (abstract, p. 1). The hypothesis, boxed on p. 1: "Neural networks, trained with different objectives on different data and modalities, are converging to a shared statistical model of reality in their representation spaces." The name is Plato's cave: images and text are "projections of a common underlying reality (Z)" (Fig. 1, p. 1), and a good model of either recovers Z.

### The metric
They compare *kernels*, not coordinates: a representation $f$ induces $K(i,j)=\langle f(x_i), f(x_j)\rangle$, and two models are aligned if their kernels agree, which sidesteps the fact that two networks' coordinates are unrelated. The measure is **mutual $k$-nearest neighbours** (Appendix A, p. 18, eqs. 9–11): for each probe point $i$, take the $k$ nearest neighbours of $f(x_i)$ among the $f$'s and of $g(x_i)$ among the $g$'s, and report the mean overlap $|S_f(i)\cap S_g(i)|/k$. They chose it over CKA because CKA "has a very strict definition of alignment" and showed "a very weak trend" (p. 18). For cross-modal alignment the probes are image–caption pairs from Wikipedia (WIT), $k=10$, 1024 samples, features from every layer with the best-aligned layer pair reported (Appendix C.2, p. 24).

### The evidence
Within vision, 78 models' pairwise alignment rises with the number of VTAB tasks they solve (Fig. 2, p. 3). Across modalities (Fig. 3, p. 4), alignment between a language model and a vision model, measured on captions versus images, grows linearly with the language model's score (1 − bits per byte), "a general trend is that more capable language models align better with more capable vision models"; CLIP, trained with text supervision, is more aligned than models trained on images alone, and *less* so after ImageNet fine-tuning. And alignment to DINOv2 predicts downstream language performance (Fig. 4, p. 5; Hellaswag linearly, GSM8K with an "emergence-esque" curve). Their explanation is selection pressure: more tasks leave fewer representations that solve all of them (the "Anna Karenina" argument), bigger models can reach the good ones, and simplicity bias picks the same one. The limits they list: the evidence is for vision and language, alignment plateaus well below 1, and specialized models need not converge.

### A toy measurement: ViT vs CNN on MNIST
The same metric, $k=10$ on 1,024 test images, between the Chapter 26 ViT ([CLS] output, 64-d) and small CNN (penultimate layer, 128-d) as both train, two seeds each, plus the raw-pixel kernel as a reference:

```
    step   ViT0-CNN0   ViT0-ViT1   CNN0-CNN1    ViT0-pix    CNN0-pix   acc(ViT0) acc(CNN0)
       0       0.159       0.266       0.354       0.189       0.434       0.099     0.096
      25       0.158       0.256       0.533       0.186       0.412       0.448     0.631
      50       0.157       0.265       0.596       0.195       0.353       0.500     0.779
     100       0.225       0.280       0.550       0.246       0.350       0.662     0.944
     200       0.275       0.332       0.512       0.305       0.313       0.858     0.961
     400       0.306       0.404       0.503       0.343       0.316       0.913     0.983
     800       0.359       0.445       0.534       0.366       0.331       0.957     0.988
   chance level for k=10 of 1024 points: 0.010
```

![alignment during training](figures/platonic_alignment.png)

Read it as the paper's Figure 2 at toy scale, with its caveats. ViT–CNN alignment rises from 0.159 to 0.359 as both become competent (flat for the first 50 steps, then monotone), and even the 0.159 at initialization is far above the 0.010 chance level, because an untrained network's kernel still reflects pixel similarity: the random CNN agrees with raw pixels at 0.434. Two ViTs with different seeds align more and more (0.266 → 0.445); two CNNs agree from the start (their convolutional prior fixes most of the kernel), peak early (0.596 at step 50) and then settle around 0.53. The CNN moves *away* from pixel space as it trains (0.434 → 0.331) while the ViT moves toward it (0.189 → 0.366), and both move toward each other. This is one dataset, two tiny architectures and one metric; it says nothing about modalities or scale, which is where the paper's claim lives. It does show the mechanism: a task constrains which neighbourhoods a representation must preserve, and two models that solve the task come to agree on them.

---

## 35.16 Qwen3: the 2025 shape of these ideas

[Qwen3](https://arxiv.org/abs/2505.09388) (`paper/03_pretraining_and_scaling/yang_qwen3_technical_report_2505.09388.pdf`) is a useful snapshot because one model family holds all four lines. Six dense models from 0.6B to 32B and two MoEs, Qwen3-30B-A3B (128 experts, 8 active) and the flagship Qwen3-235B-A22B (235B total, 22B active; §2, p. 3, Tables 1–2), pre-trained on 36 trillion tokens in 119 languages (p. 2). Its "key innovation ... is the integration of thinking mode (for complex, multi-step reasoning) and non-thinking mode (for rapid, context-driven responses) into a unified framework" (abstract, p. 1), so that one model replaces the chat-model/reasoning-model pair.

The post-training is four stages (§4, p. 9–12): (1) **long-CoT cold start**, (2) **reasoning RL** with GRPO on 3,995 query–verifier pairs chosen to be "not used during the cold-start phase", "learnable for the cold-start model" and "as challenging as possible" (p. 10), raising the flagship's AIME'24 from 70.1 to 85.1 in 170 steps (p. 11), (3) **thinking mode fusion**, SFT on a mix of thinking and non-thinking data with `/think` and `/no_think` flags in the chat template (Table 9, p. 11; the Hugging Face template's `enable_thinking=False`, which the script uses, inserts an empty `<think></think>` block), and (4) **general RL** with rule-based, model-based and preference rewards "covering over 20 distinct tasks" including tool invocation with "real environment execution feedback" and RAG tasks (§4.4, p. 12). The small models, including the 0.6B used in this chapter, are not put through the four stages but through **strong-to-weak distillation** from the flagships, "requiring only 1/10 of the GPU hours" of the four-stage method (p. 10): R1's distillation lesson as a product decision.

The **thinking budget** is the most direct descendant of §35.9–35.12: when the thinking reaches a user-set length, the server inserts "Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>" and the model answers from its partial chain (§4.3, p. 11), with accuracy rising with the budget (p. 3). The authors note that this ability "is not explicitly trained but emerges naturally as a result of applying Thinking Mode Fusion". It is also the operational answer to R1's "overthinking" limitation: the user pays for exactly as much chain as they want.

---

## 35.17 What to remember

| Line | The one mechanism | What we measured |
|---|---|---|
| MoE | $y=\sum_{i\in\text{TopK}}g_i\,\text{FFN}_i(x)$; balance with $\alpha N\sum f_iP_i$ or a routing bias | dense 1.968 vs MoE 2.002–2.090 at equal active params after 300 steps; routing collapse (80% to one expert) without the loss, max share 0.28–0.37 with it or with the bias |
| Upcycling | copy the FFN $E$ times, add a router, continue | upcycled 1.714 vs dense-continued 1.746 vs from-scratch 1.942 at equal extra steps |
| RAG | chunk → embed → cosine top-$k$ → prompt; BM25 for exact terms | BM25 0.80 / dense 0.75 / hybrid 0.80 recall@1 on 20 questions; retrieval removed the 0.6B model's hallucinations and left its comprehension errors |
| CoT / self-consistency | write the steps; vote over sampled chains | majority of 8 lifted the RL policy from 26% to 43% |
| ReAct | Thought → Action → Observation loop with a parser | the loop works with a stub; a 0.6B driver feeds the calculator a number the observation did not contain, and skips the lookup |
| RL for reasoning | GRPO on a checker's reward | scratchpad use 0.55 → 1.00, length 11 → 18, greedy accuracy 35.5% → 66.5%; distilled student 50.0% |
| Platonic | mutual $k$-NN kernel alignment | ViT–CNN alignment 0.159 → 0.359 over 800 steps |

---

### 🔬 Do: an experiment, end to end

**Research move: a paired ablation over seeds, with a systems threshold and a rerun control.** Remove one ingredient (the balance loss), pair every arm with its partner on the same seed, state in advance the load level that counts as "balanced", and rerun once to learn whether reruns, seeds or machines are your variance source.

**Question and hypotheses.** Does balancing expert traffic also improve language modelling at this budget? (H1, systems) With coefficient 0.01, the largest routed share (the busiest expert's, i.e. the busiest device's, fraction of tokens) falls below 0.5 in every seed. (H2, quality) Balancing does *not* improve validation loss: the mean paired change (0.01 minus 0) is above −0.02 nats.

**Design.** The driver reuses `make_model`, `train_lm` and `routing_fractions` from `19_moe_rag_agents.py`. It compares coefficient 0 against 0.01 for initialization seeds 0, 1 and 2; within each pair the initial weights, paper-text split, optimizer schedule and sampled training windows match. Four top-1 experts per layer, expert width 88, model width 128, four layers, B8/T32, one hundred updates; no capacity limit, bias update or shared expert. Final loss is evaluated on fixed held-out windows; the maximum routed share is taken over layers and experts on four fixed validation batches. This CPU workload uses the paper text, a different corpus and budget from §35.4's library experiment: do not pool their numbers. **Metrics:** validation nats per arm, paired difference per seed, maximum routed share per arm. **Variance source:** the spread across three paired seeds; and a second, identical run (`repeat02`) to measure rerun variation. **Reference:** the author's run on the Spark's CPU and a run on the x86 laptop, both below.

From the repository root, on any CPU (about 7 s per run on the laptop):

```bash
for r in 1 2; do
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python code/research/experiments/ch35_balance.py --out work/chapters/ch35/repeat0$r
done
diff work/chapters/ch35/repeat01/raw.txt work/chapters/ch35/repeat02/raw.txt && echo "reruns identical"
```

Each run needs a new directory: the driver stops if `--out` already exists (without `--out` it writes to `work/chapters/ch35/mine`), and it refuses any folder under `runs/`, where the author's reference lives. For a quicker code check, add `--smoke` and an `--out` under `work/chapters/ch35/extra/`; see the [driver guide](../code/research/experiments/README.md).

| Seed | Val nats, coefficient 0 / 0.01 | Paired difference | Max routed share, 0 / 0.01 | Below 0.5? |
|---|---|---|---|---|
| 0 / 1 / 2 | ___ | ___ | ___ | ___ |
| mean (range) | | ___ (___ to ___) | | ___ of 3 |

**[run on the Spark]** Author's reference, 2026-10-06, `example-gpu-host`; CPU, torch 2.14.1+cu130 (`runs/research/reference/ch35/reference/raw.txt`):

```text
CPU paper-text MoE E=4 top1 d=128 L=4 expert_ff=88 steps=100 B=8 T=32
seed alpha val_nats max_routed_share
0 0.00 3.145308 0.9727
0 0.01 3.134444 0.4873
1 0.00 3.192283 0.8994
1 0.01 3.236885 0.3848
2 0.00 3.124456 0.6826
2 0.01 3.268716 0.8438
paired_val_delta_mean=+0.059333 (alpha0.01-minus-alpha0)
```

**[run here]** The same command twice on the x86 laptop, torch 2.14.1+cpu, 2026-10-06; both runs printed identical lines:

```text
CPU paper-text MoE E=4 top1 d=128 L=4 expert_ff=88 steps=100 B=8 T=32
seed alpha val_nats max_routed_share
0 0.00 3.145467 0.9707
0 0.01 3.127746 0.6172
1 0.00 3.181329 0.8398
1 0.01 3.238567 0.4570
2 0.00 3.130219 0.6650
2 0.01 3.238510 0.5430
paired_val_delta_mean=+0.049269 (alpha0.01-minus-alpha0)
```

Compute each paired difference before averaging. Read the two references together: reruns on one machine were bit-identical, so a rerun is *not* a variance source here; changing the machine (a different CPU and PyTorch build) moved the balanced seed-0 share from 0.4873 to 0.6172 and seed 2's from 0.8438 to 0.5430. The variance sources that matter are seeds and machines.

**What would change your mind.** H1 fails if any seed's balanced share is 0.5 or more; both references already fail it (seed 2 on the Spark, seeds 0 and 2 on the laptop), so "100 updates of balancing reliably spread the load" is not supported here. H2 fails if all three paired differences are negative and their mean is below −0.02 nats: then balancing improved quality after all. A longer budget could reverse either result. **What this does not show:** what the experts learned (a lower maximum share is traffic, not specialization), anything about frontier-scale MoEs, or wall-clock load on real devices, since one CPU runs all four experts.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
35-trial1 (exit 0):
CPU paper-text MoE E=4 top1 d=128 L=4 expert_ff=88 steps=100 B=8 T=32
seed alpha val_nats max_routed_share
0 0.00 3.145308 0.9727
0 0.01 3.134444 0.4873
1 0.00 3.192283 0.8994
1 0.01 3.236885 0.3848
2 0.00 3.124456 0.6826
2 0.01 3.268716 0.8438
paired_val_delta_mean=+0.059333 (alpha0.01-minus-alpha0)
35-trial2 (exit 0):
CPU paper-text MoE E=4 top1 d=128 L=4 expert_ff=88 steps=100 B=8 T=32
seed alpha val_nats max_routed_share
0 0.00 3.145308 0.9727
0 0.01 3.134444 0.4873
1 0.00 3.192283 0.8994
1 0.01 3.236885 0.3848
2 0.00 3.124456 0.6826
2 0.01 3.268716 0.8438
paired_val_delta_mean=+0.059333 (alpha0.01-minus-alpha0)
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch35/results.md`: the six arms from `repeat01`, the three paired differences and their mean and range, both maximum shares per seed with the 0.5 verdict, a line stating whether `repeat02` matched `repeat01` exactly, and a reference column with the Spark and laptop runs above. Below it, one paragraph explaining the seed that contradicts your routing story, and the full per-layer fractions and the corpus hash from `result.json`. Compare with `runs/research/reference/ch35/reference/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch35 done` (it fails on a fresh clone, where `work/chapters/ch35/` does not exist yet, and it fails on a copy of the author's `reference/` folder, which has no `repeat02/`, `results.md` or `log.md`):

```bash
test -f work/chapters/ch35/repeat02/result.json && grep -q "repeat02" work/chapters/ch35/results.md \
  && grep -qi "routed share" work/chapters/ch35/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch35/log.md && echo "ch35 done"
```

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “At 100 updates, the Switch balance loss did not improve validation loss (mean change ___ nats), and it did not reliably bring the busiest expert's share below 0.5 (___ of 3 seeds).”
- **Why:** “The auxiliary loss pushes router probability away from popular experts; it competes with the language-modelling objective, and 100 updates may be too few for routing to settle.”
- **Evidence:** “Three paired seeds: differences ___, ___, ___; shares ___; identical on a rerun, different on another machine.”
- **Caveat:** “A short run on one small text; traffic balance is not expertise.”

**Whiteboard:** trace one token through router probabilities, selected expert, weighted output and auxiliary loss; mark which path supplies the router's gradient, then draw four devices and shade each one's load for a collapsed and a balanced router.

**Model abstract (150 words):** use this measured reference to check scope; write your own abstract from your run before requesting feedback.

We tested whether the Switch-style balancing loss improves held-out character modeling in the chapter's small mixture-of-experts implementation. Three paired seeds compared coefficients zero and 0.01 while holding the paper-text split, training windows and optimizer schedule fixed. Each model used four top-one experts per layer and trained for one hundred updates. Validation-loss changes for seeds zero, one and two had mixed signs, with a mean increase of 0.059333 nats under balancing. Maximum routed share decreased from 0.9727 to 0.4873 and from 0.8994 to 0.3848 in the first two seeds, but increased from 0.6826 to 0.8438 in the third. Thus this short experiment supports neither universal balancing nor a quality improvement from the auxiliary objective. Routing concentration and performance must be reported separately. The corpus is small, the budget short and the seed sample limited. A matched longer-budget study would discriminate transient router dynamics from a persistent regularization tradeoff in this setup.

**The senior researcher's follow-up question:** “Your rerun was identical but another machine gave different routing. Which of your conclusions survive the change of machine, and which do not?” *A good answer sorts the claims: the sign of the mean loss change survived (+0.059 and +0.049), the "balancing does not reliably fix the load" conclusion survived (H1 failed on both), but every individual share did not; it concludes that claims must be stated at the level that replicates, and proposes more seeds on one machine as the cheaper way to estimate the spread.* Two more: “Why not average only the two well-balanced seeds?” *That selects outcomes after seeing them.* “Why not call a lower maximum share specialization?” *Traffic says nothing about which functions experts learned.*

### 📓 Act: the researcher's log

Create `work/chapters/ch35/log.md` from the [research log template](../code/research/research_log_template.md): **date / question / prediction / setup / result / interpretation / surprise / prediction score / decision / next experiment**. Record the machine, CPU and torch build (they changed the result), and link both runs' `raw.txt`, your table, abstract and recording.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your predicted mean change (a) has the right sign and is within 0.03 nats, *and* your seed count (b) is exactly right; **near** if one of the two is right; **miss** if neither. Explain without rewriting the prediction. State one next experiment with a stopping condition, for example seeds 3–8 on the same machine (under a minute of CPU), stopping when the sign of the mean is clear.

**Spaced practice:** redraw the whiteboard tomorrow and next week without notes; revisit your weakest critique dimension when re-scoring the five skills monthly ([mentor loop](../MENTOR.md)).

**Open questions:**

- Can bias-based routing change this trade-off without an auxiliary loss? [DeepSeek-V3](../paper/explainers/deepseek_v3_2412.19437.md); §35.4's single run gave the lowest share of all.
- How should a follow-up distinguish transient router dynamics from a persistent trade-off? [Chapter 47](47_how_research_works.md).
- When is an apparent difference of a few hundredths of a nat evaluation noise? [Chapter 42](42_evaluation.md).

**Submit for critique:** render the fixed prompt with your files and paste it, with the [rubric](../code/research/rubric.md), into Claude or Codex; include the raw evidence:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch35/log.md ABSTRACT=work/chapters/ch35/abstract.md \
  RESULTS=work/chapters/ch35/results.md RAW=work/chapters/ch35/repeat01/raw.txt \
  > work/chapters/ch35/critique_prompt.txt
```

Save the critique in your log. After the protocol's reflection interval, record **agree / disagree with evidence / next step**, then revise the weakest part.

## ✅ Check yourself

1. An MoE layer has $E=8$ experts of $d_\text{ff}=2048$, $d=1024$, SwiGLU, top-2 routing. How many FFN parameters does it hold, how many does one token use, and what is the FLOP ratio to a dense SwiGLU of the same $d_\text{ff}$? *(Each expert $3\cdot1024\cdot2048 = 6.29$M; held $8\times = 50.3$M plus an $8\times1024$ router; used $2\times6.29$M $+ 8$K $= 12.6$M. A token does $2\times$ the dense FLOPs, because it runs two experts; the parameter count is $8\times$.)*
2. Why does the Switch loss multiply $f_i$ (not differentiable) by $P_i$ (differentiable), and what would go wrong if it used $\sum_i P_i^2$ instead? *($f$ is the actual load, which is what must be balanced; $P$ is the handle the gradient can turn. $\sum P_i^2$ would balance the router's average probabilities, but a router can have uniform average probabilities while every token's argmax is the same expert (small confident differences), so the load would still collapse. The product ties the push on $P_i$ to the real load $f_i$.)*
3. With the balance loss off, our top-1 MoE sent 80% of layer 0's tokens to one expert and still reached about the same validation loss as the balanced one. Why is collapse a problem then? *(At this size the single busy expert is as good as a dense FFN, so quality is not hurt; the loss is in the unused parameters (you paid for four FFNs and use one) and, with expert parallelism, in wall-clock: the device holding the busy expert does all the work while the others idle, and capacity limits would drop its overflow tokens.)*
4. Why is an upcycled MoE with top-2 routing exactly the dense model at initialization but a top-1 Switch-style one not? *(Top-2 weights are a softmax over the two selected logits and sum to 1, and both experts are the dense FFN, so $g_1F(x)+g_2F(x)=F(x)$. Top-1 uses $g=p_{i^*}<1$, so the output is the FFN scaled by the router's probability.)*
5. BM25 ranked ALiBi's paper first for "which paper introduced RoPE?". What kind of error is this, and which component of a RAG system fixes it? *(The retriever answers "where is RoPE discussed?", not "where was it introduced?"; term frequency rewards discussion. A reranker that reads the candidates with the question, or metadata (titles, dates), fixes it; a bigger embedding model alone does not, since MiniLM made the same kind of error with YaRN.)*
6. In §35.12 the reward never mentioned the scratchpad, yet after RL every response has one. State the mechanism in GRPO terms. *(Within a group of 8 samples, scratchpad responses are correct 27% of the time and direct ones 2%, so the group-normalized advantage is positive for scratchpad samples and negative for direct ones almost every time; REINFORCE raises the log-probability of the scratchpad tokens. The style is reinforced because it is correlated with reward, exactly as R1-Zero's "wait" was.)*
7. R1's distilled Qwen-32B scored 72.6 on AIME while the same base trained with RL directly reached 47.0. Give the chapter's two measured analogues of "SFT on a strong teacher's samples beats the student's own RL". *(§35.12: a fresh base copy fine-tuned on 355 correct samples of the RL policy reached 50.0% greedy against 35.5% for SFT on 2,048 human examples; and the RL policy itself only reached that quality because its SFT start could already produce correct chains sometimes. Qwen3's strong-to-weak distillation for its small models is the same choice.)*
8. Two untrained networks already had mutual-$k$-NN alignment 0.159, far above chance 0.010. Does that contradict the Platonic hypothesis? *(No. Random features preserve input similarity (the random CNN agreed with raw pixels at 0.434), so part of any alignment is inherited from the data. The hypothesis is about the increase with competence, which we saw (0.159 → 0.359), and about the direction: the two models moved toward each other, while the CNN moved away from the pixel kernel (0.434 → 0.331) and the ViT moved toward it (0.189 → 0.366).)*

## Sources

Checked on 2026-12-08 against the papers themselves (arXiv PDF text). Page numbers in the lesson refer to the PDF version named here; section, table and equation numbers are the stable locators.

**Primary sources**

1. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. Shazeer, Mirhoseini, Maziarz, Davis, Le, Hinton, Dean, 2017. <https://arxiv.org/abs/1701.06538> (v1), accessed 2026-12-08. Used in §35.2, §35.3, §35.5.
2. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. Fedus, Zoph, Shazeer, JMLR 23 (2022). <https://arxiv.org/abs/2101.03961> (v3), accessed 2026-12-08. Used in the 🧠 block, §35.2–35.5, the 🔬 block.
3. *Mixtral of Experts*. Jiang, Sablayrolles, Roux, Mensch et al., 2024. <https://arxiv.org/abs/2401.04088> (v1), accessed 2026-12-08. Used in §35.2, §35.5.
4. *DeepSeek-V3 Technical Report*. DeepSeek-AI, 2024. <https://arxiv.org/abs/2412.19437> (v2), accessed 2026-12-08. Used in §35.2–35.5, §35.11.
5. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints*. Komatsuzaki, Puigcerver, Lee-Thorp et al., ICLR 2023. <https://arxiv.org/abs/2212.05055> (v2), accessed 2026-12-08. Used in §35.4–35.6.
6. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. Lepikhin, Lee, Xu et al., 2020. <https://arxiv.org/abs/2006.16668> (v1), accessed 2026-12-08. Used in §35.3, §35.5.
7. *GLaM: Efficient Scaling of Language Models with Mixture-of-Experts*. Du, Huang, Dai et al., ICML 2022. <https://arxiv.org/abs/2112.06905> (v2), accessed 2026-12-08. Used in §35.5.
8. *ST-MoE: Designing Stable and Transferable Sparse Expert Models*. Zoph, Bello, Kumar et al., 2022. <https://arxiv.org/abs/2202.08906> (v2), accessed 2026-12-08. Used in §35.3 (router z-loss, eq. 5).
9. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Lewis, Perez, Piktus et al., NeurIPS 2020. <https://arxiv.org/abs/2005.11401> (v4), accessed 2026-12-08. Used in §35.7, §35.8.
10. *Lost in the Middle: How Language Models Use Long Contexts*. Liu, Lin, Hewitt et al., 2023. <https://arxiv.org/abs/2307.03172> (v3), accessed 2026-12-08. Used in §35.8.
11. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. Wei, Wang, Schuurmans et al., NeurIPS 2022. <https://arxiv.org/abs/2201.11903> (v6), accessed 2026-12-08. Used in §35.9.
12. *Large Language Models are Zero-Shot Reasoners*. Kojima, Gu, Reid, Matsuo, Iwasawa, NeurIPS 2022. <https://arxiv.org/abs/2205.11916> (v4), accessed 2026-12-08. Used in §35.9.
13. *Self-Consistency Improves Chain of Thought Reasoning in Language Models*. Wang, Wei, Schuurmans et al., ICLR 2023. <https://arxiv.org/abs/2203.11171> (v4), accessed 2026-12-08. Used in §35.9, §35.12.
14. *ReAct: Synergizing Reasoning and Acting in Language Models*. Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao, ICLR 2023. <https://arxiv.org/abs/2210.03629> (v3), accessed 2026-12-08. Used in §35.9, §35.10.
15. *Toolformer: Language Models Can Teach Themselves to Use Tools*. Schick, Dwivedi-Yu, Dessì et al., 2023. <https://arxiv.org/abs/2302.04761> (v1), accessed 2026-12-08. Used in §35.10.
16. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. DeepSeek-AI (Guo, Yang, Zhang et al.), *Nature* 645, 633–638 (2025). <https://arxiv.org/abs/2501.12948> (v2, 4 January 2026), accessed 2026-12-08. Used in §35.11, §35.12.
17. *PaLM: Scaling Language Modeling with Pathways*. Chowdhery, Narang, Devlin et al., 2022. <https://arxiv.org/abs/2204.02311> (v5), accessed 2026-12-08. Used in §35.8, §35.13.
18. *Textbooks Are All You Need*. Gunasekar, Zhang, Aneja et al., 2023. <https://arxiv.org/abs/2306.11644> (v2), accessed 2026-12-08. Used in §35.14.
19. *The Platonic Representation Hypothesis*. Huh, Cheung, Wang, Isola, ICML 2024. <https://arxiv.org/abs/2405.07987> (v5), accessed 2026-12-08. Used in §35.15.
20. *Qwen3 Technical Report*. Yang, Li, Yang et al. (Qwen Team), 2025. <https://arxiv.org/abs/2505.09388> (v1), accessed 2026-12-08. Used in §35.8, §35.16.
21. *Adaptive Mixtures of Local Experts*. Jacobs, Jordan, Nowlan, Hinton, *Neural Computation* 3(1), 79–87, 1991. <https://doi.org/10.1162/neco.1991.3.1.79> (bibliographic record read through Crossref, accessed 2026-12-08; the article text was not opened). Used in §35.8 (the one PDF without a text layer).

**Secondary sources to expand with**

- This repository's explainers under `paper/explainers/` for sources 1–7, 9, 11 and 14–20 (one page per paper, with the same file stems).
- Fedus, Dean and Zoph, *A Review of Sparse Expert Models in Deep Learning* (2022, arXiv 2209.01667): the survey Mixtral cites for MoE background.
- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (2024, arXiv 2408.15664): the paper DeepSeek-V3 cites for its routing bias.
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020): the retriever inside RAG (its reference [26]).
- Shao et al., *DeepSeekMath* (2024, arXiv 2402.03300): where GRPO was introduced (Chapter 24.8).
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval* (2008), for BM25 and the evaluation of ranked retrieval.

These secondary items are reading suggestions; apart from the explainers they were not opened for this check.

**Unverified claims**

- §35.8: the BM25 idf form being "the variant Lucene uses", the constant $c=60$ as the usual reciprocal-rank-fusion choice, and the size figures for `all-MiniLM-L6-v2` (22M parameters, about 90 MB) and `Qwen/Qwen3-0.6B` (596M parameters, about 1.2 GB) were not checked against the Lucene documentation or the model cards (unverified).
- §35.11: the "sober note" quoted from Appendix B.3.2 of the DeepSeek-R1 paper, the limitations list (§6) and the 2–3 epoch distillation detail were not re-read (unverified).
- §35.13–35.15: the PaLM optimizer and bitwise-determinism quotes, the phi-1 data-pipeline details (§2) and the Platonic paper's equation numbers and CLIP fine-tuning remark were not re-read; the headline numbers of each were (unverified for those details).
- §35.5 and [Chapter 57](57_nemotron.md): the Nemotron expert and parameter counts were not checked here (unverified).

Previous: [Chapter 34: Cloud GPUs with NVIDIA Brev: renting an H200 for the big runs ←](34_brev_cloud_gpus.md)

Next: [Chapter 36: Running your own experiments: one GPU to many →](36_experiments_one_gpu_to_many.md)
