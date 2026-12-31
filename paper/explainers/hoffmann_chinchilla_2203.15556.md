# Training Compute-Optimal Large Language Models
**Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al., 2022** · arXiv 2203.15556 · `paper/03_pretraining_and_scaling/hoffmann_chinchilla_2203.15556.pdf`
**Read this when you reach:** Chapter 22 (budget parameters and tokens before a Spark training run) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

Many large language models had grown in parameter count while remaining near the same training-token budget. A parameter is a learned weight; a training token is a prediction opportunity. A large model with too few learning opportunities may be a poor use of the available compute.

The paper asks a constrained question: with a fixed training-compute budget, which model size and token count minimize final language-model loss? It revisits Kaplan's allocation recommendation rather than denying that larger models can improve when properly trained.

## The key idea, in plain words

Spend additional compute on both a larger model and more training tokens, in roughly equal proportions. **Compute-optimal** means best predicted loss for a given training budget under the studied recipe. It does not mean cheapest deployment, fastest response or the best model under every constraint.

Chinchilla tests the prediction directly: use Gopher's training-compute budget for a smaller model trained on much more text. The smaller model wins many evaluations. The comparison turns a fitted scaling rule into a large-scale practical experiment.

## The method, step by step

Train over **400** models, ranging from **70M** to over **16B** parameters and seeing **5B–500B** tokens. Use several ways to estimate the best resource balance: minima over training curves, fixed-compute sweeps and a fitted loss function. A **FLOP** is a floating-point arithmetic operation; an **IsoFLOP** sweep compares runs using the same number of those operations.

The fitted loss decomposition is:

\[
\widehat L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta},
\qquad C\approx6ND.
\]

- $N$: model parameter count.
- $D$: training tokens processed.
- $\widehat L$: predicted final language-model loss.
- $E$: fitted loss floor, associated with the unpredictability of the text distribution.
- $A,B$: fitted positive coefficients; this $B$ is not batch size.
- $\alpha,\beta$: fitted exponents for parameter and token improvements.
- $C$: approximate training compute in FLOPs.
- $6$: the paper's common dense-Transformer training-cost approximation, including forward and backward computation.

Under a fixed $C$, increasing $N$ forces $D$ downward. Substituting $D=C/(6N)$ into the loss makes the tradeoff explicit: the parameter-related term falls with $N$, but the token-related term rises. The best balance is near the bottom of that curve, not at the biggest possible $N$.

A worked calculation from the reported Chinchilla training quantities: **70B** parameters and **1.4T** training tokens give **20** tokens per parameter. This is the origin of the familiar rule of thumb. It is a useful reference ratio, not a theorem fixing the right corpus size for a tiny model.

For a small experiment, choose several capacities, estimate the available training FLOPs, assign each a compatible token budget, and compare held-out losses. Keep tokenization, text quality and training schedules consistent. The study stresses schedule matching: a learning-rate decay schedule aimed at the actual run length can affect the fitted optimum.

## What they showed (numbers)

Table 2 gives parameter/token compute-scaling exponents of **0.50/0.50** for training-curve minima, **0.49/0.51** for IsoFLOP profiles and **0.46/0.54** for the parametric fit. The Kaplan comparison row is **0.73/0.27**. The methods differ slightly but consistently allocate much more growth to tokens than the earlier recommendation.

The direct model comparison uses Chinchilla's **70B** parameters against Gopher's **280B** at comparable training compute. Table 6 reports five-shot MMLU accuracy of **67.6%** for Chinchilla, **60.0%** for Gopher and **43.9%** for GPT-3. MMLU is a collection of subject-specific multiple-choice questions. The abstract instead says **67.5%**; this explainer preserves the table's value and identifies the discrepancy.

The fixed-compute sweeps are the most important controlled comparison. The final large run validates their predicted direction, but the authors acknowledge limited comparable experiments at the largest scale.

## Why it matters and what came after

[Kaplan](kaplan_scaling_laws_2001.08361.md) provides the earlier allocation fit. [LLaMA](touvron_llama_2302.13971.md) then emphasizes smaller models trained longer for economical inference. [PaLM](chowdhery_palm_2204.02311.md) is a useful large dense-model comparison. These papers optimize related but different objectives; deployment cost can rationally justify training beyond the training-only optimum.

## Where it shows up in this tutorial

[Chapter 12.11](../../tutorial/12_after_the_paper.md) names the Chinchilla rule. [Chapter 22.5 and 22.12](../../tutorial/22_scaling_and_systems.md) connect FLOP estimates and token budgeting to Spark training. `code/15_systems_memory_and_flops.py` handles accounting; `code/train_gpu.py` runs the decoder trainer. The chapter's budget is an illustrative application, not a new fitted optimum for its tiny dataset.

## How to read the paper

Read the introduction, Figure 1 and Table 2 first. Then read the three estimation approaches and the Chinchilla–Gopher evaluation. Finish with Section 5's limitations, especially the limited largest-scale comparisons and mostly single-pass data regime. Save optimizer-fitting details for a second pass.

Compute tokens per parameter, then hold $ND$ fixed and reason about what happens when model size grows. That explains the constraint without requiring advanced calculus.

## Common misreadings

“Undertrained” here is relative to a compute-allocation comparison, not a guarantee that more epochs always help. Twenty tokens per parameter is approximate and recipe-dependent. Repeated tokens and distinct corpus tokens are also different quantities. Finally, compute-optimal training does not minimize lifetime inference cost.

## ✅ Check yourself (3 questions, answers in italics)

1. What stays fixed in an IsoFLOP comparison? *The training arithmetic budget.*
2. Why can a smaller model win? *It can spend the saved per-token compute on more learning opportunities.*
3. What is the reported token-to-parameter ratio? *Chinchilla's 1.4T tokens divided by 70B parameters gives 20.*
