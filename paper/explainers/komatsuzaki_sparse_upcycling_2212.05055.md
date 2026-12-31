# Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints
**Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp, Carlos Riquelme, Basil Mustafa, Joshua Ainslie, Yi Tay, Mostafa Dehghani, Neil Houlsby, 2022** · arXiv 2212.05055 · `paper/08_mixture_of_experts/komatsuzaki_sparse_upcycling_2212.05055.pdf`
**Read this when you reach:** Chapter 22 (reusing training investment when expanding a model) · **Difficulty:** 3/5 · **Time:** ~9 min

Version note: this is the 2023 ICLR version of the 2022 preprint.

## The problem (what was broken before)

Training a large model from random weights is expensive. A **checkpoint** stores learned parameters so training or inference can resume. Many dense checkpoints already exist, but turning one into a larger sparse model could seem to require starting training again.

The authors ask whether that earlier computation can be reused. They call the earlier training investment a **sunk cost**, meaning it has already been spent. Their goal is to expand a trained model's capacity and improve it with a smaller additional budget than training a new sparse model from scratch.

## The key idea, in plain words

Copy each chosen dense FFN into several independent experts. Keep the existing attention, embeddings, normalization, and other layers. Add a randomly initialized router, then continue training.

The experts begin with useful identical weights instead of unrelated random weights. Routing sends them different training examples, so they can gradually diverge. **Upcycling** means converting the old model into a new architecture while preserving useful learned weights. It is different from ordinary fine-tuning, which usually keeps the architecture fixed.

## The method, step by step

First, load the dense checkpoint. Choose which feed-forward layers to expand. The paper normally replaces half the MLP layers. **MLP**, multilayer perceptron, is another name used here for the position-wise feed-forward network.

Second, create an expert bank at each chosen layer and copy the original MLP into every expert. These must be independent parameter copies: merely storing several references to the same module would keep them tied together. Copy all unchanged layers directly.

Third, initialize routers and select a routing method. **Token-choice routing** lets each token choose its highest-scoring experts. **Expert-choice routing** instead lets each expert choose its highest-scoring tokens from the batch. Expert choice fixes the number of tokens each expert handles, but different tokens can receive different numbers of expert assignments.

The paper uses expert choice in vision and language encoders. It uses top-two token choice in the language decoder, avoiding a mismatch between batch-based training and step-by-step generation.

The method is described algorithmically rather than through a single central numbered equation. Its initialization can be written as:

\[
\theta_{\ell,i}^{\text{expert}}\leftarrow\theta_\ell^{\text{dense}},\qquad
y_\ell(x)=\sum_{i\in\mathcal A_\ell(x)}g_{\ell,i}(x)E_{\ell,i}(x).
\]

- \(\ell\): a layer chosen for expansion.
- \(i\): expert index within that layer.
- \(\theta_\ell^{\text{dense}}\): the original FFN parameters.
- \(\theta_{\ell,i}^{\text{expert}}\): an independent copy used by expert \(i\).
- \(\leftarrow\): assignment during initialization, not a learned equality constraint.
- \(x\): the token representation, width \(d_{\text{model}}\).
- \(\mathcal A_\ell(x)\): experts assigned to that token by the chosen routing method.
- \(g_{\ell,i}(x)\): their output combination weights.
- \(E_{\ell,i}\): expert network, whose hidden width maps to \(d_{\text{ff}}\).
- \(y_\ell\): the new expert-layer output.

For a constructed example, an old FFN returns (2, −1). Two exact copies return the same vector. If both process the token with weights 0.7 and 0.3, their weighted output is again (2, −1). However, copying alone does not guarantee exact preservation: dropped assignments, expert-choice coverage, or weights that do not sum to one can change the output. The paper observes an initial quality drop after conversion.

A minimal copying sketch is:

```python
from copy import deepcopy

experts = [deepcopy(dense_ffn) for _ in range(n_experts)]
router = make_random_router(d_model, n_experts)
# Copy unchanged layers, insert the expert bank, continue training.
```

Fourth, resume training within an additional computation budget. Compare with continuing the dense model and with training sparse models from scratch. Compare elapsed compute as well as step count: an expanded model can cost more per step. Attention's \(Q,K,V,h,d_k\) remain part of the copied attention layers, not the new router.

## What they showed (numbers)

The abstract reports improvements for T5 Base, Large, and XL and for Vision Transformer Base and Large using approximately 50% of the original dense pretraining cost as additional computation. It also reports outperforming sparse models trained from scratch on 100% of that original dense budget. The main results are curves; this is not a claim of universally halving total training cost.

For exact readable table values, Appendix B.1, Table 2 gives an L/32 vision routing comparison. All dense-start rows begin from seven epochs of pretraining and receive seven extra epochs:

| Continuation | JFT validation Prec@1 | ImageNet ten-shot accuracy |
|---|---:|---:|
| Dense | 49.60 | 73.59 |
| Expert choice, capacity 1 | 51.91 | 74.04 |
| Top-one token choice | 51.51 | 74.40 |
| Expert choice, capacity 2 | 52.80 | 74.83 |
| Top-two token choice | 52.88 | 74.91 |

**Prec@1** measures whether the highest-ranked prediction is correct under the dataset's evaluation rule. **Ten-shot** uses ten labeled training examples per class for the transfer evaluation. These columns describe different evaluations, not interchangeable accuracy estimates.

The important routing ablation shows both routing methods can beat dense continuation. Top-two is slightly higher in these per-step values, while expert choice is slightly faster; the paper favors expert choice when comparing training time. Figure 6 additionally varies how much dense pretraining occurs before conversion and finds fairly consistent gains after further training. Avoid reading those curves as exact numbers absent from extraction.

## Why it matters and what came after

[Switch](fedus_switch_transformers_2101.03961.md) explains sparse Transformer training, while [GShard](lepikhin_gshard_2006.16668.md) explains distributing experts. Upcycling contributes a way to initialize them from existing work. [T5](raffel_t5_1910.10683.md) supplies the language architecture, and [Mixtral](jiang_mixtral_of_experts_2401.04088.md) provides another sparse model to understand afterward. This paper does not establish that Mixtral used its recipe.

## Where it shows up in this tutorial

No existing chapter names sparse upcycling. It belongs after Chapter 12.10 and Chapter 22's training-budget discussion. `upcycle` and `stage_upcycle` in `code/19_moe_rag_agents.py` explicitly implement the copying experiment and label it planned Chapter 35.6. That Markdown chapter is currently absent. The local demonstration uses token-choice experts, so it does not reproduce the paper's expert-choice encoder setup.

## How to read the paper

Start with Figure 1, Section 3, and the main comparison curves. Then read Section 3.1 for routing and optimizer choices and Appendix B.1 for the table above. Skip vision-data and optimizer appendices initially. Work out when copied expert outputs preserve the original FFN output and when they do not.

## Common misreadings

Copying weights does not mean sharing weights forever. Additional cost is not total historical cost. Equal training steps do not guarantee equal computation. Expert choice is not token top-k under another name. Finally, an initial quality drop is compatible with useful eventual improvement.

## ✅ Check yourself (3 questions, answers in italics)

1. Which weights are randomly initialized? *The new router; the experts are copied from the dense FFN.*
2. Why can copied experts diverge? *They are independent parameters and receive different routed training cases.*
3. Why use token choice in the decoder? *It avoids relying on batch-level expert selection during one-token-at-a-time generation.*
