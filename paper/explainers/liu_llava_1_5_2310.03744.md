# Improved Baselines with Visual Instruction Tuning
**Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee, 2023** · arXiv 2310.03744 · `paper/07_multimodal/liu_llava_1_5_2310.03744.pdf`
**Read this when you reach:** Chapter 26 (improving the miniature vision–language model) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

The first LLaVA showed that a simple image encoder, projector, and language model can support visual conversations. But fluent conversation and accurate benchmark answers are different abilities. A model may give a long explanation when the evaluation expects one word. It may also miss details because the image input is too coarse.

Comparing entirely different multimodal systems makes it difficult to identify the cause of improvement. This paper studies changes within the LLaVA framework: answer formatting, connector design, training tasks, image resolution, and language-model size. A **baseline** is a clear reference system against which later changes can be measured.

## The key idea, in plain words

Preserve the basic architecture and improve the recipe. Replace the linear projector with a small nonlinear network, use a higher-resolution CLIP encoder, and mix visual conversation examples with more task-oriented question answering. Tell the model explicitly when a short answer is required.

The resulting LLaVA-1.5 is still image features mapped into the language model's input space, followed by next-token prediction. Its benchmark gains do not require introducing a new attention operator or a complicated query-compression module.

## The method, step by step

1. Start from a CLIP vision encoder and Vicuna language model. Freeze the visual encoder during the standard two training stages.
2. Section 3.3 replaces the single linear projection with a two-layer **multilayer perceptron**, or MLP: a linear map, a nonlinear activation, and another linear map. The nonlinearity lets the connector learn more than a single matrix multiplication.
3. Add academic visual question-answering tasks. **VQA** means answering questions about images. Data involving text reading, object regions, and other visual skills broadens supervision.
4. Append a response-format instruction when a dataset needs a short answer, so the model learns both concise task responses and longer conversations.
5. Increase standard image resolution to 336×336 and use CLIP ViT-L/14 at that resolution. Train feature alignment first, then update the connector and language model on instructions.

The paper specifies the connector architecture in prose. For a concrete coding illustration, choose GELU as the activation (my inference); this PDF names a two-layer MLP but does not specify the activation in that paragraph. Using the first LLaVA paper's feature notation, the shape is:

\[
Z_v=g(X_v),\qquad
H_v=W_2\,\operatorname{GELU}(W_1 Z_v+b_1)+b_2.
\]

- \(X_v\): image; \(g\): frozen vision encoder; \(Z_v\): its patch features.
- \(W_1,W_2\): learned linear maps; \(b_1,b_2\): learned offsets, or biases.
- GELU: Gaussian Error Linear Unit, a smooth nonlinear activation that attenuates negative values and passes large positive values almost unchanged.
- \(H_v\): projected features with width \(d_{model}\) for the language model.

This is an illustrative MLP expression, not a numbered equation from this paper. The input features and projected features remain continuous vectors. The language model still constructs \(Q,K,V\) and uses its ordinary head width \(d_k\) and feed-forward width \(d_{ff}\).

A hand calculation helps show the cost of increasing resolution. With patch side \(p\) and square image side \(R\), patch-token count is

\[
N_{\mathrm{patch}}=(R/p)^2.
\]

- \(R\): image side in pixels; \(p\): patch side in pixels.
- \(N_{\mathrm{patch}}\): patch tokens, excluding any separate special token.

Using the paper's 336 resolution and patch size 14 gives 24 patches per side and 576 patch tokens. At 224 it gives 16 per side and 256 tokens. These are derived counts, not numbers printed in the results table. More detail consumes more language-model sequence positions before the question and answer are included.

```python
# Connector sketch; normal training includes task-format instructions.
projector = Sequential(
    Linear(vision_width, language_width),
    GELU(),
    Linear(language_width, language_width),
)
visual_tokens = projector(frozen_vision(image))
# Insert visual_tokens as the prefix, then supervise assistant answers.
```

Section 3.4 also explores a high-resolution variant, LLaVA-1.5-HD. It divides an image into separately encoded tiles, recombines their features, and includes a resized whole-image view for global context. That is a separate variant, not the standard 336-resolution model.

## What they showed (numbers)

Table 3's standard Vicuna-13B model uses 558K alignment samples and 665K instruction-tuning samples. Here K means thousand, and 13B describes roughly thirteen billion language-model parameters. The table reports:

| Benchmark | LLaVA-1.5 13B | Qwen-VL-Chat |
|---|---:|---:|
| VQAv2 | 80.0 | 78.2 |
| GQA | 63.3 | 57.5 |
| VizWiz | 53.6 | 38.9 |
| TextVQA | 61.3 | 61.5 |

These are each benchmark's answer scores; do not average them without a defined protocol. Stars in the original table mark benchmarks whose training images or annotations were used. VQAv2 and GQA are marked for LLaVA-1.5, so they are not unseen-task evidence. The specialist PaLI-X row also beats these results on several tasks; “best” claims depend on the comparison set.

Table 4 gives MME 1531.3 and MM-Vet 36.1 for the standard 13B model, compared with original LLaVA-7B at 809.6 and 25.5. MME is an aggregate benchmark score, not a percentage accuracy, and this comparison changes both recipe and language-model size.

The more revealing Table 2 ablation adds the MLP after the formatting change: MME rises from 1323.8 to 1355.2 and MM-Vet from 26.3 to 27.8. Later rows add data and scale. The whole improvement should not be credited to the MLP alone. Section 3.3 reports roughly 6 hours of alignment and 20 hours of instruction tuning on eight A100 GPUs, not a DGX Spark measurement.

## Why it matters and what came after

This paper makes a strong reference recipe easier to inspect and reproduce. Read [LLaVA](liu_llava_2304.08485.md) for the original stages, [CLIP](radford_clip_2103.00020.md) for the visual representation, and [Flamingo](alayrac_flamingo_2204.14198.md) for a different connector. (my inference) Controlled recipe comparisons are especially useful before spending effort on a more complex bridge.

## Where it shows up in this tutorial

Chapter 26.10 contrasts linear and MLP connectors and cites the alignment and instruction sample counts. `code/18_vision_transformer.py` implements `MiniVLM` with a linear projector and `train_vlm` for staged training. Replacing that projector with an MLP illustrates one change, but the code does not reproduce LLaVA-1.5's data mixture, CLIP resolution, or large language model.

## How to read the paper

Read Sections 3.1–3.3 with Table 2, then Tables 3–4 and their footnotes. Figure 2 explains the HD variant. Table 9 gives training settings when you are ready to implement. Skip qualitative conversation galleries initially. Compute both patch counts by hand and explain why the extra tokens affect memory and training time.

## Common misreadings

The standard model and HD model are different rows. The reported training cost assumes an eight-A100 node. More accurate short answers are partly a formatting and supervision change. A simple connector does not imply a small overall model, and a benchmark trained on during instruction tuning is not a new-task zero-shot test.

## ✅ Check yourself (3 questions, answers in italics)

1. Why insert GELU between linear maps? *Without a nonlinearity, their composition is still a single linear map, apart from bias.*
2. What does a result-table star tell you? *The benchmark's training images or annotations were seen in training.*
3. Why can higher resolution slow the language model? *It supplies more visual prefix tokens to process.*
