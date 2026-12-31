# Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
**Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo, 2021** · arXiv 2103.14030 · `paper/07_multimodal/liu_swin_2103.14030.pdf`
**Read this when you reach:** Chapter 26 (local image attention and feature hierarchies) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Image classification assigns one label to an image. **Object detection** must locate objects, usually with rectangles called bounding boxes. **Semantic segmentation** assigns a category to each pixel. The latter tasks need detailed spatial information and must recognize objects at different sizes.

A plain Vision Transformer uses one patch scale and lets every patch attend to every other patch. For a long sequence this creates a large attention-score matrix. High-resolution images make this expensive. Swin asks how a Transformer can become a general **backbone**, the feature-producing network that feeds different task-specific output modules.

## The key idea, in plain words

Attend inside small windows, then move the window boundaries in the next layer. A patch that could not meet a neighbor across a boundary can meet it after the shift. Periodically merge neighboring patches to build a hierarchy: many detailed tokens near the input, fewer broader tokens deeper in the network.

This preserves familiar attention operations while giving them image-specific structure. Locality becomes a design choice rather than something the model must discover entirely from data.

## The method, step by step

1. Section 3.1 starts with non-overlapping patches of 4×4 RGB pixels. RGB means red, green, and blue color channels. Flattening gives 48 values per patch; a linear layer maps them to width \(C\).
2. Partition tokens into windows. Each attention head compares only patches within its window.
3. Alternate regular window attention with shifted-window attention. The efficient implementation cyclically shifts the feature grid, partitions it, applies a mask, then reverses the shift. The mask prevents artificial connections created by wrapping opposite image edges together.
4. Between stages, concatenate each group of neighboring 2×2 tokens, then project width \(4C\) to \(2C\). Token count falls while channel width increases.

Section 3.2 gives the attention rule:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{SoftMax}\!\left(QK^T/\sqrt d+B\right)V.
\]

- \(Q,K,V\): query, key, and value matrices for one window and one head.
- \(d\): query/key width, the tutorial's \(d_k\).
- \(B\): learned relative-position bias; an entry adjusts a score according to the patches' horizontal and vertical displacement.
- Softmax operates across the keys available to each query.

The head outputs are combined as usual. Stage width \(C\) plays the role of \(d_{model}\); the paper's feed-forward expansion is four times the stage width, corresponding to \(d_{ff}\). Heads still use the tutorial's \(h\)-head organization.

The paper also compares computation, omitting softmax costs:

\[
\Omega(\mathrm{MSA})=4hwC^2+2(hw)^2C,\qquad
\Omega(\mathrm{W\!\! -MSA})=4hwC^2+2M^2hwC.
\]

- \(h,w\): token-grid height and width here; this \(h\) is **not** the tutorial's number of heads.
- \(C\): feature width.
- \(M\): window side length in patches.
- \(\Omega\): operation-count expression; MSA means multi-head self-attention, and W-MSA restricts it to windows.

The first term covers linear projections. The second covers attention matrix products. With fixed window size and width, the window expression grows linearly with the number of patches.

For a constructed tiny example, use a 4×4 token grid with 2×2 windows. Global attention has 16×16 = 256 score entries per head. Four windows each need 4×4 entries, totaling 64. Shifting changes which pairs can interact without changing that count. This counts scores, not total runtime: projections, masks, and data movement still cost work.

## What they showed (numbers)

Table 1(a) compares ImageNet-1K training. **Top-1 accuracy** measures whether the highest-scoring class is correct.

| Model | Input resolution | Top-1 |
|---|---:|---:|
| DeiT-S | 224×224 | 79.8% |
| Swin-T | 224×224 | 81.3% |
| DeiT-B | 224×224 | 81.8% |
| Swin-B | 224×224 | 83.5% |

The PDF's nearby prose prints 83.3% for Swin-B, disagreeing with its table. This explainer uses the table's 83.5% and preserves that discrepancy rather than silently correcting it.

Table 3 reports Swin-L at 53.5 mIoU on ADE20K versus SETR at 50.3. **mIoU**, mean intersection over union, averages how much predicted regions overlap true category regions. Swin-L here uses ImageNet-22K pretraining. This is not the smaller-data setting of Table 1(a).

The crucial ablation is shifted versus fixed windows. Section 4.4, discussing Table 4, reports improvements of 1.1 percentage points in ImageNet accuracy, 2.8 box AP on COCO, and 2.8 mIoU on ADE20K. **AP**, average precision, summarizes detection quality across confidence thresholds; it is not classification accuracy.

## Why it matters and what came after

Swin supplies spatial feature maps at several scales, making attention useful beyond one image label. Compare [ViT](dosovitskiy_vit_2010.11929.md), [DeiT](touvron_deit_2012.12877.md), and [MAE](he_mae_2111.06377.md): global patch attention, improved supervised training, and masked pretraining are separate choices. (my inference) Reading these together makes “vision Transformer” a family of design decisions rather than one fixed architecture.

## Where it shows up in this tutorial

Chapter 26.7 explains shifted windows and patch merging. Chapter 26.2 teaches the patch conversion. `code/18_vision_transformer.py` contains `patchify` and the global-attention `ViT`; it does not implement Swin windows, shifting, or merging. Use that code to understand the input shape before extending the attention mask and stage structure.

## How to read the paper

Read Figures 2–4 with Sections 3.1–3.2 first. Trace a patch across two window partitions. Then read Table 4 before the larger benchmark tables: it tests the central architectural claim. Skip detection framework details and training schedules on a first pass. Compute the tiny score counts by hand and explain where information can cross a boundary.

## Common misreadings

Shifted windows do not make every layer globally connected. Information travels across layers. A cyclic shift without the boundary mask gives incorrect wraparound neighbors. “Linear complexity” assumes fixed window size and concerns growth with patch count; it does not promise constant cost or faster execution for every input.

## ✅ Check yourself (3 questions, answers in italics)

1. Why shift windows? *To exchange information across previous window boundaries.*
2. What does patch merging change? *It reduces spatial token count and increases feature width.*
3. Is \(B\) an added input embedding? *No; it biases attention scores according to relative displacement.*
