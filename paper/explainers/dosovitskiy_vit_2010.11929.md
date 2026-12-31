# An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
**Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby, 2020; ICLR 2021** · arXiv 2010.11929 · `paper/02_architecture/dosovitskiy_vit_2010.11929.pdf`
**Read this when you reach:** Chapter 26 (turn images into tokens for the existing encoder) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
Convolutional neural networks dominated image recognition. A **convolution** applies a shared filter to local neighborhoods of pixels. Earlier attention-based vision systems often kept convolutional components or introduced special attention structures for images.

The authors ask whether a standard Transformer encoder can process images directly, with only a simple conversion at its input. Their task is **image classification**, assigning an image a category. The challenge is both architectural and statistical: an image has a grid structure, and a general Transformer must learn useful visual relationships from data.

## The key idea, in plain words
Cut an image into fixed-size square patches. Flatten each patch into a vector and project it into the Transformer's feature width. Those projected patches become tokens.

Add positional embeddings and a learned classification token, then use an ordinary encoder. The output state of the classification token summarizes information for the final classifier. This model is the **Vision Transformer**, or ViT. A patch is analogous to an input token, but it is not literally an image word with an independently defined meaning.

## The method, step by step
The paper's patch count and initial sequence are:

\[
N=\frac{HW}{P^2},\qquad
z_0=[x_{\mathrm{class}};x_p^1E;\ldots;x_p^NE]+E_{\mathrm{pos}}.
\]

- \(H,W\): image height and width in pixels.
- \(P\): square patch width and height, assuming dimensions divide evenly.
- \(N\): number of patch tokens.
- \(C\): image channels, such as red, green, and blue.
- \(x_p^i\): flattened patch \(i\), containing \(P^2C\) numbers.
- \(E\): learned projection matrix of shape \((P^2C)\times D\).
- \(D\): encoder feature width, called \(d_{\text{model}}\) in the tutorial.
- \(x_{\mathrm{class}}\): learned classification-token vector of width \(D\).
- \(E_{\mathrm{pos}}\): learned position vectors with shape \((N+1)\times D\).
- \(z_0\): initial token sequence supplied to the encoder.
- Semicolons: concatenation along the sequence axis.

First extract patches in a consistent order. Then apply the same projection to every patch. Prepend the classification vector, add a position vector to each sequence position, and process the complete sequence through the encoder. Unlike a causal language model, this encoder allows each patch to attend to all patches.

Teaching example: use a four-by-four image with one channel and two-by-two patches. There are four patches, each flattened to four values. With feature width three, the projection is a four-by-three matrix. Adding the classification token makes the encoder sequence length five. These dimensions are for hand calculation, not the paper's experimental model sizes.

```python
# patches: [batch, N, P*P*C]
tokens = patch_projection(patches)
cls = class_token.expand(tokens.shape[0], -1, -1)
z = torch.cat((cls, tokens), dim=1) + position_embeddings
encoded = encoder(z)  # full, bidirectional self-attention
class_logits = classifier(encoded[:, 0])
```

The encoder uses normalization before attention and before the feed-forward branch, with residual additions afterward. The final classification representation is normalized. A **classification head** is the last trainable mapping from that representation to category scores.

Patch size also changes cost. Halving patch width at fixed image dimensions quadruples the number of patch tokens. Since full attention compares token pairs, its patch-to-patch score count then grows by a factor of sixteen. This is derived shape arithmetic, not a reported speed measurement. Finer patches retain finer spatial detail but require more computation.

When fine-tuning at a higher image resolution, the sequence has more patches. The paper interpolates the learned patch-position embeddings across their spatial grid while treating the classification position separately. **Fine-tuning** means further training a pretrained model on a target task.

## What they showed (numbers)
Table 2 reports ImageNet accuracy **88.55 ± 0.04%** for ViT-H/14 and **87.76 ± 0.03%** for ViT-L/16, pretrained on JFT-300M. The ResNet-based BiT-L comparison gets **87.54 ± 0.02%**. Reported pretraining costs are **2.5k**, **0.68k**, and **9.9k TPUv3-core-days**, respectively. A core-day measures one TPU core used for one day.

With public ImageNet-21k pretraining, ViT-L/16 instead gets **85.30 ± 0.02%**. The data source matters: comparing that number directly with JFT-trained models without naming the datasets would mislead the reader.

The key data-scale comparison appears in Figure 3: Transformers are weaker than comparable convolutional models with insufficient pretraining data, then benefit substantially from larger datasets. Appendix D.4 also investigates position encoding. The central lesson is not “vision needs no prior structure,” but that sufficient data can compensate for weaker image-specific preferences in this setup.

## Why it matters and what came after
[ResNet](https://arxiv.org/pdf/1512.03385) supplies an important convolutional baseline. [DeiT](touvron_deit_2012.12877.md) investigates more data-efficient vision-Transformer training. [CLIP](radford_clip_2103.00020.md) connects image representations with text. [MAE](he_mae_2111.06377.md) studies learning image representations by reconstructing masked patches. They build on different aspects of the patch-token approach.

## Where it shows up in this tutorial
[Chapter 26.2](../../tutorial/26_beyond_text.md) derives image patches, and Chapter 26.3 builds a ViT around the existing encoder. `code/18_vision_transformer.py` contains the implementation and comparisons with other classifiers. Chapters 26.6 and 26.7 examine positions and limited data. These small tutorial experiments demonstrate mechanisms rather than reproduce JFT-scale pretraining.

## How to read the paper
Start with Figure 1 and Equations 1–4. Read Table 2 with its pretraining labels, then Figure 3 and the conclusion. Skip the extensive optimizer grid initially. Compute patch dimensions and encoder sequence length by hand; then recalculate after changing patch size.

## Common misreadings
The title does not require every ViT to use sixteen-pixel patches. Patch extraction still introduces spatial structure. Global attention does not eliminate the need for positional information. Strong large-data results do not guarantee success training a large ViT from scratch on a tiny dataset.

## ✅ Check yourself (3 questions, answers in italics)
1. What replaces word embeddings? *Learned linear projections of flattened image patches.*
2. Which output feeds the classifier? *The final normalized classification-token representation.*
3. Why does smaller patch size cost more? *It increases token count, and full attention compares pairs of tokens.*
