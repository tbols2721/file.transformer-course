# Masked Autoencoders Are Scalable Vision Learners
**Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick, 2021** · arXiv 2111.06377 · `paper/07_multimodal/he_mae_2111.06377.pdf`
**Read this when you reach:** Chapter 26 (learning image features before supervised training) · **Difficulty:** 3/5 · **Time:** ~9 min

## The problem (what was broken before)

A large Vision Transformer can overfit a modest labeled image collection: it learns training-specific details that do not help on new images. **Pretraining** means learning useful parameters before the final task. Can images provide their own pretraining targets, without requiring a person to label every object?

Language models can learn from missing words. Images also contain redundant information, but neighboring pixels often make small missing regions easy to guess. Merely copying nearby colors may not teach useful object features. MAE asks how to make reconstruction challenging and affordable enough to train a large encoder.

## The key idea, in plain words

A **masked autoencoder**, or MAE, removes many image patches and predicts their pixels from the remaining patches. An autoencoder is a network that encodes an input into features and decodes those features to reconstruct the input.

The important asymmetry is that the large encoder sees only visible patches. A smaller decoder receives those encoded features plus placeholders for missing patches. After pretraining, discard the decoder and use the encoder for recognition. “Self-supervised” means the original image supplies the target; it does not mean that later classification evaluation uses no labels.

## The method, step by step

1. Split an image into patches and linearly embed each patch. Add position information so a feature still knows where it belongs.
2. Randomly hide 75% of patches, the paper's standard setting. Send only the remaining patches through the encoder. There are no placeholder mask tokens in this encoder input.
3. Project encoder outputs to decoder width. Insert a shared learned mask token for each missing location, restore spatial order, and add decoder position embeddings.
4. Run the small decoder. A final linear layer predicts a vector of pixel values for each patch.
5. Compute mean squared error only on masked patches. Fine-tune the encoder afterward for a labeled task, or freeze it and train a linear classifier to assess its features.

Section 3 states the reconstruction objective in words. Written mathematically here, it is:

\[
\mathcal L_{\mathrm{MSE}}=
\frac{1}{|\mathcal M|P}
\sum_{i\in\mathcal M}\sum_{j=1}^{P}
(\hat x_{ij}-x_{ij})^2.
\]

- \(\mathcal M\): indices of masked patches; \(|\mathcal M|\) is their count.
- \(P\): number of pixel-channel values in each flattened patch.
- \(x_{ij}\): target value \(j\) in patch \(i\).
- \(\hat x_{ij}\): corresponding decoder prediction.
- \(\mathcal L_{\mathrm{MSE}}\): mean squared error, averaging squared prediction differences.

This is a mathematical restatement of the described loss, not a numbered equation copied from the paper. Its stronger variant normalizes each target patch using that patch's mean and standard deviation before reconstruction. This makes the task less dominated by absolute brightness.

For a constructed hand example, take four patches and mask three. Only one patch enters the encoder. If one masked patch has target values \([0,1]\) and predictions \([0.2,0.8]\), its mean squared error is \((0.04+0.04)/2=0.04\). Repeat the calculation for the other masked patches and average. Predictions for the visible patch do not contribute to this loss.

```python
# Shape sketch; restore places visible and missing tokens correctly.
visible = patch_tokens[keep_indices]
encoded = encoder(visible)
full = restore(project(encoded), mask_token, original_order)
pred = decoder(full + decoder_positions)
loss = ((pred[masked] - target[masked]) ** 2).mean()
```

The encoder uses the tutorial's \(Q,K,V\) attention and feed-forward layers. Its feature width is \(d_{model}\); the decoder has its own, typically smaller, width. Reducing encoder token count saves work in attention and in the per-token projections and feed-forward network. A shorter sequence therefore matters even if an optimized attention implementation avoids storing all scores.

## What they showed (numbers)

Table 3 compares end-to-end fine-tuned ImageNet-1K top-1 accuracy. **Fine-tuning** means updating pretrained parameters on the final task; top-1 means the highest-scoring label is correct.

| Method | ViT-B | ViT-L |
|---|---:|---:|
| Training from scratch, authors' implementation | 82.3% | 82.6% |
| MoCo v3 | 83.2% | 84.1% |
| BEiT | 83.2% | 85.2% |
| MAE | 83.6% | 85.9% |

MAE uses ImageNet-1K images for pretraining. BEiT's tokenizer was pretrained on additional DALLE data, a difference noted in the table caption. MAE's ViT-H reaches 86.9% at image size 224 and 87.8% at 448; retain the resolution when quoting that headline.

Table 1(c)'s key ablation removes mask tokens from the encoder. Fine-tuned accuracy rises from 84.2% to 84.9%, while **linear probing**, training only a linear classifier on frozen features, rises from 59.6% to 73.5%. Table 2 reports ViT-L training time dropping from 42.4 to 15.4 hours, a 2.8× speedup on the stated TPU setup. That is a measured training result, not a DGX Spark runtime prediction.

## Why it matters and what came after

MAE shows that simple pixel reconstruction can prepare a large encoder for recognition. It does not establish that good reconstruction alone guarantees good classification. [BERT](devlin_bert_1810.04805.md) supplies the missing-input analogy; [ViT](dosovitskiy_vit_2010.11929.md) supplies the patch encoder. [DeiT](touvron_deit_2012.12877.md) is a supervised alternative, while [DiT](peebles_xie_dit_2212.09748.md) predicts noise for generation rather than missing pixels for encoder pretraining.

## Where it shows up in this tutorial

Chapter 26.7 describes MAE's masking and asymmetric encoder–decoder. `code/18_vision_transformer.py` provides `patchify`, `unpatchify`, and `ViT` for the supporting shapes. It does not implement MAE pretraining. The decoder described here is a separate paper component, not the tutorial's text-generating GPT decoder.

## How to read the paper

Start with Figure 1 and Section 3. Read Table 1(c), Table 2, and then Table 3. Figure 5 explains masking ratios; Figure 9 shows why linear probing and fine-tuning can tell different stories. Skip transfer-task implementation details initially. By hand, place visible outputs and mask tokens back into a small patch grid and calculate a masked-only loss.

## Common misreadings

A mask token enters the decoder, not the encoder. Removing patches does not erase their positions: visible tokens retain position information. MAE predicts continuous pixels, not a word vocabulary. The classification results require supervised evaluation after self-supervised pretraining. The initial release was in 2021; the conference publication was CVPR 2022.

## ✅ Check yourself (3 questions, answers in italics)

1. Where do missing-patch placeholders first appear? *In the decoder.*
2. Which reconstruction errors enter the loss? *Those on masked patches only.*
3. What remains after pretraining for recognition? *The encoder; the reconstruction decoder is discarded.*
