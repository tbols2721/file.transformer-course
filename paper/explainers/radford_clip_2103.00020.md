# Learning Transferable Visual Models From Natural Language Supervision
**Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever, 2021** · arXiv 2103.00020 · `paper/07_multimodal/radford_clip_2103.00020.pdf`
**Read this when you reach:** Chapter 12 (beyond text), then Chapter 26 (implementing image–text alignment) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

A conventional image classifier learns a fixed list of labels. To recognize a new concept, you often need a new labeled dataset and another training run. Meanwhile, images on the web already have accompanying text: captions, descriptions, and other language written by people.

CLIP asks whether this language can teach transferable image features. **Transfer** means using knowledge learned during one training setup on another task. The goal is not just to classify the categories in a single benchmark, but to let natural language specify the categories at test time.

## The key idea, in plain words

CLIP, Contrastive Language–Image Pre-training, trains two encoders. One maps an image to a vector; the other maps its text to a vector of the same width. Matching pairs should have high similarity, while mismatched pairs in the training batch should have lower similarity.

**Contrastive learning** means learning by comparing matches with alternatives. Here the alternatives come from other examples in the batch. After training, encode class descriptions such as “a photo of a dog.” Choose the description most similar to the image. This is **zero-shot classification**: no labeled examples from the target classification task are used to fit a new classifier.

## The method, step by step

1. Collect paired images and text. Section 2.2 describes a dataset of 400 million pairs.
2. Run separate image and text encoders. The paper tests CNN and Vision Transformer image encoders; its text encoder is a Transformer.
3. Linearly project both outputs to a shared width. Normalize each projected vector to unit length. Their dot product is now **cosine similarity**, a measure of directional agreement.
4. Compute all image–text similarities within the batch. Each image's correct text is its paired example; each text's correct image is likewise its pair.
5. Apply cross-entropy in both directions and average. Update both encoders and the learned score scale.

Figure 3's pseudocode can be written mathematically as:

\[
S_{ij}=e^t I_i^T T_j,\qquad
\mathcal L=-\frac{1}{2n}\sum_{i=1}^n
\left[
\log\frac{e^{S_{ii}}}{\sum_{j=1}^n e^{S_{ij}}}
+\log\frac{e^{S_{ii}}}{\sum_{j=1}^n e^{S_{ji}}}
\right].
\]

- \(I_i,T_j\): unit-normalized image and text embeddings.
- \(n\): batch size, meaning the number of paired examples processed together.
- \(S_{ij}\): score for image \(i\) against text \(j\).
- \(t\): learned log scale from Figure 3; \(e^t\) is the inverse temperature.
- \(\mathcal L\): mean bidirectional contrastive loss; the diagonal contains correct pairs.

A **temperature** controls how sharply softmax favors high scores. The paper initializes its temperature to 0.07 and limits score scaling to 100 (Section 2.5). These concern the contrastive classifier, not the attention layer's \(1/\sqrt{d_k}\) factor. The shared embedding width need not equal either encoder's \(d_{model}\). Within each Transformer, \(Q,K,V\), heads, and \(d_{ff}\) retain their usual meanings.

For a constructed two-pair example, use unit vectors \(I_1=T_1=[1,0]\), \(I_2=T_2=[0,1]\), and scale one. The score matrix has ones on the diagonal and zeros elsewhere. Each correct pair has probability \(e/(e+1)\), about 0.731, so the symmetric mean loss is about 0.313. Perfectly matching directions do not give zero loss at a finite scale.

```python
# PyTorch-shaped sketch: images and texts are already encoded.
i = normalize(image_projection(images), dim=-1)
t = normalize(text_projection(texts), dim=-1)
scores = logit_scale.exp() * (i @ t.T)
target = arange(len(i))
loss = (cross_entropy(scores, target)
        + cross_entropy(scores.T, target)) / 2
```

For classification, replace batch captions with class prompts. No new output head is required. Averaging embeddings from several phrasings is **prompt ensembling**: combining descriptions to reduce dependence on one wording.

## What they showed (numbers)

Table 1 compares zero-shot classification with Visual N-Grams, an earlier method using text supervision.

| Dataset | Visual N-Grams | CLIP |
|---|---:|---:|
| aYahoo | 72.4% | 98.4% |
| ImageNet | 11.5% | 76.2% |
| SUN | 23.0% | 58.5% |

The paper states that the ImageNet result matches the original supervised ResNet-50 without training on ImageNet's labeled examples. It does not mean CLIP trained without supervision: paired web text supplies supervision.

The most useful controlled comparison for a beginner concerns prompts. Section 3.1.4 reports a 1.3 percentage-point ImageNet gain from a photo-style prompt over bare class names, and a further 3.5 points from ensembling 80 prompts. Figure 5's broader comparison finds zero-shot CLIP ahead of a supervised linear classifier on ResNet-50 features on 16 of 27 datasets. Transfer is uneven, not universal.

## Why it matters and what came after

CLIP turns language into a task interface for image features. [ViT](dosovitskiy_vit_2010.11929.md) explains one of its encoders. [LLaVA](liu_llava_2304.08485.md) reuses CLIP patch features to support generated answers rather than similarity-based classification. [Flamingo](alayrac_flamingo_2204.14198.md) uses a separately contrastively trained visual encoder and a different bridge to language. Both extend the idea of connecting visual and textual representations, but neither is simply CLIP's loss with a bigger output vocabulary.

## Where it shows up in this tutorial

Chapter 12.13 introduces models beyond text. Chapter 26.8 derives CLIP's loss and zero-shot classification. `code/18_vision_transformer.py` implements `CLIP`, `clip_loss`, and `zero_shot_classify`. The tutorial uses a small digit dataset and character text encoder; these illustrate the mechanism rather than reproduce web-scale benchmark scores.

## How to read the paper

Read Figure 1, then Figure 3 with Sections 2.3–2.5. Read Table 1 and Section 3.1.4 before studying the many transfer plots. Skip the large model-by-dataset appendix tables initially, then return when checking a specific claim. Compute both row and column softmax losses for the tiny matrix above.

## Common misreadings

CLIP does not generate captions. It scores image–text agreement. The batch diagonal encodes paired identity, not an explicit object class. Different captions can still describe the same thing, which complicates treating every other pair as a negative. Zero-shot does not guarantee that similar images or concepts were absent from web pretraining, and prompt wording is part of evaluation.

## ✅ Check yourself (3 questions, answers in italics)

1. Why normalize embeddings? *To compare direction using cosine similarity rather than arbitrary vector length.*
2. What supplies the cross-entropy labels? *The known pairing positions in the batch.*
3. How do you add a class at inference? *Encode a description of it and compare its embedding with the image.*
