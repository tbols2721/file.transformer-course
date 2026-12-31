# Training data-efficient image transformers & distillation through attention
**Hugo Touvron, Matthieu Cord, Matthijs Douze, Francisco Massa, Alexandre Sablayrolles, Hervé Jégou, 2020** · arXiv 2012.12877 · `paper/07_multimodal/touvron_deit_2012.12877.pdf`
**Read this when you reach:** Chapter 26 (training image Transformers with limited data) · **Difficulty:** 2/5 · **Time:** ~9 min

## The problem (what was broken before)

A Vision Transformer, or ViT, cuts an image into patches and treats each patch as a token. Its attention layers resemble the encoder you already know. But the original ViT results relied on pretraining with very large image collections. A beginner with one labeled dataset could not assume the same recipe would work.

A convolutional neural network, or CNN, applies shared filters to nearby pixels. That builds in a useful preference for local patterns. This preference is an **inductive bias**: an assumption in the architecture that helps learning before the data teaches it. ViT has less of this visual structure built in. DeiT asks whether training choices and a teacher can close that gap without collecting extra images.

## The key idea, in plain words

DeiT means Data-efficient image Transformer. First, improve the training recipe. Then add a learned **distillation token**, a vector whose final output learns to imitate a stronger classifier called the teacher. **Distillation** means training one model using another model's predictions.

The usual class token learns from the dataset labels. The extra token learns from the teacher. Both exchange information with patch tokens through ordinary self-attention. At inference, combine their predictions. The teacher is needed during training, but the student can run by itself afterward.

## The method, step by step

1. Flatten each patch, project it to the Transformer width, and add position information. Insert the class token and distillation token.
2. Run the encoder's self-attention and feed-forward layers. The extra token does not require a new attention rule.
3. Obtain separate class scores, called **logits**, from the two final special-token vectors.
4. Train the class output on the true label and the distillation output on the teacher's most likely label. Average the two output probability distributions for prediction.

Section 4 gives the hard-label objective in Equation (3):

\[
y_t=\arg\max_c Z_t(c),\qquad
\mathcal L^{\mathrm{hardDistill}}_{\mathrm{global}}
=\tfrac12\mathcal L_{CE}(\psi(Z_s),y)
+\tfrac12\mathcal L_{CE}(\psi(Z_s),y_t).
\]

- \(Z_t\): teacher logits; \(Z_t(c)\) is the score for class \(c\).
- \(y_t\): the teacher's hard decision, meaning a single class label.
- \(Z_s\): student logits in the paper's generic hard-distillation equation.
- \(y\): the dataset label.
- \(\psi\): softmax; \(\mathcal L_{CE}\): cross-entropy.
- The two halves give equal weight to the two supervision sources.

The token implementation uses distinct heads for the two loss terms; the printed generic equation should not hide that distinction. **Soft distillation**, also described in Section 4, instead matches the teacher's probability distribution. DeiT finds hard decisions effective.

For a constructed hand example, suppose the correct-label head assigns probability 0.8 to the dataset label, while the teacher-label head assigns 0.5 to the teacher's decision. The loss is \((-\log 0.8-\log 0.5)/2\), about 0.458. The labels can disagree without making the training rule undefined: each head has its own target.

```python
# Structural sketch: ce accepts logits, not softmax probabilities.
cls, dist = student(image)
with no_grad():
    teacher_label = teacher(image).argmax(dim=-1)
loss = (ce(cls, true_label) + ce(dist, teacher_label)) / 2
loss.backward()
```

In tutorial notation, each special token has width \(d_{model}\). Its attention projections still produce \(Q,K,V\), split across \(h\) heads with query/key width \(d_k\). The usual feed-forward hidden width is \(d_{ff}\). Distillation changes supervision, not those matrix multiplications.

## What they showed (numbers)

**Top-1 accuracy** is the percentage of images whose highest-scoring class is correct. Table 3 reports ImageNet results after 300 training epochs, where an epoch is a pass through the training data.

| DeiT-B variant | ImageNet top-1, 224 resolution |
|---|---:|
| No distillation | 81.8% |
| Usual soft distillation | 81.8% |
| Hard distillation | 83.0% |
| Distillation token, combined heads | 83.4% |

This ablation—a controlled comparison of design choices—supports both the hard target and the complementary heads. Table 5 lists ResNet-50 at 76.2% and RegNetY-4GF at 80.0%, though these are different model sizes, not identical-compute controls. The abstract's 83.1% undistilled result uses higher resolution; do not substitute it into the 224-resolution comparison. Table 3 gives 84.5% for the combined-head model fine-tuned at 384 resolution.

## Why it matters and what came after

DeiT makes the training recipe part of the explanation for ViT's data needs. It does not show that attention automatically learns every visual bias from a small dataset. Related paths are [ViT](dosovitskiy_vit_2010.11929.md), which supplies the architecture; [Swin](liu_swin_2103.14030.md), which changes the architecture's locality; and [MAE](he_mae_2111.06377.md), which learns from missing patches before classification. These address different parts of the same learning problem.

## Where it shows up in this tutorial

Chapter 26.7, “Little data: the inductive-bias story, measured,” discusses DeiT directly. Chapter 26.2 introduces patches. In `code/18_vision_transformer.py`, `ViT` and `stage_lowdata` provide the relevant image-token and limited-data experiments. They do not implement DeiT's teacher or distillation token; those remain a paper extension.

## How to read the paper

Start with the abstract and Figure 2. Read Section 4 alongside Table 3, then inspect Table 5's resolution column before comparing headline results. Section 5 and Table 8 explain the training recipe. Skip the detailed transfer-dataset results on a first pass. Compute the two-head loss above by hand, then explain which target reaches which head.

## Common misreadings

The distillation token is learned, not a copy of the teacher's hidden state. “Through attention” means it interacts with the student's tokens; the teacher is not inside the student's attention layers. “No external data” describes this ImageNet training setup, not label-free learning. The year here follows the initial arXiv release; the paper appeared at ICML in 2021.

## ✅ Check yourself (3 questions, answers in italics)

1. What supervises the extra token? *The teacher's predicted class.*
2. Must the teacher run during deployment? *No; the trained student supplies both heads.*
3. Why keep the resolution column? *Changing resolution changes the experimental condition and reported accuracy.*
