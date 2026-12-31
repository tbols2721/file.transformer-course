# Rethinking the Inception Architecture for Computer Vision
**Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens, and Zbigniew Wojna, 2015** · arXiv 1512.00567; CVPR 2016 · `paper/01_foundations/szegedy_inception_v3_label_smoothing_1512.00567.pdf`
**Read this when you reach:** Chapter 10 (label smoothing); Chapter 07 (borrowed regularizers) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

This is primarily an image-classification architecture paper. Larger convolutional models can improve recognition, but their compute and parameter costs matter. The authors study factorized convolutions, auxiliary classifiers (extra prediction heads attached to intermediate layers), and regularization to improve the tradeoff. Factorization replaces one larger operation with a sequence of smaller operations.

The tutorial mainly borrows its label-smoothing method. A one-hot target assigns probability one to the correct class and zero to every other class. Minimizing cross-entropy against that target can encourage arbitrarily large gaps between the correct logit and the others. The paper identifies overconfidence and reduced adaptability as potential consequences.

## The key idea, in plain words

Replace the completely certain target with a mixture of the one-hot label and a simple prior distribution. Most mass remains on the correct class, but every class receives a little mass when the prior is uniform. This discourages forcing the predicted probability of the labeled class all the way to one.

This does not change the observed class label or request random wrong labels. It changes the distribution used to calculate the loss. The wider paper's architecture improvements are important context: its headline image accuracy is not an isolated demonstration of smoothing.

## The method, step by step

The paper defines the smoothed target as:
\[
q'(k\mid x)=(1-\epsilon)\delta_{k,y}+\epsilon u(k),
\qquad
H(q',p)=-\sum_{k=1}^{K}q'(k\mid x)\log p(k\mid x).
\]

- \(x\): input image or, in translation, a prediction context.
- \(y\): correct class; \(k\): class index; \(K\): number of classes.
- \(\delta_{k,y}\): one if \(k=y\), otherwise zero.
- \(\epsilon\): smoothing strength between zero and one.
- \(u(k)\): prior distribution; the paper chooses uniform \(1/K\).
- \(q'\): training target distribution; \(p\): predicted softmax probabilities.
- \(H(q',p)\): cross-entropy of the target with the prediction.

First choose the ordinary one-hot target. Mix it with the prior. Compute cross-entropy against the mixed distribution and backpropagate as usual. The loss can also be viewed as a weighted sum of ordinary labeled cross-entropy and cross-entropy against the prior. This equivalence is useful for implementation: a full target tensor is not always necessary.

Illustrative calculation: take four classes, correct class first, and \(\epsilon=0.1\). The uniform prior contributes 0.025 to every class. The target is \((0.925,0.025,0.025,0.025)\). The correct class receives both the main label mass and its share of prior mass. These are teaching numbers applying the paper's formula.

```python
target = (1-eps) * one_hot(label, classes) + eps/classes
loss = -(target * log_softmax(logits)).sum()
```

Some translation implementations distribute smoothing mass only over allowed non-target vocabulary entries, excluding padding. Then the exact target differs from this uniform-over-all-classes example. In the tutorial, inspect `LabelSmoothing` and its treatment of padding before assuming the correct-class probability is 0.925. The invariant idea is a softer target, not one universal distribution for all codebases.

Smoothing can improve translation BLEU while worsening ordinary perplexity: perplexity measures confidence on observed next tokens, whereas smoothing deliberately discourages extreme confidence. Better values of one metric need not imply better values of every other metric.

## What they showed (numbers)

The abstract reports single-frame image results of 21.2% top-1 error and 5.6% top-5 error, with fewer than 25 million parameters and about five billion multiply-adds per inference. Its four-model, multi-crop ensemble gets 17.3% top-1 and 3.5% top-5 error. Those evaluate different prediction procedures.

Table 3 is the important cumulative ablation. The RMSProp row, using an optimizer based on averaged squared gradients, has 23.1% top-1 and 6.3% top-5 error; adding label smoothing gives 22.8% and 6.1%. Later factorized-convolution and auxiliary-normalization changes yield 21.2% and 5.6%. Therefore the entire improvement cannot be credited to smoothing. The table supports a modest gain at the smoothing step in that particular architecture and training context.

## Why it matters and what came after

The [Transformer](attention_is_all_you_need_1706.03762.md) borrows label smoothing for translation and reports its own ablation. [Dropout](srivastava_dropout_web.md) injects noise into activations rather than targets. [Weight tying](press_wolf_weight_tying_1608.05859.md) constrains shared parameters. These methods can all discourage overfitting, but their mechanisms and observable consequences differ. Image architecture results should not be transferred numerically to translation.

## Where it shows up in this tutorial

[Chapter 10.3](../../tutorial/10_training_and_inference.md) develops the loss, and §10.6 places it among regularizers. `code/transformer.py` defines `LabelSmoothing`. Chapter 21.11 annotates the original paper's training description; Chapter 23.6 uses the loss in `code/wmt14/train_translation.py`. The tutorial borrows the target modification, not the Inception image network.

## How to read the paper

For this tutorial, read §7, “Model Regularization via Label Smoothing,” first. Compute its uniform-mixture example, then inspect Table 3's cumulative changes. Read the introduction and conclusion to understand the actual architecture scope. Skip most convolution layouts on a first pass unless you also want to learn Inception. The one hand calculation to retain is the target's total mass: it must still sum to one.

## Common misreadings

Smoothing does not mean applying softmax twice or smoothing logits directly. It need not improve ordinary perplexity. The smoothing constant here is different from Adam's denominator stabilizer. Finally, the best Inception result combines several changes, so it is not a measurement of smoothing alone.

## ✅ Check yourself (3 questions, answers in italics)

1. Where does uniform smoothing put its extra mass? *Across all classes, including the correct class.*
2. Why inspect padding behavior in translation code? *Padding is not an ordinary prediction class and may be excluded from the target distribution.*
3. Why can BLEU improve while perplexity worsens? *The two metrics reward different prediction behavior.*
