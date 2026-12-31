# Layer Normalization
**Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton, 2016** · arXiv 1607.06450 · `paper/01_foundations/ba_layer_normalization_1607.06450.pdf`
**Read this when you reach:** Chapter 07 (normalizing each representation) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

The distribution of activations changes as a network's weights learn. Very different scales across layers or time steps can make optimization sensitive. Batch normalization addresses scale using statistics across examples in a batch, but that couples the result to the batch's size and contents. It is also awkward for recurrent networks with variable sequence lengths.

The paper proposes normalization computed within one training case. That avoids requiring a large batch to estimate a feature's statistics. Its experiments primarily study recurrent models and related tasks; the Transformer adopts the method later. The original paper is not an experiment on attention networks.

## The key idea, in plain words

Look across the hidden features of one layer for one example. Subtract their mean and divide by their standard deviation. Then give each feature a learned gain and bias so the model can choose an appropriate output scale and offset.

For a Transformer, apply this operation separately to each token's feature vector. Different tokens and different examples use their own statistics, while the layer's learned gain and bias are shared. Normalization is therefore not an attention operation and does not mix information between token positions.

## The method, step by step

Using the paper's notation for a layer:
\[
\mu^l=\frac1H\sum_{i=1}^H a_i^l,\qquad
\sigma^l=\sqrt{\frac1H\sum_{i=1}^H(a_i^l-\mu^l)^2},\qquad
\bar a_i^l=\frac{g_i^l}{\sigma^l}(a_i^l-\mu^l)+b_i^l.
\]

- \(l\): layer index; \(i\): hidden-feature index.
- \(H\): number of features; \(a_i^l\): input activation being normalized.
- \(\mu^l\), \(\sigma^l\): mean and standard deviation over those features.
- \(g_i^l\), \(b_i^l\): learned featurewise gain and bias.
- \(\bar a_i^l\): normalized and affine-transformed feature.

Calculate the statistics from the current vector, transform every feature with the same mean and standard deviation, then apply its own gain and bias. For recurrent models this is repeated separately at each step. There is no running batch mean to estimate at inference: training and inference use the same statistical computation.

Illustrative example: \(a=(1,1,3,3)\) has mean 2 and variance 1. With gains all one and biases all zero, its normalized output is \((-1,-1,1,1)\). Adding the same constant to every input coordinate leaves this normalized vector unchanged. Unequal feature gains can make the final output's mean nonzero, so “LayerNorm output always has zero mean” is only true before the learned affine transform.

```python
mean = x.mean(dim=-1, keepdim=True)
var = ((x - mean)**2).mean(dim=-1, keepdim=True)
y = gain * (x - mean) / sqrt(var + eps) + bias
```

The code includes a small \(\epsilon\) for numerical stability, avoiding division by zero when all features match. That implementation detail modifies the idealized formula slightly. The variance divides by feature count, not feature count minus one: this is a normalization statistic, not an unbiased sample-variance estimator.

The paper's \(H\) maps to \(d_{model}\) for token vectors. Do not confuse this \(H\) with tutorial \(h\), the number of attention heads. For tensor shape batch × sequence × features, normalize the last dimension rather than pooling the batch or sequence axes.

## What they showed (numbers)

Table 2 compares image and caption retrieval on MSCOCO. Order-embeddings, a model matching images and captions with ordered vector representations, without normalization in the authors' implementation achieve caption Recall@1 of 46.6 and image Recall@1 of 37.8. Adding layer normalization gives 48.5 and 38.9. Recall@1 is the percentage of queries whose correct paired item ranks first; larger is better.

Mean caption rank falls from 5.2 to 5.1, while mean image rank falls from 7.9 to 7.6. Results are averaged over five test splits. Figure 1 supplies the corresponding training curves, and later experiments examine recurrent reading and sentence representations. The important component comparison is the same order-embedding model with and without normalization. These task-specific gains do not prove every architecture benefits equally; the conclusion emphasizes recurrent models, long sequences, and small batches.

## Why it matters and what came after

[ResNet](he_resnet_1512.03385.md) supplies the residual addition surrounding Transformer sublayers. The [Transformer](attention_is_all_you_need_1706.03762.md) uses layer normalization after each residual sum. [Xiong and colleagues](xiong_on_layer_normalization_2002.04745.md) study normalization placement; [RMSNorm](zhang_sennrich_rmsnorm_1910.07467.md) studies a variant without mean subtraction. The statistic and its architectural placement are separate design decisions.

## Where it shows up in this tutorial

[Chapter 7.5](../../tutorial/07_transformer_architecture.md#75-step-3-the-encoder-layer-31-6) introduces normalization in the encoder; §7.12 discusses post-LN versus pre-LN. `code/transformer.py` implements the original-style LayerNorm wrapper and an alternative placement. Chapter 15's hand backpropagation work and Chapter 18.5's `code/12_optimization_experiments.py` deepen the gradient story. This explainer concerns the operation itself before those architectural comparisons.

## How to read the paper

Read §3's definition, the recurrent-network application, and Table 1's invariance comparisons. Invariance means that certain transformations leave normalized behavior unchanged under stated assumptions. Then inspect Figure 1 and Table 2. Save the geometric analysis for a second pass. Compute normalization of the small vector above, then apply a nonuniform learned gain to see which output properties cease to hold.

## Common misreadings

LayerNorm does not average neighboring tokens. It is not batch normalization with a smaller batch. Its learned gain is not the optimizer's learning rate. Finally, post-LN and pre-LN use essentially the same local normalization operation but place it on different paths through the block, so their optimization behavior can differ.

## ✅ Check yourself (3 questions, answers in italics)

1. Which Transformer axis supplies LayerNorm statistics? *The feature axis within each token.*
2. Why can it work with a single example? *It estimates statistics across that example's features.*
3. Must the affine-transformed output have zero mean? *No; learned gains and biases can change it.*
