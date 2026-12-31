# Deep Residual Learning for Image Recognition
**Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, 2015** · arXiv 1512.03385; CVPR 2016 · `paper/01_foundations/he_resnet_1512.03385.pdf`
**Read this when you reach:** Chapter 07 (the residual connection) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

Increasing network depth should enlarge the set of functions a model can express. Yet the authors observe a degradation problem: a deeper plain network can have higher training error than a shallower one. Training error is measured on examples used for fitting. This is therefore not simply the usual story that a larger model overfits and performs worse only on held-out data.

In principle, added layers could implement identity transformations and preserve the shallower solution. In practice, optimization struggles to find such behavior. The paper asks whether changing the parameterization of each block can make useful deep solutions easier to reach.

## The key idea, in plain words

Make a block learn an adjustment to its input. Pass the input forward along a shortcut and add the learned branch's output. If no adjustment is needed, the branch can produce zero and the shortcut carries the input unchanged.

The authors call the learned adjustment a residual function. Residual means a difference from a reference value; here the reference is the input. This does not restrict the network to tiny corrections. It gives optimization a direct identity route while still allowing the learned branch to make a large transformation.

## The method, step by step

The basic residual block is:
\[
y=F(x,\{W_i\})+x.
\]
When shapes differ, a projection shortcut can be used:
\[
y=F(x,\{W_i\})+W_sx.
\]

- \(x\): block input; \(y\): output before the block's subsequent activation in the original design.
- \(F\): learned residual branch.
- \(\{W_i\}\): weights of the layers inside that branch.
- \(W_s\): learned shortcut projection when dimensionality must change.
- Addition requires matching output shapes.

First compute the residual branch, typically several convolutional layers in this paper. In parallel, retain the input or transform it to the output shape. Add the two paths elementwise, then apply the block's specified activation. Stacking these blocks allows information to travel through many short identity routes as well as through learned transformations.

Illustrative example: if \(x=(2,-1)\) and \(F(x)=(0.5,0.2)\), the pre-activation sum is \((2.5,-0.8)\). A subsequent ReLU would return \((2.5,0)\). If \(F(x)=0\), the sum equals the input, but a subsequent activation can still change negative coordinates. That detail prevents confusing this original block with a completely unmodified identity map everywhere.

```python
shortcut = x if shapes_match else project(x)
y = activation(residual_branch(x) + shortcut)
```

For the bare addition, the derivative with respect to input includes an identity contribution plus the branch derivative. This explains a direct route for the training signal. It does not prove that every deep residual model has stable gradients: nonlinearities, normalization, and parameter choices still matter.

The Transformer borrows the addition, not the entire convolutional block. Its original wrapper is `LayerNorm(x + Sublayer(x))`, with dropout on the branch. There \(x\) has feature width \(d_{model}\); attention or a feed-forward network supplies the learned branch. All sublayers return that same width so addition is possible. The internal feed-forward width \(d_{ff}\) can differ because the branch projects back before adding.

## What they showed (numbers)

Table 2 makes the degradation comparison concrete. On ImageNet validation, the 18-layer plain network has 27.94% top-1 error; the 34-layer plain network has 28.54%. Residual versions have 27.88% and 25.03%. These are 10-crop testing results, meaning predictions use several image crops, not a single input view.

Table 4 lists single-model validation results: ResNet-152 reaches 19.38% top-1 and 4.49% top-5 error. Table 5 reports an ensemble test top-5 error of 3.57%, versus 4.94% for PReLU-net. An ensemble combines models, so it is a different evaluation category. The key ablation is plain versus residual at matched depth; it directly tests shortcuts rather than attributing an ensemble gain only to deeper networks.

## Why it matters and what came after

[He initialization](he_kaiming_init_1502.01852.md) explains rectifier-aware starting scale. [Layer normalization](ba_layer_normalization_1607.06450.md) supplies another ingredient used by the [Transformer](attention_is_all_you_need_1706.03762.md). [The later pre-LN study](xiong_on_layer_normalization_2002.04745.md) examines where normalization belongs relative to residual addition. A shortcut's benefit depends partly on what other operations lie along its route.

## Where it shows up in this tutorial

[Chapter 7.5](../../tutorial/07_transformer_architecture.md#75-step-3-the-encoder-layer-31-6) describes the Transformer's residual wrapper; §7.12 contrasts normalization placements. `code/transformer.py` implements those wrappers. Chapter 18.5 uses `code/12_optimization_experiments.py` to compare gradient behavior. Those experiments concern Transformer blocks, not a reproduction of the image-classification ResNet.

## How to read the paper

Read the introduction's distinction between training degradation and overfitting, Figure 2's block, and Table 2. Then compare shortcut options and the deeper bottleneck architectures. A bottleneck here is a branch that reduces the number of channels (feature maps) and later restores it; it is unrelated to the seq2seq fixed-vector bottleneck. Save detection benchmarks for later. Compute one residual sum and its derivative in a scalar toy block.

## Common misreadings

Residual learning does not mean subtracting a target label from the prediction. It does not make every layer identity or remove nonlinear computation. A shortcut need not have learnable weights when dimensions match. Finally, the Transformer is not a ResNet image model: it adopts the additive architectural device while changing the learned branches and normalization.

## ✅ Check yourself (3 questions, answers in italics)

1. Why is degradation different from ordinary overfitting? *The deeper plain model also has worse training error.*
2. What does a zero residual branch do before activation? *It leaves the input unchanged through the addition.*
3. Why must a Transformer branch return \(d_{model}\) features? *Its output must match the residual input's shape.*
