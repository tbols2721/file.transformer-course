# Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification
**Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, 2015** · arXiv 1502.01852 · `paper/01_foundations/he_kaiming_init_1502.01852.pdf`
**Read this when you reach:** Chapter 18 (initialization for rectifiers) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

Deep networks often use ReLU, the activation that returns its input when positive and zero otherwise. An initialization derived as though every layer were linear overlooks this clipping. Even well-scaled linear transformations can progressively shrink signals once rectification is included.

The paper tackles both activation design and initialization. It introduces parametric ReLU, or PReLU, whose negative-side slope is learned, and derives a weight scale that accounts for rectifiers. Its experiments concern image classification, where a convolutional layer applies shared filters to local image regions. The variance argument also applies to a fully connected layer's sum of inputs.

## The key idea, in plain words

ReLU removes the negative half of a symmetric input distribution. To keep the signal's squared magnitude from shrinking at each layer, compensate in the initial weight variance. For ordinary ReLU, the familiar result is variance two divided by the number of incoming connections.

PReLU retains a scaled negative part rather than setting it to zero. Its learned slope lets the network choose how much negative information to pass. Initialization can account for that slope too. These are separate contributions: the final image results should not all be credited to the initialization formula alone.

## The method, step by step

The activation is:
\[
f(y_i)=\begin{cases}y_i,&y_i>0,\\a_i y_i,&y_i\le0.\end{cases}
\]
The forward variance-preservation condition for a shared negative slope is:
\[
\frac12(1+a^2)n_l\operatorname{Var}(w_l)=1.
\]

- \(y_i\): pre-activation in a channel (a feature map) or unit \(i\).
- \(f\): PReLU function; \(a_i\): its learned negative-side slope.
- \(a\): shared slope for the simplified initialization condition.
- \(l\): layer index; \(n_l\): number of incoming connections per output.
- \(w_l\): a representative weight; \(\operatorname{Var}\): variance.

For convolution, the paper counts incoming connections as filter area times input-channel count. For a dense layer it is the input width. Assume independent, zero-mean weights and a suitable symmetric pre-activation distribution. Rectification changes the second moment, the expected square of a signal. Combining that change with the weighted-sum calculation gives the condition above. ReLU sets \(a=0\), giving \(\operatorname{Var}(w_l)=2/n_l\).

Illustrative calculation: with four incoming connections, ReLU requires weight variance 0.5 and Gaussian standard deviation \(\sqrt{0.5}\), about 0.707. With slope 0.5, the variance becomes \(2/(4\times1.25)=0.4\). The negative side now passes some signal, so less compensation is needed. These numbers illustrate the formula rather than reproduce an experiment.

```python
std = sqrt(2 / ((1 + negative_slope**2) * fan_in))
weight = normal(mean=0, std=std, shape=weight_shape)
```

The paper also derives a backward-preservation condition using outgoing connections. Fan-in and fan-out need not match, so choose according to the signal path you intend to preserve. “Preserves variance” is shorthand for the assumptions of this derivation; ReLU outputs have a nonzero mean, and their second moment must not be confused with centered variance.

For the Transformer's ReLU feed-forward layer, \(d_{model}\) is the first projection's fan-in and \(d_{ff}\) its fan-out. Attention logits have a separate scaling argument involving \(d_k\). Choosing He initialization does not replace the attention square-root divisor.

## What they showed (numbers)

Table 2 compares activations in the small image model. ReLU gives 33.82% top-1 and 13.34% top-5 error. Channel-wise PReLU gives 32.64% and 12.75%; channel-shared PReLU gives 32.71% and 12.87%. Top-5 error means the correct class is absent from the five highest-ranked predictions.

The abstract reports 4.94% top-5 test error for the combined classification system. This is not an isolated initialization ablation or a direct measure of general visual reasoning. The initialization-focused comparison is Figure 3 and its discussion: the derived scheme permits a 30-layer rectifier network to converge, while Xavier initialization fails in the shown setting. Table 2 principally isolates activation choice; keep those two lines of evidence separate.

## Why it matters and what came after

[Glorot initialization](glorot_bengio_init_web.md) supplies the earlier linearized variance compromise. [ResNet](he_resnet_1512.03385.md) addresses a further depth-related optimization problem with shortcuts. The [Transformer](attention_is_all_you_need_1706.03762.md) uses ReLU in its feed-forward layers, but does not claim that this paper's initialization is its documented training recipe. Activation-aware reasoning remains useful when building and checking new blocks.

## Where it shows up in this tutorial

[Chapter 18.8](../../tutorial/18_optimization_deep_dive.md#188-initialization-in-depth-block-g) compares Xavier and Kaiming in `code/12_optimization_experiments.py`. Chapter 19 constructs dense projections in `code/lab_gpt/my_gpt.py`; inspect its initialization behavior independently. The reference `code/transformer.py` explicitly reinitializes matrices with Xavier. Therefore the README's statement that default PyTorch `Linear` initialization describes that reference model needs qualification.

## How to read the paper

Read §2.1's PReLU definition, §2.2's initialization derivation, and Figure 3. Then inspect Table 2 before the larger architecture comparisons. Skip detailed image-crop and ensemble recipes until the local signal calculation is clear. Compute a ReLU layer's required weight variance for a small fan-in, and separately check why its activation second moment is not its centered variance.

## Common misreadings

PReLU's learned slope is not a learning rate. Kaiming initialization does not mean every PyTorch layer uses the variance appropriate for a following ReLU; library defaults may specify a different slope convention. The “human-level” title refers to a specific ImageNet error comparison. It does not establish that the network matches humans across visual tasks.

## ✅ Check yourself (3 questions, answers in italics)

1. Why is the ReLU factor different from a linear layer? *Rectification removes half the symmetric input's squared signal.*
2. What does PReLU learn? *The slope for negative pre-activations.*
3. Does the headline test result isolate initialization? *No; activation, architecture, and evaluation choices also contribute.*
