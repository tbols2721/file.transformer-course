# Neural Networks Foundations, Part 2: Architectures — convolution, recurrence, and the road to attention

> **Level:** 201–301. Assumes affine layers, the chain rule, gradient descent, and train/validation/test separation from Part 1 and Chapters 0–4.
> **Goal:** Derive the computations and gradients of spatial and sequence architectures, audit their implementations, and distinguish an architectural mechanism from evidence that a trained model uses it.
> **Code:** [nn2.py](../code/nn/nn2.py), [CPU and optional GPU tests](../code/nn/test_nn_nn2.py), execution report (local/historical artifact omitted). · notebook: [notebooks/nb00n_2_architectures.ipynb](../notebooks/nb00n_2_architectures.ipynb)
> **Tests:** `pytest code/nn -q` (CPU, anywhere). The GPU cases are opt-in: on the Spark run `NN2_GPU_TEST=1 flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python -m pytest code/nn -q` — see [`code/README.md`](../code/README.md) for the convention.
> **Time:** Several study sessions: work the derivations and exercises before running the labs. The reference experiments are deliberately short; their measured durations appear below and in the report.

An architecture specifies which quantities may interact, which parameters are shared, and which computations must wait for others. It is more than a list of layer classes. A convolution says that the same local test should be useful at many positions. A recurrent network says that a state carried through time should summarize a prefix. Attention says that a query should retrieve from a set of stored representations. These are different assumptions about a problem, each with a cost.

This part develops those assumptions rather than repeating the introductory tour. [Chapter 0 §0.3](00_foundations_ai_ml_deep_learning.md#03-the-kinds-of-learning) defines kinds of learning; [Chapter 3 §3.7](03_neural_networks_from_zero.md#37-the-training-loop-memorize-this-its-universal) owns the basic training loop. [Chapter 5 §§5.5–5.10](05_sequences_before_transformers.md#55-recurrent-neural-networks-rnns) supplies the historical sequence narrative. Here we supply indexing, reverse accumulation, controlled interventions, and measured failures beneath that narrative. [Chapter 26 §26.4](26_beyond_text.md#264-train-it-vit-vs-cnn-vs-logistic-regression) later compares image models, while [Chapter 15 §15.10](15_backprop_by_hand.md#1510-gradient-checking-as-a-discipline) extends our audit discipline to a whole Transformer.

The imported [NN13](../prereq/research/neural_networks/13_convolutions_shared_weights_and_pooling.md) and [NN14](../prereq/research/neural_networks/14_sequence_networks_and_temporal_gradients.md) are substantial prerequisites, not disposable source material. Our convolution audit and spatial exercises are adapted from NN13's coefficient-collection method. Our recurrence audits and state distinctions are adapted from NN14. The [array-autodiff project](../prereq/research/neural_networks/array_autodiff/README.md) supplies a deeper implementation of seeded array pullbacks and shared-edge accumulation. Those chapters go deeper than this part into grouped convolution, asymmetric boundaries, masked recurrence, ownership of cached arrays, complete gated-cell reverse equations, and deliberately incorrect derivative rules. Their historical results are not reused as our measurements. The imported [backpropagation study](../prereq/documents/04_backpropagation/TUTORIAL.md), [initialization tutorial](../prereq/documents/05_initialization/TUTORIAL.md), and [historical perceptron tutorial](../prereq/documents/06_perceptron/TUTORIAL.md) reinforce three distinctions: summed versus averaged objectives, moment calculations versus realized Jacobians, and supplied representations versus learned ones. The Math Foundations parts 2–4 were not present when this part was written (they now are: [linear algebra](00_math_foundations_2_linear_algebra.md), [calculus and optimization](00_math_foundations_3_calculus_optimization.md), [probability and information](00_math_foundations_4_probability_statistics_information.md)); the notation below is therefore explicit and agrees with the imported row-vector treatment.

## Contents

- [Reading and execution contract](#contract)
- [A. Spatial computation](#spatial): [1. Convolution](#convolution), [2. Sharing and equivariance](#equivariance), [3. Pooling](#pooling), [4. A CNN by hand](#cnn-hand)
- [B. Trainable vision systems](#vision): [5. LeNet to ResNet](#history), [6. Batch normalization](#batchnorm), [7. CIFAR-10 lab](#cifar), [8. Transposes and U-Nets](#transpose)
- [C. State and retrieval](#sequences): [9. RNN and BPTT](#rnn), [10. LSTM and GRU](#gates), [11. Bidirectional and stacked](#bidirectional), [12. Seq2seq](#seq2seq), [13. Additive attention](#attention), [14. Temporal convolutions](#temporal-conv)
- [D. Representations and architecture choice](#representations): [15. Embeddings](#embeddings), [16. Graph networks](#gnn), [17. Comparison](#comparison), [18. The architecture zoo in 2026](#zoo)
- [Research practice and checkpoint](#research-practice)

<a id="contract"></a>
## Reading and execution contract

Use $B$ for batch size, $T$ for sequence length, $D$ for input feature width, $H$ for recurrent width, and $V$ for vocabulary size. Image height and width are named explicitly where $H$ would otherwise collide. A row-vector recurrence is $xW_x+hW_h+b$; a column Jacobian maps column perturbations. We state the change of convention when writing a Jacobian. $\odot$ means coordinatewise multiplication. A bar, such as $\bar h$, means the derivative of a declared scalar objective with respect to that array. It is not an average.

All **[run on the Spark]** outputs below were executed on `example-gpu-host`, aarch64. Tiny demonstrations use its CPU; training uses its GB10. **[from docs]** identifies paper or framework statements, not our benchmark results. Calculated examples are fixtures, not claims about learned weights. We round displayed floating-point values; timestamped JSON retains the actual values. Symbolic bounds are not empirical timings.

Every item has an entry point:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/nn2.py --item convolution
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/nn2.py --item all_cpu
```

The snippets assume `import torch`, `from torch import nn`, and `from torch.nn import functional as F`. Helper imports use `code/nn` on `sys.path`. All snippets are checked independently in the report. Training snippets show the computation; the CLI provides seeds, data, accounting, and evidence retention. Always launch GPU work with the shared lock:

```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  .venv/bin/python -B code/nn/nn2.py --item memory --device cuda
```

The timeout is an outer failure ceiling. Internal guards keep normal runs below eight minutes. Do not start a second GPU process to check progress; inspect the log. The scripts default to CPU and refuse a requested unavailable CUDA device rather than silently changing the experiment.

### 🧠 Think: the question behind this chapter

How should a network make distant information accessible to both its predictions and its gradients? The [LSTM authors](../paper/explainers/hochreiter_lstm_web.md) addressed temporal credit assignment; [Bahdanau and colleagues](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md) addressed retrieval from an encoded sequence; [ResNet's authors](../paper/explainers/he_resnet_1512.03385.md) addressed training degradation with depth. Earlier chains could represent complicated functions yet be hard to optimize or query. Each intervention changed a route through the computation graph.

Prediction: ____ (write it in your log before continuing). Predict which initialized cell will have the largest first-input gradient at sequence length 128, then predict whether that ranking will guarantee the best accuracy after the fixed delayed-bit training budget. Record both predictions separately. The second is intentionally stronger: a derivative mechanism and successful optimization are different claims. Also predict whether adding residuals helps the short CNN run when batch normalization is absent. Do not revise these predictions after reading the results.

<a id="spatial"></a>
## A. Spatial computation

> **Mental model.** A layer is an indexed collection of small computations. The window moves; the parameter identity does not. Reverse mode sends a contribution down every used edge and adds contributions that reach the same input or parameter. Draw one window before thinking about a whole image.

<a id="convolution"></a>
## 1. Convolution: define the coordinates first

**Definition.** For a one-dimensional input $x$ of length $L$, kernel $k$ of length $K$, bias $b$, stride $s$, dilation $d$, and left padding $p_l$, define cross-correlation

$$y_u=b+\sum_{a=0}^{K-1}k_a\tilde x_{su-p_l+da}.$$

Here $\tilde x$ equals the stored input at valid coordinates and zero outside. Stride separates window origins; dilation separates taps within a window. Neither changes the number of kernel parameters. Classical discrete convolution uses $\sum_a k_a x_{u-a}$. At a common finite-window origin, reversing the kernel converts our cross-correlation into convolution, with the output-origin shift accounted for. PyTorch calls the unflipped operation `Conv1d` or `Conv2d`; [the documented definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) is cross-correlation **[from docs]**.

For images in $(B,C,H_i,W_i)$ layout and filters $(O,C,K_h,K_w)$, without groups,

$$Y_{n,o,u,v}=b_o+\sum_{c,a,t}K_{o,c,a,t}\tilde X_{n,c,s_hu-p_t+d_ha,s_wv-p_l+d_wt}.$$

$C$ counts input channels and $O$ output channels. A spatially small filter still combines all input channels unless groups restrict connectivity. A batch axis never joins the channel sum.

**Why it exists / intuition.** The operation asks the same local question at successive positions. In the figure, reversing an asymmetric kernel changes the answer; naming the operation is therefore not pedantry.

![Two kernel orientations applied to the same input](figures/nn/nn2_convolution.png)

**Derivation.** The taps span $E=d(K-1)+1$ coordinates. In the padded array of length $L+p_l+p_r$, window $u$ begins at $su$ and ends at $su+E-1$. Legal windows satisfy $u\ge0$ and $su+E\le L+p_l+p_r$. Counting the integers gives

$$L_o=\left\lfloor\frac{L+p_l+p_r-d(K-1)-1}{s}\right\rfloor+1.$$

Require $L_o\ge1$. Apply this independently to height and width. The floor matters: an unused right tail does not create a partial extra window. Framework `ceil_mode` options define a different convention.

**Worked example by hand.** With $x=(1,2,3,4)$ and $k=(2,-1)$, the first result is $2\cdot1-2=0$ and the next is $4-3=1$. Reversing gives $-1+4=3$. For $L=7,K=3,s=2,p_l=p_r=1,d=2$, the effective span is $5$, so the output length is $\lfloor(9-5)/2\rfloor+1=3$. The dilated taps on $x=(0,\ldots,6)$ yield $(4,9,8)$.

**In code — `--item convolution`.**

```python
x = torch.tensor([1., 2., 3., 4.]).view(1, 1, 4)  # B,C,L
k = torch.tensor([2., -1.]).view(1, 1, 2)          # O,C,K
y = F.conv1d(x, k)                                # B,O,3
z = F.conv1d(x, k.flip(-1))                        # B,O,3
print(y.flatten().tolist())
print(z.flatten().tolist())
```

**Measured [run on the Spark]:**

```text
[0.0, 1.0, 2.0]
[3.0, 4.0, 5.0]
```

**Common mistakes.** Reading dilation as extra trainable taps; forgetting that padding is a boundary function; silently switching NCHW to NHWC; treating “same” as a universal alignment rule for even kernels. Establish coordinates before shapes.

**Where you will use this.** [Chapter 26 §26.2](26_beyond_text.md#262-images-as-sequences-the-patch-trick) turns local image patches into token vectors. [ConvS2S](../paper/explainers/gehring_convs2s_1705.03122.md) applies the same indexing idea along time.

**Exercises.**

1. ★ Explain why the two kernel orientations above disagree.
2. ★★ Derive the output formula for asymmetric padding.
3. ★★ Count the parameters of a $3\times3$, three-input-channel, sixteen-output-channel layer with bias.
4. ★★★ Prove that the layer is affine in $x$ with fixed $k$, but generally not jointly affine in $(x,k)$.

<details><summary>Full solutions</summary>

1. Cross-correlation aligns the first kernel entry with the left input. Reversal aligns the second there. Our kernel is asymmetric, so the products differ; symmetry of the kernel would make these orientations agree.
2. The last tap is at $su+d(K-1)$ in padded coordinates. Requiring it to be at most $L+p_l+p_r-1$ gives the stated upper bound on $u$. Include zero and count all allowed integers.
3. Each output owns $3\cdot3\cdot3$ coefficients and one bias. Thus $16(27+1)=448$, verified by `equivariance`.
4. At fixed $k$, the map is $A_kx+b$, so affine combinations with coefficients summing to one are preserved. Jointly even a one-tap output contains $kx$. Its mixed second derivative is one, whereas an affine map has zero second derivatives. Hence joint affinity fails in general.

</details>

The coordinate rule is now settled. Next we ask what the shared identity buys us, and exactly when moving an input moves the answer.

<a id="equivariance"></a>
## 2. Weight sharing, translation equivariance, and receptive fields

**Definition.** Weight sharing means one parameter object participates at several graph locations. Translation equivariance is $C(T_\tau x)=T_\tau C(x)$ for a specified translation $T_\tau$. Translation invariance is the different equation $f(T_\tau x)=f(x)$. A receptive field is the set of input coordinates with computational paths to an output. Its bounding span can include holes and zero-sensitivity positions.

**Why it exists / intuition.** An edge detector should not need a separately learned coefficient at every possible edge location. Sharing reduces freedom while adding an assumption: the same pattern has the same local meaning at different locations. This is an **inductive bias**, a restriction or preference built into the model before data select its parameters. Whether it helps depends on the task.

![A circular shift moves the output response](figures/nn/nn2_equivariance.png)

**Derivation.** On the full integer lattice, define $T_\tau x[i]=x[i-\tau]$. At unit stride,

$$C(T_\tau x)[u]=\sum_a k_a x[u+a-\tau]=C(x)[u-\tau]=T_\tau C(x)[u].$$

A constant shared bias preserves the equality. This is a layer theorem with stated boundary assumptions. Finite zero extension followed by output cropping can break it near an edge. Circular boundaries give an exact finite periodic version. At stride $s$, shifts by $s q$ correspond to shifts by $q$ in output coordinates; arbitrary one-pixel shifts do not have that correspondence.

To calculate receptive spans, start with span $r=1$ and neighboring-output spacing $j=1$ in input coordinates. Adding a kernel of effective span $E$ reads $E$ locations separated by the old $j$. Hence

$$r_{\rm new}=r+(E-1)j,\qquad j_{\rm new}=sj.$$

Use the old spacing in the first formula. This is a geometric upper span, not an empirical claim about which pixels dominate a prediction.

**Worked example by hand.** A size-three stride-two layer has span three and jump two. Follow it by size-three dilation-two, stride-one: add four old jumps to get span eleven. Enumerating actual coordinates gives $\{0,1,2,4,5,6,8,9,10\}$; coordinates three and seven are holes. A span of eleven does not imply eleven independent observations.

**In code — `--item equivariance`.**

```python
x = torch.arange(8.).view(1, 1, 8)                # B,C,L
k = torch.tensor([1., 2., -1.]).view(1, 1, 3)     # O,C,K
def circular(z):
    return F.conv1d(F.pad(z, (1, 1), mode='circular'), k)
error = circular(x.roll(1, -1)) - circular(x).roll(1, -1)
print(error.abs().max().item())
```

**Measured [run on the Spark]:** `0.0`. The figure shows the actual shifted arrays. The separate stride-two phase intervention in the CLI gives a maximum output difference of `14.0`; it compares the two sampling phases, not a purported fractional output shift.

**Common mistakes.** Calling a feature map invariant; extending an interior proof across cropped boundaries; confusing fewer parameters with fewer arithmetic operations. Sharing saves parameter storage even though the coefficients are used repeatedly.

**Where you will use this.** [Chapter 26 §26.7](26_beyond_text.md#267-little-data-the-inductive-bias-story-measured) asks when image biases help with little data. The [ViT explainer](../paper/explainers/dosovitskiy_vit_2010.11929.md) motivates a different allocation of those assumptions.

**Exercises.**

1. ★ State the difference between equivariance and invariance without using either word in its explanation.
2. ★★ Prove the stride-$s$ translation relation.
3. ★★ Explain why a dilation-two layer can miss coordinates inside its span.
4. ★★★ Give a condition under which global average pooling makes a circularly equivariant map invariant.

<details><summary>Full solutions</summary>

1. In the first case, moving the input moves the output in a corresponding way. In the second, moving the input leaves the output unchanged.
2. Substitute an input shift $sq$ into $\sum_a k_ax[su+da]$. The expression becomes $\sum_a k_ax[s(u-q)+da]$, which is output index $u-q$. The proof assumes the same infinite or periodic domain.
3. Tap offsets are multiples of the dilation. Intermediate coordinates need not occur in any selected path. Earlier layers can fill some holes, so enumerate the composed support rather than infer it from one layer.
4. Pool over the entire finite periodic spatial domain with equal weights. Circular translation permutes that domain, and a sum is unchanged by permutation. Cropping, unequal spatial weights, or a non-equivariant preceding layer invalidates the conclusion.

</details>

<a id="pooling"></a>
## 3. Pooling and downsampling

**Definition.** Pooling applies a fixed reduction to each local window. Average pooling returns $m^{-1}\sum_{i\in W}x_i$ for a declared divisor $m$. Max pooling returns $\max_{i\in W}x_i$. Downsampling retains fewer spatial positions, often through stride greater than one. Pooling can use stride one, and downsampling can occur in a learned convolution; the terms are not synonyms.

**Why it exists / intuition.** Later layers often need a broad summary more than exact pixel placement. Pooling trades spatial detail for a coarser representation. The trade can help classification and harm localization. Sampling also creates a phase dependence: shifting a checkerboard can swap which values survive. Averaging before decimation suppresses some high-frequency variation, but does not establish universal shift invariance.

![Overlapping pooling accumulates input gradients](figures/nn/nn2_pooling.png)

**Derivation.** For average output $y_u=m_u^{-1}\sum_{i\in W_u}x_i$, coefficient collection gives

$$\bar x_i=\sum_{u:i\in W_u}\frac{\bar y_u}{m_u}.$$

Overlaps add. With zero padding, including padded zeros in the denominator versus counting only real entries defines different functions. For a unique max winner $i_u$, the derivative is $\bar x_i=\sum_{u:i_u=i}\bar y_u$. At a tie, the max is generally nondifferentiable. A framework's selected winner is a branch convention, not a unique mathematical derivative. A centered finite difference at that tie need not agree with the chosen branch.

**Worked example by hand.** Take $(1,3,2,0)$, windows of length two, stride one. Means are $(2,2.5,1)$; maxima are $(3,3,2)$. For a sum of outputs, the average gradient is $(.5,1,1,.5)$. The value three wins two windows, so the max gradient is $(0,2,1,0)$. Assigning instead of adding would lose one contribution to the second entry.

**In code — `--item pooling`.**

```python
x = torch.tensor([1., 3., 2., 0.], requires_grad=True)  # L
avg = F.avg_pool1d(x.view(1, 1, 4), 2, stride=1)        # B,C,3
mx = F.max_pool1d(x.view(1, 1, 4), 2, stride=1)          # B,C,3
ga = torch.autograd.grad(avg.sum(), x, retain_graph=True)[0]
gm = torch.autograd.grad(mx.sum(), x)[0]
print(ga.tolist(), gm.tolist())
```

**Measured [run on the Spark]:**

```text
[0.5, 1.0, 1.0, 0.5] [0.0, 2.0, 1.0, 0.0]
```

**Common mistakes.** Zero-padding a negative-valued max window by hand and letting the zero win; claiming pooling has no backward pass because it has no learned parameters; treating discarded details as recoverable from output shape alone.

**Where you will use this.** U-Nets below combine coarse computation with preserved fine features. [Chapter 26 §26.3](26_beyond_text.md#263-build-a-vit-from-the-tutorials-own-encoder) instead aggregates token representations. The [ResNet explainer](../paper/explainers/he_resnet_1512.03385.md) connects spatial reduction with channel changes.

**Exercises.**

1. ★ Why does the second max-pool input receive two units of gradient?
2. ★★ Derive the average-pool adjoint for overlapping windows.
3. ★★ Explain why recording argmax indices does not invert max pooling.
4. ★★★ Construct two distinct inputs with the same pooled output and explain the information loss.

<details><summary>Full solutions</summary>

1. It participates in two different output nodes and wins both. Each output has unit seed, so both routes add at the same input node.
2. Expand $\sum_u\bar y_u\delta y_u$ using the averaging equation, interchange the finite sums, and collect the coefficient of each $\delta x_i$. That coefficient is the displayed sum over windows containing $i$.
3. The indices identify selected locations but give no values for the losers. Scattering maxima back constructs one possible sparse array, not the original array.
4. Swap the two entries of a nonconstant two-entry average window; its sum and mean stay fixed. For max pooling, lower a nonwinning entry while leaving the winner fixed. Both operations change the input without changing the corresponding output, so no single-valued inverse can recover every input.

</details>

<a id="cnn-hand"></a>
## 4. A convolutional network by hand: one filter and its reverse

**Definition.** Our minimal CNN consists of a spatial filter followed by a scalar readout. The input is a $5\times5$ image, the filter is $3\times3$, and the valid output is $3\times3$. We use a linear readout $L=\sum_{u,v}\Delta_{uv}Y_{uv}$ so every upstream sensitivity is known. $L$ is a derivative probe, not a classification loss.

**Why it exists / intuition.** A shared weight is changed once by an optimizer, but its gradient must account for all its uses. Working one complete filter is more revealing than recognizing `loss.backward()`. The figure visualizes the accumulated sensitivity of each filter entry.

![The complete filter gradient](figures/nn/nn2_cnn_hand.png)

**Derivation.** With $Y_{uv}=\sum_{a,t}K_{at}X_{u+a,v+t}$, perturb the filter:

$$\delta L=\sum_{u,v}\Delta_{uv}\sum_{a,t}X_{u+a,v+t}\delta K_{at}
=\sum_{a,t}\left(\sum_{u,v}\Delta_{uv}X_{u+a,v+t}\right)\delta K_{at}.$$

Thus $\bar K_{at}=\sum_{u,v}\Delta_{uv}X_{u+a,v+t}$. Bias receives $\sum\Delta$ once per output. Input reverse scatters $\Delta_{uv}K_{at}$ to coordinate $(u+a,v+t)$, adding overlaps. In a batch, sum these contributions over examples too. If the loss is a mean, its denominator enters through $\Delta$; do not average again inside the layer.

**Worked example by hand.** Let image rows be $(1,2,3,4,5)$ through $(21,22,23,24,25)$, and let every filter row be $(1,0,-1)$. Each window's row contributes minus two, so every output is minus six. Choose

$$\Delta=\begin{pmatrix}1&-2&1\\0&1&0\\2&0&-1\end{pmatrix}.$$

For the top-left filter coefficient, add $1-4+3+7+22-13=16$. Moving that tap right increases every sampled input by one, so the derivative increases by $\sum\Delta=2$. Moving it down increases each input by five, giving an increase of ten. Therefore the gradient rows are $(16,18,20)$, $(26,28,30)$, and $(36,38,40)$; $L=-12$.

**In code — `--item cnn_hand`.**

```python
x = torch.arange(1., 26., dtype=torch.float64).view(1, 1, 5, 5)
k = torch.tensor([[1., 0., -1.]] * 3, dtype=x.dtype, requires_grad=True)
y = F.conv2d(x, k[None, None])[0, 0]  # output 3,3
seed = torch.tensor([[1., -2., 1.], [0., 1., 0.], [2., 0., -1.]], dtype=x.dtype)
grad = torch.autograd.grad((y * seed).sum(), k)[0]
print(y.tolist())
print(grad.tolist())
```

**Measured [run on the Spark]:**

```text
[[-6.0, -6.0, -6.0], [-6.0, -6.0, -6.0], [-6.0, -6.0, -6.0]]
[[16.0, 18.0, 20.0], [26.0, 28.0, 30.0], [36.0, 38.0, 40.0]]
```

The independent loop and autograd agree exactly on this integer fixture. Tests additionally use nonsymmetric random float64 data and centered differences at three step sizes. They reject reversed signs and overwriting with the last spatial contribution. This protocol is adapted from [NN13](../prereq/research/neural_networks/13_convolutions_shared_weights_and_pooling.md) and the [gradient audit report](../prereq/research/neural_networks/GRADIENT_AUDIT_REPORT.md); passing it establishes these local checks, not universal correctness.

**Common mistakes.** Testing only an all-ones seed, updating weights before reverse, or obtaining two “independent” gradients by calling the same implementation twice.

**Where you will use this.** [Chapter 15 §15.8](15_backprop_by_hand.md#158-multi-head-splitmerge-residual-connections-one-block) applies the same accumulation principle to attention branches. [Rumelhart's imported study](../prereq/documents/04_backpropagation/TUTORIAL.md) derives shared case accumulation for dense networks.

**Exercises.**

1. ★ Explain the constant forward output without multiplying all entries.
2. ★★ Derive the filter gradient from a perturbation, with a batch axis included.
3. ★★ Derive the input reverse and state when overlapping contributions add.
4. ★★★ Design a negative control that an all-zero fixture cannot detect.

<details><summary>Full solutions</summary>

1. Each row difference compares entries two columns apart in an arithmetic progression, so it is minus two. The filter adds three such differences.
2. Add $n$ to the image, output, and seed indices. Collect $\delta K_{at}$ across all $n,u,v$: the same coefficient is reused at every one of those positions. There is one gradient array with the original filter shape.
3. An input coordinate receives one contribution from each output window and tap that reads it. Initialize an input-shaped zero array and scatter-add $\Delta_{nuv}K_{at}$ to the corresponding real coordinate. Padding constants receive no input derivative.
4. Deliberately retain only the final spatial contribution. All-zero inputs make the correct and incorrect filter gradients zero, hiding the fault. Use signed nonzero seeds and varied image entries; the omitted contributions then produce a measurable discrepancy. The test suite includes this witness.

</details>

<a id="vision"></a>
## B. Trainable vision systems

> **Mental model.** Depth, normalization, and shortcuts change the optimization problem as well as the represented function. A paper's successful recipe is a bundle of choices. To investigate one choice, declare what you hold fixed and keep the failed runs. Accuracy alone cannot tell you which computation caused a difference.

<a id="history"></a>
## 5. LeNet → AlexNet → VGG → ResNet

**Definition.** A CNN stacks shared spatial maps and nonlinearities, usually changing spatial resolution and channel width before a task head. A residual block instead parameterizes $y=x+F(x)$, or $y=P(x)+F(x)$ when a projection $P$ matches shapes. The original ResNet block applies a rectifier after addition. A **top-$k$ error** occurs when the correct class is absent from the $k$ largest predicted scores; it differs from ordinary top-one error.

**Why it exists / intuition.** Read the historical sequence as changes to a working recipe, not as a claim that each paper invented every ingredient. LeNet demonstrated learned local features within a document-recognition system. AlexNet made a large GPU-trained rectified CNN an effective ImageNet competitor. VGG systematically investigated depth with small kernels. ResNet changed the parameterization so added layers could learn corrections through shortcut paths.

![Parameter counts for two ways to obtain a five-by-five span](figures/nn/nn2_history.png)

**Derivation.** Two stride-one $3\times3$ layers have a $5\times5$ nominal span. With constant channel width $C$, their weights total $18C^2$, compared with $25C^2$ for one $5\times5$ layer. Intervening nonlinearities mean these are not generally the same function family. For a bare residual sum, perturbation gives $\delta y=(I+J_F)\delta x$. The identity provides a route, but $F(x)=-x$ makes the total derivative zero. For post-addition ReLU, its diagonal derivative multiplies the whole sum and can close coordinates.

**Worked example by hand.** At $C=16$, the counts are $4,608$ and $6,400$, excluding biases. With $x=(2,-1)$ and $F(x)=x/4$, the residual output is $(2.5,-1.25)$; its derivative is $1.25I$. If a ReLU follows, the negative output is zero and its local derivative is zero. The code measures the bare sum so the graph is unambiguous.

**In code — `--item history`.**

```python
x = torch.tensor([2., -1.], requires_grad=True)  # two features
branch = .25 * x                               # same shape
y = x + branch                                # residual addition
grad = torch.autograd.grad(y.sum(), x)[0]
print(y.tolist(), grad.tolist())
print(25 * 16 * 16, 2 * 9 * 16 * 16)
```

**Measured [run on the Spark]:**

```text
[2.5, -1.25] [1.25, 1.25]
6400 4608
```

**Paper evidence [from docs].** These figures are deliberately labeled by evaluation protocol; they are not our runs and not one directly comparable leaderboard.

| Architecture | Addition emphasized here | Paper number and scope |
|---|---|---|
| LeNet-5 | Shared local features, subsampling, end-to-end learned recognition | MNIST test error 0.95% without distortions, 0.8% with distortions; [LeCun et al., §III, comparison figure on PDF page 12](https://leon.bottou.org/publications/pdf/ieee-1998.pdf) |
| AlexNet | GPU training, ReLU, augmentation, dropout in a large CNN | 18.2% single-CNN top-five validation error; 15.3% seven-CNN competition test error with additional pretraining in part of the ensemble; [Table 2](https://www.cs.toronto.edu/~hinton/absps/imagenet.pdf) |
| VGG | Repeated small filters and systematic increased depth | Configuration E, 19 weight layers, 7.1% top-five validation error with combined dense/multicrop evaluation; [Tables 1 and 5](https://arxiv.org/pdf/1409.1556) |
| ResNet | Identity/projection shortcuts addressing degradation | Plain 34-layer top-one validation error 28.54%, residual 34-layer 25.03%, ten-crop evaluation; [Table 2 and explainer](../paper/explainers/he_resnet_1512.03385.md) |

The LeNet and AlexNet papers have no corresponding local explainer in this checkout; their primary PDFs are linked. No arXiv identifier is invented for these older sources. The [Dropout explainer](../paper/explainers/srivastava_dropout_web.md) and [He-initialization explainer](../paper/explainers/he_kaiming_init_1502.01852.md) separate training ingredients from architecture names.

**Common mistakes.** Calling the best ensemble number a single-model result; interpreting training degradation as ordinary overfitting; assuming equal receptive spans imply equal computation or expressivity.

**Where you will use this.** [Chapter 19, Step 5](19_build_a_modern_gpt.md#step-5-the-block) uses residual additions with entirely different branches. [Chapter 18 §18.5](18_optimization_deep_dive.md#185-pre-ln-versus-post-ln-where-the-gradients-are-at-initialization-blocks-d-e) studies how normalization placement changes their gradients.

**Exercises.**

1. ★ Why cannot the AlexNet ensemble error be compared directly with our small CNN accuracy?
2. ★★ Derive the two parameter counts above for general $C$.
3. ★★ Prove the residual Jacobian formula.
4. ★★★ Give a counterexample to “an identity shortcut guarantees nonzero gradients.”

<details><summary>Full solutions</summary>

1. Dataset, class count, metric, training resources, preprocessing, and ensemble size differ. Even error versus accuracy must first be converted consistently. A meaningful comparison requires a shared protocol.
2. An ordinary filter bank has output channels times input channels times spatial taps. One bank has $C^2\cdot25$ entries; two banks have $2C^2\cdot9$. Biases add $C$ versus $2C$ if enabled.
3. Differentiate $y=x+F(x)$ at fixed parameters: $\delta y=\delta x+J_F\delta x$. Factor the input perturbation. With a projection replace $I$ by $J_P$.
4. Choose $F(x)=-x$. The output and Jacobian are zero even though the graph contains an identity edge. Alternatively, a post-addition ReLU closes a negative summed coordinate. Paths add algebraically; their existence alone does not determine the final derivative.

</details>

<a id="batchnorm"></a>
## 6. Batch normalization in a CNN

**Definition.** Batch normalization, BN, standardizes each channel using a specified group of activations. In a CNN the training group is the batch and both spatial axes, so $m=BH_iW_i$ for each channel. Define

$$\mu=\frac1m\sum_i x_i,\quad v=\frac1m\sum_i(x_i-\mu)^2,\quad
\hat x_i=\frac{x_i-\mu}{\sqrt{v+\epsilon}},\quad y_i=\gamma\hat x_i+\beta.$$

$\gamma,\beta$ are learned per-channel scale and offset; $\epsilon>0$ stabilizes the denominator. Running statistics are persistent model state, distinct from learned parameters and optimizer moments. Evaluation normally uses those stored statistics instead of the current batch.

**Why it exists / intuition.** Rescaling an internal representation changes the numerical environment in which the next layer learns. BN introduces a controlled normalization and learned restoration of scale. It also couples examples during training and changes the function between training and evaluation. “Internal covariate shift” is the original paper's motivation, not a complete causal explanation established by this small example. [Ioffe and Szegedy, Algorithm 1 and §3.2](https://arxiv.org/abs/1502.03167) describe the method **[from docs]**.

![Training and evaluation use different variance estimates in this fixture](figures/nn/nn2_batchnorm.png)

**Derivation.** Write $q=(v+\epsilon)^{-1/2}$ and incoming seed $g_i=\bar y_i$. Since $\delta\mu=m^{-1}\sum_i\delta x_i$ and $\delta v=2m^{-1}\sum_i(x_i-\mu)\delta x_i$, substitution into $\delta\hat x_i=q(\delta x_i-\delta\mu)-(x_i-\mu)q^3\delta v/2$ gives

$$\bar x_i=\gamma q\left[g_i-\operatorname{mean}(g)-\hat x_i\operatorname{mean}(g\hat x)\right].$$

Also $\bar\gamma=\sum_i g_i\hat x_i$ and $\bar\beta=\sum_i g_i$. This is a within-channel group derivative, not an independent derivative per pixel. In evaluation with fixed running statistics, reverse through the input is simply the corresponding fixed affine scale.

**Worked example by hand.** Use $(1,3,5,7)$ in one channel across two images. The mean is four; squared deviations sum to twenty. Dividing by four gives variance five. Dividing by three gives the unbiased estimate $20/3$. PyTorch uses the biased estimate for the training normalization but the unbiased estimate in the stored running variance **[from docs: BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)**. With momentum one, the stored statistic is replaced by this batch's estimate, so train and evaluation differ even on the identical input.

**In code — `--item batchnorm`.**

```python
x = torch.tensor([1., 3., 5., 7.]).view(2, 1, 1, 2)  # B,C,H,W
bn = nn.BatchNorm2d(1, momentum=1., affine=False)
y = bn(x)                                           # uses batch statistics
bn.eval()
z = bn(x)                                           # uses stored statistics
print([round(v, 6) for v in y.flatten().tolist()])
print([round(v, 6) for v in z.flatten().tolist()])
```

**Measured [run on the Spark]:**

```text
[-1.341639, -0.447213, 0.447213, 1.341639]
[-1.161894, -0.387298, 0.387298, 1.161894]
```

**Common mistakes.** Leaving a classifier in training mode during evaluation; treating BN momentum as optimizer momentum; assuming nearby pixels provide independent samples; confusing the channelwise group with LayerNorm's chosen within-example group.

**Where you will use this.** The next lab makes BN an explicit experimental factor. [Chapter 3 §3.10](03_neural_networks_from_zero.md#310-three-building-blocks-the-transformer-borrows) and the [LayerNorm explainer](../paper/explainers/ba_layer_normalization_1607.06450.md) motivate a normalization suited to per-token computation.

**Exercises.**

1. ★ Name every axis in a CNN BN statistics group.
2. ★★ Derive the input gradient from the perturbations above.
3. ★★ Why does adding the same scalar to every group member leave training normalization unchanged?
4. ★★★ Explain how evaluation data can alter a model without any optimizer step.

<details><summary>Full solutions</summary>

1. For each fixed channel, include every batch member and spatial position. Do not pool separate channels unless defining a different normalizer.
2. Collect the coefficient of each $\delta x_i$ after substituting $\delta\mu$ and $\delta v$. The mean derivative subtracts the mean seed; the variance derivative subtracts $\hat x_i\operatorname{mean}(g\hat x)$. Multiply by the shared $\gamma q$.
3. The mean increases by the same scalar, so every centered value and the variance remain unchanged. Consequently the normalized values and learned affine outputs are unchanged, for the same $\epsilon$.
4. In training mode, a forward pass updates running means and variances. If held-out data are forwarded that way, they change the state later used at inference. `no_grad()` alone disables differentiation, not BN updates; call `eval()` as well.

</details>

<a id="cifar"></a>
## 7. A bounded CIFAR-10 architecture experiment

**Definition.** An ablation removes or changes a specified component while retaining a declared comparison protocol. Here the factors are identity residual additions and BN, each present or absent. The outcome is accuracy after a fixed update budget. It is not accuracy after convergence, equal wall time, or a reproduction of a published ResNet.

**Why it exists / intuition.** Optimization aids can interact. Residuals may change activation scale when BN is absent; BN may make a plain network trainable even without shortcuts. Four cells reveal this interaction more honestly than one “good model” and one weak baseline. A full scientific study would repeat initializations and consider matched tuning budgets; this short teaching study is a first observation.

![Measured fixed-budget CNN comparison](figures/nn/nn2_cifar.png)

**Derivation.** For ten classes, logits $z_{nc}$ define $p_{nc}=\exp z_{nc}/\sum_j\exp z_{nj}$. Mean cross-entropy is $L=-B^{-1}\sum_n\log p_{n,y_n}$. Differentiating the log denominator gives $\partial L/\partial z_{nc}=(p_{nc}-1\{c=y_n\})/B$. Backpropagation then combines the convolution and residual derivatives already derived. This identifies the exact scalar being optimized; accuracy uses argmax and is not the differentiated objective.

A factorial interaction in an outcome $a$ can be summarized as $[a_{11}-a_{01}]-[a_{10}-a_{00}]$, with residual as the first index and BN as the second. The expression compares the residual effect with and without BN. Its sign on one seed is a descriptive contrast, not a population significance test.

**Worked example by hand.** Trace a batch through the network: RGB $32\times32$ input becomes 24 channels at the same resolution; average pooling halves each spatial axis. Four blocks each contain two $3\times3$ convolutions at width 24. Global spatial averaging leaves a 24-component vector; a linear head emits ten logits. Identity additions are legal because every block preserves channels and resolution. The unit tests execute all four variants and check this shape and finite backward pass.

**In code — `--item cifar`.** This is the core training computation; the complete CLI adds the fixed data stream, checkpoints, and timer.

```python
from nn2 import TinyCNN
model = TinyCNN(residual=True, bn=True)           # CPU shape check
x = torch.zeros(2, 3, 32, 32)                     # B,C,H,W
target = torch.tensor([1, 7])                    # B class IDs
logits = model(x)                                # B,10
loss = F.cross_entropy(logits, target)
loss.backward()
print(tuple(logits.shape), bool(torch.isfinite(loss)))
```

**Measured [run on the Spark]:** `(2, 10) True`. The actual GPU training uses seed zero, batch 128, 220 updates, AdamW with learning rate .001 and weight decay .0001, and no augmentation. Fixed scaling maps pixels from $[0,1]$ to $[-1,1]$. The same seeded index stream is used in every cell. BN adds affine parameters and state; the convolutional weights start identically because constructing BN does not consume random initialization draws.

The data split is a seed-zero permutation of the official training split: 12,000 training images followed by 2,000 validation images. The remaining training images are unused. Every final model is evaluated once on all 10,000 official test images. The checkpoint is the final fixed update; validation is reported but does not select it. Training accuracy below is on the first 2,000 selected training images in evaluation mode. These scope labels matter when interpreting its relation to validation.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/nn2.py --item data
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  .venv/bin/python -B code/nn/nn2.py --item cifar --device cuda
```

**Training results [run on the Spark]:**

| Residual | BN | Parameters | Training subset accuracy | Validation accuracy | Test accuracy |
|---|---|---:|---:|---:|---:|
| False | False | 42,370 | 0.2420 | 0.2595 | 0.2282 |
| True | False | 42,370 | 0.2875 | 0.2935 | 0.2952 |
| False | True | 42,754 | 0.4360 | 0.4335 | 0.4243 |
| True | True | 42,754 | 0.4010 | 0.4010 | 0.4022 |

The full item took 5.726 seconds of recorded elapsed time, including loading the prepared arrays and evaluation (the one-time `--item data` download and conversion is a separate, much longer run); this is not a kernel-throughput benchmark. Residuals improve test accuracy without BN but reduce it with BN in this seed. The lowest final sampled training loss belongs to residual+BN, yet its test accuracy is below plain+BN. Sampled training loss and held-out classification are different measurements. These weak accuracies are reported as observed; no extra epochs or favorable seed were selected.


**Common mistakes.** Calling a fixed-update comparison compute-matched; silently adding augmentation only to the preferred model; changing the learning rate after seeing test accuracy; treating one seed's difference as an architecture theorem. The memory budget also applies to data: the loader verifies torchvision's archive checksum, reads batches into memory, removes its own archive, then writes a compact dataset, avoiding an extracted duplicate.

**Where you will use this.** [Chapter 26 §26.4](26_beyond_text.md#264-train-it-vit-vs-cnn-vs-logistic-regression) extends the model-family comparison. [Chapter 18 §18.10](18_optimization_deep_dive.md#1810-reading-loss-curves-and-what-to-do-when-training-diverges) helps distinguish optimization failure from generalization failure; the [Adam explainer](../paper/explainers/kingma_adam_1412.6980.md) explains adaptive updates.

**Exercises.**

1. ★ Which data determine the checkpoint in this experiment?
2. ★★ Derive the cross-entropy logit derivative above.
3. ★★ Compute the residual effect separately within each BN condition from the table.
4. ★★★ Design the next experiment that could falsify your preferred explanation of this result.

<details><summary>Full solutions</summary>

1. The fixed step count determines it. Neither validation nor test outcomes select a checkpoint. Training data determine the updates, while validation and test data supply distinct observations afterward.
2. Expand each term as $-z_{n,y_n}+\log\sum_j\exp z_{nj}$. The first derivative is the negative class indicator and the second is softmax. Divide by the batch size exactly once.
3. Without BN the test-accuracy difference is $0.2952-0.2282=0.0670$, or 6.70 percentage points. With BN it is $0.4022-0.4243=-0.0221$, or minus 2.21 points. The interaction is minus 8.91 points. These calculated contrasts describe this seed; they do not establish a population interaction.
4. Predeclare several seeds and give each cell the same modest learning-rate selection budget using validation only. Keep test evaluation until selection finishes. If the initial result disappears with equally tuned plain models, the original observation supported a recipe advantage at that budget rather than an intrinsic representational advantage. Preserve all seeds, not only a favorable one.

</details>

<a id="transpose"></a>
## 8. Transposed convolutions and U-Nets

**Definition.** With a fixed kernel and zero bias, a convolution is a linear map $y=Ax$. Its transposed convolution is the Euclidean adjoint $A^\top$, defined by $\langle Ax,g\rangle=\langle x,A^\top g\rangle$. It is the input-gradient operation, not generally an inverse. A U-Net is an encoder–decoder architecture with downsampling, upsampling, and lateral transfers of encoder features to matching decoder resolutions.

**Why it exists / intuition.** Classification compresses spatial information; segmentation and image generation must produce a spatial answer. Upsampling supplies a larger coordinate grid. Lateral skip connections supply fine-scale features that a compressed bottleneck may have discarded. In the original U-Net, skips concatenate feature channels, unlike ResNet's addition. [Ronneberger et al., Figure 1](https://arxiv.org/abs/1505.04597) specify the encoder–decoder structure **[from docs]**.

![Applying a transpose does not recover the original input](figures/nn/nn2_transpose.png)

**Derivation.** Reverse the convolution's window inequality. For symmetric padding $p$, effective extent $E=d(K-1)+1$, and known output length $L_o$, compatible original lengths are

$$L=s(L_o-1)-2p+E+r,\qquad 0\le r<s.$$

The remainder $r$ corresponds to a valid shape disambiguation, often expressed as `output_padding`. It does not insert recovered information. The adjoint scatters each output seed times the corresponding filter coefficient back to every input coordinate used by the forward map. Overlapping scatters sum, which can produce uneven coverage for particular stride/kernel combinations. That offers a mechanism for periodic artifacts; observing an artifact still requires examining the trained model and data.

**Worked example by hand.** A length-two all-ones filter at stride two maps $(1,2,3,4)$ to $(3,7)$. Its matrix has rows $(1,1,0,0)$ and $(0,0,1,1)$. The transpose maps $(p,q)$ to $(p,p,q,q)$, so applying it to the forward result gives $(3,3,7,7)$. A perturbation $(1,-1,0,0)$ lies in the nullspace: no operation on the output can know how much of it was present.

**In code — `--item transpose`.**

```python
x = torch.tensor([1., 2., 3., 4.]).view(1, 1, 4)
k = torch.ones(1, 1, 2)                         # shared pair sum
encoded = F.conv1d(x, k, stride=2)               # B,C,2
expanded = F.conv_transpose1d(encoded, k, stride=2)
print(encoded.flatten().tolist())
print(expanded.flatten().tolist())
```

**Measured [run on the Spark]:**

```text
[3.0, 7.0]
[3.0, 3.0, 7.0, 7.0]
```

The independent inner-product check gives `-1.0` on both sides. A shape-remainder test additionally verifies a multi-channel case. In a U-Net, a 16-channel upsampled feature map concatenated with a 16-channel encoder map has 32 channels; the subsequent filter must expect that width. Spatial sizes also need explicit alignment, especially for odd input sizes or valid convolutions.

**Common mistakes.** Naming this operation “deconvolution” and assuming inversion; using an output-padding choice to hide a mistaken shape derivation; adding unequal channel arrays; believing a skip retrieves details the encoder never represented.

**Where you will use this.** Part 3 uses image denoisers and diffusion. [Chapter 26 §26.11](26_beyond_text.md#2611-other-modalities-one-paragraph-each-descriptions-not-measured-here) introduces image generation; the [DiT explainer](../paper/explainers/peebles_xie_dit_2212.09748.md) shows that a diffusion objective need not mandate a U-Net.

**Exercises.**

1. ★ Explain the observed repeated entries in the transpose output.
2. ★★ Derive the shape formula by undoing the floor inequalities.
3. ★★ Prove that a nontrivial nullspace prevents a left inverse.
4. ★★★ Contrast U-Net concatenation and residual addition in forward and reverse.

<details><summary>Full solutions</summary>

1. Each encoded coordinate contributed equally to a nonoverlapping input pair. The transpose sends its seed back to both positions with coefficient one.
2. Let $Q=L+2p-E$. The forward formula gives $L_o-1=\lfloor Q/s\rfloor$, so $Q=s(L_o-1)+r$ with remainder between zero and $s-1$. Solve for $L$.
3. If $Av=0$ for nonzero $v$, then $A(x+v)=Ax$. A left inverse would have to map the same output to both $x$ and $x+v$, a contradiction.
4. Concatenation retains both channel arrays in separate slices; reverse splits a seed into those slices. Addition combines aligned coordinates; reverse sends the same incoming seed down both paths. Concatenation usually changes width, while addition requires equal shapes.

</details>

<a id="sequences"></a>
## C. State and retrieval

> **Mental model.** Unroll the state into separate time nodes while keeping the weights shared. A long forward dependency is also a long reverse route. Gating modifies that route; attention creates another route to stored representations. Neither removes the need to define the objective, the inference procedure, and the evaluation horizon.

<a id="rnn"></a>
## 9. RNN equations, unrolling, and backpropagation through time

**Definition.** A vanilla recurrent neural network uses

$$a_t=x_tW_x+h_{t-1}W_h+b,\qquad h_t=\tanh(a_t).$$

Rows $x_t\in\mathbb R^D$, $h_t\in\mathbb R^H$ multiply $W_x\in\mathbb R^{D\times H}$ and $W_h\in\mathbb R^{H\times H}$. The initial state $h_0$ is part of the function. Unrolling draws a separate state node at each time while reusing the same matrices. BPTT means ordinary reverse-mode differentiation of that unrolled graph.

**Why it exists / intuition.** A fixed-size state permits streaming computation without retaining every earlier input for inference. It must learn which information is useful to keep. During training, the loss must also tell earlier computations what to change. A parameter count independent of sequence length does not mean a gradient path independent of sequence length.

![Exact contracting and expanding temporal derivative fixtures](figures/nn/nn2_rnn.png)

**Derivation.** Let $s_t$ be the direct seed from the loss at time $t$. Add it to the future-state seed before differentiating the current cell:

$$g_t=s_t+\bar h_t^{\rm future},\qquad
\bar a_t=g_t\odot(1-h_t^2).$$

Then

$$\bar x_t=\bar a_tW_x^\top,\quad
\bar h_{t-1}^{\rm future}=\bar a_tW_h^\top,$$

$$\bar W_x=\sum_t x_t^\top\bar a_t,\quad
\bar W_h=\sum_t h_{t-1}^\top\bar a_t,\quad
\bar b=\sum_t\bar a_t.$$

For batched rows, the matrix products and bias sum also sum examples. Finish with $\bar h_0$; it is not a recurrent-weight gradient. The proof is the local affine/tanh chain rule plus coefficient collection across every shared use. The test suite compares all five returned gradient banks, including the initial state, with a nonsquare fixture and signed direct seeds at multiple times.

For column perturbations, $J_t=D_tW_h^\top$, where $D_t=\operatorname{diag}(1-h_t^2)$. Thus $\delta h_T=J_T\cdots J_{k+1}\delta h_k$, and reverse uses the transposed product. Submultiplicativity yields

$$\|J_T\cdots J_{k+1}\|_2\le\prod_{t=k+1}^{T}\|J_t\|_2.$$

Uniform contraction bounds imply decay. Factors with norm above one do not force every direction to grow: orientations, cancellation, and saturation matter. Eigenvalues of $W_h$ alone do not characterize a product with changing $D_t$; even fixed nonnormal matrices can transiently amplify directions.

**Worked example by hand.** Replace tanh by identity to expose exact reuse. Let $x=(1,2,0)$, $W_x=1$, $W_h=.5$, $b=h_0=0$, and $L=h_3$. States are $1,2.5,1.25$. Input seeds are $.25,.5,1$. Recurrent-weight contributions are $0,.5,2.5$, totaling three. Separately, on a zero tanh trajectory its slope is one, so a scalar recurrent coefficient $a$ gives $\partial h_T/\partial h_0=a^T$.

**In code — `--item rnn`.**

```python
x = torch.tensor([1., 2., 0.], requires_grad=True)  # T
w = torch.tensor(.5, requires_grad=True)           # one shared scalar
h = torch.tensor(0.)                              # initial state
for xt in x:
    h = xt + w * h                                # linear audit recurrence
gx, gw = torch.autograd.grad(h, (x, w))
print(h.item(), gx.tolist(), gw.item())
```

**Measured [run on the Spark]:** `1.25 [0.25, 0.5, 1.0] 3.0`. The zero-state derivative fixtures at 32 steps are $2.3283064\times10^{-10}$ for $a=.5$ and $21.113777$ for $a=1.1$. These are controlled local derivatives, not trained memory results.

The separate `--item memory` training task presents a binary sign first, then 63 small random distractors, and predicts the first sign from the final state of the 64-step sequence. All cells have hidden width 32, seed zero, 250 Adam updates, batch 64, learning rate .003, and gradient clipping at one. Evaluation uses a fresh generator seed and 1,024 sequences. The table is a fixed-budget result, not a cell-capacity test.

| Cell | Held-out accuracy | Norm of first-input loss gradient on an evaluation batch |
|---|---:|---:|
| tanh RNN | 0.512695 | $1.21787\times10^{-17}$ |
| LSTM | 0.496094 | $1.72007\times10^{-10}$ |
| GRU | 0.496094 | $1.57353\times10^{-16}$ |

All are near the balanced-task chance level. LSTM's larger gradient did not establish successful learning. These loss gradients include the trained output head and loss, unlike the initialized probes in the next item.

This table answered a different question from the gradient probes: after a fixed training budget, can any cell recall the first bit? The accuracies near one half answer no for all three, and that rules out reading a larger initialized gradient as evidence of memory. Keep the two questions apart when you design an experiment: a derivative measurement can support or refute a mechanism, but only a trained run can test recall.

**Common mistakes.** Forgetting future seeds; overwriting shared gradients; treating detach as a reset. Detach preserves state values and cuts the reverse graph; reset changes the forward state. Clipping limits the gradient presented to the optimizer, not the true Jacobian product.

**Where you will use this.** [Chapter 5 §5.5](05_sequences_before_transformers.md#55-recurrent-neural-networks-rnns), the [LSTM explainer](../paper/explainers/hochreiter_lstm_web.md), and [Chapter 18 §18.6](18_optimization_deep_dive.md#186-gradient-clipping-block-d).

**Exercises.**

1. ★ Why does unrolling not multiply the parameter count by $T$?
2. ★★ Derive $\bar W_h$ and explain the sum over time.
3. ★★ Prove the contraction bound when every $\|J_t\|_2\le\rho<1$.
4. ★★★ Explain why equal forward outputs do not prove equal gradients after detach.

<details><summary>Full solutions</summary>

1. The boxes refer to the same matrix. They have different input states and caches but one parameter identity, so one perturbation affects every use.
2. The local differential contains $h_{t-1}\delta W_h$. Pair it with $\bar a_t$, giving outer product $h_{t-1}^\top\bar a_t$. Collect all occurrences of the same $\delta W_h$ to obtain the sum.
3. Repeatedly apply $\|AB\|\le\|A\|\|B\|$. The product is bounded by $\rho^{T-k}$, which tends to zero with horizon. This concerns the selected state-to-state route, not every parameter gradient under losses at many times.
4. Detach treats the boundary state as a constant. Its numeric value is unchanged, so later outputs can match exactly, but earlier parameters no longer receive the later loss's seed across that edge. Forward equality is therefore compatible with different differentiated functions.

</details>

<a id="gates"></a>
## 10. LSTM and GRU: every gate has a job

**Definition.** A modern, independent-gate, peephole-free LSTM carries hidden state $h_t$ and cell state $c_t$. Each gate has hidden width $H$:

$$f_t=\sigma(x_tW_f+h_{t-1}U_f+b_f),\quad
i_t=\sigma(x_tW_i+h_{t-1}U_i+b_i),$$
$$o_t=\sigma(x_tW_o+h_{t-1}U_o+b_o),\quad
g_t=\tanh(x_tW_g+h_{t-1}U_g+b_g),$$
$$c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).$$

$\sigma(a)=1/(1+e^{-a})$. Forget $f$ controls retention, input $i$ controls writing, candidate $g$ supplies content, and output $o$ controls exposure. Gates are computed functions, not externally assigned decisions during ordinary training.

For the PyTorch-style GRU used in our measurement, define reset $r$, retain/update gate $z$, and candidate $n$:

$$r=\sigma(xW_{ir}+b_{ir}+h^-U_{hr}+b_{hr}),$$
$$z=\sigma(xW_{iz}+b_{iz}+h^-U_{hz}+b_{hz}),$$
$$n=\tanh(xW_{in}+b_{in}+r\odot(h^-U_{hn}+b_{hn})),\quad
h=(1-z)\odot n+z\odot h^-.$$

This reset-after convention differs from placing $r\odot h^-$ before the matrix multiplication. The imported NN14 uses reset-before and a write-gate convention. Both are legitimate declared graphs, but their derivatives cannot be interchanged. [PyTorch's GRU documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) explicitly distinguishes its candidate calculation **[from docs]**.

**Why it exists / intuition.** The additive cell path can keep information without repeatedly applying a full nonlinear state transformation. The original [1997 LSTM](../paper/explainers/hochreiter_lstm_web.md) had a unit self-connection, the constant-error carousel; the forget gate is a later addition ([Gers, Schmidhuber and Cummins, 2000](https://doi.org/10.1162/089976600300015015)). The carousel names one derivative route, not every route through a modern cell.

![Measured initialized RNN, LSTM, and GRU gradient decay](figures/nn/nn2_gates.png)

**Derivation.** Holding gates fixed, $\partial c_t/\partial c_{t-1}=\operatorname{diag}(f_t)$, so that direct route multiplies forget factors. With a unit factor it preserves a seed. With finite sigmoid logits each mathematical factor is below one, and products can still decay. The full Jacobian on $(h,c)$ additionally includes gate dependencies through $h^-$.

For reverse, first combine future cell seed with the hidden route:

$$\bar c=\bar c^{\rm future}+\bar h\odot o\odot(1-\tanh^2c).$$

Then $\bar c^-=\bar c\odot f$, $\bar f=\bar c\odot c^-$, $\bar i=\bar c\odot g$, $\bar g=\bar c\odot i$, and $\bar o=\bar h\odot\tanh c$. Multiply sigmoid-gate seeds by gate times one-minus-gate, and candidate seeds by $1-g^2$. Each affine gate contributes an outer product and a hidden-state seed; sum all four hidden routes. This derivation explains why an LSTM reverse needs two state banks.

For GRU, differentiate the sum: $\bar n=\bar h\odot(1-z)$, $\bar z=\bar h\odot(h^--n)$, and direct $\bar h^-=\bar h\odot z$. For reset-after candidate, let $v=h^-U_{hn}+b_{hn}$ and $q=\bar n\odot(1-n^2)$. Then $\bar r=q\odot v$, $\bar v=q\odot r$, and the candidate adds $\bar vU_{hn}^\top$ to the old-state seed. Add the reset/update gate routes too. This is a chain-rule recipe, not a claim that the direct retain term is the whole derivative.

**Worked example by hand.** Set $c^-=1$, $f=i=o=.5$, and $g=.5$. Then $c=.75$ and $h=.5\tanh(.75)$. For a GRU with $h^-=.5$, $n=-.5$, and retain gate $z=.25$, output is $-.25$. Calling the same numeric gate a write gate would instead give $+.25$: a convention changes meaning.

**In code — `--item gates`.**

```python
old = torch.tensor(1., dtype=torch.float64)
f = i = o = torch.tensor(.5, dtype=torch.float64)
g = torch.tensor(.5, dtype=torch.float64)
c = f * old + i * g
h = o * torch.tanh(c)
print(c.item(), h.item())
```

**Measured [run on the Spark]:** `0.75 0.31757447619364365`. The initialized probe uses width 16, float64 CPU arithmetic, seeds zero through two, small Gaussian inputs, and terminal scalar $\sum_jh_{Tj}/\sqrt{16}$. LSTM's total forget bias is set to one; other settings are framework defaults. Each row below is the median of three first-input gradient norms, not a confidence interval.

| Length | RNN | LSTM | GRU |
|---:|---:|---:|---:|
| 8 | 1.03342e-3 | 2.45022e-3 | 1.06472e-3 |
| 32 | 5.21770e-10 | 2.73678e-5 | 1.65371e-8 |
| 64 | 2.87534e-18 | 3.82775e-8 | 9.66144e-15 |
| 128 | 8.46544e-35 | 2.84799e-13 | 7.14470e-28 |

All three decay. Our LSTM initialization decays less severely. A constant $\sigma(1)$ forget route alone at length 128 is `3.8537075e-18`; it is not the measured full input-to-hidden derivative. That mismatch is expected because the differentiated objects differ.

Read the table as the answer to one question: under this initialization, does any cell avoid exponential decay of the first-input gradient? None does, which rules out "LSTM eliminates vanishing gradients" as a claim about this probe. The comparison with the $\sigma(1)$ route shows that the cell-route model gets the *level* wrong. It cannot say whether it also gets the *rate* wrong. Constant factors at the two ends could explain the level alone, and the [🔬 Do block](#research-practice) separates the two.

**Common mistakes.** Saying LSTM eliminates vanishing gradients; comparing full hidden sensitivity to only the cell carry route; silently complementing a GRU gate without changing its logit sign; assuming a larger gradient contains useful task information.

**Where you will use this.** [Chapter 5 §5.6](05_sequences_before_transformers.md#56-lstms-and-grus-rnns-with-gates) and the [seq2seq explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md). NN14's full gated reverse and masking treatment is deeper than this condensed presentation.

**Exercises.**

1. ★ Distinguish retaining a cell value from exposing it.
2. ★★ Derive the direct forget-path product over several times.
3. ★★ Derive the reset-after candidate's recurrent matrix gradient.
4. ★★★ Explain why our initialized LSTM result does not predict universal superiority.

<details><summary>Full solutions</summary>

1. Forget and input gates determine the stored cell update. The output gate controls the transformed part exposed as hidden state. Closing output can hide information without erasing it.
2. Holding the gate values fixed along the selected cell edges, apply the chain rule: coordinate $j$ receives $\prod_t f_{tj}$. This is a diagonal route. It omits all hidden-to-gate dependencies and cannot replace the full state Jacobian.
3. Using $\bar v=q\odot r$, the gradient is $(h^-)^\top\bar v$, summed over batch and time. Reset-before instead uses $(r\odot h^-)^\top q$; a dense matrix generally makes them different.
4. The result is tied to width, biases, random draws, input scale, output probe, and horizon. The families also have different parameter counts. A task loss, training dynamics, or different initialization can change the ranking, and our delayed-bit study already demonstrates that a larger gradient is insufficient for success.

</details>

<a id="bidirectional"></a>
## 11. Bidirectional and stacked RNNs

**Definition.** A bidirectional layer computes a forward recurrence $\overrightarrow h_t=f(x_t,\overrightarrow h_{t-1})$ and a backward recurrence $\overleftarrow h_t=g(x_t,\overleftarrow h_{t+1})$, then concatenates their states at the same input position. A stacked RNN feeds one recurrent layer's sequence of outputs into another recurrent layer. Time depth and layer depth are distinct axes.

**Why it exists / intuition.** A token in a fully observed sentence can benefit from both left and right context. Stacking lets the second recurrence operate on learned sequence features rather than raw embeddings. In a stacked bidirectional model, even the upper forward direction can receive future information through lower backward features. Direction labels must therefore be interpreted at the layer where they occur.

![A future input changes the first output of a stacked bidirectional RNN](figures/nn/nn2_bidirectional.png)

**Derivation.** If each direction has hidden width $H$, concatenation has width $2H$. The next layer's input matrix must accept that width. For $L$ bidirectional layers, the returned final hidden-state array has $2L$ direction/layer entries per batch member. The forward final state summarizes a prefix ending at the last token; the backward final state summarizes its reverse traversal ending at the first token. Grabbing the last output row is not generally equivalent to concatenating those two terminal summaries.

**Worked example by hand.** With two layers, width two per direction, batch one, and three time steps, output has shape $(1,3,4)$ and final-state storage $(4,1,2)$. Change only the last input. The first output can change because a backward route carries that intervention toward the beginning. For an ordinary causal forward layer, the corresponding first output would be unchanged.

**In code — `--item bidirectional`.**

```python
torch.manual_seed(0)
model = nn.RNN(1, 2, num_layers=2, bidirectional=True, batch_first=True)
x = torch.tensor([1., 2., 3.]).view(1, 3, 1)       # B,T,D
y, h = model(x)                                   # B,T,2H; 2L,B,H
changed = x.clone(); changed[:, 2] = 9
print(tuple(y.shape), tuple(h.shape))
print([round(v, 6) for v in (model(changed)[0][:, 0]-y[:, 0]).abs().flatten().tolist()])
```

**Measured [run on the Spark]:**

```text
(1, 3, 4) (4, 1, 2)
[0.023693, 0.021569, 0.180291, 0.057676]
```

**Common mistakes.** Using a bidirectional encoder on a target prefix while allowing unavailable future targets; forgetting that packed sequence lengths affect traversal; carrying hidden states between unrelated shuffled examples. Padding is a state-transition policy as well as a loss policy.

**Where you will use this.** [Bahdanau attention](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md) uses bidirectional source annotations. [Chapter 5 §5.7](05_sequences_before_transformers.md#57-sequence-to-sequence-seq2seq-and-its-bottleneck) distinguishes an observed source from a generated target.

**Exercises.**

1. ★ Why is a bidirectional source encoder compatible with autoregressive translation?
2. ★★ Derive the stacked layer's input width.
3. ★★ Explain why both halves of the measured upper-layer first output can change.
4. ★★★ Design a causality test for a target-side implementation.

<details><summary>Full solutions</summary>

1. The whole source is already available when decoding begins. The constraint concerns unavailable future target tokens, not future positions in an observed source.
2. Each direction emits $H$ features at each aligned time. Concatenating gives $2H$, so an upper input projection has $2H$ incoming coordinates before its recurrent-state contribution.
3. Lower backward features at time zero depend on the last input. Those features become input to both upper directions. Thus an upper forward label does not imply causality with respect to the raw input.
4. Freeze the known prefix, alter only future target entries, and compare logits at every earlier position. They must remain unchanged under the declared causal convention. Use unequal lengths and padding too, since an accidental reverse traversal or misaligned mask can otherwise remain hidden.

</details>

<a id="seq2seq"></a>
## 12. Seq2seq and the fixed-vector bottleneck

**Definition.** An encoder–decoder, or sequence-to-sequence model, maps an observed source sequence to a distribution over a target sequence. A fixed-vector encoder passes its final state $c$ to a decoder. Autoregressive factorization writes $p(y\mid x)=\prod_t p(y_t\mid y_{<t},c)$. Teacher forcing supplies the actual preceding target during training; greedy decoding instead feeds the preceding argmax prediction.

**Why it exists / intuition.** A fixed-dimensional interface permits input and output lengths to differ, but every source detail needed later must remain accessible through that interface. This is an optimization and representation pressure, not an absolute impossibility theorem about real-valued vectors: ideal real numbers have unlimited precision. Finite precision, noise, bounded computation, and learnability make the practical bottleneck meaningful.

![Learned source retrieval weights on a held-out copy sequence](figures/nn/nn2_seq2seq.png)

**Derivation.** Taking negative logs of the autoregressive factorization turns a sequence likelihood into a sum of token cross-entropies. Teacher forcing evaluates those factors on observed prefixes; greedy evaluation follows the model's own prefixes. One early error can therefore change later inputs. Token accuracy counts correct positions; exact-sequence accuracy requires every position to be correct. A token metric cannot be substituted for the latter.

**Worked example by hand.** For a target $(a,b,c)$, training decoder inputs are $(\mathrm{BOS},a,b)$. If greedy decoding predicts $d$ first, its second input is $d$, so its later trajectory differs from the training trajectory. The copy task below makes source preservation directly observable, with vocabulary IDs one through eight and zero reserved for the initial decoder input.

**In code — `--item seq2seq`.** The small API check runs on CPU; the training CLI performs the fixed comparison.

```python
from nn2 import CopyNet
torch.manual_seed(0)
model = CopyNet(attention=True)
src = torch.tensor([[1, 2, 3]])                   # B,T source and copy target
teacher_logits, weights = model(src, teacher=True)
greedy_logits, _ = model(src, teacher=False)
print(tuple(teacher_logits.shape), tuple(weights.shape))
```

**Measured [run on the Spark]:** `(1, 3, 9) (1, 3, 3)`. Both training variants use GRU encoding, 48 hidden features, 24 embedding features, seed zero, 450 Adam updates at .003, batches of 64, gradient clipping at one, and train length 12. The comparison changes fixed context to learned additive retrieval. The plain variant retains unused scorer modules in storage to preserve initialization order; its registered parameter count therefore does not imply equal active computation or equal effective capacity. Both checkpoints and the plotted held-out example are retained.

| Context | Evaluation length | Teacher-forced token accuracy | Greedy token accuracy | Greedy exact sequence |
|---|---:|---:|---:|---:|
| Fixed final vector | 12 | 0.689128 | 0.384115 | 0.003906 |
| Fixed final vector | 24 | 0.352214 | 0.206543 | 0.000000 |
| Additive attention | 12 | 1.000000 | 1.000000 | 1.000000 |
| Additive attention | 24 | 0.609375 | 0.577637 | 0.000000 |

These are **[run on the Spark]**, on 256 fresh sequences per length using the same evaluation cohort in both variants. Length 24 is extrapolation outside the training length, not ordinary same-distribution evaluation. Attention solved the observed length-12 cohort but did not solve any length-24 sequence exactly. The heatmap supports a description of where the model retrieved; it is not a complete causal explanation of its predictions.

**Common mistakes.** Reporting teacher-forced accuracy as generation accuracy; using training examples as the copy test; treating attention's success at one length as an unbounded algorithm; selecting a flattering heatmap without retaining its input and prediction.

**Where you will use this.** [Chapter 5 §5.7](05_sequences_before_transformers.md#57-sequence-to-sequence-seq2seq-and-its-bottleneck) and [Sutskever et al.](../paper/explainers/sutskever_seq2seq_1409.3215.md) supply the translation setting. [Chapter 20](20_inside_a_trained_transformer.md) develops stronger tests of interpretations.

**Exercises.**

1. ★ Why are the two evaluation modes different functions of the model?
2. ★★ Derive the summed training loss from the sequence likelihood.
3. ★★ Explain why zero exact accuracy is compatible with substantial token accuracy.
4. ★★★ Propose a control that distinguishes retrieval from merely adding parameters.

<details><summary>Full solutions</summary>

1. Teacher forcing conditions on correct prior targets. Greedy decoding conditions on earlier model decisions. Once those diverge, the hidden trajectory and conditional probabilities can differ at all later steps.
2. Apply $-\log$ to the product of conditionals. The logarithm changes the product into a sum, each term being the negative log probability assigned to the observed next token. A token mean divides by the number of scored positions once.
3. Every sequence can have at least one error while many of its positions are correct. Exact accuracy records whether the entire conjunction of correctness events holds; it is more demanding and not inferable from the mean token score alone.
4. Compare attention with a larger fixed-vector model and with a retrieval intervention such as shuffled source annotations, using predeclared training and tuning budgets. Parameter matching alone does not equalize computation, so report both. If shuffling destroys copying under an otherwise fixed trained model, that supplies causal evidence for positional retrieval's role in that model.

</details>

<a id="attention"></a>
## 13. Additive attention: retrieving instead of compressing once

**Definition.** Let source annotations be rows $h_j$, decoder query $s$, and alignment width $A$. With $W_s\in\mathbb R^{H_s\times A}$, $W_h\in\mathbb R^{H_h\times A}$, bias $b\in\mathbb R^A$, and scoring vector $v\in\mathbb R^A$,

$$e_j=\tanh(sW_s+h_jW_h+b)v,\quad
\alpha_j=\frac{e^{e_j}}{\sum_k e^{e_k}},\quad c=\sum_j\alpha_jh_j.$$

This is additive attention: projected query and annotation are added before a nonlinear compatibility score. The score is a scalar, the weights sum to one over source positions, and the context has annotation width. Our copy implementation omits the bias $b$, as the original alignment model $v_a^\top\tanh(W_as_{i-1}+U_ah_j)$ does ([Bahdanau et al., Appendix A.1.2](https://arxiv.org/abs/1409.0473)); the bias in the definition above is a common generalization.

**Why it exists / intuition.** Store a collection of source states and let each decoding step ask a different question. The context need not carry the entire source at every moment; it can retrieve what the current prediction needs. Bahdanau attention still uses recurrent encoding and decoding. The later Transformer changes the sequence-processing backbone as well as retaining this retrieval idea.

![The normalized source weights in the hand example](figures/nn/nn2_attention.png)

**Derivation.** This scoring function is a design choice, not uniquely derivable from probability theory. Its gradient follows from the normalized exponential. Differentiate $\alpha_j$ with respect to $e_k$:

$$\frac{\partial\alpha_j}{\partial e_k}=\alpha_j(1\{j=k\}-\alpha_k).$$

For incoming context seed $g$, $\bar\alpha_j=g\cdot h_j$, so

$$\bar e_j=\alpha_j\,g\cdot(h_j-c).$$

Define $u_j=\tanh(sW_s+h_jW_h+b)$. Then $\bar u_j=\bar e_jv^\top$, and preactivation seed $q_j=\bar u_j\odot(1-u_j^2)$. The query receives $\sum_jq_jW_s^\top$; annotation $j$ receives both direct value seed $\alpha_jg$ and score-path seed $q_jW_h^\top$. Omitting either route changes the differentiated function. Padding masks must be applied before normalization; an entirely masked source needs a defined error policy.

**Worked example by hand.** Scores $(0,\log3)$ give weights $(1/4,3/4)$. Annotations $(2,0)$ and $(0,4)$ give context $(.5,3)$. For the sum of context coordinates, $g=(1,1)$, so $g\cdot h$ is $(2,4)$ and $g\cdot c=3.5$. Score gradients are $(.25(-1.5),.75(.5))=(-.375,.375)$. Increasing a score reallocates probability rather than changing just one independent weight.

**In code — `--item attention`.**

```python
scores = torch.tensor([0., 3.0], dtype=torch.float64)
scores[1] = scores[1].log(); scores.requires_grad_()
values = torch.tensor([[2., 0.], [0., 4.]], dtype=torch.float64)
alpha = scores.softmax(-1)                       # source positions
context = alpha @ values                         # value features
grad = torch.autograd.grad(context.sum(), scores)[0]
print(alpha.tolist(), context.tolist(), grad.tolist())
```

**Measured [run on the Spark]:** `[0.25, 0.75] [0.5, 3.0] [-0.375, 0.375]`. The test suite also checks derivatives through query, keys, values, both projections, and the scorer using float64 finite differences. The previous copy experiment measures learned use of this mechanism, beyond the arithmetic fixture.

**Common mistakes.** Adding a Transformer-style $1/\sqrt{d_k}$ factor by habit; normalizing across features instead of source positions; treating attention weights as guaranteed linguistic alignments or complete explanations.

**Where you will use this.** [Bahdanau's explainer](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md), [Chapter 5 §5.8](05_sequences_before_transformers.md#58-the-first-attention-let-the-decoder-look-back-20142015), and [Chapter 6](06_attention_intuition.md). There the query/key/value roles become separate learned projections and scaled dot products replace the additive scorer.

**Exercises.**

1. ★ Explain why the context is a vector rather than a selected token.
2. ★★ Derive the score gradient $\alpha_jg\cdot(h_j-c)$.
3. ★★ Prove that adding a constant to all scores leaves the context unchanged.
4. ★★★ Enumerate the two annotation-gradient routes and design a check for the missing one.

<details><summary>Full solutions</summary>

1. It is a weighted sum of annotation coordinates. Several source positions can contribute, and the result need not equal any stored annotation or correspond to one vocabulary item.
2. Insert $\bar\alpha_j=g\cdot h_j$ into the softmax Jacobian. The weighted sum over $j$ is $g\cdot\sum_j\alpha_jh_j=g\cdot c$, leaving the displayed centered expression.
3. Multiplying numerator and denominator by $e^a$ cancels when every score increases by $a$. The weights and their weighted context therefore stay fixed. This also explains why score gradients sum to zero.
4. An annotation changes its retrieved value and its compatibility score. Use nonconstant annotations, nonzero scoring weights, and a signed context probe in a finite-difference check. Freezing scores tests only the value route and cannot validate the full model.

</details>

<a id="temporal-conv"></a>
## 14. One-dimensional convolutions for sequences

**Definition.** A causal sequence convolution at time $t$ reads only coordinates at or before $t$. In the unflipped PyTorch window convention, left padding of $d(K-1)$ yields a length-preserving output whose taps end at the current time. A dilated stack increases the distance between taps at successive layers. A gated linear unit, GLU ([Dauphin et al.](https://arxiv.org/abs/1612.08083)), splits features into $A,B$ and returns $A\odot\sigma(B)$.

**Why it exists / intuition.** Training examples already contain their prefixes. A convolution can process all known positions at one layer in parallel without waiting for a previous hidden-state update. Locality limits the one-layer reach, so depth or dilation broadens access. ConvS2S combines convolutions, GLUs, residuals, and source attention. WaveNet uses dilated causal convolutions for autoregressive audio **[from docs: WaveNet](https://arxiv.org/abs/1609.03499)**. These are distinct designs sharing a coordinate principle.

![A causal dilated filter applied to a short sequence](figures/nn/nn2_temporal_conv.png)

**Derivation.** With stride one and kernel width $K$, dilations $1,2,\ldots,2^{L-1}$ give nominal span

$$r=1+(K-1)\sum_{\ell=0}^{L-1}2^\ell=1+(K-1)(2^L-1).$$

The geometric-series identity follows by doubling the sum and subtracting the original, leaving $2^L-1$. Causality follows inductively: each layer reads only current or earlier previous-layer positions, each of which itself depends only on current or earlier original inputs. Generation remains sequential when each unknown new token becomes the next input; parallel teacher-forced training does not make unknown future values available.

**Worked example by hand.** Use width three, dilation two, and all-one coefficients on $(1,2,\ldots,8)$. The first outputs are one and two because earlier padded values are zero. At the fifth position, the sum is $5+3+1=9$. Five width-two layers with doubled dilation have span 32; that is the code's nominal support calculation.

**In code — `--item temporal_conv`.**

```python
from nn2 import causal_conv
x = torch.arange(1., 9.).view(1, 1, 8)            # B,C,T
k = torch.ones(1, 1, 3)                          # O,C,K
y = causal_conv(x, k, dilation=2)
changed = x.clone(); changed[..., 6:] = 100
print(y.flatten().tolist())
print((y[..., :6]-causal_conv(changed, k, 2)[..., :6]).abs().max().item())
```

**Measured [run on the Spark]:**

```text
[1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 18.0]
0.0
```

**Common mistakes.** Symmetric padding on an autoregressive target; forgetting that the prediction target is shifted relative to the known input; treating receptive span as guaranteed learned long-range dependence; confusing a GLU with recurrent memory.

**Where you will use this.** [Chapter 5 §5.9](05_sequences_before_transformers.md#59-convolutional-sequence-models), the [ConvS2S explainer](../paper/explainers/gehring_convs2s_1705.03122.md), and [Chapter 25 §25.8](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution).

**Exercises.**

1. ★ Which side receives padding in our causal convention?
2. ★★ Prove the doubled-dilation span formula.
3. ★★ Prove stacked causality by induction.
4. ★★★ Describe a future-token intervention that would expose a padding error.

<details><summary>Full solutions</summary>

1. Only the left side. The last tap of each window reaches the current stored input; earlier taps reach past inputs or boundary constants.
2. Apply the receptive-span recurrence with jump one and sum $(K-1)2^\ell$. Evaluate the geometric sum by multiplying it by two and subtracting, then add the initial one-coordinate span.
3. The input layer is causal trivially. If every previous-layer coordinate uses only its own past, then a current layer combining positions no later than $t$ uses only original positions no later than $t$. This proves the induction step.
4. Run identical prefixes with very different suffix values, comparing all logits that should precede the change. Nonzero differences imply an unauthorized dependency, whether caused by padding, target alignment, or a noncausal auxiliary path. Our fixture performs exactly such an intervention.

</details>

<a id="representations"></a>
## D. Representations and architecture choice

> **Mental model.** An embedding, a local window, a recurrent state, and a graph neighborhood are different interfaces for information. Ask what each interface exposes, what it hides, and how the learning signal returns. Choose an architecture against a task and a budget, not against an architectural fashion.

<a id="embeddings"></a>
## 15. Embeddings and skip-gram representation learning

**Definition.** A one-hot row $s\in\{0,1\}^V$ selects one vocabulary entry. Multiplication by an embedding matrix $E\in\mathbb R^{V\times D}$ returns $e=sE$, exactly the selected row. An embedding is a learned coordinate representation; numeric token IDs themselves carry no distance meaning. Skip-gram trains a center-word vector to predict words observed nearby in text.

Full-softmax skip-gram defines $p(o\mid c)=\exp(u_o\cdot e_c)/\sum_w\exp(u_w\cdot e_c)$, with separate center table $E$ and output/context table $U$. Negative sampling instead trains binary discrimination between observed pairs and sampled noise pairs. For positive pair $(c,o)$ and negatives $n_1,\ldots,n_K$,

$$\ell=-\log\sigma(u_o\cdot e_c)-\sum_{k=1}^K\log\sigma(-u_{n_k}\cdot e_c).$$

This is a different objective, not an unbiased estimate of full-softmax cross-entropy. The [word2vec negative-sampling paper, §2.2](https://arxiv.org/abs/1310.4546) motivates a noise distribution proportional to unigram frequency raised to $3/4$ **[from docs]**.

**Why it exists / intuition.** Words that occur in similar contexts experience related gradient pressures. Their coordinate vectors may become similar without supplied class labels. “Similar” means relative to the corpus, objective, and comparison metric. A technical library may place memory near bandwidth terminology rather than human recollection. The resulting neighborhoods tell us something about the training text as well as the model.

![Cosine similarities among the five inspected learned word vectors](figures/nn/nn2_embeddings.png)

**Derivation.** For scalar score $z$, differentiating $-\log\sigma(z)$ gives $\sigma(z)-1$, while differentiating $-\log\sigma(-z)$ gives $\sigma(z)$. Therefore

$$\frac{\partial\ell}{\partial e_c}=(\sigma(u_o\cdot e_c)-1)u_o+
\sum_k\sigma(u_{n_k}\cdot e_c)u_{n_k}.$$

Context vectors receive the corresponding score derivative times $e_c$. Repeated vocabulary IDs must scatter-add their gradients to the same table row. No derivative with respect to an integer ID is implied. This is the same sharing rule as convolution and recurrence, now applied to vocabulary identity.

**Worked example by hand.** Let $e_c=(1,0)$, $u_o=(2,1)$, and negatives $(-1,0),(0,1)$. Scores are $2,-1,0$. The loss is $-\log\sigma(2)-\log\sigma(1)-\log\sigma(0)$. The code evaluates that expression stably through `logsigmoid`, avoiding a separate probability followed by a logarithm.

**In code — `--item embeddings`.**

```python
from nn2 import sgns
center = torch.tensor([[1., 0.]])                 # B,D
positive = torch.tensor([[2., 1.]])               # B,D
negative = torch.tensor([[[-1., 0.], [0., 1.]]])   # B,K,D
loss = sgns(center, positive, negative)
print(loss.item())
```

**Measured [run on the Spark]:** `1.1333369016647339`. The training corpus is the local paper-library explainers, including their Markdown text, plus `paper/attention_is_all_you_need.txt`; it is not an extraction of every library PDF. Lowercased alphabetic tokens of at least three letters are retained, with vocabulary frequency at least five. Context radius is two within each line, with no cross-document or cross-line pairs. Unknown tokens are skipped as pair endpoints without closing their original positional gaps. Links and prose boilerplate remain a known corpus contaminant.

The run contains 105,841 tokens, 2,646 vocabulary entries, and 341,066 ordered positive pairs. It uses 48 dimensions, five negatives per pair, batch 512, Adam at .01, seed zero, and 1,500 sampled updates. Training took 2.164 seconds, inside the two-minute budget; the complete item including preparation and plotting took 3.278 seconds. Negative samples may coincide with positive words; they remain draws from the specified noise law. We do not silently reject those draws. The first and final sampled-batch losses were 4.158883 and 2.049652, which are not a held-out likelihood comparison.

| Query | Five nearest input-table neighbors, cosine similarity |
|---|---|
| attention | projections .6421; caching .6300; luong .6069; voita .6047; sinks .6002 |
| gradient | gradients .6408; suggests .5918; coordinate .5754; minibatch .5692; moment .5598 |
| recurrent | convolutional .6214; absence .5975; additive .5847; cell .5712; state .5704 |
| model | models .6243; transformer .5547; therefore .5533; excluded .5460; classifier .5310 |
| memory | paged .6909; parallel .6875; traffic .6640; temporary .5971; communication .5849 |

**Common mistakes.** Describing these neighborhoods as semantic understanding; evaluating only attractive queries; assuming center and context tables are interchangeable; interpreting a lower sampled training objective as generalization. The mixed-quality neighbors are part of the evidence.

**Where you will use this.** [Chapter 3 §3.10](03_neural_networks_from_zero.md#310-three-building-blocks-the-transformer-borrows), [Chapter 5 §5.3](05_sequences_before_transformers.md#53-embeddings-and-the-context-problem), and [Chapter 15 §15.3](15_backprop_by_hand.md#153-embedding-lookup-and-positional-encoding). The [weight-tying explainer](../paper/explainers/press_wolf_weight_tying_1608.05859.md) addresses when input and output tables deliberately share identity.

**Exercises.**

1. ★ Why does changing an ID by one not represent a small semantic perturbation?
2. ★★ Derive the center-vector gradient of negative sampling.
3. ★★ Prove the lookup adjoint is scatter-add.
4. ★★★ Propose a representation evaluation that does not select examples after viewing neighbors.

<details><summary>Full solutions</summary>

1. IDs label rows arbitrarily. Adjacent rows can contain unrelated vectors. A continuous mixture of rows would be a different differentiable input model.
2. Apply the two scalar score derivatives above and then $\partial(u\cdot e)/\partial e=u$. Add every negative-pair contribution because each shares the same center vector. Batch averaging divides the total by the actual batch size once.
3. Write all lookups as $X=SE$, where $S$ is the row-selection matrix. The identity $\langle G,SE\rangle=\langle S^\top G,E\rangle$ gives $\bar E=S^\top G$. Repeated selections contribute separate terms to the same row, hence addition rather than assignment.
4. Predeclare a query set and a task, such as retrieving related technical terms from manually labeled pairs held out from query selection. Compare with frequency and co-occurrence baselines, report all queries and failures, and reserve a test set before tuning tokenization. Corpus leakage and the subjectivity of relatedness still need explicit treatment.

</details>

<a id="gnn"></a>
## 16. Graph neural networks: neighborhoods are the architecture

**Definition.** A graph has nodes and edges. A message-passing neural layer computes a message from neighbor $j$ to node $i$, aggregates incoming messages with a permutation-invariant operation such as sum, and updates node $i$:

$$m_i=\sum_{j\in\mathcal N(i)}M(h_i,h_j,e_{ij}),\qquad h'_i=U(h_i,m_i).$$

$h_i$ is a node feature vector; $e_{ij}$ is an optional edge feature. The neighbor set is a declared part of the input structure. A graph attention network replaces a uniform or fixed aggregation weight with learned normalized weights over those neighbors.

**Why it exists / intuition.** An image supplies a regular lattice; a molecule, dependency graph, or network topology does not. Message passing lets the data specify which objects may interact. Sharing the message and update functions across nodes avoids giving meaning to an arbitrary node-numbering convention.

![A three-node chain with self-message routes](figures/nn/nn2_gnn.png)

**Derivation.** For the original single-head GAT form, with transformed node features $z_i=Wh_i$ in column notation,

$$e_{ij}=\operatorname{LeakyReLU}(a^\top[z_i\Vert z_j]),\quad
\alpha_{ij}=\frac{\exp e_{ij}}{\sum_{k\in\mathcal N(i)}\exp e_{ik}},\quad
h'_i=\sigma\left(\sum_{j\in\mathcal N(i)}\alpha_{ij}z_j\right).$$

Concatenation is denoted $\Vert$. The activation $\sigma$ here is a chosen output nonlinearity, not necessarily logistic. [Veličković et al., equations 1–4](https://arxiv.org/abs/1710.10903) give the source method **[from docs]**. Under a simultaneous permutation of nodes, features, and adjacency, shared pair functions produce correspondingly permuted messages. Sum and softmax denominators are unchanged by reordering their terms. Therefore the output permutes with the nodes: permutation equivariance.

Transformer self-attention can be viewed as message passing on a complete graph with learned, input-dependent edge weights and projected values. A causal mask removes future edges. Positional information supplies node/edge structure; a bare complete-graph statement does not explain sequence order. This is a computational correspondence, not a claim that every GNN is a Transformer or every graph task is solved by full attention.

**Worked example by hand.** In the chain with node features $(1,2,4)$, include self-loops and average neighbors. Node one averages one and two; the middle averages all three; the last averages two and four. The result is $(1.5,7/3,3)$. Relabeling the nodes must relabel this output without changing its content.

**In code — `--item gnn`.**

```python
from nn2 import graph_mean
x = torch.tensor([[1.], [2.], [4.]])               # nodes,features
adj = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
y = graph_mean(x, adj)                             # self-loops added internally
p = torch.tensor([2, 0, 1])                        # new node order
print(y.flatten().tolist())
print((graph_mean(x[p], adj[p][:, p])-y[p]).abs().max().item())
```

**Measured [run on the Spark]:** `[1.5, 2.3333334922790527, 3.0]` and `0.0`. This verifies the declared mean-message fixture. We have not trained a molecular model or measured GAT benchmark accuracy.

**Common mistakes.** Permuting features without permuting adjacency; using an order-sensitive neighbor concatenation while claiming permutation symmetry; assuming more message layers always help. Repeated averaging can make node representations similar, and a narrow graph cut can limit information transfer.

**Where you will use this.** [Chapter 8](08_math_deep_dive.md) develops attention's algebraic views; [Chapter 26 §26.11](26_beyond_text.md#2611-other-modalities-one-paragraph-each-descriptions-not-measured-here) broadens the modality map. GAT supplies the sparse-neighborhood comparison to dense attention.

**Exercises.**

1. ★ Why include self-loops in the mean fixture?
2. ★★ Prove permutation equivariance of the neighbor mean.
3. ★★ Explain which graph represents causal self-attention.
4. ★★★ Give a reason complete connectivity may be a poor choice for a large sparse graph.

<details><summary>Full solutions</summary>

1. They allow a node's current feature to participate in its own update and guarantee a nonempty group in this fixture. A different update could preserve self-information through a separate residual instead.
2. Write $D^{-1}(A+I)X$. Under permutation matrix $P$, adjacency becomes $PAP^\top$, degrees become $PDP^\top$, and features become $PX$. Substitute and cancel $P^\top P=I$ to obtain $P D^{-1}(A+I)X$.
3. There is an edge from each allowed past or current source position to the current destination, according to the mask and shifted-target convention. Future positions have no contributing edge. This directed structure is not the unrestricted complete graph.
4. It creates quadratic candidate interactions and discards the strong prior encoded by meaningful sparse edges unless those edges are represented separately. Extra connectivity can add cost and irrelevant mixing; whether it improves the task requires a measured comparison.

</details>

<a id="comparison"></a>
## 17. Comparing architectures without a universal winner

**Definition.** An architecture comparison specifies an input size, width, computation graph, training/inference phase, and resource metric. **Work** counts total operations; **dependency depth** counts sequentially dependent stages; **state** is information retained between generation steps. These quantities need not rank models identically.

**Why it exists / intuition.** A recurrent model can have linear work in sequence length and still underuse a parallel processor because its steps depend on one another. Attention can expose substantial parallelism while creating many pair interactions. A local convolution can train in parallel but need enough layers to connect distant positions. The architecture table is a set of questions to measure, not a shopping list ordered by prestige.

![Calculated leading terms at one declared sequence length and width](figures/nn/nn2_comparison.png)

**Derivation.** At length $n$ and width $d$, a dense recurrent matrix multiply per token gives a leading term $nd^2$. A width-$k$ full-channel convolution gives $knd^2$. Dense self-attention has pair products of order $n^2d$, plus projection work of order $nd^2$. Constants, heads, feed-forward blocks, batching, precision, kernel implementations, and hardware are suppressed here. The formulas are architectural estimates, not measured FLOPs or timings.

| Family | Inductive bias | Leading mixing work | Training parallelism | Historical or practical fit |
|---|---|---|---|---|
| CNN | Locality and shared translations | $knd^2$ for a 1-D window | Positions parallel within each layer | Image recognition; local signals |
| RNN | Prefix summarized by carried state | $nd^2$ | Time-dependent chain | Streaming sequence processing |
| LSTM/GRU | Learned retention and writing | $nd^2$ with gate-dependent constants | Still recurrent in time | Long-delay and encoder–decoder sequence tasks |
| Dilated convolution | Sparse multiscale temporal locality | $knd^2$ per layer | Positions parallel | WaveNet audio; ConvS2S translation |
| Dense attention | Content-dependent all-pairs access | $n^2d+nd^2$ | Known positions parallel | Translation and general token mixing |
| Sparse graph messages | Declared relational neighborhoods | Edge-dependent; plus node projections | Nodes/edges within a layer | Molecules and other relational inputs |
| SSM | Compressed dynamical state | State- and implementation-dependent, often linear in $n$ | Some recurrences support parallel scans | Long streams with bounded generation state |

“Where it won” is scoped by the linked papers, not a timeless ranking. LeNet and AlexNet's image results, ConvS2S's translation results, and the Transformer comparison used different experimental conditions. Modern systems often combine these mechanisms.

**Worked example by hand.** At $n=128,d=64,k=3$, $nd^2=524,288$. Adding $n^2d$ to one projection term gives $1,572,864$, coincidentally equal to $knd^2$ here. This equality of simplified terms does not predict equal runtime. Dense attention has $16,384$ score entries per head and example if materialized; a recurrent hidden vector has 64 entries at a generation boundary. BPTT training needs additional saved states, so the inference-state comparison is not a training-memory comparison.

**In code — `--item comparison`.**

```python
n, d, k = 128, 64, 3
recurrent = n * d * d
convolution = k * n * d * d
attention = n * n * d + n * d * d
counts = torch.tensor([recurrent, convolution, attention])
print(counts.tolist(), n * n, d)
```

**Measured arithmetic [run on the Spark]:** `[524288, 1572864, 1572864] 16384 64`. No hardware speed conclusion was measured by this snippet.

**Common mistakes.** Equating asymptotic work with elapsed time; omitting projection work when $n$ is small relative to $d$; comparing recurrent inference state with attention training activations; ignoring the receptive field needed for the task.

**Where you will use this.** [Chapter 25 §25.1](25_efficient_attention_and_ssms.md#251-the-wall-measured) measures attention costs. [The Transformer explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) interprets the original Table 1 comparison.

**Exercises.**

1. ★ Why can more arithmetic finish sooner on a GPU?
2. ★★ Derive the $knd^2$ convolution term.
3. ★★ Explain when the pair term exceeds the projection term in this simplified attention model.
4. ★★★ Design a fair streaming-memory benchmark for recurrence and attention.

<details><summary>Full solutions</summary>

1. Independent work can occupy many processing units simultaneously, while a dependency chain limits concurrency. Memory access and kernel overhead matter too; operation counts alone do not determine time.
2. At each of $n$ positions, each of $d$ output features sums over $k$ offsets and $d$ input features. Multiplying these counts gives $knd^2$ multiply-accumulate terms.
3. Compare $n^2d$ with $nd^2$, divide by positive $nd$, and obtain $n>d$. This ignores constants and all other blocks, so it is only a crossover of the named terms.
4. Fix sequence length, batch, dtype, model width, and generation API; measure live device allocations and latency after warmup at several context lengths. Report model parameters separately from persistent state and temporary workspaces. For attention specify KV caching; for recurrence specify hidden/cell or SSM state. Do not include backward caches in only one arm.

</details>

<a id="zoo"></a>
## 18. The architecture zoo in 2026: MoE, SSMs, and hybrids

**Definition.** A mixture of experts, MoE, routes each input to selected parameterized experts and combines their outputs. A state-space model, SSM, evolves a dynamical state and reads outputs from it. A hybrid combines mechanisms, such as selective state updates with attention layers and expert feed-forward blocks. These labels describe different axes of design: MoE mainly changes conditional parameter use, while attention or state-space recurrence changes token mixing.

**Why it exists / intuition.** The useful 2026 map is a collection of mechanisms with documented examples, not a claim about today's fastest or best model. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) documents a large MoE system, [Mamba](https://arxiv.org/abs/2312.00752) documents selective state-space processing, and [Jamba](https://arxiv.org/abs/2403.19887) documents their hybrid use with attention **[from docs; source pages checked for this chapter]**. These papers predate the chapter; they establish examples available by 2026, not an exhaustive survey of that year's releases.

![A scalar state-space update exposes retention and writing](figures/nn/nn2_zoo.png)

**Derivation.** A simple linear SSM is $h_t=Ah_{t-1}+Bx_t$, $y_t=Ch_t$. Repeated substitution at zero initial state gives $y_t=\sum_{j=1}^{t}CA^{t-j}Bx_j$, a causal convolution with an implicitly parameterized kernel. Input-dependent coefficients break the fixed-kernel description but can still admit structured execution.

For scalar affine updates $f(h)=ah+b$ and $g(h)=ch+d$, composition has pair $(ca,cb+d)$. Composition is associative because function composition is associative; direct expansion of three pairs gives the same coefficients. This property permits a parallel prefix scan over known update coefficients. It does not make arbitrary nonlinear RNN updates equally cheap to scan.

For MoE, write $y=\sum_{e\in S(x)}p_e(x)F_e(x)$, where $S(x)$ is the selected expert set. Stored expert parameters scale with all experts; arithmetic per token can scale with selected experts. Routing, imbalance, memory traffic, and communication remain costs. “More total parameters at fixed active expert count” is not “free capacity.”

**Worked example by hand.** With $h_0=0$, $A=.5$, $B=2$, and inputs $(1,0,3)$, states are $2,1,6.5$. Compose $(.5,.2)$ followed by $(.8,.3)$: the combined scale is $.4$ and offset $.46$. Eight experts each holding a $64\times128$ matrix store 65,536 weights; selecting two uses 16,384 expert weights per input in this simplified count, excluding routing and other layers.

**In code — `--item zoo`.**

```python
inputs = torch.tensor([1., 0., 3.])               # T
h = torch.tensor(0.)                             # scalar state
states = []
for x in inputs:
    h = .5 * h + 2 * x
    states.append(h.item())
print(states)
```

**Measured arithmetic [run on the Spark]:** `[2.0, 1.0, 6.5]`. The `zoo` item additionally records the composition and expert counts. No production MoE or Mamba performance is benchmarked here.

**Common mistakes.** Treating MoE as a replacement for attention rather than a potentially independent choice; assuming every recurrence supports an efficient scan; describing bounded state as lossless storage of an arbitrary prefix; using architecture names as evidence of current product capabilities.

**Where you will use this.** [Chapter 25 §§25.8–25.10](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution) derives and measures state-space alternatives. [Chapter 35 §§35.2–35.6](35_reasoning_agents_rag_moe.md#352-mixture-of-experts-the-ffn-as-a-memory-you-can-enlarge-for-free) develops experts, load balancing, and upcycling. Read the local [Mamba](../paper/explainers/gu_dao_mamba_2312.00752.md), [Jamba](../paper/explainers/lieber_jamba_2403.19887.md), and [Switch](../paper/explainers/fedus_switch_transformers_2101.03961.md) explainers next.

**Exercises.**

1. ★ Which design axis changes when an ordinary feed-forward block becomes MoE?
2. ★★ Derive the linear recurrence's convolution kernel.
3. ★★ Prove associativity of affine-update composition.
4. ★★★ State an experiment that tests a hybrid's value without crediting every gain to one component.

<details><summary>Full solutions</summary>

1. Parameter selection becomes conditional on the input. Token mixing may remain exactly the same attention operation. Total stored capacity and active per-token computation can change differently.
2. Substitute backward until $h_t=A^th_0+\sum_{j=1}^tA^{t-j}Bx_j$. At zero initial state, multiply by $C$ and identify lag kernel $CA^\ell B$. Nonzero initial state adds its own response term.
3. Compose three pairs representing $ah+b$, $ch+d$, and $eh+f$. Both associations yield scale $eca$ and offset $ecb+ed+f$. Thus grouping does not affect the mathematical result, although floating-point grouping can change rounding.
4. Use a factorial or staged ablation over attention placement, state-space blocks, and expert blocks, with declared data, active/total parameter counts, and tuning budgets. Measure quality, prefill throughput, generation latency, and memory separately. A gain under one budget supports that configuration; it does not prove every component is necessary or universally better.

</details>

<a id="research-practice"></a>
## Research practice and checkpoint

### 🔬 Do: an experiment, end to end

**Research move: a quantitative model tested by ablating one factor across a seed spread, with a tolerance declared in advance.** Item 10 derived that, holding gates fixed, the LSTM's direct cell route multiplies one forget factor $f_t$ per step. It also found that the measured *level* of the gradient at length 128 is nowhere near the constant $\sigma(1)$ route ($3.85\times10^{-18}$ against $2.85\times10^{-13}$), and it explained that mismatch by the different objects being differentiated. A sharper question removes the constant factors at the two ends: does the *rate* of decay per extra step match the forget gate?

**Question and hypothesis.** Let the per-step retention be $\big(\|g_{128}\|/\|g_{64}\|\big)^{1/64}$, where $g_T$ is item 10's first-input gradient at sequence length $T$. Hypothesis (the cell-route model): with inputs and hidden states small, $f_t\approx\sigma(b_f)$, so the per-step retention equals $\sigma(b_f)$ for any forget bias $b_f$.

**Prediction: write it in `work/day0/nn2/log.md` before running.** For each $b_f\in\{0,1,3\}$, will the median per-step retention over five seeds be within 10% of $\sigma(b_f)$ ($0.500$, $0.731$, $0.953$)? Answer yes or no for each bias. Where you answer no, say whether the measured retention will be *above* or *below* $\sigma(b_f)$, and name the route through the cell that you think causes it. Also predict for which bias the five seeds will disagree most.

**Design.** Independent variable: the forget bias, set on the input-side bias with the hidden-side forget bias zeroed (the convention in `code/nn/nn2.py`). Held fixed: `LSTMCell(1, 16)` in float64, framework default weights for each seed, item 10's input law ($0.1\times$ standard normal, generator seed $100+s$) and terminal probe $\sum_j h_{Tj}/\sqrt{16}$. Seeds 0–4 for each bias. Metric: per-step retention and its relative error against $\sigma(b_f)$. Variance source: five seeds per bias; report the median and the range. The chapter's RNN and GRU comparison, and the delayed-bit training run, are the author's evidence in Items 9–10. They are not rerun here because `--item gates` and `--item memory` overwrite the tracked figures in `tutorial/figures/nn/` and write receipts to `work/day0/nn2/`.

**[run here]** (under a second on a laptop CPU):

```bash
mkdir -p work/day0/nn2
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/nn2/forget_bias.txt
import json, math, statistics, torch
from torch import nn
torch.set_num_threads(4)

def first_input_grad(cell, length, seed):          # Item 10's probe: d(sum h_T / 4)/d x_1, float64
    gen = torch.Generator().manual_seed(100 + seed)
    x = (.1 * torch.randn(length, 1, 1, generator=gen, dtype=torch.float64)).requires_grad_()
    h = torch.zeros(1, 16, dtype=torch.float64); c = torch.zeros_like(h)
    for xt in x:
        h, c = cell(xt, (h, c))
    return torch.autograd.grad(h.sum() / 4, x)[0][0].norm().item()

rows = []
for bias in (0.0, 1.0, 3.0):                       # the forget-gate bias: the one factor varied
    for seed in range(5):
        torch.manual_seed(seed)
        cell = nn.LSTMCell(1, 16).double()
        with torch.no_grad():                      # same convention as code/nn/nn2.py: input-side bias set, hidden-side zeroed
            cell.bias_ih[16:32].fill_(bias); cell.bias_hh[16:32].zero_()
        g64, g128 = first_input_grad(cell, 64, seed), first_input_grad(cell, 128, seed)
        factor = (g128 / g64) ** (1 / 64)          # measured retention per extra time step
        model = 1 / (1 + math.exp(-bias))          # cell-route model: retention = sigmoid(forget bias)
        rows.append(dict(bias=bias, seed=seed, grad_64=g64, grad_128=g128, per_step=factor, model=model))
        print(f"forget bias {bias:.0f}  seed {seed}  |g|64 {g64:.3e}  |g|128 {g128:.3e}"
              f"  per-step {factor:.4f}  sigmoid(bias) {model:.4f}  relative error {(factor - model) / model:+.3f}")
for bias in (0.0, 1.0, 3.0):
    f = [r['per_step'] for r in rows if r['bias'] == bias]; m = 1 / (1 + math.exp(-bias))
    print(f"forget bias {bias:.0f}: median per-step {statistics.median(f):.4f} (range {min(f):.4f}-{max(f):.4f})"
          f"  model {m:.4f}  median relative error {(statistics.median(f) - m) / m:+.3f}")
json.dump(rows, open('work/day0/nn2/forget_bias.json', 'w'), indent=1)
PY
```

**What would change your mind.** A median relative error above 10% at a given bias falsifies the cell-route model *as a description of the rate* at that bias. The size and sign of the error then measure how much the other routes contribute: through $h_{t-1}$ into the gates, and through the output gate. If the error shrinks as $b_f$ grows, that is evidence that the forget route dominates only when it is close to one. If the seeds disagree in *sign* at some bias, five seeds are too few for a rate claim there. Report that rather than the median alone. A retention above one in any seed means the gradient *grew* between lengths 64 and 128, and the two-length ratio is then a poor estimator. Note it; do not drop it.

**What this does not show.** This is the initialized cell, not a trained one; Item 9's memory table already showed that a larger initialized gradient did not produce learning. The two-length ratio assumes geometric decay between 64 and 128. Different input scales or a different probe could change the answer. None of this bears on parameter-matched comparisons with GRU or attention.

<details><summary>Author's reference run [run here], x86_64 laptop CPU. Open it after you have scored your prediction.</summary>

```text
forget bias 0  seed 0  |g|64 5.645e-16  |g|128 1.628e-29  per-step 0.6144  sigmoid(bias) 0.5000  relative error +0.229
forget bias 0  seed 1  |g|64 2.226e-15  |g|128 2.037e-27  per-step 0.6485  sigmoid(bias) 0.5000  relative error +0.297
forget bias 0  seed 2  |g|64 1.149e-16  |g|128 8.578e-30  per-step 0.6236  sigmoid(bias) 0.5000  relative error +0.247
forget bias 0  seed 3  |g|64 1.005e-14  |g|128 6.847e-27  per-step 0.6455  sigmoid(bias) 0.5000  relative error +0.291
forget bias 0  seed 4  |g|64 1.193e-14  |g|128 3.097e-27  per-step 0.6358  sigmoid(bias) 0.5000  relative error +0.272
forget bias 1  seed 0  |g|64 3.534e-08  |g|128 7.896e-14  per-step 0.8160  sigmoid(bias) 0.7311  relative error +0.116
forget bias 1  seed 1  |g|64 2.230e-07  |g|128 1.246e-11  per-step 0.8581  sigmoid(bias) 0.7311  relative error +0.174
forget bias 1  seed 2  |g|64 3.828e-08  |g|128 2.848e-13  per-step 0.8315  sigmoid(bias) 0.7311  relative error +0.137
forget bias 1  seed 3  |g|64 1.744e-06  |g|128 3.029e-10  per-step 0.8735  sigmoid(bias) 0.7311  relative error +0.195
forget bias 1  seed 4  |g|64 3.337e-06  |g|128 2.655e-10  per-step 0.8629  sigmoid(bias) 0.7311  relative error +0.180
forget bias 3  seed 0  |g|64 4.751e-02  |g|128 3.376e-03  per-step 0.9595  sigmoid(bias) 0.9526  relative error +0.007
forget bias 3  seed 1  |g|64 6.274e-02  |g|128 6.758e-04  per-step 0.9317  sigmoid(bias) 0.9526  relative error -0.022
forget bias 3  seed 2  |g|64 2.870e-03  |g|128 3.833e-03  per-step 1.0045  sigmoid(bias) 0.9526  relative error +0.055
forget bias 3  seed 3  |g|64 3.671e-04  |g|128 1.223e-03  per-step 1.0190  sigmoid(bias) 0.9526  relative error +0.070
forget bias 3  seed 4  |g|64 3.735e-01  |g|128 1.197e-02  per-step 0.9477  sigmoid(bias) 0.9526  relative error -0.005
forget bias 0: median per-step 0.6358 (range 0.6144-0.6485)  model 0.5000  median relative error +0.272
forget bias 1: median per-step 0.8581 (range 0.8160-0.8735)  model 0.7311  median relative error +0.174
forget bias 3: median per-step 0.9595 (range 0.9317-1.0190)  model 0.9526  median relative error +0.007
```

The cell-route model fails at $b_f=0$ and $b_f=1$: the gradient decays more slowly than the forget gate alone predicts, in every seed. It holds at $b_f=3$, where the forget factor is near one, but there two seeds had larger gradients at 128 than at 64, so the per-seed spread is widest exactly where the median fits best.

</details>

Analyze: which of your yes/no answers were wrong, and in which direction? Item 10's derivation lists the extra routes; which one could make retention *larger* than $f_t$? How would you test that guess with one more ablation? One option is to zero the hidden-to-gate weights and rerun; write that down as a new prediction before running it.

### 🛠 Build: the artefact

Keep a compact research packet in `work/day0/nn2/`: `forget_bias.txt` and `forget_bias.json` from your run, your log, and `note.md`. The note is a paragraph that separates three claims: the derivative route item 10 derived, the rate you measured, and the trained-recall result in Item 9's memory table, which you did not rerun. Compare with the author's packet in `runs/nn/nn2/`, but do not copy from it.

**Done when** this prints PASS (it fails on a fresh clone; it needs your run, your scored log and your note):

```bash
test -s work/day0/nn2/forget_bias.json && test -s work/day0/nn2/note.md && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/nn2/log.md && grep -Eq '0\.[0-9]{3}' work/day0/nn2/note.md && echo "nn2 done-when: PASS"
```

### 🗣 Speak: explain it out loud

Use a two-minute structure: **claim** — the declared LSTM initialization retains a larger early-input sensitivity; **why** — additive state and gates alter temporal Jacobian routes; **evidence** — name the probe, horizon, seeds, and measured norms; **caveat** — the bounded memory task still fails. Record the explanation once more with your own 🔬 rates as the evidence, and use one of your failed yes/no answers as the caveat. Whiteboard task: draw three unrolled cells, add a direct loss at the middle cell, and derive the shared recurrent-matrix gradient without dropping the future seed. Then draw the LSTM cell route separately from its hidden-to-gate routes.

Model abstract, 150 words:

> We examined temporal sensitivity and learned recall in small recurrent networks on a DGX Spark. An initialization probe differentiated a terminal hidden-state sum with respect to the first input across four sequence lengths and three seeds. All tested cell families showed gradient decay. At length 128, median norms were approximately 8.47e-35 for the tanh RNN, 2.85e-13 for LSTM, and 7.14e-28 for GRU under the declared initialization. A separate fixed-budget task required retaining an initial binary sign through a sequence of distractors. None of the three trained models achieved convincing recall: held-out accuracies remained near one half. These observations distinguish a comparatively favorable derivative route from successful optimization of a memory task. They do not establish universal architectural rankings, matched-capacity superiority, or failure at larger training budgets. Further experiments should vary forget bias, initialization, task delay, and optimization settings while preserving evaluation cohorts and reporting all seeds rather than selecting successes.

“Why not compare equal parameter counts?” *That would answer a complementary resource question; this probe holds hidden width fixed, so we must disclose the different gate counts.* “What breaks the memory claim?” *Chance-like task accuracy already breaks the inference from a large gradient to successful recall.* “Does the attention heatmap explain copying?” *It records retrieval weights; interventions on retrieved states are needed for stronger causal claims.*

### 📓 Act: the researcher's log

Keep the entry at `work/day0/nn2/log.md` in the [research log template](../code/research/research_log_template.md): date (with timezone), question, prediction, setup (command, seeds 0–4, torch version), result (the three medians and ranges, every seed with retention above one), surprise, prediction score, next. Score each prediction separately as *hit*, *near* or *miss*. That means the 🧠 ordering prediction against item 10's table, the 🧠 accuracy prediction against Item 9's memory table, and each of your three yes/no answers here, where *near* means the right answer with the wrong direction of error. Include unsuccessful results rather than removing them from the story. Name the strongest remaining confound before proposing another experiment.

Open questions this leaves:

- Which route makes retention exceed $\sigma(b_f)$, and does zeroing the hidden-to-gate weights remove the excess? For the original constant-error carousel, see the [LSTM explainer](../paper/explainers/hochreiter_lstm_web.md).
- Does a forget bias of 3 that preserves the gradient at initialization also make Item 9's delayed-bit task learnable within the same budget? That is a trained experiment, comparable to [Chapter 18](18_optimization_deep_dive.md)'s optimizer studies.
- Can a different training distribution improve length extrapolation? See the [seq2seq explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md).
- When does bounded state beat direct retrieval under the actual latency and memory budget? See [Chapter 25](25_efficient_attention_and_ssms.md).

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md) attached:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/nn2/log.md ABSTRACT=work/day0/nn2/abstract.md RESULTS=work/day0/nn2/forget_bias.txt RAW=work/day0/nn2/forget_bias.json > work/day0/nn2/critique_prompt.txt
```

Record the critique and a three-line response: agree, disagree with evidence, next action. The goal is an inspectable claim and a better experiment, not approval of a preferred architecture.

## ✅ Check yourself

1. Does a convolution move the kernel's identity or reuse it? *It reuses one identity; all its gradient contributions add.*
2. Is a transposed convolution an inverse? *It is an adjoint; a nullspace prevents general inversion.*
3. What is BPTT? *Reverse mode on the unrolled graph with shared parameter banks.*
4. Does a direct cell carry route determine the full LSTM derivative? *No; hidden-to-gate paths also contribute.*
5. What did attention solve in our copy run? *The observed trained-length evaluation cohort; not exact copying at the longer evaluated length.*
6. Can symbolic operation counts rank GPU runtime? *They identify work terms, but scheduling, memory, and implementation require measurement.*

## Sources

All URLs were opened on 2026-12-08; the phrase found on each page is recorded in the evidence file (local/historical artifact omitted). arXiv papers were checked in the PDF text behind the abstract page that is linked. The PyTorch links that say `stable` redirected to the 2.15 pages on that date, and the behaviours cited were also run in the installed PyTorch 2.15.0.

**Primary sources**

1. *PyTorch 2.15 documentation*, PyTorch Foundation. [Conv2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html): “the valid 2D cross-correlation operator”, the output-size formula (item 1). [MaxPool2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html): `ceil_mode` (items 1, 3). [BatchNorm2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html): biased estimator in the forward pass, unbiased estimator in the moving average, statistics on (N, H, W) slices, momentum 0.1 (item 6). [ConvTranspose2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ConvTranspose2d.html): “not an actual deconvolution”, `output_padding` only fixes the shape (item 8). [GRU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html): the reset-after candidate and the note that it “subtly differs from the original paper” (item 10). [LSTM](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html): the gate equations and the `(D * num_layers, N, H_out)` final-state shape (items 10, 11). Accessed 2026-12-08.
2. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, “Gradient-Based Learning Applied to Document Recognition”, *Proceedings of the IEEE* 86(11), 1998, pp. 2278–2324, <https://leon.bottou.org/publications/pdf/ieee-1998.pdf> (the comparison figure on PDF page 12: LeNet-5 0.95, LeNet-5 with distortions 0.8; item 5). Volume and pages from the [Crossref record](https://doi.org/10.1109/5.726791). Accessed 2026-12-08.
3. A. Krizhevsky, I. Sutskever and G. E. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks”, *Advances in Neural Information Processing Systems 25*, 2012 ([proceedings record](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)), <https://www.cs.toronto.edu/~hinton/absps/imagenet.pdf> (Table 2: one CNN 18.2% top-5 validation; seven CNNs, two of them pre-trained on the Fall 2011 release, 15.3% test; GPUs, non-saturating units, dropout; item 5). Accessed 2026-12-08.
4. K. Simonyan and A. Zisserman, “Very Deep Convolutional Networks for Large-Scale Image Recognition”, ICLR 2015, <https://arxiv.org/abs/1409.1556> (Table 1: configuration E has 19 weight layers; Table 5: E with multi-crop and dense evaluation, 7.1% top-5; two 3×3 layers span 5×5; item 5). Accessed 2026-12-08.
5. K. He, X. Zhang, S. Ren and J. Sun, “Deep Residual Learning for Image Recognition”, arXiv, 2015, <https://arxiv.org/abs/1512.03385> (Table 2: plain-34 28.54, ResNet-34 25.03, 10-crop; the degradation problem “is not caused by overfitting”; “the second nonlinearity after the addition”; the projection shortcut; 🧠 block and item 5). Accessed 2026-12-08.
6. S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift”, arXiv, 2015, <https://arxiv.org/abs/1502.03167> (Algorithm 1; §3.1 unbiased variance at inference; §3.2 the effective batch of size m·p·q in a convolutional layer; “Internal Covariate Shift” as the paper's stated motivation; item 6). Accessed 2026-12-08.
7. O. Ronneberger, P. Fischer and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation”, arXiv, 2015 (the abstract page says “conditionally accepted at MICCAI 2015”), <https://arxiv.org/abs/1505.04597> (Figure 1; “a concatenation with the correspondingly cropped feature map from the contracting path”; item 8). Accessed 2026-12-08.
8. S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory”, *Neural Computation* 9(8), 1997, pp. 1735–1780, <https://doi.org/10.1162/neco.1997.9.8.1735> (abstract: “constant error carousels”, “multiplicative gate units”; 🧠 block and item 10). The author's copy at <https://people.idsia.ch/~juergen/lstm1997-2024head.pdf> was opened for the citation line; its text layer is not readable by machine. Accessed 2026-12-08.
9. F. A. Gers, J. Schmidhuber and F. Cummins, “Learning to Forget: Continual Prediction with LSTM”, *Neural Computation* 12(10), 2000, pp. 2451–2471, <https://doi.org/10.1162/089976600300015015> (abstract: “a novel, adaptive ‘forget gate’”; item 10). Only the publisher's Crossref record was readable. Accessed 2026-12-08.
10. D. Bahdanau, K. Cho and Y. Bengio, “Neural Machine Translation by Jointly Learning to Align and Translate”, ICLR 2015, <https://arxiv.org/abs/1409.0473> (the bidirectional encoder; Appendix A.1.2: the alignment model $v_a^\top\tanh(W_as_{i-1}+U_ah_j)$, with no bias; 🧠 block and items 11 to 13). Accessed 2026-12-08.
11. I. Sutskever, O. Vinyals and Q. V. Le, “Sequence to Sequence Learning with Neural Networks”, arXiv, 2014, <https://arxiv.org/abs/1409.3215> (an LSTM maps the input “to a vector of a fixed dimensionality”; item 12). Accessed 2026-12-08.
12. A. van den Oord et al., “WaveNet: A Generative Model for Raw Audio”, 2016, <https://arxiv.org/abs/1609.03499> (dilated causal convolutions; item 14). Accessed 2026-12-08.
13. Y. N. Dauphin, A. Fan, M. Auli and D. Grangier, “Language Modeling with Gated Convolutional Networks”, ICML 2017, <https://arxiv.org/abs/1612.08083> (equation 1 and “We dub this gating mechanism Gated Linear Units (GLU)”; item 14), and J. Gehring, M. Auli, D. Grangier, D. Yarats and Y. N. Dauphin, “Convolutional Sequence to Sequence Learning”, arXiv, 2017, <https://arxiv.org/abs/1705.03122> ($v([A\,B])=A\otimes\sigma(B)$, residual connections, multi-step attention; item 14). Accessed 2026-12-08.
14. T. Mikolov, I. Sutskever, K. Chen, G. Corrado and J. Dean, “Distributed Representations of Words and Phrases and their Compositionality”, arXiv, 2013, <https://arxiv.org/abs/1310.4546> (§2.2: the negative-sampling objective, equation 4, and the unigram distribution “raised to the 3/4rd power”; item 15). Accessed 2026-12-08.
15. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio, “Graph Attention Networks”, ICLR 2018, <https://arxiv.org/abs/1710.10903> (equations 1 to 4: learned attention coefficients normalized by a softmax over each node's neighbours; item 16). Accessed 2026-12-08.
16. A. Vaswani et al., “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (Table 1: per-layer complexity O(n²·d), O(n·d²) and O(k·n·d²); item 17). Accessed 2026-12-08.
17. K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk and Y. Bengio, “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation”, EMNLP 2014, <https://arxiv.org/abs/1406.1078> (equations 5 to 8: the reset gate multiplies the previous state before the weight matrix, the form PyTorch's GRU page contrasts with its own; item 10). Accessed 2026-12-08.
18. DeepSeek-AI, “DeepSeek-V3 Technical Report”, 2024, <https://arxiv.org/abs/2412.19437> (“a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token”); A. Gu and T. Dao, “Mamba: Linear-Time Sequence Modeling with Selective State Spaces”, 2023, <https://arxiv.org/abs/2312.00752>; O. Lieber et al., “Jamba: A Hybrid Transformer-Mamba Language Model”, 2024, <https://arxiv.org/abs/2403.19887> (“a novel hybrid Transformer-Mamba mixture-of-experts (MoE) architecture”) (item 18). Accessed 2026-12-08.
19. A. Krizhevsky, *The CIFAR-10 dataset*, University of Toronto, <https://www.cs.toronto.edu/~kriz/cifar.html> (“60000 32x32 colour images in 10 classes … 50000 training images and 10000 test images”; item 7). Accessed 2026-12-08.

**Secondary sources to expand with**

- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), free at <https://www.deeplearningbook.org/>: chapter 9 on convolution and pooling, chapter 10 on recurrent networks and backpropagation through time.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning* (Cambridge University Press, 2023), free at <https://d2l.ai/>: runnable PyTorch versions of LeNet, AlexNet, VGG, ResNet, GRU, LSTM, seq2seq and Bahdanau attention.
- V. Dumoulin and F. Visin, “A guide to convolution arithmetic for deep learning”, 2016, <https://arxiv.org/abs/1603.07285>: every output-size and transposed-convolution case of items 1 and 8, with pictures.
- L. Bottou, F. E. Curtis and J. Nocedal, “Optimization Methods for Large-Scale Machine Learning”, 2016, <https://arxiv.org/abs/1606.04838>: a survey to read beside the training runs of items 7 and 12.
- The paper explainers this lesson links, in `paper/explainers/`, each a short guided reading of one of the papers above.

**Unverified claims**

- The section label “§III” for the LeNet-5 numbers (item 5): the PDF's body text does not extract (custom font encoding), so only the figure on PDF page 12 was read. The two numbers are confirmed.
- The original LSTM's self-connection has weight exactly one (item 10): the abstract confirms the constant error carousel, but no readable copy of the body was available today (publisher page refused the request; the institute's copy has an expired certificate).
- The conference venues of the papers listed above as “arXiv, year”: only the arXiv record was opened, so no venue is stated.
- That Transformers “usually” use per-token normalization and that modern systems “often combine these mechanisms” (items 6, 17): teaching judgments, not measured here.
- The secondary sources above were opened only far enough to confirm title, authors, year and chapter list; their contents were not checked against this lesson.

Next: [Part 3 — Generalization and generative models →](00_nn_foundations_3_generalization_and_generative_models.md)
