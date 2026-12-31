# Neural Networks Foundations, Part 1: From the neuron to trainable deep networks

> **Level:** 101 → 301. Assumes vectors, matrix multiplication, derivatives, expectations, and Python tensors; use Chapter 2 and the imported mathematics lessons when a symbol is unfamiliar.
> **Goal:** Derive, implement, audit, and diagnose a dense network; then train an MLP past 98% on MNIST on the DGX Spark.
> **Code:** [nn1.py](../code/nn/nn1.py), [CPU tests](../code/nn/test_nn_nn1.py), run report (local/historical artifact omitted). · notebook: [notebooks/nb00n_1_from_neuron_to_deep_mlp.ipynb](../notebooks/nb00n_1_from_neuron_to_deep_mlp.ipynb)
> **Tests:** `pytest code/nn -q` (CPU, anywhere). The GPU cases are opt-in: on the Spark run `NN1_GPU_TEST=1 flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python -m pytest code/nn -q` — see [`code/README.md`](../code/README.md) for the convention.
> **Time:** Plan several study sessions: roughly 12–18 hours including derivations and exercises. This is a study estimate, not a measured reader completion time. Reference GPU execution totals are in the report.

Chapter 0 explains what learning is; Chapter 3 introduces its vocabulary. This part supplies the missing mathematical and experimental middle: when a network can represent a function, when a derivative is correct, when an optimizer can reach a useful solution, and when that solution predicts held-out examples. These are different questions. An equation, a unit test, a training curve, and a test score each provide a different kind of evidence.

Read this between [Chapter 3 §3.4](03_neural_networks_from_zero.md#34-a-network--layers-stacked) and the full Transformer reverse pass in [Chapter 15 §15.4](15_backprop_by_hand.md#154-linear-layer-and-relu). We deepen the dense-network mechanisms rather than repeat Chapter 3's tour. Chapter 18 remains the detailed optimizer reference; Chapter 19 assembles these components into a modern language model.

The reference execution occurred on Linux `example-gpu-host`, `aarch64`, using PyTorch `2.14.1+cu130`, Python `3.12.3`, and the native GB10. CPU examples also ran on that Spark. **[run on the Spark]** identifies local observations; **[from docs]** identifies a published statement. Hand examples are designed fixtures, independently executed by the accompanying script. The named Math Foundations parts were absent in this repo copy during authoring; the links below use the available imported mathematics instead.

Before the compact perceptron section, use [NN1A: One prediction and one update](00_nn_foundations_1a_prediction_and_update.md) to separate measurements, score, prediction and a mistake update. Return here for XOR and nonlinear features.

## Contents

- [1. Representation: what a network can express](#representation)
  - [1.1 Perceptron and XOR](#perceptron)
  - [1.2 Artificial neurons and activations](#activations)
  - [1.3 Layers as affine maps](#layers)
  - [1.4 MLPs and universal approximation](#approximation)
  - [1.5 Depth versus width](#depth)
- [2. Learning: what the derivative says](#learning)
  - [2.1 Losses and their gradients](#losses)
  - [2.2 Vector backpropagation and gradient audits](#backprop)
- [3. Trainability: keeping the computation usable](#trainability)
  - [3.1 Initialization and signal propagation](#initialization)
  - [3.2 Normalization and state](#normalization)
  - [3.3 Residual connections and path sums](#residual)
  - [3.4 Regularization and selection](#regularization)
  - [3.5 The optimization landscape](#landscape)
- [4. Practice: constructing evidence](#practice)
  - [4.1 The full training recipe](#recipe)
  - [4.2 MNIST capstone](#mnist)
  - [Research experiment, speaking practice, and log](#research)

### 🧠 Think: the question behind this chapter

Why did adding trainable hidden layers make useful representations possible, yet adding more layers sometimes prevent learning? The [Rumelhart reconstruction](../prereq/documents/04_backpropagation/TUTORIAL.md) studies learned internal representations; [Glorot and Bengio](../paper/explainers/glorot_bengio_init_web.md) study the signals that make them trainable. Representation alone was never an optimizer guarantee. A deep model may contain a suitable function while its actual training procedure fails to find it.

**Prediction: ____ (write it in your log before continuing).** For the fixed quadrant task in §1.5, predict the first tested depth at which an unnormalized, default-initialized ReLU MLP fails our training gate. Choose among the tested architectures before looking at the table. Also predict whether switching to He initialization could invalidate a claim that this depth is a universal limit. We will score the first prediction and use the second to design a better explanation.

<a id="representation"></a>
## 1. Representation: what a network can express

> **Mental model.** A network repeatedly changes coordinates. A boundary that is awkward in the input coordinates can become simple in a learned representation. First ask what functions the architecture permits. Then ask whether the training procedure finds one. Never use an existence theorem as a promise about a finite training run.

Throughout, $B$ counts examples, $d$ input features, $h$ hidden features, and $C$ classes. Batch arrays store examples in rows. A column-vector equation uses $z=Wx+b$, with $W\in\mathbb R^{h\times d}$. Its batched implementation is $Z=XW^\top+\mathbf1b^\top$. PyTorch `Linear` stores that same output-by-input weight layout. A bar, as in $\bar Z$, means the gradient of a specified scalar loss with respect to $Z$, not its mean. The symbol $\odot$ means elementwise multiplication. These conventions match [array reverse mode](../prereq/research/neural_networks/06_array_reverse_mode.md), after accounting for its explicitly discussed transposes.

<a id="perceptron"></a>
### 1.1 The perceptron and its limits

**Definition.** A modern binary threshold perceptron computes

$$s(x)=w^\top x+b,\qquad \hat y=\mathbf1\{s(x)\ge0\}.$$

The indicator is one if its statement is true and zero otherwise. Inputs $x$ are data; $w,b$ are parameters. Its positive decision region is a halfspace, the set on one side of an affine hyperplane. In two dimensions the boundary is a line. The bias translates that line. The equality convention matters: a score exactly zero belongs to the positive class here.

**Why it exists / intuition.** A weighted vote is a compact way to combine measurements. Increasing one feature changes the score by its weight times the change. The same straight boundary must serve every example, however. Hidden features let us change the geometry before making the final decision. The figure shows XOR's diagonal classes and a representation in which the positive examples occupy distinct positive axes.

![XOR corners and the two ReLU features that separate them.](figures/nn/nn1_perceptron.png)

**Derivation.** XOR assigns targets zero to $(0,0),(1,1)$ and one to $(1,0),(0,1)$. Correct negative predictions require $b<0$ and $w_1+w_2+b<0$. Correct positives require $w_1+b\ge0$ and $w_2+b\ge0$. Adding the first pair gives $w_1+w_2+2b<0$; adding the second gives the same quantity at least zero. Contradiction. This proves impossibility for the entire threshold-affine class, including parameters no optimizer has tried.

A modern perceptron mistake update, with labels $t\in\{-1,+1\}$, adds $\eta tx$ to $w$ and $\eta t$ to $b$ when a sample is misclassified. It is a rule for changing a linear classifier, not differentiation through the discontinuous threshold. We do not invoke its convergence theorem here: the XOR data violate linear separability. Also do not confuse this update with Rosenblatt's historical alpha mechanism. The imported [perceptron document](../prereq/documents/06_perceptron/TUTORIAL.md) reconstructs fixed sensory representations and activity-contingent gains; it is substantially deeper on that historical distinction.

**Worked example by hand.** For AND, choose $w=(1,1)$ and $b=-1.5$. The scores in the order $00,01,10,11$ are $-1.5,-0.5,-0.5,0.5$. For XOR instead construct $h_1=\operatorname{ReLU}(x_1-x_2)$ and $h_2=\operatorname{ReLU}(x_2-x_1)$. Their sum is $|x_1-x_2|$, producing exactly the XOR target on the four binary corners. This is a representation proof with chosen weights, not a learning result.

**In code.** The exact short example is also available through `--item perceptron --example`.

```python
import torch
x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])  # (4,2)
w = torch.tensor([[1., -1.], [-1., 1.]])  # (2,2)
h = (x @ w).relu()  # (4,2)
print(h.sum(1).tolist())  # (4,)
```

**[run on the Spark]**

```text
[0.0, 1.0, 1.0, 0.0]
```

**Measured.** The executed truth-table check gives zero disagreements across all four corners. The full item saves both hidden coordinates, the AND scores, and the figure. There is no held-out set: the corners exhaust the specified domain. Extending the input to real numbers changes the question; the sum can exceed one and is not then a probability.

**Common mistakes.** Training longer cannot satisfy contradictory inequalities. Changing the learning rate does not enlarge a hypothesis class. A successful hand construction does not prove gradient descent will discover it. “Perceptron” can name different historical and modern mechanisms, so specify the equations before discussing learning.

**Where you will use this.** Return to [Chapter 3 §3.2](03_neural_networks_from_zero.md#32-why-we-need-the-non-linear-activation) and the [historical perceptron source notes](../prereq/documents/06_perceptron/SOURCE.md). Later, a learned representation in [Chapter 20 §20.7](20_inside_a_trained_transformer.md) can make a target linearly decodable; that does not prove a causal role in the model's own decision.

**Exercises.** Adapted from imported NN01's distinction between representation and optimization.

1. ★ Compute the AND scores and state which equality convention was used.
2. ★ Evaluate the two XOR features at $(1,0)$ and $(0,1)$.
3. ★★ Prove that an affine threshold also cannot implement the complement of XOR.
4. ★★★ Explain how a feature $x_1x_2$ can repair linear separability without contradicting the proof.

<details><summary>Full solutions</summary>

1. Summing the coordinates and subtracting $1.5$ gives the four scores above. The rule is score at least zero; only the final score qualifies.
2. The features are $(1,0)$ and $(0,1)$, respectively. Summing yields one in both cases.
3. Positive diagonal corners would require $b\ge0$ and $w_1+w_2+b\ge0$. The off-diagonal negatives require $w_1+b<0$ and $w_2+b<0$. Summing again makes the same expression both nonnegative and negative.
4. On binary inputs, $x_1+x_2-2x_1x_2$ equals XOR. A threshold at one half separates its zero and one values. The new classifier is affine in the expanded feature vector $(x_1,x_2,x_1x_2)$, but nonlinear in the original coordinates. The original proof assumed only the original two features.

</details>

The threshold argument establishes why a representation matters. To learn the representation with derivatives, we next replace hard intermediate decisions with functions whose local sensitivities can be propagated.

<a id="activations"></a>
### 1.2 Artificial neurons, activations, and derivatives

**Definition.** An artificial neuron computes $z=w^\top x+b$, then $a=\phi(z)$. The scalar $z$ is its preactivation; $a$ is its activation. A derivative $\phi'(z)$ describes the first-order change of $a$ under a small change in $z$. It is not a statement about the biological neuron. Let $\sigma(z)=1/(1+e^{-z})$, $\Phi(z)$ be the standard normal cumulative distribution, and $\varphi(z)=e^{-z^2/2}/\sqrt{2\pi}$ its density.

| Activation | Definition | Derivative away from kinks | Small-gradient region |
|---|---|---|---|
| Sigmoid | $\sigma(z)$ | $\sigma(z)(1-\sigma(z))$ | Both tails; maximum slope $1/4$ |
| Tanh | $(e^z-e^{-z})/(e^z+e^{-z})$ | $1-\tanh^2z$ | Both tails |
| ReLU | $\max(0,z)$ | $0$ for $z<0$, $1$ for $z>0$ | Entire negative half-line |
| Leaky ReLU | $\max(z,\alpha z)$, $0<\alpha<1$ | $\alpha$ negative, $1$ positive | Negative slope is small when $\alpha$ is small |
| PReLU | Same piecewise map, learned $\alpha$ | Same input derivative; $\partial a/\partial\alpha=z\mathbf1_{z<0}$ | Depends on the learned slope |
| GELU, exact | $z\Phi(z)$ | $\Phi(z)+z\varphi(z)$ | Far negative tail, plus a narrow band where the slope crosses zero near $z\approx-0.75$ |
| SiLU / Swish with fixed unit scale | $z\sigma(z)$ | $\sigma(z)+z\sigma(z)(1-\sigma(z))$ | Far negative tail, plus a narrow band where the slope crosses zero near $z\approx-1.28$ |
| SwiGLU gate product | $u=\operatorname{SiLU}(a)\odot v$ | Partial slopes $v\odot\operatorname{SiLU}'(a)$ and $\operatorname{SiLU}(a)$ | Depends on both branches |

**Why it exists / intuition.** A nonlinearity controls how a feature is passed onward. Sigmoid can encode a probability or gate; tanh is centered and bounded; ReLU preserves positive magnitudes. Smooth gates such as GELU and SiLU pass a graded fraction of an input. The PReLU plot fixes its learned slope at 0.1; the SwiGLU panel fixes the value branch at two and varies only the gate. These slices are not the full block Jacobian. The red regions below mark the chosen diagnostic threshold $|\phi'|<0.05$. That threshold is a visualization convention, not a universal definition of vanishing gradients.

![Activation values and local derivatives; red shading marks slopes below the declared threshold.](figures/nn/nn1_activations.png)

**Derivation.** Differentiating $(1+e^{-z})^{-1}$ gives $e^{-z}/(1+e^{-z})^2=\sigma(1-\sigma)$. Completing the square, $p(1-p)=1/4-(p-1/2)^2$, proves the maximum slope. Differentiating tanh's quotient gives $1-\tanh^2z$. The product rule gives GELU's derivative because $\Phi'=\varphi$, and gives SiLU's derivative because $\sigma'=\sigma(1-\sigma)$. ReLU's left and right derivatives at zero differ; the classical derivative does not exist there. PyTorch chooses zero as its reverse-mode convention at that point.

SwiGLU is a **gated block**, not just another scalar activation: with projected vectors $a=W_ax+b_a$ and $v=W_vx+b_v$, let $u=\operatorname{SiLU}(a)\odot v$, optionally followed by an output projection. The local reverse equations are $\bar a=\bar u\odot v\odot\operatorname{SiLU}'(a)$ and $\bar v=\bar u\odot\operatorname{SiLU}(a)$. Both input routes contribute to $\bar x$. See the [SwiGLU explainer](../paper/explainers/shazeer_glu_variants_swiglu_2002.05202.md); its architecture and experiment are distinct from our scalar gate check.

**Worked example by hand.** At zero, sigmoid is $1/2$ and its slope $1/4$; tanh is zero with slope one. SiLU at zero is zero with slope $1/2$. For a scalar gated product $u=\operatorname{SiLU}(a)v$ at $a=0,v=2$, $u=0$, $\partial u/\partial a=1$, and $\partial u/\partial v=0$. A zero output can still have a nonzero derivative.

**In code.** Run `--item activations --example` for this exact calculation; the full item also draws the table's functions.

```python
import torch
from torch.nn import functional as F
x = torch.tensor([0., 6.], dtype=torch.float64, requires_grad=True)  # (2,)
p = x.sigmoid()  # (2,)
g, = torch.autograd.grad(p.sum(), x)  # (2,)
print(p.detach().tolist(), g.tolist())
a = torch.tensor([0., 2.], requires_grad=True)  # (2,), gate and value
out = F.silu(a[0]) * a[1]  # scalar gate product
print(out.item(), torch.autograd.grad(out, a)[0].tolist())
```

**[run on the Spark]**

```text
[0.5, 0.9975273768433653] [0.25, 0.002466509291359931]
0.0 [1.0, 0.0]
```

**Measured.** At $z=6$, the measured sigmoid slope is $0.00246651$ and tanh slope $0.0000245765$. SiLU's is $1.01232643$, slightly above one. A gate is therefore not necessarily a contraction everywhere. A multilayer gradient depends on weights and all intervening derivatives, so these scalar observations diagnose a possible mechanism rather than prove a whole-network failure.

**Common mistakes.** “Smooth” does not mean nonvanishing. ReLU cannot recover a consistently negative unit through that unit's zero local slope alone. GELU is not exactly ReLU plus noise at evaluation. PyTorch supports approximations to GELU; this figure uses its default exact formulation. A negative derivative in a smooth gate is not automatically a bug.

**Where you will use this.** [Chapter 19's modern GPT](19_build_a_modern_gpt.md) uses gated feed-forward computation; [Chapter 5 §5.6](05_sequences_before_transformers.md#56-lstms-and-grus-rnns-with-gates) uses sigmoid gates with a different recurrence. Read [He initialization/PReLU](../paper/explainers/he_kaiming_init_1502.01852.md) alongside the activation choice.

**Exercises.**

1. ★ State sigmoid and tanh values and slopes at zero.
2. ★★ Derive the SiLU derivative using only the product rule and sigmoid derivative.
3. ★★ Prove the displayed sigmoid slope bound and explain why it does not bound a full layer's Jacobian norm by $1/4$.
4. ★★★ Derive both SwiGLU branches' contributions to the input gradient, including the final projection if present.

<details><summary>Full solutions</summary>

1. Sigmoid gives value $1/2$, slope $1/4$; tanh gives value zero, slope one.
2. For $z\sigma(z)$, differentiate the first factor to get $\sigma(z)$ and the second to get $z\sigma(z)(1-\sigma(z))$. Add them.
3. Complete the square as above. A layer has Jacobian $\operatorname{diag}(\phi'(z))W$, so its norm also depends on $W$; large weights can outweigh the scalar slope bound.
4. If $o=W_ou+b_o$, first $\bar u=W_o^\top\bar o$. Then apply the two elementwise rules above, and add $W_a^\top\bar a+W_v^\top\bar v$ for $\bar x$. The output projection's weight gradient is $\bar o u^\top$. Bias gradients follow the corresponding local adjoints, summed over examples when shared.

</details>

A neuron is a useful local unit, but training code processes entire arrays. The next step is to make the shape convention as explicit as the scalar derivative.

<a id="layers"></a>
### 1.3 Layers are affine maps followed by nonlinearities

**Definition.** A dense layer has $h$ output coordinates, each connected to all $d$ input coordinates. Its parameters are $W\in\mathbb R^{h\times d}$ and $b\in\mathbb R^h$. For a batch $X\in\mathbb R^{B\times d}$, $Z=XW^\top+\mathbf1b^\top$ and $H=\phi(Z)$, with both outputs shaped $(B,h)$. “Affine” means linear plus an offset. The linear part preserves sums and scalar multiples; the full affine map generally does not because of its bias.

**Why it exists / intuition.** A row of $W$ defines one measurement of the input. Matrix multiplication computes all those measurements for all examples at once. Broadcasting a bias means reusing the same learned offset in every row, not allocating a new parameter for every example. The figure shows the worked example's preactivation table; compare which entries survive the ReLU.

![The two examples and three output features in the affine-layer calculation.](figures/nn/nn1_layers.png)

**Derivation.** Expand an entry: $Z_{ij}=\sum_{k=1}^dX_{ik}W_{jk}+b_j$. There are $hd+h$ parameters, independently of $B$. Two affine layers without an intervening nonlinearity collapse: $W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)$. Inductively, any finite stack of affine layers is affine. Its parameterization may change optimization or constrain rank, but its input-output map is still affine. A narrow bottleneck bounds the rank of the product by its width, so even representational equivalence needs that qualification.

**Worked example by hand.** Use rows $(1,2)$ and $(-1,0)$ for $X$. Let the weight rows be $(2,-1),(1,3),(-2,1)$ and bias $(1,0,-1)$. The first output row is $(2-2+1,1+6,-2+2-1)=(1,7,-1)$. The second is $(-2+1,-1,2-1)=(-1,-1,1)$. ReLU gives $(1,7,0)$ and $(0,0,1)$. Count six weights and three biases.

**In code.** The orientation matches `torch.nn.functional.linear` exactly.

```python
import torch
from torch.nn import functional as F
x = torch.tensor([[1., 2.], [-1., 0.]])  # (2,2)
w = torch.tensor([[2., -1.], [1., 3.], [-2., 1.]])  # (3,2)
b = torch.tensor([1., 0., -1.])  # (3,)
z = F.linear(x, w, b)  # (2,3)
print(z.tolist())
print(z.relu().tolist())
```

**[run on the Spark]**

```text
[[1.0, 7.0, -1.0], [-1.0, -1.0, 1.0]]
[[1.0, 7.0, 0.0], [0.0, 0.0, 1.0]]
```

**Measured.** The full `layers` item records nine parameters, the two preactivation rows, and their activated outputs. This is a deterministic forward audit, not a performance benchmark. Shape comments in the snippet identify the contracted axis; a matrix with the same total entry count but a different layout represents another function.

**Common mistakes.** `reshape` does not perform a transpose. An output-shaped tensor is not necessarily an output with the intended coordinate meaning. A batch axis is not a feature axis. Adding biases to only one row while relying on a later broadcast differentiates a different computation. Parameter count says nothing by itself about how much activation memory training stores.

**Where you will use this.** [Chapter 3 §3.3](03_neural_networks_from_zero.md#33-a-layer--many-neurons--one-matrix-multiply) introduces the matrix view. [Chapter 15 §15.4](15_backprop_by_hand.md#154-linear-layer-and-relu) uses the same contract inside attention's projections and feed-forward networks. The [Rumelhart source](../prereq/documents/04_backpropagation/SOURCE.md) supplies the historical learned-representation context.

**Exercises.**

1. ★ Recompute the second output row without using a matrix library.
2. ★★ Prove the affine-collapse statement for an arbitrary finite number of layers by induction.
3. ★★ Explain why doubling $B$ doubles some memory requirements but not the parameter count.
4. ★★★ A linear map passes through a hidden width smaller than both its input and output widths. Prove a rank bound and explain why more affine factors do not remove it.

<details><summary>Full solutions</summary>

1. Dotting $(-1,0)$ into each weight row gives $(-2,-1,2)$; adding $(1,0,-1)$ gives $(-1,-1,1)$.
2. The base case is the layer definition. If the first $k$ layers equal $Ax+c$, composing the next yields $W(Ax+c)+b=(WA)x+(Wc+b)$, which is affine. Induction completes the claim.
3. Parameters are shared over rows. Inputs, outputs, and saved per-example activations have sizes proportional to $B$, while $W,b$ do not. Optimizer state is usually proportional to parameters, also independent of $B$ for a fixed architecture.
4. For $W_2W_1$, every output lies in the image of $W_2$ restricted to a hidden space of dimension at most $h$. Hence rank is at most $h$. Multiplying further matrices cannot increase rank beyond the bottleneck. This is a structural limitation of the composite linear part.

</details>

<a id="approximation"></a>
### 1.4 MLPs and universal approximation

**Definition.** A multilayer perceptron, or MLP, composes dense affine maps and elementwise nonlinearities. We count **hidden depth** as the number of hidden nonlinear layers; the final affine output layer is counted separately. A one-hidden-layer scalar-output model is $f_\theta(x)=c+\sum_{j=1}^m v_j\phi(w_j^\top x+b_j)$. Its width is $m$. Its hypothesis class contains all such functions as the parameters vary.

**Why it exists / intuition.** Each hidden feature supplies a shape that an output layer can combine. In one dimension, ReLU units form hinges; changing their bias moves the hinge and changing their output coefficient changes its slope contribution. A network can therefore approximate curves using pieces even though its individual affine maps are simple. Smooth activations give different basis shapes. The figure compares actual trained sine fits, not an abstract drawing of a theorem.

![Sine and trained one-hidden-layer tanh models of four widths.](figures/nn/nn1_approximation.png)

**Derivation and theorem [from docs].** One standard universal approximation statement is: for a compact $K\subset\mathbb R^d$, a continuous target $f:K\to\mathbb R$, and $\varepsilon>0$, a one-hidden-layer network with a suitable continuous nonpolynomial activation, including tanh or ReLU, can approximate $f$ uniformly to error below $\varepsilon$, with sufficient finite width. Here uniform means $\sup_{x\in K}|f_\theta(x)-f(x)|<\varepsilon$. See the theorem discussion and references in [Gühring, Raslan, and Kutyniok's expressivity survey](https://arxiv.org/abs/2007.04759). This is an existence theorem; its cited general proof is beyond this part.

We can prove the relevant one-dimensional construction directly. Let $t_0<\cdots<t_n$ partition an interval, and let a continuous piecewise-linear interpolant have successive slopes $s_0,\ldots,s_{n-1}$. It equals

$$a+s_0(x-t_0)+\sum_{j=1}^{n-1}(s_j-s_{j-1})\operatorname{ReLU}(x-t_j).$$

Before the first knot the slope is $s_0$; crossing knot $t_j$ adds exactly the change required for the next slope. Choose $a=f(t_0)$. Continuity of $f$ on a compact interval implies uniform continuity. On a sufficiently fine partition, each endpoint value differs little from every value inside its interval; the interpolant is a convex combination of the endpoint values, so its uniform error is small. Linear terms themselves can be represented using $x=\operatorname{ReLU}(x)-\operatorname{ReLU}(-x)$. Thus this construction fits the one-hidden-layer ReLU form.

**Worked example by hand.** $|x|=\operatorname{ReLU}(x)+\operatorname{ReLU}(-x)$ has a single slope change at zero. At $-1,0,1$ it gives $1,0,1$. For scalar input and output, a width-$m$ model has $m+m+m+1=3m+1$ parameters: incoming weights, hidden biases, outgoing weights, and output bias.

**In code.** The small construction and parameter counts run independently of the training experiment.

```python
import torch
x = torch.tensor([-1., 0., 1.])  # (3,)
f = x.relu() + (-x).relu()  # (3,), exact |x| construction
print(f.tolist())
for width in (4, 16, 64, 256):
    model = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.Tanh(), torch.nn.Linear(width, 1))
    print(width, sum(p.numel() for p in model.parameters()))
```

**[run on the Spark]**

```text
[1.0, 0.0, 1.0]
4 13
16 49
64 193
256 769
```

**Measured.** `--item approximation --device cuda` fits $\sin(x)$ on 128 equally spaced training points in $[-\pi,\pi]$, using tanh, seed zero, Adam at $0.01$, and 1,600 full-batch updates. A 1,001-point grid checks interpolation on the same interval. It is not an independent random test sample and is not a uniform-error certificate.

| Width | Parameters | Training MSE | Grid MSE |
|---:|---:|---:|---:|
| 4 | 13 | 0.00352899 | 0.00330214 |
| 16 | 49 | 0.00000246146 | 0.00000232286 |
| 64 | 193 | 0.000000428318 | 0.000000412945 |
| 256 | 769 | 0.00000898411 | 0.00000879168 |

**[run on the Spark]** Width 256 was worse than width 64 under this optimization budget. Existence of a better function in a larger class does not establish that this initialization and optimizer reach it. This experiment changes parameter count and computational work as well as width; it is a mechanism illustration, not a fair-compute architecture ranking.

**Common mistakes.** Universal approximation says neither efficient approximation nor learnability, generalization, extrapolation, or finite-data identification. Mean squared error does not bound the maximum error without additional information. More parameters can make the representable class richer without making the observed final error monotonic.

**Where you will use this.** [Chapter 3 §3.4](03_neural_networks_from_zero.md#34-a-network--layers-stacked) supplies the architectural vocabulary; [Chapter 20's MLP discussion](20_inside_a_trained_transformer.md) asks what a trained representation actually computes. Keep the approximation theorem separate from interpretability claims about individual neurons.

**Exercises.**

1. ★ Derive the parameter count for the sine networks.
2. ★★ Prove the hinge formula by comparing slopes on every interval and one initial value.
3. ★★ Explain why small grid MSE does not establish the uniform norm promised by the theorem.
4. ★★★ Design a follow-up that separates increased representation capacity from an inadequate optimization budget.

<details><summary>Full solutions</summary>

1. There is one scalar input weight and bias per hidden unit, one output coefficient per unit, and one scalar output bias: $3m+1$.
2. On interval $[t_k,t_{k+1})$, active hinges have indices at most $k$. The total slope telescopes to $s_0+\sum_{j=1}^k(s_j-s_{j-1})=s_k$. Matching the first value and maintaining continuity uniquely determines the interpolant.
3. Grid MSE averages squared errors at finitely many points. A narrow error spike between grid points can be invisible; even on the grid, averaging can conceal one large error. A uniform bound requires controlling all points, for example using a derivative bound plus a sufficiently dense grid and a maximum-error calculation.
4. Prespecify widths, several seeds, training budgets, and both mean and maximum grid errors. Compare optimization trajectories as the budget grows. Use validation for any choice of rate or stopping point. Retain all seeds. A wider model that eventually improves supports a finite-budget explanation, but still does not prove a universal efficiency theorem.

</details>

<a id="depth"></a>
### 1.5 Depth versus width

**Definition.** Width counts the features available at one stage; depth counts successive nonlinear transformations. A depth comparison must also specify parameter counts, optimizer, initialization, data, and budget. Equal update counts are not equal arithmetic cost. A **linear region** of a ReLU network is a region of input space on which the activation signs stay fixed, making its input-output map affine there.

**Why it exists / intuition.** A wide layer can combine many features at once. A deep network can reuse intermediate features and repeatedly transform them. Composition can express intricate functions compactly, while also multiplying local sensitivities. The same structure that enriches representation can complicate optimization. The curves below make that tension observable on a deliberately simple task.

![Loss curves for the fixed depth comparison, retaining all three initialization seeds.](figures/nn/nn1_depth.png)

**Derivation.** Consider the tent map on $[0,1]$,

$$T(x)=2\operatorname{ReLU}(x)-4\operatorname{ReLU}(x-1/2)+2\operatorname{ReLU}(x-1).$$

It rises linearly to one and falls to zero. Composing it with itself makes each monotone half traverse another tent. Every monotone piece maps onto $[0,1]$, so induction doubles the number of pieces under each composition. This gives a concrete example of depth creating many pieces from a repeated small computation. It does not prove that every target benefits from depth, nor that all the pieces are useful for classification. A shallow spline can represent the same function by providing enough hinges.

**Worked example by hand.** On $x=(0,1/4,1/2,3/4,1)$, the first tent gives $(0,1/2,1,1/2,0)$. Applying it again gives $(0,1,0,1,0)$. No training is involved; we chose the coefficients to show composition.

**In code.**

```python
import torch
x = torch.tensor([0., .25, .5, .75, 1.])  # (5,)
def tent(u):
    return 2*u.relu() - 4*(u-.5).relu() + 2*(u-1).relu()
print(tent(x).tolist())  # (5,)
print(tent(tent(x)).tolist())  # (5,)
```

**[run on the Spark]**

```text
[0.0, 0.5, 1.0, 0.5, 0.0]
[0.0, 1.0, 0.0, 1.0, 0.0]
```

**Measured.** The quadrant task samples $x$ uniformly from $[-1,1]^2$ and labels one when $x_1x_2>0$. Training uses 1,024 points, validation 4,096 independently generated points, with fixed data seeds 123 and 456. Three initialization seeds share these data. The shallow model has width 128; deeper models have width 16. All use ReLU, PyTorch `Linear` default initialization, Adam at $0.003$, and 300 full-batch updates. No normalization or residual connections are present.

| Hidden depth / width | Seed | Final training CE | Validation accuracy |
|---|---:|---:|---:|
| 1 / 128 | 0 | 0.06012 | 99.561% |
| 1 / 128 | 1 | 0.05707 | 99.512% |
| 1 / 128 | 2 | 0.05647 | 99.658% |
| 4 / 16 | 0 | 0.00624 | 99.683% |
| 4 / 16 | 1 | 0.00643 | 99.634% |
| 4 / 16 | 2 | 0.00587 | 99.341% |
| 12 / 16 | 0 | 0.01163 | 99.512% |
| 12 / 16 | 1 | 0.00014 | 99.634% |
| 12 / 16 | 2 | 0.00012 | 99.609% |
| 20 / 16 | 0, 1, 2 | 0.69296 each | 50.293% each |

**[run on the Spark]** The measured limit is conditional on this procedure. For the reader reproduction, define successful training as final CE below $0.1$ and training accuracy at least $0.95$. Applied retrospectively to our exploratory reference runs, all runs through depth 12 pass, and all depth-20 runs fail. The author did not preregister this threshold; fix it before your own reproduction. We did not test every intermediate depth. Thus “20 was the first tested failing depth” is justified; “MLPs stop learning at depth 20” is not. Section 3.3 supplies a direct counterexample using a different initialization and width.

As research, this table answers one question: under this fixed recipe, which of the tested depths train? The evidence is the gate column across three seeds. It rules out "every tested depth trains" and supports "20 is the first tested failure". It does not answer *why*, and the cheapest way to start on that question is to change one factor and keep everything else fixed. The [🔬 Do block](#research) does exactly that with the initializer.

**Common mistakes.** Do not call this a matched-parameter or matched-compute study. Sharing a data split across seeds measures initialization variation, not sampling uncertainty across datasets. A flat loss can suggest a signal problem without isolating its cause; measure gradients and intervene on initialization before attributing causality.

**Where you will use this.** Read the deeper implementation and state contracts in [imported NN09](../prereq/research/neural_networks/09_trainable_deep_dense_networks.md). Connect the observed failure to [Chapter 18 §18.8](18_optimization_deep_dive.md#188-initialization-in-depth-block-g) and [He et al.'s initialization study](../paper/explainers/he_kaiming_init_1502.01852.md), without claiming to reproduce its image benchmark.

**Exercises.**

1. ★ Recompute the two tent-map rows.
2. ★★ Prove the piece-count doubling argument, naming the interval and range assumptions.
3. ★★ Explain why three seeds on one dataset do not provide three independent datasets.
4. ★★★ Design an experiment that brackets the failing depth while separating initialization from depth.

<details><summary>Full solutions</summary>

1. Substitute each input into the piecewise expression. The first map takes the midpoint to one; the second sends that one back to zero while sending the two half-height values to one.
2. Each existing monotone piece maps its domain onto the entire interval $[0,1]$. The next tent has two monotone branches there, separated at $1/2$, so each piece splits into two. Starting with two pieces gives repeated doubling. The argument depends on full interval traversal and the absence of degenerate flat pieces.
3. Only model initialization changes. Errors arising from the particular sampled inputs are shared. Estimating data-sampling variation requires independently generated data samples or another justified resampling design.
4. Prespecify intermediate depths and two initializer families with shared data, width, rates, and budgets. Record every outcome and initial activation/gradient statistics. Compare success gates within each initializer. Add new data seeds if making population-level stability claims. Do not adjust the gate after seeing where failure occurs.

</details>

<a id="learning"></a>
## 2. Learning: what the derivative says

> **Mental model.** The forward computation says what the model predicts. The loss says which prediction changes count as improvement. Reverse mode transports that loss's local sensitivity back to shared parameters. An optimizer then makes a finite change. These are separate operations, and each can be correct while another is wrong.

<a id="losses"></a>
### 2.1 Loss functions and their gradients

**Definition.** A loss is a scalar objective contribution associated with a prediction and target. For scalar regression, mean squared error is $L=B^{-1}\sum_i(\hat y_i-y_i)^2$. For vector predictions, PyTorch's default MSE averages every entry, so the denominator becomes $BD$ if there are $D$ outputs per example. Specify whether a half factor is included. Here the backpropagation audit later uses $\sum_{ij}(\hat y_{ij}-y_{ij})^2/(2B)$, deliberately a different normalization.

For classification, logits $z_j$ are unconstrained real scores. The softmax probabilities are $p_j=e^{z_j}/\sum_ke^{z_k}$. For a target distribution $y$ with nonnegative entries summing to one, cross-entropy is $\ell=-\sum_jy_j\log p_j$. A one-hot target concentrates all mass on the observed class. Loss and accuracy differ: accuracy uses the largest logit, while cross-entropy also responds to confidence.

**Why it exists / intuition.** MSE penalizes distance in target units. Cross-entropy penalizes assigning little probability to what happened. The logarithm strongly penalizes confident mistakes. This gives the training signal a different geometry from squared error on probabilities. The plot compares the two as a function of the probability assigned to a positive outcome.

![Cross-entropy and squared probability error for a positive target.](figures/nn/nn1_losses.png)

**Derivation.** MSE gives $\partial L/\partial\hat y_i=2(\hat y_i-y_i)/B$. For softmax, the quotient rule yields

$$\frac{\partial p_i}{\partial z_j}=p_i(\mathbf1_{i=j}-p_j).$$

An easier route to the composed loss substitutes $\log p_j=z_j-\log\sum_ke^{z_k}$:

$$\ell=\log\sum_ke^{z_k}-\sum_jy_jz_j,\qquad
\frac{\partial\ell}{\partial z_j}=p_j-y_j.$$

The coefficient of log-sum-exp is one because $\sum_jy_j=1$. For the mean over examples, $\bar Z=(P-Y)/B$. Summing each row gives zero, consistent with invariance to adding a common constant to every logit. Computing log-sum-exp stably subtracts the largest logit before exponentiation. Use the combined library loss on logits; applying softmax first changes what `cross_entropy` treats as its input.

**Worked example by hand.** For logits $(\log2,0,0)$, probabilities are $(1/2,1/4,1/4)$. Target class two, using zero-based indexing, gives loss $\log4$ and logit gradient $(1/2,1/4,-3/4)$. Separately, predictions $(2,4)$ against targets $(1,2)$ give MSE $(1+4)/2=2.5$ and gradient $(1,2)$.

**In code.**

```python
import torch
from torch.nn import functional as F
z = torch.tensor([[2., 1., 1.]]).log().requires_grad_()  # (1,3)
loss = F.cross_entropy(z, torch.tensor([2]))  # scalar
loss.backward()
print(round(loss.item(), 6), z.grad.tolist())
pred = torch.tensor([2., 4.], requires_grad=True)  # (2,)
mse = F.mse_loss(pred, torch.tensor([1., 2.]))
mse.backward()
print(mse.item(), pred.grad.tolist())
```

**[run on the Spark]**

```text
1.386294 [[0.5, 0.25, -0.75]]
2.5 [1.0, 2.0]
```

**Measured.** The float64 full item records classification loss $1.3862943611198906$ and the exact displayed gradient components. The short float32 example rounds its loss for readable output. Both implementations use the same mathematical objective, but identical final decimals are not a cross-dtype requirement. The figure is a deterministic objective comparison, not evidence that one loss always trains every task better.

**Common mistakes.** A target shaped $(B,)$ and predictions shaped $(B,1)$ can accidentally broadcast into a $(B,B)$ regression residual. Averaging bias gradients again after seeding with $(P-Y)/B$ divides twice. Squared error through sigmoid retains the extra sigmoid derivative; it does not simplify to $p-y$. The imported [backpropagation recreation](../prereq/documents/04_backpropagation/TUTORIAL.md) is especially useful on that historical squared-loss distinction.

**Where you will use this.** [Chapter 3 §3.6](03_neural_networks_from_zero.md#36-measuring-wrongness-the-loss) introduces losses; [Chapter 15 §15.9](15_backprop_by_hand.md#159-cross-entropy-with-an-ignore-index-and-the-whole-model) handles masked sequence targets. [Adam's explainer](../paper/explainers/kingma_adam_1412.6980.md) concerns how these gradients become updates, a separate question.

**Exercises.**

1. ★ Compute the worked MSE and its two derivatives.
2. ★★ Derive the softmax Jacobian in indices, including the off-diagonal entries.
3. ★★ Prove that a shared logit shift leaves both softmax probabilities and cross-entropy unchanged.
4. ★★★ Derive the loss gradient for normalized soft targets and state what changes if their entries do not sum to one.

<details><summary>Full solutions</summary>

1. The squared residuals are one and four. Divide their sum by two to obtain $2.5$; multiplying each residual by $2/B=1$ gives $(1,2)$.
2. Differentiate numerator and denominator. For $i=j$, the result is $p_i-p_i^2$; for $i\ne j$, it is $-p_ip_j$. Both cases are $p_i(\mathbf1_{i=j}-p_j)$.
3. Multiplying every numerator and the denominator by $e^c$ cancels. In the substituted CE expression, log-sum-exp gains $c$ and the target dot product gains $c\sum_jy_j=c$, so the loss also cancels.
4. For normalized targets the same derivation gives $p-y$, regardless of whether targets are one-hot. If their sum is $s$, the derivative of $-\sum_jy_j\log p_j$ is $sp-y$. Using $p-y$ without checking normalization differentiates a different objective.

</details>

<a id="backprop"></a>
### 2.2 Backpropagation in vector form and a gradient audit

**Definition.** A Jacobian $J_F$ contains the partial derivatives of a vector-valued function, with output coordinates indexing rows and input coordinates indexing columns. For column perturbations, $\delta h_{l+1}=J_l\delta h_l$ to first order. Reverse mode computes $\bar h_l=J_l^\top\bar h_{l+1}$ for a specified scalar objective. It applies transposed linear maps; it does not invert the forward function.

**Why it exists / intuition.** A parameter often influences many later values. Reverse mode collects every contribution once the later sensitivities are available, reusing saved forward values. This costs a small multiple of the original arithmetic for a scalar objective, rather than perturbing every parameter during training. The finite-difference figure below is a diagnostic of our implementation, not the algorithm used to train MNIST.

![Finite-difference epsilon sweep, showing truncation error at large steps and cancellation at small steps.](figures/nn/nn1_backprop.png)

**Derivation.** For $Z=XW^\top+\mathbf1b^\top$ and $H=\phi(Z)$, first compute $\bar Z=\bar H\odot\phi'(Z)$. Expanding the scalar differential gives

$$dL=\sum_{ij}\bar Z_{ij}\left(\sum_kdX_{ik}W_{jk}+\sum_kX_{ik}dW_{jk}+db_j\right).$$

Collect the coefficient of each independent perturbation:

$$\boxed{\bar W=\bar Z^\top X,\quad \bar b=\sum_i\bar Z_{i,:},\quad \bar X=\bar ZW.}$$

The shapes are $(h,d)$, $(h,)$, and $(B,d)$, exactly matching their variables. Reuse over examples forces the sums. In a chain, forward Jacobians multiply in order $J_{L-1}\cdots J_0$; reverse transposes the full product and therefore reverses multiplication order. In a branched graph, add contributions from every use. If a variable is used twice, as in $q=x\cdot x$, both argument slots contribute even though there is only one variable.

For equal width $h$ and hidden depth $L$, dense forward arithmetic scales as $O(BLh^2)$. Each layer's backward needs products for its input and weight gradients, of comparable size to the forward multiplication. Saving activations scales as $O(BLh)$, while parameters and their gradients scale as $O(Lh^2)$. Adam adds moment arrays proportional to the parameter count. These are scaling estimates, not measured kernel-time ratios. Activation checkpointing trades recomputation for saved activations; see [the checkpointing explainer](../paper/explainers/chen_activation_checkpointing_1604.06174.md).

**Worked example by hand.** Use three affine layers of width one, ReLU after the first two, input $x=2$, weights $(1,2,3)$, biases $(1,-1,1)$, and target ten. Forward: $h_1=3$, $h_2=5$, output $16$, half squared loss $18$. Reverse: output adjoint is six; $\bar w_3=6\cdot5=30$, $\bar b_3=6$. The second hidden adjoint is $6\cdot3=18$, so $\bar w_2=18\cdot3=54$, $\bar b_2=18$. Finally $\bar h_1=18\cdot2=36$, $\bar w_1=36\cdot2=72$, $\bar b_1=36$. Both ReLU slopes are one because their preactivations are strictly positive. A separate central-difference check of these same six hand-example parameters has maximum absolute error $9.32587\times10^{-10}$; the exact values and all six numerical estimates are retained in `backprop_final.json`.

**In code.**

```python
import torch
w = torch.tensor([1., 2., 3.], requires_grad=True)  # (3,)
b = torch.tensor([1., -1., 1.], requires_grad=True)  # (3,)
h1 = (2*w[0]+b[0]).relu()  # scalar
h2 = (h1*w[1]+b[1]).relu()  # scalar
out = h2*w[2]+b[2]  # scalar
loss = (out-10).square()/2
loss.backward()
print(h1.item(), h2.item(), out.item(), loss.item())
print(w.grad.tolist(), b.grad.tolist())
```

**[run on the Spark]**

```text
3.0 5.0 16.0 18.0
[72.0, 54.0, 30.0] [36.0, 18.0, 6.0]
```

**Measured: audit protocol.** Adapted from [NN04](../prereq/research/neural_networks/04_gradient_audits_and_numerical_failures.md) and its [audit report](../prereq/research/neural_networks/GRADIENT_AUDIT_REPORT.md). Our separate nonsquare network has dimensions $2\to3\to2\to1$, tanh hidden activations, a two-row batch, and 20 parameter coordinates. The manual reverse pass is checked against autograd and central differences at the same parameter state. Tanh avoids ReLU kink crossings in the numerical audit; the ReLU hand fixture checks its smooth positive branch separately.

For coordinate $r$, compute $[L(\theta+h e_r)-L(\theta-h e_r)]/(2h)$, using the actual representable upper/lower separation in code. Restore each parameter in a `finally` clause. Fix the primary $h=10^{-5}$ and require

$$|g_r-n_r|\le10^{-8}+10^{-5}\max(|g_r|,|n_r|).$$

We call error divided by this allowance the scaled error. Report the maximum across coordinates. Do not choose whichever epsilon happens to look best after execution. The sweep is diagnostic. The numerical loss shares the forward function with the manual route, so this comparison cannot detect every shared forward error; the hand calculation addresses another part of that risk.

| Check | Observed result |
|---|---:|
| Manual versus autograd, maximum absolute error | $4.33681\times10^{-19}$ |
| Primary finite difference, maximum absolute error | $5.71104\times10^{-13}$ |
| Primary maximum scaled error; pass if at most one | $0.0000201581$ |
| Deliberately sign-flipped gradient, scaled error | $198659.38$ |
| Deliberately twice-averaged gradient, scaled error | $49664.85$ |

**[run on the Spark]** Both wrong controls fail decisively. At coarse step $0.01$, the correct derivative comparison has scaled error $24.0676$ and fails the primary tolerance; at $10^{-8}$ it is $0.0476522$. We retain these observations instead of loosening the gate. Central differences have $O(h^2)$ truncation error under bounded third derivatives; subtracting nearly equal floating-point losses creates a competing small-step error.

**Common mistakes.** Updating a weight before computing earlier derivatives mixes parameter states. Calling `.backward()` repeatedly without clearing parameter gradients accumulates them. A finite-difference check across a ReLU kink is not a valid smooth derivative test. A zero-gradient fixture can let a wrong sign pass vacuously. Passing an audit does not prove every future update decreases loss.

**Where you will use this.** [Chapter 15 §15.10](15_backprop_by_hand.md#1510-gradient-checking-as-a-discipline) scales the discipline to attention. Imported [NN05](../prereq/research/neural_networks/05_building_a_scalar_autodiff_engine.md), [NN06](../prereq/research/neural_networks/06_array_reverse_mode.md), and the [array engine](../prereq/research/neural_networks/array_autodiff/README.md) go deeper than this part into implementing tapes, ownership, broadcasting, and adversarial audit controls. The historical [Rumelhart document](../prereq/documents/04_backpropagation/TUTORIAL.md) additionally reconstructs momentum and a published representation task.

**Exercises.**

1. ★ Recompute all six derivatives in the hand network.
2. ★★ Derive the affine weight gradient by collecting the coefficient of one $dW_{jk}$.
3. ★★ Prove the $O(h^2)$ central-difference truncation bound under a bounded third derivative.
4. ★★★ Explain why replacing reverse accumulation with assignment fails for shared parameters; design a nonzero witness.

<details><summary>Full solutions</summary>

1. Start with output error six. Multiply by cached input to each layer for its weight derivative and by one for its bias derivative. The resulting weight derivatives are $(72,54,30)$ and bias derivatives $(36,18,6)$, using the old weights throughout.
2. The coefficient is $\sum_i\bar Z_{ij}X_{ik}$. The $(j,k)$ entry of $\bar Z^\top X$ is precisely that sum. Its origin is shared use, not a guessed transpose based only on dimensions.
3. Taylor-expand the plus and minus losses through the quadratic term with remainders bounded by $M|h|^3/6$. Subtraction cancels constant and quadratic terms. Divide the remainder difference by $2h$ to bound the derivative error by $Mh^2/6$. This assumes a smooth neighborhood, which a crossed ReLU kink violates.
4. Let $q=x^2$ and $L=q+q$. Each use adds one to $\bar q$, giving $\bar q=2$ and $dL/dx=4x$. At nonzero $x$, overwriting one contribution gives only $2x$. Reusing one leaf is essential; two equal-valued independent leaves describe different partial derivatives.

</details>

<a id="trainability"></a>
## 3. Trainability: keeping the computation usable

> **Mental model.** A trainable deep network needs useful forward distinctions and useful backward sensitivities. Initialization sets the starting scale; normalization changes the function and sometimes its state; residual connections add routes; regularization changes the objective, stochastic function, or selection procedure. These mechanisms interact, but they are not synonyms for “make training work.”

<a id="initialization"></a>
### 3.1 Initialization and signal propagation

**Definition.** Initialization specifies the parameter distribution before learning. Define a signal's mean $\mu=E[H]$, second moment $q=E[H^2]$, and centered variance $v=q-\mu^2$. State the averaging space: a distribution over initial weights differs from the empirical distribution of examples through one fixed network. Fan-in $n$ is the number of incoming coordinates for one neuron; fan-out $m$ counts outgoing neurons reached by one input coordinate.

**Why it exists / intuition.** If each stage repeatedly shrinks the signal, early features may barely affect the loss. If each stage amplifies it, intermediate values or gradients can become huge. Random unequal weights also prevent identical hidden units from remaining locked together under identical updates. The figure separately shows activation variance, activation second moment, and the variance of an output-probe gradient. These quantities answer different questions.

![Twenty-layer signal propagation for small, Xavier, He, and large Gaussian scales. Plot values below 1e-38 are displayed at that floor; raw values remain in JSON.](figures/nn/nn1_initialization.png)

**Derivation.** Suppose $Z_j=\sum_{i=1}^nW_{ji}H_i$, weights are independent and centered with variance $v_W$, and they are independent of the incoming vector. Expanding $E[Z_j^2]$ gives diagonal terms $\sum_iE[W_{ji}^2]E[H_i^2]$ and cross terms $E[W_{ji}W_{jk}]E[H_iH_k]$. The cross terms vanish for $i\ne k$ because the weights are independent and centered. Equal input second moments therefore give

$$E[Z_j^2]=nv_Wq.$$

The input coordinates need not themselves be independent for that particular averaged-weight calculation. For a fixed realized weight row, however, input covariances can matter. Do not silently move between the two probability spaces.

If $Z$ has a symmetric law, $E[\operatorname{ReLU}(Z)^2]=E[Z^2]/2$. Thus the approximate layerwise initialization recursion is $q_{l+1}=n_lv_{W,l}q_l/2$. **He fan-in initialization** sets $v_W=2/n$ to preserve this modeled second moment. For leaky ReLU with negative slope $\alpha$, the retained factor is $(1+\alpha^2)/2$, yielding $v_W=2/[n(1+\alpha^2)]$. This is a second-moment calculation; ReLU has a positive mean, so it is not the assertion that its centered output variance equals its preactivation variance.

For a linear or locally unit-slope centered activation, forward coordinate preservation suggests $nv_W=1$. An independent output gradient probe yields backward coordinate factor $mv_W$, suggesting $mv_W=1$. When widths differ, both requirements cannot hold simultaneously. **Xavier initialization** uses the compromise $v_W=2/(n+m)$. A uniform variable on $[-a,a]$ has variance $a^2/3$, so its corresponding bound is $a=\sqrt{6/(n+m)}$. These derivations and their assumptions are discussed in [Glorot/Bengio](../paper/explainers/glorot_bengio_init_web.md) and [He et al.](../paper/explainers/he_kaiming_init_1502.01852.md). Backward independence is an approximation for nonlinear networks because gradients and weights can be dependent.

**Worked example by hand.** At equal width four, Xavier variance is $1/4$ and He variance $1/2$. The ReLU second-moment gains are respectively $1/2$ and one. For the symmetric finite values $(-2,-1,1,2)$, the input second moment is $2.5$, the ReLU second moment $1.25$, and its centered variance $0.6875$. The difference is the square of its nonzero mean.

**In code.**

```python
import torch
fan = torch.tensor(4.)  # scalar
for name, variance in [('Xavier', 1/fan), ('He', 2/fan)]:
    gain = fan*variance/2  # scalar, symmetric ReLU second-moment gain
    print(name, variance.item(), gain.item())
z = torch.tensor([-2., -1., 1., 2.])  # (4,), symmetric finite law
h = z.relu()  # (4,)
print(z.square().mean().item(), h.square().mean().item(), h.var(unbiased=False).item())
```

**[run on the Spark]**

```text
Xavier 0.25 0.5
He 0.5 1.0
2.5 1.25 0.6875
```

**Measured.** The experiment uses 512 random input rows, width 128, 20 ReLU layers, zero biases, seed zero, and one Gaussian terminal probe with scalar objective $\Psi=\sum H_{20}\odot Q$. This is an initialization diagnostic; there are no labels or updates. All initializer families use the same underlying random draws, scaled differently. Gradients below are $\partial\Psi/\partial H_l$, not weight gradients.

| Gaussian initializer | Last activation variance | Last second moment | First activation-gradient variance |
|---|---:|---:|---:|
| Standard deviation 0.01 | $5.60519\times10^{-45}$ | $8.40779\times10^{-45}$ | $1.75723\times10^{-42}$ |
| Xavier, variance $1/128$ | $4.51211\times10^{-7}$ | $5.91570\times10^{-7}$ | $1.61400\times10^{-6}$ |
| He, variance $2/128$ | 0.473130 | 0.620306 | 0.846227 |
| Standard deviation 0.3 | $7.64593\times10^{14}$ | $1.00244\times10^{15}$ | $2.37411\times10^{14}$ |

**[run on the Spark]** He stays within a useful scale range for this sample; it does not produce exactly constant variance. The smallest values are near float32 underflow, so their precise relative magnitudes are not trustworthy measures of real-number decay. The plot explicitly floors displayed values at $10^{-38}$; the JSON retains the observed subnormal values. A log-floor plateau is not preserved signal.

**Common mistakes.** Passing a variance as a normal sampler's standard deviation squares the intended scale. Xavier is not a universal ReLU prescription. A healthy pooled variance can reflect offsets between units rather than distinctions across examples. A single terminal probe does not characterize all Jacobian directions or a real classification gradient.

**Where you will use this.** [Chapter 18 §18.8](18_optimization_deep_dive.md#188-initialization-in-depth-block-g) transfers initialization to Transformer projections. Adapted from [NN08](../prereq/research/neural_networks/08_initialization_and_signal_propagation.md) and [document 05](../prereq/documents/05_initialization/TUTORIAL.md); those sources go deeper into probability spaces, within-unit variation, singular values, symmetry, and counterexamples to simplistic variance arguments.

**Exercises.**

1. ★ Recompute the finite four-point example's mean, second moment, and variance after ReLU.
2. ★★ Derive the leaky-ReLU second-moment factor by splitting a symmetric distribution into its positive and negative halves.
3. ★★ Prove that scalar weight variance cannot preserve both forward and backward coordinate variances when fan-in and fan-out differ under the stated model.
4. ★★★ Explain how activation variance can remain nonzero when every unit is constant across examples. Propose the additional statistic to measure.

<details><summary>Full solutions</summary>

1. Outputs are $(0,0,1,2)$. Their mean is $3/4$ and second moment $5/4$; subtracting $9/16$ gives $11/16=0.6875$.
2. Symmetry assigns equal squared mass to positive and negative halves. The positive half is unchanged; the negative half is multiplied by $\alpha^2$. Summing gives $(1+\alpha^2)E[Z^2]/2$.
3. The two requirements are $nv_W=1$ and $mv_W=1$. Positive $v_W$ then implies $n=m$. For unequal widths, a compromise necessarily changes at least one gain.
4. Different units can have different constant offsets. Pooled variance includes variance of unit means. Measure variance across examples separately for each unit, then average those variances. The exact decomposition is pooled variance equals average within-unit variance plus variance of unit means.

</details>

<a id="normalization"></a>
### 3.2 Normalization: groups, backward paths, and state

**Definition.** For a group $x\in\mathbb R^n$, define $\mu=n^{-1}\sum_ix_i$, centered vector $c=x-\mu\mathbf1$, variance $v=n^{-1}\sum_ic_i^2$, scale $s=\sqrt{v+\epsilon}$ with $\epsilon>0$, and normalized values $\hat x=c/s$. An affine normalization returns $y=\gamma\odot\hat x+\beta$. The group and parameter-sharing axes are part of the definition.

**BatchNorm** on $(B,D)$ normalizes each feature over the batch axis. **LayerNorm** normalizes the $D$ features within each example; on $(B,T,D)$ it treats each token independently over its feature axis. **RMSNorm** divides by $r=\sqrt{n^{-1}\sum_ix_i^2+\epsilon}$ without subtracting the mean, commonly using a learned gain but no learned shift. It therefore preserves a different set of directions and invariances.

**Why it exists / intuition.** Normalization supplies a reference scale computed from a specified group. It changes sensitivities as well as magnitudes. BN makes a training example's representation depend on its companions. LN and RMSNorm avoid that particular dependence by using within-example or within-token groups. The diagram compares these groupings on the same input table.

![BatchNorm, LayerNorm, and RMSNorm produce different values on the same three-row input.](figures/nn/nn1_normalization.png)

**Derivation: the full backward pass.** Set $P=I-\mathbf1\mathbf1^\top/n$, so $c=Px$. For a differential $dx$, $dc=Pdx$ and $dv=(2/n)c^\top dx$, because $c^\top\mathbf1=0$. Differentiating the inverse scale gives

$$d\hat x=\frac1s\left[P-\frac{cc^\top}{ns^2}\right]dx.$$

Let incoming sensitivity be $g=\partial L/\partial y$ and $u=g\odot\gamma$. The normalized-core Jacobian is symmetric, giving

$$\boxed{\bar x=\frac1s\left[u-\operatorname{mean}(u)\mathbf1-\hat x\operatorname{mean}(u\odot\hat x)\right].}$$

Both means are over the normalization group. The first correction differentiates the mean; the second differentiates the variance. Detaching either statistic loses a real dependency. Shared affine gradients are $\bar\gamma=\sum g\odot\hat x$ and $\bar\beta=\sum g$ over every use of each parameter. For LN on tokens, those sums cover batch and token axes, while the input-gradient means cover only features.

For RMSNorm, the same differential without centering yields

$$\bar x=\frac{u}{r}-\frac{x}{r^3}\operatorname{mean}(u\odot x).$$

This lacks the mean-removal term. LN is exactly invariant to adding the same constant to all group coordinates; RMSNorm is not. Fixed positive epsilon makes exact positive-scale invariance only approximate for both.

**Train/eval modes [from docs and checked locally].** Training BN uses batch moments. PyTorch tracks moving mean and variance by default; `momentum=0.1` gives the new batch statistic weight $0.1$. Its forward variance uses the divisor $B$, while its running-variance update uses the unbiased divisor $B-1$. In eval mode it uses stored moments and stops updating them. With `track_running_stats=False`, BN continues using batch statistics in eval mode. These behaviors were checked against the installed implementation and [PyTorch's BatchNorm documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.modules.batchnorm.BatchNorm1d.html).

LN and RMSNorm have no running batch-statistic buffers; changing train/eval mode alone does not change their group rule. `eval()` does not disable autograd, and `no_grad()` does not switch BN or dropout to evaluation behavior. Use both for ordinary scoring. Include BN buffers in checkpoints; weights alone do not identify its eval function.

**Worked example by hand.** For $x=(1,3)$, $\mu=2$, $v=1$, and $\epsilon=3$, $s=2$ and $\hat x=(-1/2,1/2)$. With $\gamma=(2,-1)$, $\beta=(1,3)$, output is $(0,5/2)$. For incoming $g=(3,4)$, $u=(6,-4)$, mean $u=1$, and mean $u\odot\hat x=-5/2$. Substitution gives $\bar x=(15/8,-15/8)$.

**In code.**

```python
import torch
x = torch.tensor([1., 3.], dtype=torch.float64, requires_grad=True)  # (2,)
h = (x-x.mean())/(x.var(unbiased=False)+3).sqrt()  # (2,)
y = h*torch.tensor([2., -1.])+torch.tensor([1., 3.])  # (2,)
g, = torch.autograd.grad((y*torch.tensor([3., 4.])).sum(), x)
print(h.tolist(), y.tolist(), g.tolist())
```

**[run on the Spark]**

```text
[-0.5, 0.5] [0.0, 2.5] [1.875, -1.875]
```

**Measured.** Change one companion row from $(5,7)$ to $(50,70)$ while retaining the first row $(1,3)$ and third row $(2,8)$. The maximum change in the first row's output is:

| Normalizer and mode | First-row change |
|---|---:|
| BN using current batch | 0.601173 |
| LN | 0 |
| RMSNorm | 0 |
| BN eval with fixed stored moments | 0 |

**[run on the Spark]** A separate double-precision BN backward fixture agrees with autograd to $1.94289\times10^{-16}$ maximum absolute error. After one two-row training call with rows $(1,3),(5,7)$, running means are approximately $(0.3,0.5)$ and running variances $(1.7,1.7)$. The stored starting variance was one; the batch unbiased variance was eight, so the update is $0.9\cdot1+0.1\cdot8$.

**Why Transformers usually use LN or RMSNorm.** Variable-length sequences, padding, and small generation batches make batch-dependent statistics awkward. Pooling across time can also introduce future-token dependence in a causal model if implemented without care. Per-token LN avoids those batch/time statistics. This is a design rationale supported by the measured local dependence, not a theorem that BN can never work in a Transformer. The original [LayerNorm paper](../paper/explainers/ba_layer_normalization_1607.06450.md) and [RMSNorm paper](../paper/explainers/zhang_sennrich_rmsnorm_1910.07467.md) specify their respective approaches; [BatchNorm's paper](https://arxiv.org/abs/1502.03167) is **[from docs]**, as no local explainer was present.

**Common mistakes.** Normalization is not whitening: correlations can remain. The normalized core variance is $v/(v+\epsilon)$, not exactly one. A constant group has zero output but generally nonzero derivative for nonuniform perturbations. A singleton centered group loses all input information, and PyTorch training BN rejects a single value per channel.

**Where you will use this.** [Chapter 15 §15.5](15_backprop_by_hand.md#155-layernorm-the-full-gradient) derives LN inside the Transformer. [Chapter 19](19_build_a_modern_gpt.md) implements RMSNorm. Adapted from [NN11](../prereq/research/neural_networks/11_normalization_and_state.md), which goes deeper on epsilon units, null directions, constant groups, and complete state.

**Exercises.**

1. ★ Recompute every intermediate in the two-entry hand example.
2. ★★ Derive the boxed backward equation and identify its two statistical paths.
3. ★★ Prove LN's shift invariance and explain the resulting Jacobian null direction.
4. ★★★ Derive RMSNorm's reverse rule and give a reason its train/eval behavior differs from stateful BN.

<details><summary>Full solutions</summary>

1. Center to $(-1,1)$, divide by two, apply gain and shift, then multiply the incoming gradient by gain. The two mean corrections give input sensitivities $1.875,-1.875$.
2. Differentiate centering with $P$, then the variance and square root. Contract the resulting symmetric core Jacobian with $u$. Replacing $c/s$ by $\hat x$ yields the boxed expression. The subtracted mean removes the common-shift component; the final term accounts for the data-dependent denominator.
3. Adding $a\mathbf1$ increases the mean by $a$, leaving centered values and variance unchanged. Differentiating this identity along $\mathbf1$ gives $J\mathbf1=0$. A learned affine transform after normalization preserves this input null direction.
4. Differentiating $x/r$ gives $dx/r-x\,dr/r^2$, and $dr=\operatorname{mean}(x\odot dx)/r$. Collecting coefficients yields the displayed RMS rule. RMSNorm computes current within-row quantities without moving batch estimates, so it has no BN-style train/eval switch in statistics.

</details>

<a id="residual"></a>
### 3.3 Residual connections: a direct route and ordered path sums

**Definition.** An identity residual block is $y=x+\alpha F_\theta(x)$, where input and output have the same shape and $\alpha$ is a fixed branch scale. A learned shortcut instead uses $Px+\alpha F_\theta(x)$, with a matrix $P$ mapping compatible coordinates. A learned projection is not automatically orthogonal or length-preserving.

**Why it exists / intuition.** A plain layer replaces the current representation. A residual branch adds a change while retaining a direct route from input to output. The direct route contributes an identity derivative. The complete derivative still includes the branch and can amplify, rotate, or cancel the incoming signal. The training figure retains both plain and residual outcomes rather than assuming the residual version must win.

![Thirty hidden affine layers with He initialization, with and without scaled residual branches, all seeds retained.](figures/nn/nn1_residual.png)

**Derivation.** Differentiate the block:

$$J_y=I+\alpha J_F,\qquad \bar x=\bar y+\alpha J_F^\top\bar y,\qquad
\bar\theta=\alpha(\partial F/\partial\theta)^\top\bar y.$$

For two blocks, $(I+A_2)(I+A_1)=I+A_1+A_2+A_2A_1$, where $A_l=\alpha_lJ_{F_l}$ at the actual intermediate input. For $L$ blocks, distributivity produces $2^L$ ordered symbolic path terms. Inductively, multiplying each old term by $I+A_{L+1}$ creates one skip extension and one branch extension. Matrix order stays fixed. These are local derivative paths, not independently trained models whose predictions are averaged.

The “gradient highway” has a precise limit. If $F(x)=-x$ and $\alpha=1$, the total Jacobian is zero. If $|\alpha|\|J_F\|_2<1$, the reverse triangle inequality instead gives $\|(I+\alpha J_F)v\|\ge(1-|\alpha|\|J_F\|_2)\|v\|$, a positive local lower stretch bound. Repeated bounds can still deteriorate with depth. Existence of a direct path is useful structure, not a universal convergence theorem.

**Worked example by hand.** For $x=2$ and $F(x)=0.1x$, output is $2.2$ and derivative $1.1$. With $F(x)=-x$, both output and derivative are zero. For shear matrices $A_1=\left[\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right]$ and $A_2=\left[\begin{smallmatrix}0&0\\1&0\end{smallmatrix}\right]$, the composed residual Jacobian is $\left[\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right]$. Reversing the order changes the diagonal entries.

**In code.**

```python
import torch
x = torch.tensor(2., requires_grad=True)  # scalar
for scale in (.1, -1.):
    y = x + scale*x  # scalar, identity plus branch
    g, = torch.autograd.grad(y, x)
    print(round(y.item(), 6), round(g.item(), 6))
a = torch.tensor([[0., 1.], [0., 0.]])  # (2,2)
b = torch.tensor([[0., 0.], [1., 0.]])  # (2,2)
print(((torch.eye(2)+b)@(torch.eye(2)+a)).tolist())
```

**[run on the Spark]**

```text
2.2 1.1
0.0 0.0
[[1.0, 1.0], [1.0, 2.0]]
```

**Measured.** Both architectures use a width-32 stem, 29 width-32 hidden branches, and a linear classifier: 30 hidden affine maps. Hidden weights use He normal initialization; biases start at zero. The residual version uses $h\leftarrow h+\operatorname{ReLU}(Wh+b)/\sqrt{29}$, while the plain version replaces $h$ with the branch. The output head uses the same default initialization. Data match §1.5; Adam uses rate $0.001$ for 250 updates. This tests a scaled-residual design against a plain design; the scaling is part of the intervention.

| Design | Seed | Final training CE | Validation accuracy |
|---|---:|---:|---:|
| Plain | 0 | 0.00002 | 99.707% |
| Plain | 1 | 0.00003 | 99.902% |
| Plain | 2 | 0.00001 | 99.805% |
| Residual | 0 | 0.01546 | 99.756% |
| Residual | 1 | 0.01239 | 99.780% |
| Residual | 2 | 0.02417 | 99.731% |

**[run on the Spark]** Both designs trained, and the plain design achieved lower training loss here. The result refutes the simplistic claim that residual connections are necessary for this task at this depth. It does not refute ResNet's published evidence on different architectures and tasks. It also does not isolate He initialization as the sole reason the plain network succeeds relative to §1.5: width, depth, rate, and budget differ too.

So the question this section answered was whether residual connections are *necessary* here, and the two-arm table answers no. The question it leaves is whether initialization alone explains §1.5's failure. That needs a paired comparison in which initialization is the only difference, which is this part's 🔬 experiment.

**Common mistakes.** Adding a post-sum activation changes the identity path's derivative. Pre-LN has Jacobian $I+J_FJ_N$, while post-LN has $J_N(I+J_F)$ at different evaluation points. They are different functions. More paths do not guarantee constructive addition. Residual branch scale and layer count belong in the experiment record.

**Where you will use this.** [Chapter 15 §15.8](15_backprop_by_hand.md#158-multi-head-splitmerge-residual-connections-one-block) carries these paths through attention. The [ResNet explainer](../paper/explainers/he_resnet_1512.03385.md) supplies the paper context. Adapted from [NN12](../prereq/research/neural_networks/12_residual_connections_and_path_sums.md), which is deeper on noncommuting products, singular-value bounds, projection derivatives, and fixed dropout masks.

**Exercises.**

1. ★ Recompute the two scalar residual examples.
2. ★★ Prove the path-sum expansion by induction without commuting matrices.
3. ★★ Derive the reverse rule for a learned shortcut $Px$ and its parameter gradient.
4. ★★★ Explain why the two depth experiments do not establish a causal estimate of initialization's effect.

<details><summary>Full solutions</summary>

1. Add $0.2$ to two for the first output; the derivative is $1+0.1$. In the second, the branch cancels the identity exactly, yielding zero value and zero derivative.
2. Start with one block's two terms. Left-multiplying by the next $I+A$ copies each term once and adds $A$ times that term. This doubles the count while preserving composition order, establishing the formula recursively.
3. Input adjoint is $P^\top\bar y+\alpha J_F^\top\bar y$. The coefficient of each $dP_{ij}$ is $\bar y_i x_j$, so $\bar P=\bar yx^\top$, summed over batch uses. A fixed identity has no trainable shortcut gradient.
4. The experiments change multiple factors together. To isolate initialization, pair architectures with identical width, depth, data, optimizer, rate, budget, and matched random draws, changing only the scale rule. The present comparison is informative but not that intervention.

</details>

<a id="regularization"></a>
### 3.4 Regularization: objectives, noise, and stopping

**Definition.** Regularization modifies a learning procedure to favor some solutions or reduce sensitivity to a limited training sample. Here we distinguish a parameter penalty, decoupled weight decay, stochastic dropout, data augmentation, label smoothing, and early stopping. They act on different objects. None guarantees better held-out performance for every dataset or training budget.

**Why it exists / intuition.** Fitting observed examples leaves many possible behaviors elsewhere. Regularization introduces preferences about which behavior to choose. The preference must suit the task: translating a digit slightly can preserve its label, while arbitrarily rotating a digit may not. The figure records validation cross-entropy for our actual small-data MNIST comparison, including a method that hurt under the chosen budget.

![Validation cross-entropy for the MNIST regularization variants, including the stopping trajectory.](figures/nn/nn1_regularization.png)

**Derivation: L2 versus weight decay.** An L2 penalty $R(\theta)=\lambda\|\theta\|^2/2$ contributes gradient $\lambda\theta$. With plain SGD and data gradient $g$, the update is $\theta^+=\theta-\eta(g+\lambda\theta)=(1-\eta\lambda)\theta-\eta g$. Thus old-parameter multiplicative decay and this penalty coincide for plain SGD under matching coefficient and update conventions.

Adam changes the situation. It forms moving first and second raw moments from its supplied gradient: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, with bias-corrected $\hat m_t,\hat v_t$. Coupled L2 inserts $g_t+\lambda\theta$ into both moments. AdamW instead uses the data gradient in the moments and separately applies

$$\theta^+=(1-\eta\lambda)\theta-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

In general these are different parameter and moment trajectories. Even with a fixed diagonal preconditioner, a coupled penalty becomes coordinate-dependent shrinkage, while scalar decoupled decay does not. The [AdamW explainer](../paper/explainers/loshchilov_hutter_adamw_1711.05101.md) and [Chapter 18 §18.3](18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c) develop the optimizer details. Our small MNIST study decays all model parameters, including biases; this explicit teaching convention differs from recipes that exclude biases and normalization gains.

**Derivation: dropout.** Let retention probability be $q\in(0,1]$, mask $M\sim\operatorname{Bernoulli}(q)$, and $\tilde h=Mh/q$. Conditional on fixed $h$, $E[\tilde h]=h$, $E[\tilde h^2]=h^2/q$, and $\operatorname{Var}(\tilde h)=h^2(1-q)/q$. This is inverted dropout: train-time kept values are scaled, and eval mode uses the identity. Reverse mode must reuse the forward mask: $\bar h=(M/q)\bar{\tilde h}$.

With $k$ independently masked units there are $2^k$ possible masks for $0<q<1$. The resulting subnetworks share parameters; they are not independently fitted ensemble members. Deterministic evaluation is not generally the exact average nonlinear prediction, because $E[f(\tilde h)]\ne f(E[\tilde h])$. The [Dropout explainer](../paper/explainers/srivastava_dropout_web.md) provides the paper's ensemble interpretation and its limits.

**Other mechanisms.** Data augmentation minimizes a loss also averaged over a declared random transformation $T$: $E_T\ell(f_\theta(Tx),y)$. Its label-preservation assumption is task-specific. Label smoothing replaces one-hot $y$ by $y'=(1-\varepsilon)y+\varepsilon\mathbf1/C$. The logit gradient becomes $p-y'$. This discourages the one-hot objective's drive toward arbitrarily extreme confident logits on separable examples, but it changes the target and can affect calibration and unsmoothed CE differently. See the [label-smoothing explainer](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md).

Early stopping uses validation observations to determine a stopping time and select a checkpoint. Our rule checks unsmoothed validation CE after every epoch, keeps the earliest strict minimum, and stops after three consecutive nonimproving checks, with maximum 60 epochs. The selected predictor and terminal training state are different objects. Restoring the best weights while keeping the terminal optimizer moments is not exact continuation of either saved training state.

**Worked example by hand.** With $h=2,q=1/2$, dropout outputs zero or four equally often, so mean is two and variance four. With zero initial Adam moments, parameters $(1,2)$, zero data gradient, rate $0.01$, and coefficient $0.1$, coupled Adam makes approximately equal-sized first moves because its adaptive denominator scales the penalty gradient. AdamW instead multiplies each parameter by $0.999$. The code computes both. A three-class target for class one with smoothing $0.1$ becomes approximately $(0.0333333,0.9333333,0.0333333)$.

**In code.**

```python
import torch
x = torch.tensor([0., 4.])  # (2,), equiprobable dropout outcomes for h=2
print(x.mean().item(), x.var(unbiased=False).item())
a = torch.nn.Parameter(torch.tensor([1., 2.]))  # (2,)
b = torch.nn.Parameter(a.detach().clone())  # (2,)
oa = torch.optim.Adam([a], lr=.01, weight_decay=.1)
ob = torch.optim.AdamW([b], lr=.01, weight_decay=.1)
a.grad = torch.zeros_like(a); b.grad = torch.zeros_like(b)
oa.step(); ob.step()
print(a.detach().tolist(), b.detach().tolist())
print((.9*torch.tensor([0.,1.,0.])+.1/3).tolist())  # (3,), smooth target
```

**[run on the Spark]**

```text
2.0 4.0
[0.9900000095367432, 1.9900000095367432] [0.9990000128746033, 1.9980000257492065]
[0.03333333507180214, 0.9333333373069763, 0.03333333507180214]
```

**Measured.** Each variant trains a $784\to128\to64\to10$ ReLU MLP on the same 3,000 MNIST training rows. Validation contains 5,000 disjoint rows. Seed zero, batch size 256, and base rate $0.001$ are fixed. The first five rows use 16 epochs; early stopping has its separately declared maximum and patience. Decay uses $0.01$; dropout drops $0.3$ after each hidden activation; smoothing uses $0.1$. Augmentation applies one sampled integer translation per batch, at most two pixels per axis, filling exposed pixels with zero instead of wrapping them.

| Procedure | Scored epoch | Training accuracy | Validation accuracy | Validation CE |
|---|---:|---:|---:|---:|
| Baseline, final | 16 | 96.533% | 89.980% | 0.349118 |
| AdamW decay, final | 16 | 96.467% | 90.000% | 0.349320 |
| Dropout, final | 16 | 95.367% | 90.080% | 0.337969 |
| Translation augmentation, final | 16 | 88.967% | 86.920% | 0.477515 |
| Label smoothing, final | 16 | 96.900% | 90.900% | 0.405486 |
| Early stopping, selected | 18 | 97.200% | 90.180% | 0.347070 |

**[run on the Spark]** Early stopping terminated at epoch 21 and restored the epoch-18 predictor for its selected-row report. Its larger allowed budget prevents treating it as an equal-compute comparison with the first five rows. Every displayed CE is unsmoothed, measured in eval mode on original unaugmented images; the training objectives can differ from this reporting metric. Smoothing improved validation accuracy here while worsening CE. Augmentation underfit at this budget. One seed and small differences do not justify a general method ranking. No test data were used in this comparison.

**Common mistakes.** Drop probability and retention probability are complements. Expected activation preservation does not mean expected nonlinear prediction preservation. `.eval()` must disable dropout when comparing deterministic scores. Validation-selected results are development evidence; do not rename them untouched test results. Do not tune augmentation intensity on the capstone's test score.

**Where you will use this.** [Chapter 18 §18.7](18_optimization_deep_dive.md#187-weight-decay-and-regularization-block-f) and [Chapter 19](19_build_a_modern_gpt.md) combine these mechanisms in training. [Chapter 26 §26.7](26_beyond_text.md#267-little-data-the-inductive-bias-story-measured) revisits data and image-model biases. Adapted from [NN10](../prereq/research/neural_networks/10_regularization_dropout_and_stopping.md), whose exact mask laws, optimizer-state examples, and stopping-policy counterexamples are deeper than this survey.

**Exercises.**

1. ★ Enumerate the dropout outcomes and derive the worked mean and variance.
2. ★★ Prove SGD's L2/decay equality and explain exactly why the Adam analogue fails.
3. ★★ Derive $p-y'$ for smoothed targets and check its coordinate sum.
4. ★★★ Explain why the selected and terminal early-stopping states must not be mixed for resume.

<details><summary>Full solutions</summary>

1. The two outcomes are zero and four with probability one half each. Their weighted mean is two; the average squared deviation from two is four.
2. Distribute the SGD subtraction to get $(1-\eta\lambda)\theta-\eta g$. Adam's moments and denominators depend on the penalty-augmented gradient in the coupled version. Decoupled decay bypasses those moments, so the algebra cannot be factored into the same transition.
3. Smoothing preserves total target mass one. The log-sum-exp derivative is still $p$, while the target dot product differentiates to $y'$. Their difference sums to zero.
4. Parameters, optimizer moments, step count, data permutation, scheduler, RNG state, and any normalization buffers describe one common point in a trajectory. Best-epoch weights combined with later moments describe a new, unrecorded algorithmic state. For inference only, the selected weights and inference-relevant buffers suffice.

</details>

<a id="landscape"></a>
### 3.5 Optimization landscapes, curvature, and loss curves

**Definition.** The optimization landscape is the scalar function $L(\theta)$ over parameter space. Its gradient gives first-order sensitivity; its Hessian $H_{ij}=\partial^2L/(\partial\theta_i\partial\theta_j)$ gives local curvature when these derivatives exist. A stationary point has zero gradient. A saddle has directions of increasing and decreasing loss, so stationarity alone does not establish a local minimum.

**Why it exists / intuition.** A step suitable for a gently curved direction can overshoot a sharply curved one. A single rate must accommodate both unless the update changes directional scaling. This makes an elongated bowl a useful diagnostic example. Real neural networks add nonconvexity, changing curvature, stochastic gradients, and ReLU kinks; the toy isolates one mechanism rather than reproducing all of them.

![Learning-rate sensitivity on an anisotropic quadratic and contours of a saddle.](figures/nn/nn1_landscape.png)

**Derivation.** For a positive-definite quadratic $L(\theta)=\theta^\top H\theta/2$, gradient descent gives $\theta^+=(I-\eta H)\theta$. In an eigenvector direction of eigenvalue $\lambda$, the coordinate is multiplied by $1-\eta\lambda$. Convergence requires $|1-\eta\lambda|<1$ for every direction, hence $0<\eta<2/\lambda_{\max}$. Negative factors cause sign alternation; magnitude above one causes growth. A zero eigenvalue requires separate treatment, and a negative eigenvalue violates the positive-definite-bowl assumptions.

The saddle $L(x,y)=x^2-y^2$ has gradient $(2x,-2y)$ and Hessian diagonal $(2,-2)$. Its origin has zero gradient but moving along $y$ lowers the loss. Exact deterministic descent initialized at the origin remains there; saying “gradient descent always escapes saddles” without qualifications is false.

**Worked example by hand.** For $H=\operatorname{diag}(1,10)$ and $\theta=(1,1)$, rate $0.05$ gives $(0.95,0.5)$. Rate $0.21$ gives $(0.79,-1.1)$: the second coordinate reverses sign and grows. The stability threshold is $0.2$, derived from the largest eigenvalue rather than guessed from the plot.

**In code.**

```python
import torch
x = torch.tensor([1., 1.], dtype=torch.float64)  # (2,)
hessian = torch.diag(torch.tensor([1., 10.], dtype=torch.float64))  # (2,2)
for lr in (.05, .21):
    after = x-lr*(hessian@x)  # (2,)
    print(lr, after.tolist())
print(torch.linalg.eigvalsh(torch.diag(torch.tensor([2., -2.]))).tolist())
```

**[run on the Spark]**

```text
0.05 [0.95, 0.5]
0.21 [0.79, -1.1]
[-2.0, 2.0]
```

**Measured.** Fifty updates from the same starting point give:

| Rate | Final quadratic loss |
|---:|---:|
| 0.001 | 2.282558 |
| 0.05 | 0.00296026 |
| 0.19 | 0.000132807 |
| 0.21 | 68903.061699 |

**[run on the Spark]** The smallest rate makes slow progress within the budget. The unstable rate diverges despite initially correct gradients. This is an exact smooth toy evaluated in float64; the formula's assumptions do not establish a safe fixed rate for a changing neural-network Hessian.

| Observed curve shape | Candidate explanations | Discriminating next check |
|---|---|---|
| Flat near chance | Broken update, symmetry, vanishing gradients, difficult task | Inspect parameter changes and layer gradients; overfit one batch |
| Smooth but slow decrease | Small rate, poor conditioning, insufficient capacity | Fixed-budget rate comparison and a capacity control |
| Repeated spikes | High rate, difficult batches, numerical problems | Record offending batch, gradient norm, and finite values |
| Training improves while validation worsens | Overfitting or split mismatch | Inspect per-class examples and training-only preprocessing |
| Sudden nonfinite loss | Overflow, invalid input, unstable update | Locate the first nonfinite tensor before applying a remedy |
| Both losses remain high | Underfitting, label noise, wrong objective | Data inspection and an easier memorization task |

These are hypotheses, not diagnoses from curve shape alone. A loss plot cannot identify a bug's source without an intervention or additional measurement.

**Common mistakes.** Small gradient does not imply low loss. Large curvature is coordinate-dependent, and a local Hessian changes during training. Different objectives can have different scales, so comparing raw loss magnitudes across tasks is usually meaningless. Gradient clipping changes the update and can conceal a problem if used before identifying it.

**Where you will use this.** [Chapter 18 §18.2](18_optimization_deep_dive.md) expands optimizer comparisons; [§18.10](18_optimization_deep_dive.md#1810-reading-loss-curves-and-what-to-do-when-training-diverges) provides debugging practice. [Adam](../paper/explainers/kingma_adam_1412.6980.md) addresses gradient scaling and state, not a blanket guarantee against divergence. For later statistical behavior, keep [double descent](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) distinct from this local curvature story.

**Exercises.**

1. ★ Recompute the two one-step quadratic updates.
2. ★★ Prove the learning-rate stability interval using the eigenbasis.
3. ★★ Show why the saddle origin is stationary but not a local minimum.
4. ★★★ A training loss is flat. Propose two incompatible explanations and one controlled test that separates them.

<details><summary>Full solutions</summary>

1. The gradient is $(1,10)$. Subtracting $0.05$ times it yields $(0.95,0.5)$; subtracting $0.21$ times it yields $(0.79,-1.1)$.
2. A symmetric positive-definite Hessian has an orthonormal eigenbasis with positive eigenvalues. Each coefficient follows a scalar geometric recurrence with ratio $1-\eta\lambda$. All ratios have magnitude below one exactly when the rate lies below $2/\lambda_{\max}$ and above zero.
3. Both first derivatives vanish at zero. Along the $x$ axis the loss increases quadratically, while along the $y$ axis it decreases quadratically. Arbitrarily nearby points therefore have lower loss, excluding a local minimum.
4. The optimizer may not be updating parameters, or the network may be updating but unable to fit the task. Save a parameter before and after a step and inspect a verified nonzero gradient. No change indicates update plumbing; a genuine change then motivates a tiny-batch capacity and optimization test. This separates one failure mode, not all possible ones.

</details>

<a id="practice"></a>
## 4. Practice: constructing evidence

> **Mental model.** Build trust one dependency at a time. A successful large run is hard to debug retrospectively. A small example with known values, a gradient audit, a memorized batch, a validation curve, and a final held-out score form a chain in which each link has a specific meaning.

<a id="recipe"></a>
### 4.1 The full training recipe

**Definition.** A training recipe specifies data roles, preprocessing, architecture, initialization, objective, update rule, schedule, evaluation mode, selection criterion, and stopping budget. A random seed alone does not define it. An overfit-one-batch test asks whether the complete training path can memorize a tiny fixed sample. A learning-rate range test raises the rate along a short diagnostic trajectory to reveal useful and unstable regimes; its selected rate is a development choice.

**Why it exists / intuition.** Complex training can fail silently. A model may appear to learn despite a wrong denominator, data leak, or inconsistent mode. Start with questions whose answers are easy to inspect. The range-test figure shows a trajectory on one batch; it is not a validation estimate of the best general-purpose rate.

![One-batch learning-rate range test; the trajectory is discarded after diagnosis.](figures/nn/nn1_recipe.png)

**Checklist [from docs, adapted].** [Karpathy's training recipe](https://karpathy.github.io/2019/04/25/recipe/) motivates this sequence: inspect examples, labels, ranges, and splits; establish a simple baseline; verify initial loss and tensor dependencies; overfit a small batch; increase capacity only after plumbing works; introduce regularization; tune using validation; then freeze the procedure and evaluate held-out data. These are process recommendations, not convergence theorems. The implementation details below are our local protocol.

**Derivation.** Uniform logits give $p_j=1/C$, hence one-hot cross-entropy $-\log(1/C)=\log C$. This is a baseline only for equal logits: an arbitrary randomly initialized classifier need not start at exactly that value. For an example-independent MLP, output row zero depends only on input row zero. Its derivative with respect to every other input row is zero. This gives a useful structural test for accidental batch mixing; training BN intentionally violates the premise.

**Worked example by hand.** A zero-logit classifier with ten classes has baseline loss $\log10$. For a linear layer with weights $(1,1)$ and rows $(1,2),(3,4)$, the first output is three. Its input gradient has rows $(1,1)$ and $(0,0)$, because the second example is not used by that output.

**In code.**

```python
import torch
from torch.nn import functional as F
z = torch.zeros(4, 10)  # (B=4,C=10), uniform-probability baseline
print(round(F.cross_entropy(z, torch.tensor([0, 1, 2, 3])).item(), 6))
model = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad(): model.weight.fill_(1.)
x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)  # (2,2)
g, = torch.autograd.grad(model(x)[0].sum(), x)  # (2,2)
print(g.tolist())
```

**[run on the Spark]**

```text
2.302585
[[1.0, 1.0], [0.0, 0.0]]
```

**Measured.** The one-batch test uses 64 training images, architecture $784\to128\to64\to10$, no dropout, Adam rate $0.003$, and 200 updates. The CE falls from $2.29917097$ to $0.0000214979$, and batch accuracy rises from $12.5\%$ to $100\%$. **[run on the Spark]** This establishes memorization of this batch by the implementation; it does not establish generalization or exhaustive correctness.

A fresh model and optimizer then run 100 rates spaced geometrically from $10^{-5}$ to one, using that same batch. The minimum observed pre-update loss is $2.79397\times10^{-8}$ at rate $0.196304$. Do **not** promote that rate to the MNIST training recipe: the network already memorized much of the batch as the rate increased, so rate and training time are confounded. Read the onset of rapid decrease and instability as diagnostic clues, then verify candidate rates with separate fixed-rate runs and validation. Our capstone rate was fixed at $0.001$ independently of this range minimum.

**Common mistakes.** Reusing the range-test optimizer state contaminates a fresh experiment. Data augmentation and dropout can obscure an initial memorization check. A tiny-batch pass can coexist with a wrong data split. A decreasing loss does not prove a custom backward pass is correct. Record failures rather than adding multiple fixes simultaneously.

**Where you will use this.** [Chapter 19's training lab](19_build_a_modern_gpt.md) and [Chapter 18 §18.10](18_optimization_deep_dive.md#1810-reading-loss-curves-and-what-to-do-when-training-diverges) expand the loop. Imported [NN03](../prereq/research/neural_networks/03_building_testing_and_training.md) is deeper on layout, full state, and exact continuation; [NN07](../prereq/research/neural_networks/07_minibatches_and_held_out_evaluation.md) is deeper on test custody and the statistical scope of held-out evidence.

**Exercises.**

1. ★ Derive the uniform-logit loss for any positive class count.
2. ★★ Explain why a dependency test must name the normalization mode.
3. ★★ Derive the geometric learning-rate schedule between endpoints $a,b$ over $N$ points.
4. ★★★ Design the next diagnostic if gradients pass but one-batch memorization fails.

<details><summary>Full solutions</summary>

1. Softmax of equal logits is uniform, so the observed class receives probability $1/C$ and loss $\log C$.
2. A plain dense model processes rows independently. Training BN computes shared batch statistics, creating deliberate cross-row derivatives. A test expecting zero cross-row derivatives would be wrong for that function, while eval BN with fixed moments restores the local independence through the normalizer.
3. Equal spacing in log rate gives $\log\eta_k=\log a+k(\log b-\log a)/(N-1)$, hence $\eta_k=a(b/a)^{k/(N-1)}$ for $k=0,\ldots,N-1$.
4. Verify labels and pairing, inspect parameter changes, disable stochastic regularization, and test a simpler model on fewer examples. Compare a small set of fixed rates from the same initial state. If an easier fixture also fails, inspect training plumbing; if it succeeds, investigate capacity, scaling, conflicting labels, or optimization on the larger batch. Preserve all changes and outcomes.

</details>

<a id="mnist"></a>
### 4.2 Capstone: an MLP beyond 98% on MNIST

**Definition.** MNIST is a digit-image classification benchmark. This lab flattens each grayscale image into a 784-coordinate vector and predicts one of ten classes with an MLP. It has no convolution, attention, pretrained weights, or test-time augmentation. The output is logits; training uses mean cross-entropy. A benchmark score is a property of a specified trained model and evaluation procedure, not a general claim about visual intelligence.

**Why it exists / intuition.** The earlier items isolate mechanisms. This lab combines data handling, optimization, regularization, mode switching, checkpoint selection, and final evaluation in a complete executable procedure. Flattening deliberately omits the spatial inductive bias that Part 2 will introduce. Inspect the example images and predictions rather than treating the final accuracy as the whole result.

Capstone training and validation curves. (not included in this public edition)

The first ten test images with their labels and frozen-model predictions, displayed after final evaluation. (not included in this public edition)

**Derivation: the evaluation denominator.** For disjoint evaluation batches with sizes $B_k$ and mean losses $L_k$, the whole-set mean is $\sum_k B_kL_k/\sum_kB_k$. This follows by expanding each batch mean and canceling $B_k$. Averaging batch means equally overweights a short final batch. Accuracy likewise divides the total correct count by the total example count. Neither expression updates parameters.

**Worked example by hand.** With two-class logit rows $(2,0),(0,2),(0,2)$ and labels $(0,1,0)$, the first two examples are correct and the third wrong. Combine the first two as one batch and the final example as another. Weighting by their sizes reproduces the mean across all three losses; an unweighted mean of the two batch means would not.

**In code.** The exact denominator fixture runs on CPU; the full lab uses the tested evaluation helper.

```python
import torch
from torch.nn import functional as F
logits = torch.tensor([[2., 0.], [0., 2.], [0., 2.]])  # (3,2)
y = torch.tensor([0, 1, 0])  # (3,)
losses = F.cross_entropy(logits, y, reduction='none')  # (3,)
weighted = (losses[:2].mean()*2+losses[2:].mean())/3
print(round(weighted.item(), 6), round(losses.mean().item(), 6))
print(round((logits.argmax(1)==y).float().mean().item(), 6))
```

**[run on the Spark]**

```text
0.793595 0.793595
0.666667
```

**Measured protocol.** `torchvision.datasets.MNIST` supplies the official training and test files under `runs/nn/data/`. The training split is shuffled once using seed 2026, then divided into 55,000 fitting rows and 5,000 validation rows. Pixel intensities are divided by 255, a fixed transformation with no fitted test statistics. Architecture is $784\to512\to256\to10$, with ReLU and dropout probability $0.1$ after each hidden activation. It has 535,818 parameters. Seed zero, batch size 256, AdamW rate $0.001$, decay $0.01$, and 12 epochs are fixed. The model is trained in float32 eager execution with tensors resident on the GB10.

After each epoch, eval-mode unsmoothed validation CE selects the earliest strict minimum. Only after that selection does the capstone loader open the test split. The checkpoint saves the selected inference weights, architecture, and epoch; it is an inference artifact, **not** a complete optimizer/RNG resume checkpoint. This distinction prevents a misleading promise about resuming training exactly.

| Quantity | Observed value |
|---|---:|
| Selected epoch | 7 |
| Test examples | 10,000 |
| Correct test predictions | 9,816 |
| Test accuracy | **98.16%** |
| Test cross-entropy | 0.0643818 |
| Training plus per-epoch train/validation scoring | 4.743 seconds |
| Full measured item body, including loading/scoring/artifacts | 5.575 seconds |

**[run on the Spark]** Timing uses a monotonic host clock and CUDA synchronization before reporting. It excludes interpreter/import startup and waiting to acquire the shared lock. The training timer excludes initial dataset loading and final test scoring; the broader item timer includes those operations. The data had already been downloaded by the initial sandbox attempt, which failed because the sandbox exposed no CUDA device. That failed attempt is retained in the report and contributes no successful GPU training claim. No timing extrapolation to another machine, precision, or model is implied.

From the repo root, reproduce with a fresh evidence tag:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1.py --item mnist --example --tag _reader
flock ~/file.transformer/.gpu.lock timeout 600 \
  env OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1.py \
  --item mnist --device cuda --tag _reader
```

Every GPU command in this part uses the shared lock. The internal reference runs were far below the requested three-minute capstone budget. The script defaults to CPU for mathematical examples and supports CPU execution of training items, but the recorded full training timings are GPU measurements. Full-size CPU capstone timing is **(unverified)**. Evidence JSON files are never silently overwritten; select a new `--tag`. Figure and checkpoint paths are regenerated, so copy a desired visualization or checkpoint within your permitted run directory before a reader rerun if you need to retain both versions.

**Common mistakes.** Repeated test-guided tuning turns the test set into development data. Evaluating in training mode leaves dropout active. Scoring only the first few test batches changes the estimate. Saving selected weights does not preserve the complete training procedure. A dense model's success here does not imply that discarding spatial structure is efficient on harder image tasks.

**Where you will use this.** [Chapter 26 §26.4](26_beyond_text.md#264-train-it-vit-vs-cnn-vs-logistic-regression) compares image architectures. The [ResNet explainer](../paper/explainers/he_resnet_1512.03385.md) prepares Part 2's spatial models; this capstone is not a reproduction of a convolutional paper. Imported [NN07](../prereq/research/neural_networks/07_minibatches_and_held_out_evaluation.md) supplies stronger machinery for sealed selection and held-out claims than this compact teaching script.

**Exercises.**

1. ★ Derive the capstone parameter count from the layer dimensions.
2. ★★ Prove the weighted evaluation-mean identity for unequal batch sizes.
3. ★★ List which saved objects would be needed to turn the inference checkpoint into an exact training-resume checkpoint.
4. ★★★ Propose a comparison with a convolutional model that separates predictive performance from compute cost and avoids using test results for model selection.

<details><summary>Full solutions</summary>

1. Add $(784\cdot512+512)+(512\cdot256+256)+(256\cdot10+10)=535818$. Dropout and ReLU add no learned parameters.
2. Substitute $L_k=B_k^{-1}\sum_{i\in k}\ell_i$. Multiplication by $B_k$ cancels the local denominator; summing over the disjoint batches counts every example exactly once. Divide by the total number of examples.
3. Save parameters, optimizer moments and counters, current epoch and minibatch cursor, shuffle state, CPU/CUDA RNG states, any scheduler or mixed-precision state, preprocessing/split identity, configuration, and normalization buffers if present. Then verify split-versus-uninterrupted continuation under the declared runtime; successful deserialization alone is insufficient.
4. Prespecify model families, training budgets, parameter counts, precision, and timing boundaries. Tune on training/validation only. Report both accuracy and measured cost, retaining unsuccessful runs. Freeze the selected models before final test evaluation. Equal epochs alone do not equalize operations or wall time.

</details>

<a id="research"></a>
### 🔬 Do: an experiment, end to end

**Research move: a paired, single-factor intervention with a pre-declared gate and a seed spread.** §1.5 found that the twenty-layer width-16 network failed for every seed, and its own warning was that the result "does not isolate" the cause. §3.3 trained a deeper plain network successfully, but it changed initialization, width, rate and budget all at once. This experiment changes exactly one thing.

**Question and hypothesis.** Is the depth-20 failure in §1.5 caused by the initialization scale? Hypothesis: PyTorch's default `Linear` initialization shrinks the signal at every ReLU layer, so after twenty layers the first layer's gradient is too small for 300 Adam updates to escape. With He initialization (normal, variance $2/\text{fan-in}$, zero bias), the same architecture, data, optimizer and budget should pass the gate.

**Prediction: write it in `work/day0/nn1/log.md` before running.** The gate is the one §1.5 declared for reader runs: final training CE below $0.1$ *and* training accuracy at least $0.95$ after 300 updates. Predict: default-initialized runs passing, out of 5: ____. He-initialized runs passing, out of 5: ____. Decision rule, declared now: the hypothesis is supported only if He passes in at least 4 of 5 seeds *and* default passes in at most 1. Also predict the order of magnitude of the first layer's gradient norm at initialization in each arm: ____ versus ____.

**Design.** Independent variable: the initializer rule, default versus He. Held fixed: the §1.5 training data (seed 123) and validation data (seed 456), architecture (20 hidden ReLU layers of width 16), Adam at $0.003$, 300 full-batch updates, and the seed used to construct each model. Pairs: seeds 0–4, each run in both arms. Metrics: gate pass/fail, final training CE, validation accuracy, and the first-layer gradient norm *before* any update, which is the mechanism measurement. Variance source: five seeds per arm; report the count of passes and the range of each metric, not one run.

**[run here]** on a laptop CPU in about 6 seconds. It imports the chapter's own `MLP`, `task2d`, `fit2d` and `seed` from `code/nn/nn1.py` and writes only to your directory:

```bash
mkdir -p work/day0/nn1
OMP_NUM_THREADS=4 PYTHONPATH=code/nn MPLCONFIGDIR="$PWD/work/day0/nn1/mpl" .venv/bin/python - <<'PY' | tee work/day0/nn1/init_pair.txt
import json, torch
from torch import nn
from torch.nn import functional as F
from nn1 import MLP, task2d, fit2d, seed           # the chapter's own model, data and trainer

x, y = task2d('cpu'); xv, yv = task2d('cpu', 4096, 456)   # same data seeds as section 1.5
rows = []
for init in ('default', 'he'):                    # the initializer rule is the only difference
    for s in range(5):                            # paired: arm pairs share data, seed, optimizer, budget
        seed(s); model = MLP(2, [16] * 20, 2)     # 20 hidden layers of width 16, as in section 1.5
        if init == 'he':
            for layer in model.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity='relu'); nn.init.zeros_(layer.bias)
        first = model.net[0].weight
        F.cross_entropy(model(x), y).backward()   # gradient at initialization, before any update
        g0 = first.grad.norm().item(); model.zero_grad()
        r = fit2d(model, x, y, xv, yv)            # Adam 0.003, 300 full-batch updates
        gate = r['loss'] < 0.1 and r['train_accuracy'] >= 0.95
        rows.append(dict(init=init, seed=s, first_layer_grad_at_init=g0, final_ce=r['loss'],
                         train_acc=r['train_accuracy'], val_acc=r['validation_accuracy'], gate=gate))
        print(f"{init:7s} seed {s}  |grad W1| at init {g0:.2e}  final CE {r['loss']:.5f}"
              f"  train acc {r['train_accuracy']:.4f}  val acc {r['validation_accuracy']:.4f}  gate {'PASS' if gate else 'fail'}")
passes = {k: sum(r['gate'] for r in rows if r['init'] == k) for k in ('default', 'he')}
print('gate passes out of 5:', passes)
json.dump({'rows': rows, 'passes': passes}, open('work/day0/nn1/init_pair.json', 'w'), indent=1)
PY
```

No Spark is needed. If you work there anyway, keep the CPU device and run it as one bounded job: `flock ~/file.transformer/.gpu.lock timeout 300 bash -c '…'` around the same commands.

**What would change your mind.** If He passes in 3 or fewer of 5 seeds, initialization scale is not sufficient to explain the failure under this budget. Then look at the budget or the narrow width next, as separate one-factor experiments. If default passes in 2 or more seeds, §1.5's three-seed failure was less robust than it looked. If both arms fail or both pass, the pairing has not isolated anything; check that the He loop actually re-initialized the weights. If the gate results go as predicted but the initialization gradient norms are similar in the two arms, the *mechanism* you proposed is wrong even though the intervention worked.

**What this does not show.** It does not show that He initialization is required in general: §3.3's thirty-layer plain network trains with a different width, rate and budget. It does not show that depth 20 is special, because intermediate depths are not tested. And it says nothing about held-out generalization beyond this synthetic quadrant task, since validation uses the same data law.

<details><summary>Author's reference run [run here], x86_64 laptop CPU. Open it after you have scored your prediction.</summary>

```text
default seed 0  |grad W1| at init 6.31e-11  final CE 0.69296  train acc 0.5098  val acc 0.5029  gate fail
default seed 1  |grad W1| at init 2.54e-11  final CE 0.69296  train acc 0.5098  val acc 0.5029  gate fail
default seed 2  |grad W1| at init 5.67e-10  final CE 0.69296  train acc 0.5098  val acc 0.5029  gate fail
default seed 3  |grad W1| at init 3.65e-11  final CE 0.69296  train acc 0.5098  val acc 0.5029  gate fail
default seed 4  |grad W1| at init 3.88e-10  final CE 0.69296  train acc 0.5098  val acc 0.5029  gate fail
he      seed 0  |grad W1| at init 3.31e-02  final CE 0.00141  train acc 1.0000  val acc 0.9949  gate PASS
he      seed 1  |grad W1| at init 3.12e-03  final CE 0.00011  train acc 1.0000  val acc 0.9956  gate PASS
he      seed 2  |grad W1| at init 4.15e-02  final CE 0.00008  train acc 1.0000  val acc 0.9961  gate PASS
he      seed 3  |grad W1| at init 1.19e-02  final CE 0.00028  train acc 1.0000  val acc 0.9976  gate PASS
he      seed 4  |grad W1| at init 2.96e-02  final CE 0.00001  train acc 1.0000  val acc 0.9980  gate PASS
gate passes out of 5: {'default': 0, 'he': 5}
```

The default arm reproduces §1.5's depth-20 row on CPU (CE 0.69296, validation 50.293%) for five seeds rather than three. The initialization gradients differ by roughly eight to nine orders of magnitude. The intervention changed the outcome, and the measured mechanism moved with it.

</details>

Analyze: did any default run make *initial* progress before stalling? Compute it from the curve that `fit2d` returns, if you save it. What is the ratio of the two arms' median initialization gradient norms, and does a ratio that large make Adam's per-coordinate rescaling irrelevant or not? Write one sentence on why Adam, which divides by a running gradient scale, still fails here. Then check that sentence against the CE values.

### 🛠 Build: the artefact

Keep a compact evidence bundle in `work/day0/nn1/`: `init_pair.json` and `init_pair.txt` from your run, your log, and a short `interpretation.md`. In it, distinguish four things: representation (can the architecture express the function?), derivative correctness (§2's checks), optimization (this experiment) and held-out performance. Compare with the author's exploratory record in `runs/nn/nn1/` (`depth.json`, `initialization.json`, `REPORT.md`), but do not copy from it: your table must come from your JSON.

**Done when** this prints PASS. It fails on a fresh clone and needs your run, your scored log and your note:

```bash
test -s work/day0/nn1/init_pair.json && test -s work/day0/nn1/interpretation.md && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/nn1/log.md && grep -Eiq 'confound' work/day0/nn1/interpretation.md && echo "nn1 done-when: PASS"
```

The note must name at least one remaining confound, for example that He changes both the distribution shape and the bias initialization, not only the variance.

### 🗣 Speak: explain it out loud

Record a two-minute explanation using this skeleton: **claim**—state the tested depth result; **why**—derive the chain of local Jacobians; **evidence**—name the data, initialization, budget, and three-seed outcomes; **caveat**—explain why the 30-layer result prevents a universal depth-limit claim. Do not say “the gradient vanished” unless you identify the particular measured gradient and point in training.

Record it a second time with your own 🔬 result as the evidence: the two pass counts and the initialization gradient norms from `work/day0/nn1/init_pair.json`. For the caveat, give the confound you named in `interpretation.md`.

Whiteboard task: derive $\bar W=\bar Z^\top X$, then add a residual shortcut and show which term changes. State every tensor shape and the objective denominator from memory.

Here is a 150-word measured-result abstract to critique:

> We investigated trainability in unnormalized multilayer perceptrons using a quadrant classification task. Networks shared training and validation samples, ReLU activations, Adam updates, and a fixed update budget. A shallow wide baseline and narrower networks with four and twelve hidden layers reached low training loss across three initialization seeds. Networks with twenty hidden layers remained near chance validation accuracy for every seed. A separate initialization diagnostic showed substantial signal contraction with Xavier weights in a twenty-layer ReLU stack, whereas He initialization preserved substantially larger activation and gradient second-order statistics. These observations motivate initialization as one possible contributor to depth-dependent optimization failure. They do not isolate that contribution because the diagnostic and training architectures differ. Furthermore, a separate thirty-layer He-initialized plain network trained successfully, demonstrating that the observed failure depth is conditional on the procedure. Future experiments should match architecture and vary initialization alone while retaining all seeds and fixed evaluation rules.

Research-discussion questions: “Why not just make the model wider?” *That changes capacity, parameter count, computation, and potentially conditioning; it is a reasonable intervention but not an explanation by itself.* “Does the residual comparison contradict ResNet?” *No. It measures a different task and scaled dense architecture; the published claim must be read with its own conditions.* “What would convince you the derivative is right?” *Independent hand values, nonsquare autograd comparisons, finite differences at declared smooth fixtures, and wrong controls; none is a universal proof of the program.*

### 📓 Act: the researcher's log

Keep the entry at `work/day0/nn1/log.md` in the [research log format](../code/research/research_log_template.md): **date (with timezone); question; prediction (both pass counts, both gradient magnitudes, the decision rule); setup (command, seeds 0–4, torch version); result (both counts, the CE and gradient ranges); surprise; prediction score; next**. You have two predictions to score:

- The 🧠 depth prediction you made before §1.5: score it *hit* (you named depth 20 as the first tested failure), *near* (you named an adjacent tested depth, 12) or *miss*. Record whether the 30-layer result in §3.3 changed your confidence.
- This experiment's prediction: *hit* if your pass counts satisfied the decision rule in the direction you predicted, *near* if the direction was right but a count was off by more than one, *miss* otherwise. Score the gradient-magnitude prediction separately.

Explain one surprise in terms of an assumption you had made. "It was surprising" is not an explanation.

Open questions this experiment leaves:

- Is the cause the variance scale, the bias initialization or the distribution shape? Each is a one-factor follow-up you can run with the same script. For the theory, see [He et al.'s initialization study](../paper/explainers/he_kaiming_init_1502.01852.md).
- How does residual placement change gradient conditioning at initialization? See [Chapter 18 §18.5](18_optimization_deep_dive.md#185-pre-ln-versus-post-ln-where-the-gradients-are-at-initialization-blocks-d-e).
- Does a Transformer block's initialization show the same contraction? [Chapter 18 §18.8](18_optimization_deep_dive.md#188-initialization-in-depth-block-g) measures it.
- How does a convolutional inductive bias change small-data image learning? See [Chapter 26 §26.7](26_beyond_text.md#267-little-data-the-inductive-bias-story-measured).

**Submit for critique:** render the fixed prompt with your files and paste it into Claude or Codex with [the rubric](../code/research/rubric.md) attached ([MENTOR.md](../MENTOR.md) step 6):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/nn1/log.md ABSTRACT=work/day0/nn1/abstract.md RESULTS=work/day0/nn1/init_pair.txt RAW=work/day0/nn1/init_pair.json > work/day0/nn1/critique_prompt.txt
```

Record the critique and your response: one point accepted, one point challenged with evidence if warranted, and one concrete next experiment.

## ✅ Check yourself

1. Can a deeper affine-only network solve XOR? *No; its composite input-output map is affine.*
2. What is the gradient of mean softmax cross-entropy at the logits? *$(P-Y)/B$, for normalized target rows.*
3. Does He initialization preserve centered ReLU variance exactly? *No; its derivation targets a modeled second moment under explicit distributional assumptions.*
4. Does an identity residual path guarantee a nonzero total gradient? *No; branch contributions can cancel it.*
5. Is a validation-selected checkpoint's validation score an untouched final estimate? *No; validation participated in selection.*
6. What did the capstone establish? *A specified dense model achieved 98.16% on the official MNIST test split after validation selection, in the recorded runtime; it did not establish universal visual generalization.*

**Sources.** All URLs were opened on 2026-12-08; the phrase found on each page is recorded in the evidence file (local/historical artifact omitted). arXiv papers were checked in the PDF text behind the abstract page that is linked. A venue is given only where the paper or its record states it. PyTorch behaviours were read on the 2.15 pages and also run in the installed PyTorch 2.15.0; the reference runs of this part used 2.14.1. This block has no heading of its own because a test pins this lesson's list of headings.

**Primary sources.**

1. F. Rosenblatt, “The perceptron: A probabilistic model for information storage and organization in the brain”, *Psychological Review* 65(6), 1958, pp. 386–408, scan at <https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf> (“In the alpha system, an active cell simply gains an increment of value for every impulse, and holds this gain indefinitely”; §1.1). Volume and pages from the [publisher's record](https://doi.org/10.1037/h0042519). Accessed 2026-12-08.
2. S. Shalev-Shwartz and S. Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (Cambridge University Press, 2014), authors' free copy at <https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf>: §9.1.2, the perceptron mistake update $w^{(t+1)}=w^{(t)}+y_ix_i$, credited there to Rosenblatt (1958) (§1.1). Accessed 2026-12-08.
3. *PyTorch 2.15 documentation*, PyTorch Foundation. [Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html): weight “of shape (out_features, in_features)” (§1, §1.3). [GELU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GELU.html): `approximate='none'` by default (§1.2). [SiLU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.SiLU.html) and [PReLU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.PReLU.html): the definitions, with a learnable slope for PReLU (§1.2). [MSELoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MSELoss.html): `reduction` defaults to `'mean'` (§2.1). [torch.nn.init](https://docs.pytorch.org/docs/2.15/nn.init.html): `kaiming_normal_` and `xavier_uniform_`, with the papers they follow (§3.1, 🔬 block). [BatchNorm1d, 2.14 page](https://docs.pytorch.org/docs/2.14/generated/torch.nn.modules.batchnorm.BatchNorm1d.html): momentum 0.1, biased estimator in the forward pass, unbiased estimator in the moving average, `track_running_stats=False` (§3.2). [Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html): outputs “scaled by a factor of 1/(1−p) during training” (§3.4). [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html): the decoupled decay step (§3.4). [CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html): `label_smoothing` (§3.4). Accessed 2026-12-08.
4. I. Gühring, M. Raslan and G. Kutyniok, “Expressivity of Deep Neural Networks”, arXiv, 2020, <https://arxiv.org/abs/2007.04759> (Theorem 2.3: for compact $K$ and a continuous activation that is not a polynomial, one-hidden-layer networks are dense in $C(K)$; §1.4). The survey credits the theorem to M. Leshno, V. Ya. Lin, A. Pinkus and S. Schocken, “Multilayer feedforward networks with a nonpolynomial activation function can approximate any function”, *Neural Networks* 6(6), 1993, pp. 861–867, <https://doi.org/10.1016/S0893-6080(05)80131-5>, of which only the publisher's record was opened. Accessed 2026-12-08.
5. X. Glorot and Y. Bengio, “Understanding the difficulty of training deep feedforward neural networks”, *Proceedings of the 13th International Conference on Artificial Intelligence and Statistics*, PMLR 9, 2010, <https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf> (equation 12, variance $2/(n_i+n_{i+1})$; equation 16, the uniform bound $\sqrt6/\sqrt{n_j+n_{j+1}}$; 🧠 block and §3.1). Accessed 2026-12-08.
6. K. He, X. Zhang, S. Ren and J. Sun, “Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification”, arXiv, 2015, <https://arxiv.org/abs/1502.01852> (PReLU with a learned slope; equation 10, $\tfrac12n_l\operatorname{Var}[w_l]=1$ and standard deviation $\sqrt{2/n_l}$; equation 15, the factor $\tfrac12(1+a^2)$; the 30-layer model on which Xavier initialization “completely stalls”; §§1.2, 1.5, 3.1, 🔬 block). Accessed 2026-12-08.
7. D. Hendrycks and K. Gimpel, “Gaussian Error Linear Units (GELUs)”, arXiv, 2016, <https://arxiv.org/abs/1606.08415> ($x\Phi(x)$); S. Elfwing, E. Uchibe and K. Doya, “Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning”, arXiv, 2017, <https://arxiv.org/abs/1702.03118> (the SiLU); N. Shazeer, “GLU Variants Improve Transformer”, arXiv, 2020, <https://arxiv.org/abs/2002.05202> ($\mathrm{SwiGLU}(x,W,V,b,c,\beta)=\mathrm{Swish}_\beta(xW+b)\otimes(xV+c)$) (§1.2). Accessed 2026-12-08.
8. S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift”, arXiv, 2015, <https://arxiv.org/abs/1502.03167> (Algorithm 1; the unbiased variance estimate at inference; §3.2); J. L. Ba, J. R. Kiros and G. E. Hinton, “Layer Normalization”, arXiv, 2016, <https://arxiv.org/abs/1607.06450> (“all the hidden units in a layer share the same normalization terms”; §3.2); B. Zhang and R. Sennrich, “Root Mean Square Layer Normalization”, NeurIPS 2019, <https://arxiv.org/abs/1910.07467> (re-centering “is dispensable”; §3.2). Accessed 2026-12-08.
9. K. He, X. Zhang, S. Ren and J. Sun, “Deep Residual Learning for Image Recognition”, arXiv, 2015, <https://arxiv.org/abs/1512.03385> (identity shortcuts; the degradation problem; §3.3). Accessed 2026-12-08.
10. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, “Dropout: A Simple Way to Prevent Neural Networks from Overfitting”, *Journal of Machine Learning Research* 15, 2014, pp. 1929–1958, <https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf> (“a collection of 2^n possible thinned neural networks”; §3.4). The paper scales weights by $p$ at test time; the inverted form in §3.4 is PyTorch's (source 3). Accessed 2026-12-08.
11. I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization”, ICLR 2019, <https://arxiv.org/abs/1711.05101> (L2 regularization and weight decay are equivalent for standard SGD, and “this is not the case for adaptive gradient algorithms, such as Adam”; §3.4); D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980> (Algorithm 1, the bias-corrected moments; §§2.1, 3.4, 3.5); C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision”, arXiv, 2015, <https://arxiv.org/abs/1512.00567> (§7, label smoothing with the uniform distribution $u(k)=1/K$; §3.4). Accessed 2026-12-08.
12. A. Karpathy, “A Recipe for Training Neural Networks”, 25 April 2019, <https://karpathy.github.io/2019/04/25/recipe/> (become one with the data; verify the loss at initialization; overfit one batch; regularize; tune; §4.1). Accessed 2026-12-08.
13. Y. LeCun, C. Cortes and C. J. C. Burges, *MNIST* dataset card, <https://huggingface.co/datasets/ylecun/mnist> (“60,000 images in the training dataset and 10,000 images in the validation dataset”; the 55,000 + 5,000 split of §4.2 uses the 60,000). Accessed 2026-12-08.

**Secondary sources to expand with.**

- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), free at <https://www.deeplearningbook.org/>: chapter 6 on feedforward networks, chapter 7 on regularization, chapter 8 on optimization.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning* (Cambridge University Press, 2023), free at <https://d2l.ai/>: chapter 4, multilayer perceptrons, with runnable PyTorch code for initialization, dropout and weight decay.
- L. Bottou, F. E. Curtis and J. Nocedal, “Optimization Methods for Large-Scale Machine Learning”, 2016, <https://arxiv.org/abs/1606.04838>: the step-size and curvature analysis behind §3.5.
- G. Cybenko, “Approximation by superpositions of a sigmoidal function”, *Mathematics of Control, Signals, and Systems* 2(4), 1989, pp. 303–314, <https://doi.org/10.1007/BF02551274>, and K. Hornik, M. Stinchcombe and H. White, “Multilayer feedforward networks are universal approximators”, *Neural Networks* 2(5), 1989, pp. 359–366, <https://doi.org/10.1016/0893-6080(89)90020-8>: the two 1989 theorems that the survey in source 4 starts from.

**Unverified claims.**

- D. E. Rumelhart, G. E. Hinton and R. J. Williams, “Learning representations by back-propagating errors”, *Nature* 323(6088), 1986, pp. 533–536, <https://doi.org/10.1038/323533a0>: the 🧠 block points to this repository's reconstruction of it. Only the publisher's record was opened; the article is behind a login, so no statement was checked against its text.
- That PyTorch returns zero for ReLU's derivative at zero (§1.2) and that training-mode BatchNorm rejects a single value per channel (§3.2): both were run in PyTorch 2.15.0 on 2026-12-08 and behave as stated, but no documentation page states either.
- The proofs of the universal approximation theorem, read only as stated in the survey (source 4), and the convergence condition $0<\eta<2/\lambda_{\max}$ (§3.5), which the lesson derives itself.
- That Transformers “usually” use LayerNorm or RMSNorm (§3.2): a design rationale, not a measured survey.
- The secondary sources above were opened only far enough to confirm title, authors and year; the three 1989 and 1993 journal articles are known from publisher records only.

Next: [Part 2 — Neural-network architectures →](00_nn_foundations_2_architectures.md)
