# Chapter 18: Optimization deep dive: how Transformers actually get trained

> **Level:** 301. Assumes Chapters 3, 8, 10.
> **Goal:** Derive SGD → momentum → RMSProp → Adam → AdamW from scratch, run experiments that show *why* warmup, decay, clipping, weight decay, initialization and mixed precision matter, and read a loss curve like someone who has trained many models.
> **Prerequisites / deeper math:** prereq lessons 047–048 ([curvature and descent](../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)), [Adam reconstruction](../prereq/documents/02_adam/TUTORIAL.md), and [NN08–12](../prereq/research/neural_networks/README.md) deepen initialization, regularization, normalization and residuals.
> **Code:** `code/12_optimization_experiments.py` (all experiments and figures, ~1–2 min on CPU), `code/test_optimizers.py`. · notebook: [notebooks/nb18_optimization.ipynb](../notebooks/nb18_optimization.ipynb) · Newton and Hessian: `code/12b_newton_and_hessian.py`, `code/test_newton_and_hessian.py`.

---

Chapter 10 told you *what* the paper does in §5.3: Adam with $\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$, and the warmup/inverse-square-root schedule of Eq. 3. This chapter is about *why*, and every claim is checked against a number you can reproduce. Run the script once now and keep its output next to you:

```bash
OMP_NUM_THREADS=4 python code/12_optimization_experiments.py
```

It prints eight blocks (A–H). The section numbers below say which block each number comes from.

---

### 🧠 Think: the question behind this chapter

Does warmup prevent failure, or merely delay training? [Xiong and colleagues](../paper/explainers/xiong_on_layer_normalization_2002.04745.md) investigated gradient scale and norm placement to explain the original Transformer’s warmup dependence. Earlier explanations often emphasized Adam’s unsettled statistics alone. Comparing matched post-LN runs tests the intervention, while leaving its exact mechanism open.

Predict the direction of the warmup effect on both final loss and exact match (the fraction of test sequences reversed with every digit right) after 300 updates. Prediction: ____ (write it in your log before continuing).

## 18.1 The loss landscape and the noisy gradient (block B)

### What we are really minimizing
The training loss we *want* to minimize is an average over the whole dataset, the **expected loss**:
$$\mathcal L(\theta)=\mathbb E_{(x,y)\sim\text{data}}\big[\ell(\theta;x,y)\big]$$
where $\theta$ is the parameter vector (the 63,082,496 numbers of Chapter 8.12) and $\ell$ is the per-example cross-entropy (Chapter 2.12). We never compute this. One step uses a **minibatch** of $B$ examples and the gradient of the minibatch loss:
$$g_B=\frac1B\sum_{i=1}^B\nabla_\theta\,\ell(\theta;x_i,y_i)$$
This is a **noisy estimate** of the true gradient $\nabla\mathcal L$: its mean is right ($\mathbb E[g_B]=\nabla\mathcal L$) but each batch gives a different answer. That is the "stochastic" in stochastic gradient descent.

### How noisy? Variance $\propto 1/B$
The $B$ per-example gradients are independent draws with the same mean and the same per-example variance $\sigma^2$ (summed over coordinates). The variance of an average of $B$ independent draws is $\sigma^2/B$ (Chapter 2.8: averaging shrinks variance). So **quadrupling the batch halves the noise's standard deviation**.

We measured this on the digit-reversal Transformer of `code/02_train_reverse_task.py` at initialization, computing the gradient 16 times for each batch size on fresh random batches and summing the per-coordinate variances (block B):

| $B$ | total gradient variance | variance $\times B$ | $\|\text{mean gradient}\|$ |
|---|---|---|---|
| 8 | 5.158 | 41.3 | 3.85 |
| 32 | 1.284 | 41.1 | 3.86 |
| 128 | 0.314 | 40.2 | 3.83 |
| 512 | 0.071 | 36.5 | 3.89 |

"Variance $\times B$" stays near 41 (the last row is 11% low: with only 16 repeats the estimate itself is noisy). The mean gradient does not change with $B$. So the picture is: every step moves along the true gradient (length ≈ 3.9 here) plus a random kick whose size shrinks like $1/\sqrt B$.

### Why this matters for choosing batch size and learning rate
- **Small batch:** cheap steps, but the noise is large, so the learning rate must be small or the noise dominates.
- **Large batch:** the gradient is accurate, so larger steps are safe, but each step costs more. Beyond some size the extra accuracy is wasted because the step is limited by curvature, not noise.

Two widely used rules of thumb, **not laws**:
1. **Linear scaling rule** (Goyal et al., 2017, for SGD on ImageNet): if you multiply the batch size by $k$, multiply the learning rate by $k$ (and keep a warmup). It holds while the noise is the limiting factor; it breaks down for very large batches and is less clean for Adam.
2. **Critical batch size / gradient noise scale** (McCandlish et al., 2018): there is a batch size $B_\text{crit}\approx\sigma^2/\|\nabla\mathcal L\|^2$ (noise variance over signal squared) below which bigger batches give almost proportionally fewer steps, and above which they stop helping. $B_\text{crit}$ grows as training proceeds and the loss gets lower. GPT-3's authors state that they "measure the gradient noise scale during training and use it to guide our choice of batch size" (Brown et al., 2020, §2.3).

The paper's batches of ~25,000 source + 25,000 target tokens (§5.1; Chapter 10.7) are large enough that the gradient is quite accurate, which is one reason a peak learning rate as high as $7\times10^{-4}$ works.

---

## 18.2 A toy landscape: SGD, momentum and Adam side by side (block A)

Before deriving anything, look at the three optimizers on the simplest hard problem: a bowl that is much steeper in one direction than another,
$$f(x,y)=\tfrac12\,(x^2+100\,y^2)$$
The gradient is $(x,\ 100y)$: the $y$-direction is 100× steeper ("ill-conditioned", condition number 100). Real loss surfaces have millions of directions with curvatures spread over many orders of magnitude, so this is the right cartoon. All three start at $(-9, 1)$, where $f=90.5$.

![SGD vs momentum vs Adam on an ill-conditioned quadratic](figures/opt_toy_surface.png)

| optimizer | loss at step 10 | step 30 | step 100 | $x$ at step 10 | $\|y\|$ at step 10 |
|---|---|---|---|---|---|
| SGD, $\eta=0.019$ | 33.67 | 12.90 | 0.873 | −7.43 | 0.349 |
| momentum, $\eta=0.019$, $\beta=0.9$ | 22.00 | 3.60 | 0.00244 | −3.02 | 0.591 |
| Adam, $\eta=0.3$ | 24.57 | 1.81 | 0.00182 | −6.04 | 0.355 |

What the picture shows:
- **SGD zigzags in $y$ and crawls in $x$.** Along a direction with curvature $\lambda$, one SGD step multiplies the coordinate by $(1-\eta\lambda)$. Here $1-0.019\cdot1=0.981$ for $x$ (slow) and $1-0.019\cdot100=-0.90$ for $y$: negative, so it flips sign every step (the zigzag) and shrinks only 10% per step. SGD is stable only if $\eta\lambda<2$ for *every* direction, so the steepest direction caps the learning rate and the shallow direction pays for it.
- **Momentum takes long strides in $x$.** After 10 steps it is at $x=-3.02$ versus SGD's $-7.43$ with the same $\eta$. Its effective step along a consistent direction is $\eta/(1-\beta)=0.19$, ten times larger. Plain SGD at $\eta=0.19$ would multiply $y$ by $1-0.19\cdot100=-18$ per step and explode; momentum at the same effective step stays stable because its stability limit is $\eta\lambda<2(1+\beta)=3.8$ ([Goh, 2017](https://distill.pub/2017/momentum/)), and here $\eta\lambda=1.9$. That is the precise sense in which momentum "damps the steep direction": the alternating $y$-gradients partly cancel inside the running average. The cost is the slow, wide wobble you see: in this oscillating regime the heavy-ball amplitude decays by $\sqrt\beta=0.949$ per step, so $|y|$ at step 10 (0.59) is actually larger than SGD's (0.35). Momentum wins overall (loss 0.0024 vs 0.87 at step 100) because the shallow direction, not the steep one, is the bottleneck.
- **Adam moves at about the same speed in every direction.** Its step per coordinate is ≈ $\eta$ regardless of how big the gradient is, so the steep and shallow directions are treated alike: a smooth curve to the bottom. Near the minimum its steps do shrink here, even with a fixed $\eta$: the largest per-coordinate step is 0.288 at step 10 and 0.0036 at step 100 (block A), because $\hat v$ (with $\beta_2=0.999$) still remembers the large early gradients while $\hat m$ follows the now-small ones. That memory is a property of this noise-free toy. With noisy minibatch gradients (§18.1), $\hat m/\sqrt{\hat v}$ stays of order 1 near the minimum, steps stay ≈ $\eta$, and Adam needs a *decaying* learning rate to settle (§18.4).

---

## 18.3 Deriving the optimizers (block C)

All updates below act element-wise on the parameter vector $\theta$ with gradient $g_t$ at step $t$. The NumPy versions are in `code/12_optimization_experiments.py` (`sgd_step`, `momentum_step`, `adagrad_step`, `rmsprop_step`, `adam_step`) and are a few lines each.

### (a) SGD
Chapter 2.11: $\theta_t=\theta_{t-1}-\eta\,g_t$. One knob, $\eta$, shared by every parameter.

### (b) Momentum (heavy ball)
**Simple version.** Keep a velocity. Each step, decay the velocity a little and add the current gradient. Move along the velocity. Gradients that keep pointing the same way add up; gradients that flip sign cancel.

**Formal version.**
$$v_t=\beta v_{t-1}+g_t,\qquad \theta_t=\theta_{t-1}-\eta v_t$$
Unroll the recursion with $v_0=0$:
$$v_t=g_t+\beta g_{t-1}+\beta^2g_{t-2}+\dots=\sum_{k=1}^{t}\beta^{\,t-k}g_k$$
so the velocity is an **exponentially weighted sum of past gradients** (block C2 checks this: after 30 random gradients the buffer is 0.858313 and the closed-form sum is 0.858313). If the gradient is constant, $v_t\to g/(1-\beta)$: with $\beta=0.9$ the effective step is 10× larger than SGD's at the same $\eta$ (printed: "steady-state gain 10.0x"). If the gradient alternates $+g,-g,+g,\dots$ (the zigzag of §18.2) the terms nearly cancel: $v_t$ does not settle on one value but ends up alternating between about $+g/(1+\beta)$ and $-g/(1+\beta)$, that is $\pm0.53g$ (its sign follows the newest gradient, and its size tends to $g/(1+\beta)$). So the steep direction gets *less* than one gradient's worth of step, the flat direction ten. That is the whole trick.

PyTorch's `SGD(momentum=β)` is exactly this. (Some texts write $v_t=\beta v_{t-1}+(1-\beta)g_t$; that only rescales $\eta$ by $1-\beta$.)

### (c) Adagrad and RMSProp: a step size per parameter
Some parameters (rare tokens' embeddings, early layers) see small gradients; others see large ones. One $\eta$ cannot suit both. **Adagrad** (Duchi et al., 2011) divides each coordinate's gradient by the square root of the running *sum* of its squared gradients:
$$s_t=s_{t-1}+g_t^2,\qquad\theta_t=\theta_{t-1}-\eta\,\frac{g_t}{\sqrt{s_t}+\epsilon}$$
The sum only grows, so the step size only shrinks: good for convex problems, bad for long neural-network runs. **RMSProp** (Hinton, 2012) replaces the sum by an exponential moving average, which forgets:
$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad\theta_t=\theta_{t-1}-\eta\,\frac{g_t}{\sqrt{v_t}+\epsilon}$$
Now $\sqrt{v_t}$ is roughly the typical recent magnitude of that coordinate's gradient, and $g_t/\sqrt{v_t}$ is of order 1 for every coordinate. The step is ≈ $\eta$ everywhere: the equal-speed behaviour of Adam in §18.2.

### (d) Adam = momentum + RMSProp + bias correction
Adam (Kingma & Ba, 2015; the paper's §5.3) keeps both averages, with the $(1-\beta)$ normalization on the first one:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

**Where the bias correction comes from.** Unroll $m_t$ with $m_0=0$:
$$m_t=(1-\beta_1)\sum_{k=1}^{t}\beta_1^{\,t-k}g_k$$
Take expectations and suppose the gradient's mean $\bar g$ does not change much over the window:
$$\mathbb E[m_t]\approx\bar g\,(1-\beta_1)\sum_{k=1}^{t}\beta_1^{\,t-k}=\bar g\,(1-\beta_1)\cdot\frac{1-\beta_1^t}{1-\beta_1}=\bar g\,(1-\beta_1^t)$$
(a geometric series: $\sum_{k=1}^{t}\beta^{\,t-k}=1+\beta+\dots+\beta^{t-1}=\frac{1-\beta^t}{1-\beta}$). So $m_t$ underestimates $\bar g$ by the factor $(1-\beta_1^t)$, which is tiny at the start: at $t=1$, $m_1=0.1\,g_1$. Dividing by $(1-\beta_1^t)$ removes the bias exactly; the same argument with $g^2$ and $\beta_2$ gives $\hat v_t$. Block C4 checks it with a constant gradient $g=1$ and $\beta_2=0.98$:

| $t$ | $v_t$ | $1-0.98^t$ | $v_t/(1-0.98^t)$ |
|---|---|---|---|
| 1 | 0.0200 | 0.0200 | 1.0000 |
| 2 | 0.0396 | 0.0396 | 1.0000 |
| 5 | 0.0961 | 0.0961 | 1.0000 |

Without the correction the first step would divide $0.1g$ by $\sqrt{0.02\,g^2}=0.14|g|$, i.e. take a step of $0.7\eta$ instead of $\eta$; worse, with $\beta_2=0.999$ it would divide by $\sqrt{0.001}\,|g|=0.03|g|$ and take a step of $3\eta$. The correction makes the very first step $\eta\,g/(|g|+\epsilon)$ in each coordinate with a nonzero gradient: $\pm\eta$ to within the tiny $\epsilon$. Later steps are $\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. They stay near $\eta$ in size while a coordinate's gradients keep one sign and a similar size, and they are smaller when its recent gradients disagree in sign, because then $\hat m_t$ is small beside $\sqrt{\hat v_t}$.

**Our implementation matches PyTorch.** Block C1 runs our 10-line `adam_step` and `torch.optim.Adam` for 20 steps on a random quadratic with the paper's $(\beta_1,\beta_2,\epsilon)=(0.9,0.98,10^{-9})$: max difference $1.67\times10^{-16}$ (float64 round-off). `code/test_optimizers.py::test_numpy_adam_matches_torch_adam` asserts this with `atol=1e-6`. Note one detail that trips people up: PyTorch adds $\epsilon$ *outside* the square root, $\sqrt{\hat v}+\epsilon$, as in the paper's Algorithm 1; some papers put it inside.

### (e) AdamW: why L2 regularization is not weight decay under Adam
**Weight decay** (Hanson & Pratt, 1988) shrinks every weight a little each step: $\theta\leftarrow(1-\eta\lambda)\theta-\eta g$. **L2 regularization** adds $\frac\lambda2\|\theta\|^2$ to the loss, whose gradient is $\lambda\theta$, so $g\leftarrow g+\lambda\theta$. For SGD the two are the same update (block F: both give $w=1.99979000$ from $w=2$, $g=0.5$). Under Adam they are not, because Adam divides the whole gradient, including the $\lambda\theta$ part, by $\sqrt{\hat v}$:
$$\text{L2 in Adam:}\quad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t+\lambda\theta_{t-1}}{\sqrt{\hat v_t}+\epsilon}\qquad(\text{roughly})$$
A weight whose gradients are large has a large $\hat v$, so its decay term is divided by a large number: **the weights that most need regularizing are regularized least.** Loshchilov & Hutter (2019, Proposition 2) prove no choice of $\lambda$ fixes this. Their **AdamW** (Algorithm 2, line 12) keeps the decay outside the adaptive scaling, "decoupled":
$$\theta_t=\theta_{t-1}-\eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_{t-1}\Big)$$
Block C5 makes it concrete: two weights both equal to 1.0, gradients 100 and 0.01, $\eta=10^{-3}$, $\lambda=0.1$, one step. L2-inside-Adam shrinks them by $1.1\times10^{-16}$ and $9.1\times10^{-10}$ (essentially nothing: after one step $\hat m=g+\lambda\theta$ and $\sqrt{\hat v}=|g+\lambda\theta|$, so the update is $\eta$ times a sign whether or not the decay term is there; only $\epsilon$ and round-off leave a trace). AdamW shrinks both by exactly $\eta\lambda\theta=10^{-4}$. `test_decoupled_decay_differs_from_l2_under_adam` asserts the two updates differ, and `test_numpy_adamw_matches_torch_adamw` checks our `adam_step(..., decoupled=True)` against `torch.optim.AdamW` for 20 steps. In PyTorch, `Adam(weight_decay=λ)` is the L2 version; `AdamW(weight_decay=λ)` is decoupled. Modern LLMs use AdamW (Chapter 12.3).

### (f) What $\beta_2=0.98$ (paper) versus $0.999$ (default) changes
An exponential moving average with decay $\beta$ gives the newest value weight $(1-\beta)$ and a value $k$ steps old weight $(1-\beta)\beta^k$. The weights sum to 1 and the "effective window" is $1/(1-\beta)$ steps: the last $1/(1-\beta)$ values carry $1-\beta^{1/(1-\beta)}\approx1-e^{-1}=63\%$ of the total weight. Block C3:

| $\beta$ | window $1/(1-\beta)$ | weight on the last window | weight on the newest gradient |
|---|---|---|---|
| 0.9 | 10 steps | 0.651 | 0.100 |
| 0.98 | 50 steps | 0.636 | 0.020 |
| 0.999 | 1000 steps | 0.632 | 0.001 |

So the paper's $\beta_2=0.98$ estimates each parameter's gradient scale from the last ~50 steps instead of ~1000. Early in training the gradient scale changes quickly (the loss falls from 2.9 to below 1 in a few hundred steps in §18.4), and a 1000-step average lags badly: it remembers the large gradients of step 1 for a thousand steps and over-damps, or, after a quiet stretch, remembers small gradients and lets one large gradient produce a huge step. A 50-step window tracks the current scale; its cost is a noisier $\hat v$. GPT-3 and Llama go further, to $\beta_2=0.95$ (window 20; §18.11).

---

## 18.4 Learning-rate warmup and decay: the experiment (block D)

### Setup
The reversal task of `code/02_train_reverse_task.py` (digits in, reversed digits out; Chapter 9) with a **post-LN** Transformer like the paper's, `TransformerConfig(d_model=64, n_layers=3, n_heads=4, d_ff=256, dropout=0.1, pre_norm=False)`, batch 64, Adam$(0.9, 0.98, 10^{-9})$, 600 steps, seed 0, no gradient clipping unless stated. The peak learning rate is deliberately aggressive, $\eta_\text{max}=10^{-2}$ (Eq. 3 with warmup 200 would peak at $(64\cdot200)^{-0.5}=8.84\times10^{-3}$). Three schedules:

1. **no warmup:** $\eta=10^{-2}$ from step 1;
2. **warmup:** linear ramp from $\eta_\text{max}/200$ to $\eta_\text{max}$ over 200 steps, then constant;
3. **warmup + cosine:** the same ramp, then cosine decay to 10% of the peak at step 600: $\eta=\eta_\text{max}\,[0.1+0.9\cdot\tfrac12(1+\cos\pi p)]$ with $p$ the fraction of the post-warmup steps done.

After training, each model greedily decodes 256 fresh examples and we count exact matches.

![Warmup and decay experiment](figures/opt_warmup_experiment.png)

| run | final loss (mean of last 50 steps) | min loss | max loss | max gradient norm | exact match |
|---|---|---|---|---|---|
| post-LN, no warmup | **2.440** | 2.427 | 3.303 | 3.3 | **0.0%** |
| post-LN, warmup | 0.923 | 0.840 | 2.925 | 3.3 | 70.3% |
| post-LN, warmup + cosine | **0.686** | 0.645 | 2.925 | 3.3 | **96.5%** |
| post-LN, no warmup, clip 1.0 | 2.411 | 2.394 | 3.303 | 3.3 | 0.0% |
| pre-LN, no warmup (§18.5) | 1.028 | 0.965 | 3.679 | 8.0 | 59.0% |

Two reference values make the first row readable. Label-smoothed loss is minimized by predicting the *average* smoothed target (its minimum is that average's entropy), so we computed: a model that ignores the source and predicts the unigram token frequencies scores **2.447**; a model that knows where EOS goes but is uniform over the ten digits scores **2.149** (block D). The no-warmup run sits at 2.440: it has collapsed to a unigram predictor, and never recovers (after the first few dozen steps its loss is flat to step 600). This is not an explosion: the loss never exceeded 3.30 and the gradient norm never exceeded 3.3. Divergence in a Transformer often looks like this, a quiet collapse to a trivial solution, rather than NaNs. We call it divergence anyway: the run is dead.

Warmup fixes it: 0.923 and 70% exact match. Adding cosine decay fixes the end of training: 0.686 and 96.5%. The warmup-only run's curve in the figure is visibly noisier after step 300, bouncing around 0.9–1.1 while the cosine run keeps descending; a constant large $\eta$ keeps the parameters jittering with the gradient noise of §18.1, and shrinking $\eta$ shrinks the jitter. (The two curves coincide for the first 200 steps because the seed and the schedule are identical there.)

Also, from the table: the loss floor from label smoothing with $\epsilon=0.1$ and $V=13$ is 0.574 (block D; Chapter 10.3). The best run's 0.686 is 0.11 above that floor and already gets 96.5% of sequences exactly right. On this task a loss of 0.92 means 70% and 0.69 means 96%; loss differences that look small can be large in task terms.

**Where this leaves the 🧠 question.** The question was whether warmup prevents failure or merely delays it. Within 600 steps this table says *prevents*: without warmup the post-LN model sits at the source-ignoring loss and decodes nothing exactly. But each row is one run (seed 0). One run shows a large effect and no spread, so it cannot tell you whether the gap is larger than seed-to-seed variation, and it cannot rule out "later" at a longer budget. The 🔬 Do block replicates the warmup comparison with three paired seeds.

### The mechanism
What follows is a common interpretation, consistent with our runs but not proven by them (the runs show the collapse, not its cause): two things go wrong at step 1 without warmup, and they compound.

1. **Post-LN gradients are large near the output at initialization** (Chapter 8.10; Xiong et al., 2020). We measure it in §18.5: in the 6-layer post-LN decoder the last layer's gradient is 4.9× the first layer's. With Adam every coordinate moves ≈ $\eta$ regardless, so what matters is not the raw size but that the *directions* near the output are far from settled: large, rapidly changing gradients mean the first few steps of size $\eta_\text{max}$ are taken on bad information. One or two such steps through the LayerNorms on the residual path (which rescale everything downstream, Chapter 8.10) can push the network into the "predict the unigram" basin, which is flat and easy to reach.
2. **Adam's second moment is unreliable early.** $\hat v_t$ after $t$ steps is an average over at most $t$ samples. At $t=1$ it is a single $g_1^2$, so the step is exactly $\pm\eta$ on every coordinate, including the millions whose true gradient is ~0 and just got noise. With $\eta_\text{max}=10^{-2}$ and Xavier-initialized weights of typical size ~$0.1$ (for $d=64$), a few such steps are a 10–30% random perturbation of every weight.

Warmup makes the early steps small while $\hat v$ settles and the gradients near the output calm down. Xiong et al. (2020) report that warmup also helps SGD on post-LN Transformers, so (2) is not the whole story; (1) is architectural and is what pre-LN removes.

### The paper's schedule as a special case
Eq. 3, $\eta(s)=d_\text{model}^{-0.5}\min(s^{-0.5},\,s\cdot\text{warmup}^{-1.5})$ (Chapter 10.5), is linear warmup to the peak $(d_\text{model}\cdot\text{warmup})^{-0.5}$ followed by $1/\sqrt s$ decay. It is the "warmup + decay" recipe with (i) the peak tied to $d_\text{model}$ and the warmup length, and (ii) a decay that falls fast at first and then very slowly ($\eta$ at step 100k is still 20% of the peak, Chapter 10.5's table). Modern recipes keep the linear warmup and replace $1/\sqrt s$ with cosine decay to ~10% at a *planned* final step (GPT-3, Llama; §18.11), which spends more of the run at a high rate and then lands softly. Both are instances of the same two ideas you just saw work.

---

## 18.5 Pre-LN versus post-LN: where the gradients are at initialization (blocks D, E)

### The run
The last row of §18.4's table is the same experiment with `pre_norm=True` and the same aggressive $\eta=10^{-2}$ with no warmup. The pre-LN model **survives**: loss 1.028 and 59% exact match after 600 steps, still descending at the end (right panel of the warmup figure), while post-LN under identical conditions is dead at 2.440. It is not as good as the warmed-up runs, and it was not a smooth ride: its gradient norm hit 8.0 at step 367, mid-run, where no post-LN run ever exceeded 3.3 (the kind of spike §18.6's clipping exists for). So "pre-LN needs no warmup" should be read as "pre-LN does not *die* without warmup"; a short warmup is still cheap insurance and every modern recipe uses one.

This row is a *mechanism test*, a research move worth naming. If warmup is needed because post-LN puts large gradients near the output, then removing that imbalance should remove the need for warmup, and the pre-LN run without warmup does survive. That is evidence *consistent with* the mechanism, not proof of it: switching to pre-LN changes more than the gradient profile, so the result does not rule out the Adam-statistics explanation of §18.4.

### Measuring gradient norm per layer at initialization
Xiong et al. (2020, Theorem 1 and Figure 3) show, for a 6-layer post-LN Transformer at initialization, that the expected gradient of the FFN weights grows with the layer index, while in pre-LN it stays flat, and that the last layer's gradient scale is $O(d\sqrt{\ln d})$ for post-LN versus $O(d\sqrt{\ln d/L})$ for pre-LN. We reproduce the observation with our own model: 6 encoder + 6 decoder layers, $d_\text{model}=64$, dropout 0, Xavier init as in `transformer.py`, the gradient averaged over 8 batches of 64 and then its norm taken, for the second FFN matrix $W_2$ of each layer (block E).

![Gradient norm per layer at initialization](figures/opt_layer_grad_norms.png)

| layer | 1 | 2 | 3 | 4 | 5 | 6 | last/first |
|---|---|---|---|---|---|---|---|
| post-LN decoder $\|\mathbb E[\nabla W_2]\|$ | 0.331 | 0.447 | 0.600 | 0.747 | 1.096 | 1.635 | **4.9** |
| pre-LN decoder | 0.694 | 0.598 | 0.594 | 0.464 | 0.476 | 0.441 | 0.6 |
| post-LN encoder | 1.034 | 0.998 | 0.969 | 0.994 | 1.442 | 1.393 | 1.3 |
| pre-LN encoder | 0.645 | 0.620 | 0.553 | 0.442 | 0.441 | 0.400 | 0.6 |

In the post-LN decoder the gradient grows steadily with depth, by about 1.4× per layer, and the whole-layer gradient norm goes from 0.69 (layer 1) to 3.42 (layer 6). In pre-LN it is flat to slightly *decreasing* with depth: every layer receives the loss gradient through the identity path of the residual stream, and earlier layers also receive gradient back through each later sub-layer's branch (Chapter 8.10). The overall level is set by the final LayerNorm, which divides the gradient by the scale of a residual stream that grows with depth (we measure that growth in §18.8); that is where the $1/\sqrt L$ factor in Xiong et al.'s bound comes from. Our post-LN *encoder* is flatter (ratio 1.3), plausibly because its gradient arrives through six cross-attention layers rather than directly from the loss (unverified: we did not test this explanation); the decoder is where the paper's theorem bites, and it is the decoder that produces the output.

**Why it matters.** With post-LN, the first update changes the last layers much more than the first layers, and every LayerNorm on the residual path then rescales what the earlier layers see. With pre-LN the residual path is an identity plus small corrections, so an early misstep in one layer does not rescale the others. That is the main reason (Chapter 12.4) nearly every modern LLM is pre-norm.

---

## 18.6 Gradient clipping (block D)

`torch.nn.utils.clip_grad_norm_(model.parameters(), c)` computes the norm of the *whole* gradient, $\|g\|=\sqrt{\sum_\text{all params}g_i^2}$, and if $\|g\|>c$ multiplies every gradient by $c/\|g\|$, so the norm becomes exactly $c$. The direction is unchanged; only the length is capped. It returns the norm *before* clipping, which is why our training loop can call it with $c=\infty$ to record norms without clipping. Typical $c$ is 1.0 (GPT-3, Llama).

![Gradient norms over training](figures/opt_grad_norms.png)

The figure shows the pre-clip global gradient norm at every step of two §18.4 runs. For the healthy run (warmup + cosine): median 1.121, mean 1.154, max 3.262. The distribution has a body around 1 and a short tail: 8 steps exceed twice the median, and the largest are the first steps (its first five norms: 3.26, 2.81, 2.6, 1.93, 1.76; the no-warmup run starts 3.26, 3.33, 3.15, 1.92, 1.58) and a few spikes of 2–2.7 in the middle of training.

Clipping is a **safety net against the tail**, not a steering wheel. Two honest observations from our numbers:
- With $c=1.0$, 399 of 600 steps in the healthy run would be clipped, because this small model's typical norm happens to be ≈ 1. That turns clipping into a permanent rescaling, which is harmless with Adam (it divides by $\sqrt{\hat v}$ anyway, so a constant rescale of $g$ mostly cancels) but is not what the technique is for. Set $c$ relative to the *typical* norm of your model, a few times the median, so that only spikes are touched. Log the norm; it is the cheapest diagnostic you have.
- Clipping did not rescue the no-warmup post-LN run (2.411 vs 2.440 unclipped). Its failure was not a huge gradient; it was ordinary-sized gradients applied with a too-large $\eta$ to an unsettled network. Note also the collapsed run's gradient norm: median 0.093, ten times smaller than the healthy run's. **A flat loss with tiny gradients means the model has settled into a trivial solution**, not that it is converging.

Where clipping earns its keep is the rare, large spike in a long run: a bad batch, a rare token, a numerical hiccup in fp16, that would otherwise take one step of 10–100× normal size and knock a 10-billion-parameter model into a bad region it needs thousands of steps to leave (the "loss spike" of §18.10).

---

## 18.7 Weight decay and regularization (block F)

### What decay does to a weight over time
With AdamW the decay step is $\theta\leftarrow(1-\eta\lambda)\theta$ before the gradient step. A weight that receives no gradient therefore shrinks geometrically, $\theta_T=(1-\eta\lambda)^T\theta_0\approx e^{-\eta\lambda T}\theta_0$. Llama-style values $\eta=3\times10^{-4}$, $\lambda=0.1$ give a factor 0.999970 per step (block F):

| steps | $(1-\eta\lambda)^T$ | $e^{-\eta\lambda T}$ |
|---|---|---|
| 1,000 | 0.9704 | 0.9704 |
| 10,000 | 0.7408 | 0.7408 |
| 100,000 | 0.0498 | 0.0498 |

The time constant is $1/(\eta\lambda)=33{,}333$ steps. So decay is a slow pull toward zero that only matters over tens of thousands of steps; a weight that keeps getting gradient settles where the pull and the gradient balance, which is what regularizes. Two consequences: (i) with a learning-rate schedule, the decay also follows the schedule ($\eta_t\lambda$), so it is weak during warmup and at the end of cosine decay; (ii) because $\lambda$ multiplies $\eta$, "weight decay 0.1" with AdamW means something very different from "weight decay 0.1" in an SGD recipe where $\eta$ might be 0.1.

### Which parameters to decay
Common practice is to decay only the weight **matrices** and exclude:
- **biases**: conventionally excluded in this recipe; they are few and each only shifts an output rather than scaling an input, so decaying them buys little regularization; excluding them is a design choice rather than a theorem;
- **LayerNorm gains and biases** ($\gamma,\beta$): $\gamma$ has a natural scale of 1, not 0; decaying it toward 0 fights the normalization;
- **embeddings** (often, not always): their rows for rare tokens get gradient only when the token appears, so decay would steadily erase them between appearances. (Some recipes do decay embeddings; it is a choice, not a law.)

In PyTorch this is done with **parameter groups**, a list of dicts each with its own options:

```python
def build_param_groups(model, weight_decay=0.1):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.dim() < 2 or "lut" in name or "norm" in name:   # bias / LN / embedding
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

opt = torch.optim.AdamW(build_param_groups(model, 0.1), lr=3e-4, betas=(0.9, 0.95))
```

For the 2-layer reversal model this puts 229,376 parameters in 32 tensors into the decayed group and 4,928 parameters in 53 tensors (biases, LayerNorms, the tied embedding) into the undecayed group (block F). `test_param_groups_exclude_biases_norms_embeddings` checks that every parameter lands in exactly one group and that the embedding and LayerNorm weights are in the right one.

### Dropout and the rest
Dropout (Chapter 3.9, 10.6) is the paper's main regularizer ($P_\text{drop}=0.1$, §5.4; Table 3 row D shows 24.6 vs 25.8 BLEU without it). Weight decay is not mentioned in the paper. Modern pre-training (Chapter 12.3) flips this: dropout 0, weight decay 0.1, because with trillions of tokens seen once there is little to overfit and decay mostly serves to keep weights and attention logits from drifting large. Label smoothing (Chapter 10.3) and checkpoint averaging (Chapter 10.6) complete the paper's toolkit.

---

## 18.8 Initialization in depth (block G)

### Variance through a linear layer
Take one output of a linear layer, $y=\sum_{i=1}^{n_\text{in}}w_ix_i$ (bias 0), with the $w_i$ independent of the $x_i$, all zero-mean. Independent zero-mean products have variance equal to the product of variances, and independent terms add their variances (Chapter 2.8), so
$$\mathrm{Var}(y)=n_\text{in}\,\mathrm{Var}(w)\,\mathrm{Var}(x)$$
Block G checks this on a $512\times512$ layer with $\mathrm{Var}(w)=0.05^2$: predicted 1.2796, measured 1.2826. The variance after $L$ such layers is $\mathrm{Var}(x)\cdot[n_\text{in}\mathrm{Var}(w)]^L$: unless $n_\text{in}\mathrm{Var}(w)\approx1$, activations explode or vanish exponentially with depth, and by the chain rule so do gradients (Chapter 2.10).

- **Xavier / Glorot (2010):** $\mathrm{Var}(w)=\dfrac{2}{n_\text{in}+n_\text{out}}$, a compromise between keeping the forward variance ($1/n_\text{in}$) and the backward variance ($1/n_\text{out}$) at 1. For a uniform distribution on $[-a,a]$ the variance is $a^2/3$, hence `xavier_uniform_` uses $a=\sqrt{6/(n_\text{in}+n_\text{out})}$. This is what `transformer.py` uses for every matrix except the embedding table (below), like the authors' code.
- **Kaiming / He (2015):** ReLU zeroes half of an input that is symmetric about zero, so $\mathbb E[\mathrm{ReLU}(z)^2]=\tfrac12\mathrm{Var}(z)$ (Xiong et al.'s Lemma 1). To compensate, $\mathrm{Var}(w)=\dfrac{2}{n_\text{in}}$, i.e. gain $\sqrt2$.

![Activation variance through depth](figures/opt_init_variance.png)

The left panel pushes $N(0,1)$ inputs through 30 ReLU layers of width 512 with four initializations (block G):

| init | std after layer 1 | layer 5 | layer 10 | layer 30 |
|---|---|---|---|---|
| $N(0,0.01^2)$ | 0.132 | $8.0\times10^{-5}$ | $7.8\times10^{-9}$ | $1.2\times10^{-24}$ |
| Xavier (gain 1) | 0.584 | 0.139 | 0.0275 | $3.4\times10^{-5}$ |
| Kaiming (gain $\sqrt2$) | 0.825 | 0.779 | 0.752 | 0.553 |
| $N(0,0.1^2)$ | 1.32 | 7.67 | 83.2 | $9.7\times10^{5}$ |

Xavier with ReLU shrinks by ≈ $1/\sqrt2$ per layer (0.584 → $3.4\times10^{-5}$ over 29 layers is about 0.714 per layer, against $1/\sqrt2 \approx 0.707$), exactly the missing factor of 2; Kaiming holds the scale (the slow drift from 0.83 to 0.55 is finite-width noise compounding). "Small random numbers" without the $1/\sqrt{n_\text{in}}$ are catastrophic either way. `test_xavier_preserves_variance_through_linear_layer` and `test_kaiming_preserves_variance_through_relu` assert the two identities within 5% on $1024\times1024$ matrices.

In a Transformer the residual stream, LayerNorm and the $\sqrt{d_k}$ scaling (Chapter 8.2) do most of the scale control, which is why Xavier with a ReLU FFN still trains fine. But two places are scale-sensitive:

### The paper's embedding init and the $\sqrt{d_\text{model}}$ factor
§3.4: "In the embedding layers, we multiply those weights by $\sqrt{d_\text{model}}$." `transformer.py` initializes the embedding table as $N(0, d_\text{model}^{-1})$, i.e. std $d^{-0.5}$: measured std 0.0442 for $d=512$ ($1/\sqrt{512}=0.0442$), and after the $\times\sqrt d$ scaling the std is 1.0002 (block G). The point: the table is tied to the pre-softmax matrix (§3.4), which wants Xavier-sized entries ($\sim d^{-0.5}$) to produce reasonable logits, while the sum with the positional encoding (entries in $[-1,1]$, Chapter 7) wants the token embedding to have unit scale so the position signal does not drown it. The $\sqrt d$ factor lets one matrix serve both roles.

### GPT-2's scaled residual init
Each residual block *adds* to the stream, $x_{\ell+1}=x_\ell+F_\ell(x_\ell)$. If every $F_\ell$ outputs unit-variance noise uncorrelated with $x_\ell$, the stream's variance grows linearly: $\mathrm{Var}(x_L)\approx1+L$ (Xiong et al.'s Lemma 2 gives $(1+\tfrac l2)d\le\mathbb E\|x_l\|^2\le(1+\tfrac{3l}2)d$ for pre-LN). GPT-2 (Radford et al., 2019, §2.3): "We scale the weights of residual layers at initialization by a factor of $1/\sqrt N$ where $N$ is the number of residual layers." With $N=2L$ residual additions ($L$ blocks × attention + FFN), scaling each block's output projection by $1/\sqrt{2L}$ makes the $2L$ contributions sum to variance ≈ 1 instead of $2L$. The right panel measures a 24-block pre-LN stack of FFN-style sub-layers (block G): standard Xavier grows the residual-stream std from 1.00 to 2.15 at block 6, 2.82 at block 12 and 3.86 at block 24 (≈ $\sqrt{1+0.6\,l}$); with $W_2/\sqrt{2L}$ it stays at 1.04 / 1.07 / 1.14. With pre-LN the stream's growth is partly harmless (each sub-layer normalizes its input), but each new block's addition is a shrinking fraction of a growing stream (block $l$ adds about $1/l$ of the variance), and the gradient scale falls with depth as in §18.5. The scaled init keeps the stream's scale near that of the input at every depth.

---

## 18.9 Mixed precision (block H)

For a unified treatment of rounding, accumulation, master weights, loss scaling and per-device autocast behavior, see Chapter 40 §§40.1–6; this section and Chapter 31 §31.8 are the short version.

### The three formats
A floating-point number is $\pm\,1.f\times2^{e}$: a sign bit, an exponent $e$ (range) and a fraction $f$ (precision). `torch.finfo` reports each type's range and the spacing of representable numbers just above 1.0 ("eps"), which is $2^{-(\text{fraction bits})}$:

| format | bits | sign / exponent / fraction | max | smallest normal | eps (spacing at 1.0) |
|---|---|---|---|---|---|
| float32 | 32 | 1 / 8 / 23 | $3.40\times10^{38}$ | $1.18\times10^{-38}$ | $1.19\times10^{-7}=2^{-23}$ |
| bfloat16 | 16 | 1 / 8 / 7 | $3.39\times10^{38}$ | $1.18\times10^{-38}$ | $7.81\times10^{-3}=2^{-7}$ |
| float16 | 16 | 1 / 5 / 10 | $65{,}504$ | $6.10\times10^{-5}$ | $9.77\times10^{-4}=2^{-10}$ |

bfloat16 is float32 with the low 16 fraction bits cut off: the **same range**, between 2 and 3 significant decimal digits instead of about 7. float16 spends its bits the other way: 3 more fraction bits than bf16 but only 5 exponent bits, so it overflows at 65,504 and underflows below $6\times10^{-5}$ (subnormals reach $6\times10^{-8}$).

Measured in torch (block H):
- $1+10^{-4}$ is representable in fp32 (1.0001000166, rounded in the 8th digit) but rounds to exactly **1.0 in bf16 and in fp16**; $1+10^{-3}$ survives in fp16 (1.0009765625) but not bf16; $1+10^{-2}$ becomes 1.0078125 in bf16. `test_bf16_cannot_represent_1_plus_1e4` asserts the first fact and the three eps values.
- $70{,}000$ is `inf` in fp16 and 70,144 in bf16. $10^{-8}$ is 0.0 in fp16 and $1.001\times10^{-8}$ in bf16.
- A $256\times256$ matmul has relative error $2.9\times10^{-3}$ in bf16 and $3.6\times10^{-4}$ in fp16 versus fp32. fp16 is the *more precise* of the two; bf16 is the safer one.

### Why bf16 needs no loss scaling and fp16 does
Gradients of a deep network are often $10^{-5}$ to $10^{-8}$ in size. In fp16 those underflow to zero (as $10^{-8}$ just did), and activations or attention scores of a few tens of thousands overflow to `inf`. **Loss scaling** fixes the underflow by multiplying the loss by a constant $S$ (say $2^{16}$) before `backward()`, so every gradient is $S$ times larger and lands in fp16's range, then dividing by $S$ in fp32 before the optimizer step; a *dynamic* scaler halves $S$ whenever an `inf`/NaN appears and slowly raises it otherwise ([`torch.amp.GradScaler`](https://docs.pytorch.org/docs/2.15/amp.html)). bf16 has fp32's exponent, so neither underflow nor overflow is a practical problem and no scaling is needed. That is why bf16 is the default on hardware that supports it (Chapter 12.3).

### Master weights in fp32
Low precision is for the *matmuls*; the parameters themselves are kept in fp32. Block H shows why: subtracting $10^{-3}$ from 1.0 one hundred times gives 0.9000 in fp32 and **1.0000 in bf16**: the bf16 spacing just below 1.0 is $2^{-8}=0.0039$, so each update is smaller than half of it ($0.0020$) and rounds away, every time. Typical Adam updates are $\eta\approx10^{-4}$ times a unit-size direction, so a bf16 weight of size ~0.1–1 would never move. The recipe is therefore: fp32 master weights and optimizer state ($m$, $v$), a bf16 copy of the weights used for forward and backward, fp32 accumulation inside the matmul kernels, and the update applied to the fp32 master.

### What `torch.autocast` does
```python
with torch.autocast("cpu", dtype=torch.bfloat16):   # "cuda" on a GPU
    logits = model(src, tgt_in)                      # matmuls run in bf16
    loss = label_smoothed_loss(logits.float(), tgt_out)
loss.backward()                                      # grads land in the fp32 parameters
opt.step()
```
Inside the context, autocast runs matmul-like operations in the low-precision type and uses operation- and device-specific dtype rules; explicit `.float()` casts keep the lab’s sensitive norm, softmax and loss calculations in fp32; parameters stay fp32 and so do their `.grad`s. Block H on CPU: output dtype `torch.bfloat16`, weight dtype `torch.float32`, `weight.grad` dtype `torch.float32`. GPU speed and peak-memory effects were subsequently measured in Chapter 32 §§32.8–9; autocast does not guarantee half the memory; block H is only about numerics. (On this CPU, bf16 *can* be faster for a whole training step: Chapter 19 Step 9b measured 168 s vs 338 s for one run. The gain depends on the kernels and shapes involved.)

Blackwell's fp8/NVFP4 formats and measured matmul errors: Chapter 28.9.


---

## 18.10 Reading loss curves (and what to do when training diverges)

Every curve in this chapter is a training loss on fresh random batches, which for the reversal task is also a validation loss (new digits every step). On real data keep both; Chapter 3.9 and `code/03_train_tiny_gpt.py` show the classic pattern where training loss keeps falling while validation loss turns up (overfitting). Things to recognize:

- **The first drop** (2.9 → 2.45 within the first few dozen steps of every run above) is the model learning the unigram statistics (the 2.447 floor). It tells you nothing about whether the model will learn the task; judge a run after it has had the chance to cross the "structure" floor (2.149 here) where it starts using the input.
- **Plateaus.** A flat stretch followed by a drop is common when the model must discover a mechanism (the cross-attention anti-diagonal of Chapter 9, induction heads in LLMs). A flat stretch with *shrinking* gradient norm (median 0.093 in the collapsed run, §18.6) is a trivial solution, not a plateau: lower the learning rate, add warmup, or switch to pre-LN.
- **Noise level.** The warmup-only run's jitter after step 300 is gradient noise times learning rate. Decay the rate, or increase the batch, to see the underlying trend. Smooth with a running mean before comparing runs.
- **Spikes** (a sudden jump by a factor of 2–10, then slow recovery) in long LLM runs are typically a bad batch or an attention-logit blow-up; gradient clipping, a lower $\beta_2$ (0.95), and restarting from the last checkpoint with a skipped batch are the standard responses.
- **Loss goes down but the model is bad.** (i) Label smoothing puts a floor under the loss (0.574 here; Chapter 10.3), so compare to the floor, not to 0. (ii) Loss is per token; a model can score well by nailing easy tokens (EOS, frequent words) and never read the input: look at exact match or BLEU. In §18.4 the 0.92-loss model gets 70% and the 0.69-loss model 96.5%. (iii) Teacher forcing hides exposure bias: a model that is good one token at a time can still derail when it decodes its own outputs (Chapter 10.1).
- **Double descent.** Test error can fall, rise, then fall again as model size or training time grows past the point where the model can fit the training set (Nakkiran et al., 2019). You will not see it in these small runs; it is why "bigger got worse" is not always the end of the story.

**When training diverges, in this order:**
1. Lower the peak learning rate by 3×, and add or lengthen warmup. (This fixed every failure in this chapter.)
2. Check the schedule code: is the scheduler stepping once per optimizer step? Is `lr` what you think at step 1? (`print(sched.get_last_lr())`.)
3. Pre-LN if you are post-LN (`pre_norm=True`).
4. Clip gradients at a few × the typical norm; log the norm every step.
5. Look for NaN sources: a fully masked attention row (Chapter 9's masks), `log(0)` in the loss, fp16 overflow (switch to bf16 or add a `GradScaler`).
6. Check the init: are the embeddings scaled, are the residual projections Xavier-sized, did you accidentally zero or double-initialize something?
7. Check the data: a wrong shift of the target (Chapter 7, "shifted right"), padding counted in the loss, a batch that is all padding.
8. Lower $\beta_2$ to 0.95–0.98 and raise $\epsilon$ to $10^{-8}$ if you were using $10^{-9}$ with bf16.
9. Only then change the architecture.

[Chapter 40](40_numerics_and_mixed_precision.md) treats number formats and mixed precision in depth.

---

## 18.11 Hyperparameters that matter most

Ordered by how often they decide whether a run works: peak learning rate and warmup; norm placement; $\beta_2$; batch size (in tokens); weight decay; clipping; initialization; precision. Values below are from the papers' text (the GPT-2 paper does not state its optimizer); Chapter 12.3 has the architectural side of the modern recipe.

| | Transformer base (2017, §5) | GPT-2 (2019) | GPT-3 (2020, §2.3, App. B, Table 2.1) | Llama 1 (2023, §2.3, Table 2) |
|---|---|---|---|---|
| norm placement | post-LN | pre-LN + final LN | pre-LN (as GPT-2) | pre-norm, RMSNorm |
| optimizer | Adam $(0.9, 0.98, 10^{-9})$ | not stated | Adam $(0.9, 0.95, 10^{-8})$ | AdamW $(0.9, 0.95)$ |
| peak learning rate | $\approx7\times10^{-4}$ (Eq. 3) | tuned per model | $6\times10^{-4}$ (125M) down to $0.6\times10^{-4}$ (175B) | $3\times10^{-4}$ (7B, 13B), $1.5\times10^{-4}$ (33B, 65B) |
| warmup | 4,000 steps | not stated | 375M tokens | 2,000 steps |
| decay | $1/\sqrt{\text{step}}$ | not stated | cosine to 10% over 260B tokens | cosine to 10% |
| weight decay | none stated | not stated | 0.1 | 0.1 |
| gradient clipping | none stated | not stated | 1.0 | 1.0 |
| batch | ~25k src + 25k tgt tokens | 512 sequences × 1024 ctx | 0.5M → 3.2M tokens (ramped from 32k) | 4M tokens |
| dropout | 0.1 | not stated | not stated | not stated |
| init | Xavier (authors' code, not the paper's text); embeddings $\times\sqrt d$ | residual weights $\times1/\sqrt N$ | as GPT-2 | not stated |
| precision | not stated (fp32 era) | not stated | not stated | not stated (bf16 is the modern default, Chapter 12.3) |
| training length | 100k steps (base) | not stated | 300B tokens | 1.0T / 1.4T tokens |

Reading across the row for $\beta_2$: 0.98 → 0.95 as models grew, i.e. a 50-step window became 20; across the learning-rate row: bigger models want smaller peak rates (GPT-3's Table 2.1 drops it 10× from 125M to 175B parameters). The paper's $\epsilon=10^{-9}$ is unusually small; modern recipes use $10^{-8}$, Adam's default (unverified: the common rationale that a larger $\epsilon$ protects $\sqrt{\hat v}+\epsilon$ from rounding noise in low-precision training is not stated in the GPT-3 or Llama papers).

---

## 18.12 Second-order methods: Newton's step, the Hessian, and why Adam is not Newton

The gradient tells us which way the loss rises. It does not tell us how quickly the slope changes as we move. A **second-order method** uses that change in slope: the curvature. Newton's method asks where a local quadratic model puts the minimum, then moves toward it.

The prerequisite pieces now fit together: [lesson 047, the Hessian and Taylor model](../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md), [lesson 048, conditioning and gradient descent](../prereq/lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md), [lesson 068, a Newton step as a linear solve](../prereq/lessons/08_deeper_linear_algebra/068_numerical_elimination_pivoting_and_backward_error.md), and [lesson 079, Newton's method for roots](../prereq/lessons/08_deeper_linear_algebra/079_polynomial_root_residuals_conditioning_and_newton_methods.md). Here we apply them to optimization. The root we seek is a zero of the **gradient**, not a zero of the loss.

### Fit a local bowl, then solve for its bottom

Hold the data fixed and write the loss as $f(\theta)$. The parameter vector $\theta$ has $P$ entries. A proposed change is the vector $p$, so the new parameters will be $\theta+p$. Define
$$g=\nabla f(\theta),\qquad H=\nabla^2 f(\theta),\qquad H_{ij}=\frac{\partial g_i}{\partial\theta_j}.$$
Read $H_{ij}$ as "how gradient coordinate $i$ changes when parameter $j$ changes." The **Hessian** $H$ is a $P\times P$ matrix. Its diagonal measures curvature along coordinate axes. Its off-diagonal entries describe coupling between coordinates.

Assume $f$ has continuous second derivatives near this interior point. Then $H$ is symmetric, and the second-order Taylor expansion is
$$f(\theta+p)=\underbrace{f(\theta)+g^\top p+\tfrac12p^\top Hp}_{q(p)}+r(p).$$
Here $q$ is the quadratic model, $g^\top p$ is the slope contribution, and $p^\top Hp/2$ is the curvature contribution. The transpose symbol $\top$ turns a column into a row. The remainder $r(p)$ is what the model misses; $r(p)/\|p\|^2\to0$ as a nonzero $p$ tends to zero. This is a **local** statement. It does not promise an accurate model for a long step. Lesson 047 proves the remainder statement from continuity of the Hessian.

First suppose $H$ is **positive definite**: $u^\top Hu>0$ for every nonzero vector $u$. Then the model curves upward in every direction and has a unique minimum. Find it one operation at a time:

1. Differentiate the model with respect to the step. Hold $\theta$, $g$ and $H$ fixed. In coordinate $k$, the constant $f(\theta)$ contributes zero and $g^\top p$ contributes $g_k$. Expand the quadratic term and apply the product rule:
   $$\frac{\partial}{\partial p_k}\left(\tfrac12\sum_{i,j}H_{ij}p_i p_j\right)
   =\tfrac12\sum_j H_{kj}p_j+\tfrac12\sum_i H_{ik}p_i
   =\tfrac12\bigl(Hp+H^\top p\bigr)_k=(Hp)_k.$$
   The last equality uses $H=H^\top$: the two equal contributions cancel the factor $1/2$. Thus $\nabla_p q(p)=g+Hp$.
2. Set that gradient to zero: $g+Hp=0$.
3. Move $g$ to the other side: $Hp=-g$.
4. Solve this linear system for $p$.
5. Add the step: $\theta_{\text{new}}=\theta+p$.

This is **Newton's step**. Writing $p=-H^{-1}g$ describes the answer, but the code solves the system without constructing the inverse. If $H$ is **singular**, meaning non-invertible, no unique solution exists: there are either no solutions or infinitely many. To see why, take a nonzero $u$ with $Hu=0$. If $p_0$ solves the system, then every $p_0+cu$ also solves it, for any scalar $c$. If $H$ has negative curvature, there is a direction $u$ with $u^\top Hu<0$. Along $p=tu$, the term $t^2u^\top Hu/2$ eventually dominates the linear term as $|t|$ grows. The model is unbounded below and has no minimum. A stationary point of that model cannot be its minimum.

**[from docs, opened 2026-12-08]** Boyd and Vandenberghe's [unconstrained-minimization slides](https://web.stanford.edu/class/ee364a/lectures/unconstrained.pdf), slides 9.2 and 9.20–9.21, assume "twice continuously differentiable" functions and describe the Newton point as one that "minimizes second order approximation". Their convex setting motivates the bowl case above; the positive-definite assumption is essential for our unique model minimum. [NumPy's `linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) describes its operation as "Solve a linear matrix equation" and requires a square, full-rank coefficient matrix (opened 2026-12-08).

### The bowl of §18.2, by hand

Use the same $f(x,y)=\tfrac12(x^2+100y^2)$ and start $\theta=(-9,1)$. Its Hessian is constant, so the Taylor model is the whole function: there is no remainder. Differentiate first:
$$g=\begin{bmatrix}x\\100y\end{bmatrix},\qquad
H=\begin{bmatrix}1&0\\0&100\end{bmatrix}.$$
At the starting point, $g=(-9,100)$. The solve separates into scalar equations:
$$p_x=9,$$
$$100p_y=-100,$$
$$p_y=-1.$$
Now add the step, coordinate by coordinate:
$$x_{\text{new}}=-9+9=0,$$
$$y_{\text{new}}=1-1=0.$$
One step reaches the minimum. Newton divides each slope by the matching curvature. Gradient descent with the chapter's $\eta=0.019$ instead multiplies $x$ by $0.981$ and $y$ by $-0.900$ on every step. It needs **240 updates** to bring the distance to the minimum below **0.01 times the starting distance**. That is our stopping rule, not a claim that floating-point iterates become exactly zero.

Why does the condition number set the count? Recall [§17.5](17_linear_algebra_deeper.md#175-eigenvalues-and-eigenvectors-briefly): an **eigenvector** $u\ne0$ satisfies $Hu=au$, and $a$ is its **eigenvalue**, the curvature in that direction. For a positive-definite quadratic, let $\mu$ and $L$ be the smallest and largest Hessian eigenvalues, and let $\kappa=L/\mu$. In an eigenvector direction with curvature $a$, gradient descent multiplies the error by $1-\eta a$. Balance the endpoint factors with opposite signs:
$$1-\eta\mu=-(1-\eta L)
\quad\Longrightarrow\quad 2=\eta(L+\mu)
\quad\Longrightarrow\quad \eta=\frac{2}{L+\mu}.$$
Their common magnitude is
$$\rho=1-\frac{2\mu}{L+\mu}=\frac{L-\mu}{L+\mu}=\frac{\kappa-1}{\kappa+1}.$$
In this two-direction example, both coordinates shrink in magnitude by exactly $\rho$ per update. Thus the relative distance after $t$ updates is $\rho^t$ for a nonzero starting vector. For $\kappa>1$, reaching a target $0<\delta<1$ needs
$$\rho^t\le\delta\quad\Longrightarrow\quad t\log\rho\le\log\delta.$$
Since $0<\rho<1$, $\log\rho<0$. Dividing by it reverses the inequality:
$$t\ge\frac{\log\delta}{\log\rho}.$$
Round up to an integer. When $\kappa=1$, $\rho=0$ and one update reaches the minimum; do not take $\log 0$. The script prints the iterated counts below. `code/test_newton_and_hessian.py` checks them against the formula. Even after tuning the constant rate this way, the count grows from **23** to **231** to **2303** as $\kappa$ grows from **10** to **100** to **1000**. The contraction derivation explains the counts; the tests check the arithmetic. This statement is about full-gradient descent on these fixed quadratics, with the stated start and target.

Run all the experiments in this section with:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/12b_newton_and_hessian.py
```

Check the counts and the other numerical claims with:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_newton_and_hessian.py code/test_optimizers.py -q -p no:cacheprovider
```

The script output is split below into its named blocks, in order. **[run here]**, CPU; the full transcript is saved in runs/18_newton/review_20261208_transcript.txt (local/historical artifact omitted). This supersedes the section's original transcript, which remains as historical evidence.

<!-- newton-output:A -->
```text
[A: quadratic and gradient descent]
H diagonal = (1, 100); start = (-9, 1)
loss = 90.5; gradient = (-9, 100)
Newton step = (9, -1); new point = (0, 0)
Newton distance <= 1e-12: True
GD eta = 0.019; coordinate factors = (0.981, -0.900)
GD first relative distance <= 0.01: step 240
kappa | eta = 2/(L+mu) | contraction | steps to relative distance <= 0.01
   1 | 1.000000 | 0.000000 | 1
  10 | 0.181818 | 0.818182 | 23
 100 | 0.019802 | 0.980198 | 231
1000 | 0.001998 | 0.998002 | 2303
```

### Change coordinates: what Newton and Adam share

> **Mental model:** Newton changes the geometry so that the local bowl has the same curvature in every direction. Adam changes coordinate scales using recent gradients. Similar-looking divisions can carry different information.

For the bowl above, the matrix form is $f(\theta)=\tfrac12\theta^\top H\theta$. The quadratic-form derivative just derived gives $g=H\theta$. Use $z=H^{1/2}\theta$. The symmetric square root of a positive-definite matrix multiplies each orthogonal eigenvector direction by the square root of its eigenvalue. Its inverse undoes that scaling. Since $H=H^{1/2}H^{1/2}$ and $H^{1/2}$ is symmetric,
$$f=\tfrac12\theta^\top H^{1/2}H^{1/2}\theta
=\tfrac12(H^{1/2}\theta)^\top(H^{1/2}\theta)
=\tfrac12\|z\|^2.$$
Every direction now has unit curvature. A gradient step with unit learning rate gives $\Delta z=-z$. Transform the step back:
$$p=H^{-1/2}\Delta z,$$
$$p=-H^{-1/2}z,$$
$$p=-\theta=-H^{-1}g.$$
That is the Newton step, since $g=H\theta$ implies $H^{-1}g=\theta$.

For a general positive-definite local model, the linear term remains. Use the step coordinates $z=H^{1/2}p$, so $p=H^{-1/2}z$. Substitution gives
$$q(H^{-1/2}z)=f(\theta)+(H^{-1/2}g)^\top z+\tfrac12\|z\|^2.$$
The current step is $p=0$, hence $z=0$. The gradient of this transformed model there is $H^{-1/2}g$, not zero. A unit-rate gradient step gives $\Delta z=-H^{-1/2}g$. Transform back:
$$p=H^{-1/2}\Delta z=-H^{-1/2}H^{-1/2}g=-H^{-1}g.$$
Recompute the geometry at each point. This is the change-of-variables interpretation in Boyd and Vandenberghe, slides 9.18 and 9.22 ([source](https://web.stanford.edu/class/ee364a/lectures/unconstrained.pdf), opened 2026-12-08; words relied on: "gradient descent after change of variables").

A **preconditioner** is a matrix used to rescale or mix the gradient before the update. Call it $M$, so a preconditioned gradient step is $-\eta Mg$. Newton uses $M=H^{-1}$ when $H$ is positive definite. RMSProp uses a diagonal matrix with entries $1/(\sqrt{v_{t,i}}+\epsilon)$. Adam uses the bias-corrected version $1/(\sqrt{\hat v_{t,i}}+\epsilon)$ and applies it to $\hat m_t$, the averaged gradient, rather than to $g_t$ alone.

What they share: each changes how much a gradient component moves the parameters. What they do **not** share: squared-gradient averages are not second derivatives. They depend on recent parameter positions, data and noise. They do not measure the off-diagonal couplings $H_{ij}$ or the signs of curvature. Even for a diagonal quadratic with minimum at the origin, $g_i^2=H_{ii}^2\theta_i^2$ depends on the current displacement. If the minimum is at $\theta^*$ instead, $g_i=H_{ii}(\theta_i-\theta_i^*)$, so $g_i^2=H_{ii}^2(\theta_i-\theta_i^*)^2$. Adam's "second moment" in §18.3 is a moment of the gradient, not a second-order derivative.

**[from docs, opened 2026-12-08]** Kingma and Ba's [Adam paper](https://arxiv.org/pdf/1412.6980), introduction and Algorithm 1, says "only requires first-order gradients" and uses an element-wise squared-gradient average. Hinton, Srivastava and Swersky's [lecture 6 slides](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), RMSProp slide, say "Keep a moving average of the squared gradient for each weight". Neither update computes a Hessian.

To expose the difference, rotate the bowl so its Hessian is
$$H=\begin{bmatrix}50.5&-49.5\\-49.5&50.5\end{bmatrix}.$$
The eigenvalues are still $1$ and $100$. At $(1,1)$ the gradient is $(1,1)$. Adam's first bias-corrected squared-gradient average is also $(1,1)$. Its scaling matrix is therefore a scalar times the identity: it changes the overall size, but leaves the condition number at **100**.

For any *fixed*, symmetric positive-definite preconditioner $M$, define $z=M^{-1/2}\theta$, so $\theta=M^{1/2}z$. Write the loss in these coordinates as $\tilde f(z)=f(M^{1/2}z)$. The chain rule, with $M^{1/2}$ symmetric, gives
$$\nabla_z\tilde f=M^{1/2}g,\qquad \nabla_z^2\tilde f=M^{1/2}HM^{1/2}.$$
A gradient step $\Delta z=-\eta M^{1/2}g$ becomes
$$\Delta\theta=M^{1/2}\Delta z=-\eta Mg.$$
This recovers the preconditioned update. With $M=H^{-1}$, the transformed Hessian is the identity. Block B measures the condition number of $M^{1/2}HM^{1/2}$. Even using the inverse of the actual Hessian's diagonal leaves **100** here: both diagonal entries are equal. Using the full inverse Hessian gives **1**. A diagonal rescaling cannot remove this off-diagonal coupling. This is a measured limitation of the frozen scaling matrix at this point; it does not predict a whole Adam trajectory, whose scaling and momentum keep changing.

<!-- newton-output:B -->
```text
[B: rotated curvature and diagonal scaling]
H rows = (50.5, -49.5), (-49.5, 50.5)
eigenvalues = (1, 100); condition = 100
at (1, 1): gradient = (1, 1)
first Adam v_hat = (1, 1); beta2 = 0.98; epsilon = 1e-9
condition after Adam diagonal scaling = 100
condition after inverse Hessian-diagonal scaling = 100
condition after full Newton coordinate change = 1
```

### A saddle is a root of the gradient too

The bowl argument needed positive curvature. Now let $f(x,y)=x^2-y^2$. Its gradient is $(2x,-2y)$ and its Hessian is the diagonal matrix
$$H=\operatorname{diag}(2,-2)=\begin{bmatrix}2&0\\0&-2\end{bmatrix}.$$
Read $\operatorname{diag}(2,-2)$ as "put 2 and −2 on the diagonal, with zeros elsewhere." Along $x$ it curves up; along $y$ it curves down. A symmetric matrix with both positive and negative eigenvalues is **indefinite**. The origin is a **saddle point**, not a minimum.

The Newton equations give $2p_x=-2x$, then $p_x=-x$. They give $-2p_y=2y$, then $p_y=-y$. So Newton moves straight to the saddle from any starting point. Starting at $(1,2)$, the loss **increases from −3 to 0**. Gradient descent at $\eta=0.1$ instead reaches $(0.8,2.4)$ and lowers the loss to **−5.12**. There is no finite minimum here: increasing $|y|$ keeps lowering the loss. Newton is solving for a stationary point, which is the wrong target in this example.

Positive curvature at the current point is still not enough for a safe **full** step. Take
$$f(x)=x^4/4-x^2/2,\qquad f'(x)=x^3-x,\qquad f''(x)=3x^2-1.$$
At $x=0.6$, the gradient is $-0.384$ and the curvature is $0.08$. Divide the negative gradient by the curvature: $p=0.384/0.08=4.8$. Add it: $x_{\text{new}}=5.4$. The model predicted a long downhill move, but the real curvature changed along the way. The loss rises from **−0.147600 to 197.996400**.

One repair is **damping**: add a positive number $\lambda$ to each Hessian eigenvalue by solving
$$ (H+\lambda I)p=-g.$$
Here $I$ is the identity matrix; $\lambda$ is a damping strength, not an eigenvalue label. This minimizes the modified model $q(p)+(\lambda/2)\|p\|^2$ when $H+\lambda I$ is positive definite. The added term penalizes long steps. For this saddle, $\lambda=3$ shifts the curvatures to $2+3=5$ and $-2+3=1$. At the same start $(1,2)$, $-g=(-2,4)$, so
$$5p_x=-2,\qquad p_x=-0.4,\qquad 1p_y=4,\qquad p_y=4.$$
Add the step to the start: $(1-0.4,2+4)=(0.6,6.0)$. The loss is **−35.64**.

For the quartic, $\lambda=1.2$ gives a step of $0.3$. The new point is $0.9$, and the loss falls to **−0.240975**. Blocks C and D compare the full and damped steps:

<!-- newton-output:C -->
```text
[C: saddle and damping]
f = x^2 - y^2; start = (1, 2); gradient = (2, -4)
H diagonal = (2, -2); Newton step = (-1, -2)
Newton point = (0, 0); loss -3.00 -> 0.00
GD eta = 0.1: point = (0.8, 2.4); loss = -5.12
damping = 3: shifted curvatures = (5, 1); step = (-0.4, 4.0)
damping = 3: point = (0.6, 6.0); loss = -35.64
```

<!-- newton-output:D -->
```text
[D: full-step overshoot]
f = x^4/4 - x^2/2; x = 0.6; g = -0.384; H = 0.08
full step = 4.8; new x = 5.4; loss -0.147600 -> 197.996400
damping = 1.2; step = 0.3; new x = 0.9; loss = -0.240975
```

The limits explain the tradeoff. If $H$ is positive definite and $\lambda\to0$, the step tends to Newton's step. If $\lambda$ is much larger than the magnitudes of the Hessian eigenvalues, then
$$p\approx-\frac{1}{\lambda}g.$$
Large damping approaches a short gradient-descent step, with effective learning rate $1/\lambda$. For an indefinite $H$, let $\mu$ again denote its smallest eigenvalue; it is now negative. Adding $\lambda I$ shifts each eigenvalue by $\lambda$, so $H+\lambda I$ is positive definite exactly when $\mu+\lambda>0$, or $\lambda>-\mu$. For a singular $H$, the zero-damping limit may not exist. At the saddle itself $g=0$, so damping alone still gives a zero step and cannot escape it.

Why does damping give a downhill direction? Let $A=H+\lambda I$ be symmetric positive definite and suppose $g\ne0$. Since $Ap=-g$, $p\ne0$, and
$$g^\top p=(-Ap)^\top p=-p^\top Ap<0.$$
The last inequality is the definition of positive definiteness. To see what it guarantees, shorten the step to $\alpha p$ with $\alpha>0$. The Taylor expansion is
$$f(\theta+\alpha p)-f(\theta)=\alpha g^\top p+\tfrac12\alpha^2p^\top Hp+r(\alpha p).$$
For fixed $p$, divide by $\alpha$ and let $\alpha\to0^+$. The quadratic and remainder terms tend to zero, leaving $g^\top p<0$. Thus every sufficiently short positive step lowers the loss. This guarantees a downhill **direction**, not that the whole step lowers the true loss. Check the new loss. Increase damping or shorten the step if the local model fails. **[from docs, opened 2026-12-08]** James Martens, [*Deep learning via Hessian-free optimization*](https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf), §2 and §4.1, writes that the model "may not have a minimum" and adds $\lambda I$ to its curvature matrix; §4.1 warns against moving "outside of the region" where the model is accurate. The examples above measure both failures directly.

### Why the chapter's Transformer does not use a dense Newton solve

Count the small **two-layer reversal model of §18.7**, not the base model of Chapter 8. Its configuration is in [`code/12_optimization_experiments.py`](../code/12_optimization_experiments.py), lines 536–538; lines 540–541 count the parameter groups. Its vocabulary comes from [`code/02_train_reverse_task.py`](../code/02_train_reverse_task.py), line 28. The new script instantiates that configuration and sums the actual parameter tensors, counting tied weights once. It reproduces the chapter's **229,376 + 4,928 = 234,304** parameters.

A dense Hessian stores one entry for every ordered pair of parameters. Thus it needs $P^2$ entries. With float32's measured **4 bytes per entry**, the allocation would be **219,593,457,664 bytes**, or **204.51 GiB**, for this small model alone. A GiB is $2^{30}$ bytes. This is storage arithmetic, not an allocation we made. It excludes the training graph, gradients, model and solve workspace. Storing only one symmetric triangle reduces storage by roughly half but keeps the quadratic growth.

Even after obtaining those entries, a conventional dense solve costs $O(P^3)$ arithmetic. In the **symmetric positive-definite (SPD)** case, Cholesky factorization writes the matrix as a triangular factor times its transpose; forward and backward substitution then solve for the step. The leading factorization cost is $P^3/3$ floating-point operations, plus $O(P^2)$ for the substitutions. Here that leading term is **$4.288\times10^{15}$ FLOPs**. It is a formula estimate, not a timing. An indefinite Hessian requires a suitable different factorization or a positive-definite modification.

**[from docs, opened 2026-12-08]** Boyd and Vandenberghe's [slide 9.38](https://web.stanford.edu/class/ee364a/lectures/unconstrained.pdf) states the Cholesky cost as $(1/3)n^3$ flops "for unstructured system". Martens's [§2](https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf) identifies the "quadratic relationship" between Hessian size and parameter count. Our counts explain why a full dense Hessian is unsuitable for the Transformer training loops here. They do not rule out methods that approximate curvature or use it without storing the matrix.

<!-- newton-output:E -->
```text
[E: chapter 18.7 reversal model storage]
parameters = 229,376 + 4,928 = 234,304
dense Hessian entries = 54,898,364,416
float32 bytes/entry = 4; total bytes = 219,593,457,664; GiB = 204.51
dense SPD Cholesky leading P^3/3 FLOPs = 4.288e+15 (formula, not timed)
```

### Ask for a product instead of the matrix

A **Hessian-vector product** asks for $Hv$ for one chosen vector $v$. Hold $v$ constant. First differentiate the loss to get $g$. Then take the scalar dot product $s=g^\top v=\sum_i g_i v_i$. Differentiate component by component, using $H_{ij}=\partial g_i/\partial\theta_j$:
$$\frac{\partial s}{\partial\theta_j}=\sum_i\frac{\partial g_i}{\partial\theta_j}v_i
=\sum_i H_{ij}v_i=(H^\top v)_j.$$
The fixed index $j$ selects a column of $H$, which is a row of $H^\top$. Thus
$$\nabla_\theta s=H^\top v=Hv.$$
The last equality uses Hessian symmetry. We get a vector with $P$ entries without constructing the matrix with $P^2$ entries.

The script's tiny model is a single tanh neuron, $\hat y=\tanh(ax+b)$, with parameter vector $\theta=(a,b)$. It uses the inputs and targets printed in block F. Its loss is the mean squared prediction error divided by $2$, plus $0.05(a^2+b^2)$. Tanh makes this example smooth, so the second derivatives exist. At $\theta=(0.2,-0.3)$, use the unit vector $v=(0.6,-0.8)$. The core code is:

```python
theta = torch.tensor([0.2, -0.3], dtype=torch.float64, requires_grad=True)  # (2,)
v = torch.tensor([0.6, -0.8], dtype=torch.float64)  # (2,), held constant
loss = tiny_loss(theta)  # (), defined in code/12b_newton_and_hessian.py
g, = torch.autograd.grad(loss, theta, create_graph=True)  # (2,)
s = torch.dot(g, v)  # ()
Hv, = torch.autograd.grad(s, theta)  # (2,)
```

With the tensor inputs used here, `torch.autograd.grad` returns a tuple with one gradient tensor per input tensor. Here `theta` is the only input tensor, so `g, = ...` unpacks the one-element tuple into `g`; `Hv, = ...` does the same. `create_graph=True` records the calculation of the gradient, so the next call can differentiate it. **[from docs, opened 2026-12-08]** The [PyTorch `autograd.grad` documentation](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html) says this option allows "higher order derivative products". The script uses float64 for the check and does not change the default dtype for other code.

Check the product against a central finite difference of gradients:
$$Hv\approx\frac{\nabla f(\theta+\delta v)-\nabla f(\theta-\delta v)}{2\delta}.$$
Both sides use the same model, data and parameter point. With $\delta=10^{-5}$, the largest absolute component error is at most **$10^{-7}$**. We print that comparison, not the rounding residue. Finite differences are a check, not the implementation used for the product.

Computing a product takes a small constant number of gradient-evaluation equivalents for a differentiable computation whose operations support these derivatives. The constant and graph memory depend on the implementation. It is not a claim of a fixed wall-clock ratio in PyTorch. **[from docs, opened 2026-12-08]** Barak Pearlmutter's [*Fast Exact Multiplication by the Hessian*](https://www.bcl.hamilton.ie/~barak/papers/nc-hessian.pdf), abstract, describes a product computation taking "about as much computation" as a gradient evaluation. The script uses automatic differentiation twice to obtain the same mathematical product. Products are affordable relative to storing the dense Hessian; repeated products still cost real forward and backward work.

One use is **power iteration**: repeatedly multiply a unit vector by $H$, then divide by the product's length. Use an **orthonormal eigenbasis**: a full set of mutually perpendicular unit eigenvectors, whose existence for symmetric $H$ is proved in lesson 047. In this basis, each multiplication scales each component by its eigenvalue. If one eigenvalue has strictly largest magnitude and the starting vector has a nonzero component in its direction, that component eventually dominates. For a positive-definite Hessian this identifies the largest eigenvalue. For an indefinite Hessian it can instead find the most negative eigenvalue if that has largest magnitude; do not silently call that the largest positive curvature.

After normalization, estimate the eigenvalue with $\hat a=v^\top Hv$, the **Rayleigh quotient** for a unit vector. Read $\hat a$ as "a hat," our estimate. For an exact eigenvector with $Hv=av$ and $\|v\|=1$,
$$v^\top Hv=v^\top(av)=a(v^\top v)=a.$$
The script performs **40** iterations using products only. It checks the result against a dense Hessian **only for this tiny model**, whose Hessian is positive definite at the chosen point. It also checks the **eigenvector residual** $\|Hv-\hat a v\|_2$, the length of the error in the eigenvector equation. This is zero for an exact eigenvector-eigenvalue pair. **[from docs, opened 2026-12-08]** Yao et al., [*PyHessian: Neural Networks Through the Lens of the Hessian*](https://arxiv.org/pdf/1912.07145), §III.A and Appendix Algorithm 2, give "Power Iteration for Top Eigenvalue Computation" using the gradient-dot-vector derivative above. The eigenbasis argument states the conditions our use needs.

<!-- newton-output:F -->
```text
[F: autograd Hessian-vector product]
tanh(a*x+b); inputs = (-1, 0, 1, 2); targets = (-0.5, 0, 0.5, 1)
loss = mean squared error / 2 + 0.05 * (a^2+b^2)
theta = (0.2, -0.3); vector = (0.6, -0.8); dtype = float64
H v = (0.474602, -0.369846)
central gradient difference: delta = 1e-05; max absolute error <= 1e-07: True
power iterations = 40; largest eigenvalue = 2.008688
dense tiny-model Hessian positive definite: True
power eigenvalue error <= 1e-10: True; eigenvector residual <= 1e-10: True
local quadratic GD eta ceiling = 2/L = 0.995675
```

Now connect this to learning rate. Let $L$ again denote the largest Hessian eigenvalue. For full-gradient descent on a positive-definite quadratic, every error component contracts precisely when $|1-\eta a|<1$ for every curvature $a$. Thus $0<\eta<2/L$, or, at a fixed positive rate, $L<2/\eta$. At equality the steepest component flips sign without shrinking. Block F's eigenvalue estimate gives the local quadratic ceiling **0.995675**, rounded to six decimal places. This is a diagnostic of that model at that point, not a recommended training rate for a Transformer.

**[from docs, opened 2026-12-08]** Cohen et al., [*Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*](https://arxiv.org/pdf/2103.00065), §2, derive divergence above this threshold for a quadratic: the component will "oscillate with exponentially increasing magnitude". Their qualification is crucial: the quadratic model freezes the curvature. Real training changes it, and momentum, Adam's evolving preconditioner, minibatch noise and nonsmooth points require additional analysis. This connects the curvature limit of §18.2 to the rate and warmup choices in §18.4 without claiming that one Hessian measurement proves their mechanism.

### What to remember

In §18.3, Adam buys a per-coordinate scale from squared-gradient history. Newton buys a local curvature correction by solving $Hp=-g$. On a positive-definite quadratic the latter removes the conditioning problem in one step; off that bowl it needs safeguards. The full Hessian and dense solve are too expensive for the chapter's Transformer. A Hessian-vector product lets us inspect curvature without paying for the full matrix. That is why the learning-rate, warmup and $\beta_2$ choices in §18.11 still matter: Adam has not secretly solved Newton's system.

**✅ Check yourself.** Start with the hand solve above, then cover it and derive the saddle step yourself. Explain why solving a zero-gradient equation can raise the loss. For a changed-input check, replace the quadratic start vector in your own copy of `quadratic_demo` with another nonzero vector while keeping its positive-definite Hessian. Predict what happens to the Newton step and to the tuned-GD relative-distance count before running it. Use the equation $g=H\theta$ and the contraction factor to explain the result, rather than treating a successful run as a proof for every loss. The author checks and their limits are recorded in runs/18_newton/NOTES.md (local/historical artifact omitted).

---

### 🔬 Do: an experiment, end to end

**Research move: a paired-seed intervention with a fixed stopping budget.** Each seed trains twice, with and without warmup, from the same initialization, batches and dropout draws, so the per-seed difference removes most of the seed-to-seed noise. Stopping at a fixed budget, whatever the curves look like, prevents "train until it looks good".

**Hypothesis:** warmup improves post-LN training at an aggressive peak rate. **Prediction:** the directions you wrote in 🧠 for final loss and for exact match, after 300 updates.

**Design.** Reuse the original `train_run` and `lr_schedule` definitions in `code/12_optimization_experiments.py`, including its reversal batches and evaluation. Pair seeds 0, 1 and 2 across two arms: constant learning rate 0.01 from step 1, and a 100-update linear ramp to 0.01 followed by that constant rate. Hold two layers, width 64, four heads, FFN width 256, batch 32, dropout 0.1, Adam settings, no clipping and 300 updates fixed. Score the same 256 fresh sequences with evaluation seed 1234. The no-warmup arm is the baseline.

**Metrics:** mean training loss over the final 50 updates (`final50_nats`) and exact sequence match on the 256 evaluation sequences (one sequence is $1/256 \approx 0.0039$, so exact match moves in steps of that size); `max_grad` is a diagnostic. **Error bar and variance source:** three paired training seeds. Report each seed's paired difference (warmup minus none) for both metrics and their range, not just the mean. The evaluation set is shared and fixed, so evaluation-item noise is *not* in that spread (see the follow-up question below).

**[run here]** on your CPU (about 20 s; no GPU, no downloads). The author's reference is committed in `runs/research/reference/ch18/`, so your run goes to `mine/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch18_warmup_sweep.py --out work/chapters/ch18/mine
```

Results table template: fill one row per arm; preserve every seed and failure.

| seed | warmup | steps | final50_nats | exact_match | max_grad |
| --- | --- | --- | --- | --- | --- |
| ____ | ____ | ____ | ____ | ____ | ____ |

Reference output **[run here]** on the x86 workstation (raw and full-precision values: `runs/research/reference/ch18/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch18; smoke=False
seed | warmup | steps | final50_nats | exact_match | max_grad
0 | 0 | 300 | 2.37062 | 0 | 3.19974
0 | 100 | 300 | 1.75623 | 0.0195312 | 3.19974
1 | 0 | 300 | 2.45054 | 0 | 4.47118
1 | 100 | 300 | 1.73538 | 0.0195312 | 4.47118
2 | 0 | 300 | 2.41011 | 0 | 5.26838
2 | 100 | 300 | 1.66378 | 0.0507812 | 3.19663
```

Compare your rows with these; CPU training can differ in late digits across library versions, so compare paired directions first. Why does lower teacher-forced loss not mean that reversal is solved? Do all paired seeds support the direction?

**What would change your mind:** a paired seed in which warmup *raised* final loss, or paired differences whose signs disagree, would refute "warmup helps at this rate" as a seed-robust claim. A lower-peak-rate constant schedule that matched the warmup arm would show that the benefit comes from smaller early steps in general, not from warmup specifically. **What this does not show:** that the task is solved (exact match stays low in every arm), that warmup is needed at lower rates or in pre-LN models, or which mechanism (gradient scale, Adam's early statistics or cumulative step size) caused the benefit.

### 🛠 Build: the artefact

Keep a paired warmup table and a decision memo separating a helpful intervention from a solved task in `work/chapters/ch18/mine/`. The driver saved `raw.txt`, `results.json` and `environment.json` there. Add `results.md` (your six rows and the three paired differences per metric), `decision_memo.md` (half a page: continue with warmup or not, at what claim strength, and an explicit sentence on whether the task is solved) and `abstract.md`. Compare with the author's `runs/research/reference/ch18/results.md`; do not copy it. Your log stays at `work/chapters/ch18/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch18; test -f $d/mine/results.json && grep -q '"smoke": false' $d/mine/environment.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/mine/results.json'));assert len(r)==6 and {x['warmup'] for x in r}=={0,100} and all(x['steps']==300 and 'exact_match' in x for x in r)" \
  && grep -qi 'paired' $d/mine/results.md && grep -Eqi 'not (yet )?solved|unsolved' $d/mine/decision_memo.md \
  && test "$(wc -w < $d/mine/abstract.md)" -ge 120 && ! cmp -s $d/mine/abstract.md runs/research/reference/ch18/abstract.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** run, filling this skeleton: **claim**: warmup helped every tested seed, but the shortened runs still rarely reversed a whole sequence. **Why**: smaller early updates changed the optimization trajectory; these measurements do not isolate the precise mechanism. **Evidence**: each seed's loss difference next to its exact-match difference. **Caveat**: specific to this peak rate, post-LN model and 300-update budget; exact match differences are a handful of sequences.

**Whiteboard task:** draw two learning-rate schedules with equal update counts; shade their unequal cumulative rates and explain why that matters to causal interpretation. Redraw it from memory tomorrow and next week; it joins the chapter's Check-yourself cards in the Anki export.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch18/mine/abstract.md` from your rows. The author's model below (also `runs/research/reference/ch18/abstract.md`) shows the structure; the done-when refuses a byte copy.

We repeated a warmup intervention using the tutorial’s post-LN reversal training code on CPU. Three paired seeds compared constant learning rate 0.01 with a 100-update linear warmup to that rate, holding the two-layer model, batch size 32 and 300-update budget fixed. Without warmup, final-window loss ranged from 2.37062 to 2.45054 nats and exact match was zero for every seed. Warmup reduced loss in every pair, yielding 1.66378 to 1.75623 nats and exact-match fractions from 0.0195312 to 0.0507812. The intervention therefore improved these runs without solving reversal. These measurements do not identify whether gradient scale, adaptive statistics or cumulative update size caused the benefit. They also do not establish that warmup is necessary at lower learning rates or in pre-LN models. A lower-peak-rate constant schedule is the next discriminating control, with paired initialization and data retained and both sequence accuracy and loss reported at the same stopping budget. Retain failed runs.

Research discussion:

- “Why not declare success from the loss decrease?” *Teacher-forced token loss rewards partial structure; exact sequence match remains low in every arm.*
- “Why not say this proves the gradient-scale explanation?” *Warmup changes several properties of the trajectory; compare a lower peak rate and then norm placement in separate controlled studies.*

**The senior-researcher follow-up question:** “Your exact-match gains are five to thirteen sequences out of 256, on one evaluation set. How much of that could be evaluation noise?” *A good answer computes the item-sampling standard error, $\sqrt{p(1-p)/n}$, which is about 0.009 at $p\approx0.02$ and $n=256$, and says the smallest gain is only about two such errors. It then notes that both arms are scored on the* same *256 items, so a paired per-item comparison is the right test, and that training-seed spread is a separate variance source that three seeds only begin to measure (Chapter 42).*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/chapters/ch18/log.md`. Fill **date/timezone; question; prediction before running; setup** (source hashes, controls and budget); **result** (all arms and raw paths); **interpretation; surprise; prediction score; decision; next** (one discriminating experiment, a minutes-scale cost ceiling and a stopping rule). Do not replace an incorrect prediction after seeing the output.

**Score the prediction** you wrote in 🧠 against your paired differences. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted lower loss *and* higher exact match with warmup and every seed agrees; **near** if the loss direction was right but you expected exact match to jump (for example, toward the 70% of §18.4's longer run) or to stay at zero; **miss** if you predicted that warmup would not lower the loss. Add one sentence on why, for example what you assumed about how much 300 updates can buy.

Open questions (real ones; the chapter does not settle them):

- [Would changing norm placement remove this dependence?](../paper/explainers/xiong_on_layer_normalization_2002.04745.md)
- [Which schedules transfer to the modern decoder-only lab?](19_build_a_modern_gpt.md)
- [Is the benefit warmup itself, or a fix for Adam's unreliable early second moment that a bias-aware optimizer could supply instead?](../paper/explainers/kingma_adam_1412.6980.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch18/log.md ABSTRACT=work/chapters/ch18/mine/abstract.md RESULTS=work/chapters/ch18/mine/results.md RAW=work/chapters/ch18/mine/raw.txt > work/chapters/ch18/critique_prompt.txt
```

Ask for scores on claim precision, design validity, evidence, communication and next step ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol). Save the exact critique and your three-line response (agree / disagree with evidence / next step) in the log, then make the highest-leverage revision. At the monthly [mentor review](../MENTOR.md), use this artefact as evidence for your five-skill self-score.

## ✅ Check yourself

1. The minibatch gradient's variance at $B=8$ was 5.158. Predict it at $B=128$ and compare with the measurement. *(Variance $\propto1/B$: $5.158\times8/128=0.322$; measured 0.314, within the noise of 16 repeats.)*
2. Derive the Adam bias correction: show $\mathbb E[m_t]=(1-\beta_1^t)\,\bar g$ for a constant-mean gradient. *(Unroll: $m_t=(1-\beta_1)\sum_{k=1}^t\beta_1^{t-k}g_k$; take expectations; the geometric sum $\sum_{k=1}^t\beta_1^{t-k}=(1-\beta_1^t)/(1-\beta_1)$ cancels the $(1-\beta_1)$, leaving $\bar g(1-\beta_1^t)$. Dividing by $(1-\beta_1^t)$ makes it unbiased.)*
3. What is the effective averaging window of $\beta_2=0.98$, and how much of the total weight sits inside it? *($1/(1-0.98)=50$ steps; $1-0.98^{50}=0.636$, about 63%. For 0.999 it is 1,000 steps and 0.632.)*
4. On $f=\tfrac12(x^2+100y^2)$ with $\eta=0.019$, by what factor does one SGD step multiply $y$? What happens at $\eta=0.19$? *($1-0.019\cdot100=-0.90$: sign flip, 10% shrink. At 0.19: $1-19=-18$, divergence. Momentum with $\beta=0.9$ at $\eta=0.019$ has effective step 0.19 along flat directions but stays stable because its limit is $\eta\lambda<2(1+\beta)=3.8$.)*
5. Why is `Adam(weight_decay=0.1)` not the same as `AdamW(weight_decay=0.1)`? Which parameter is affected more? *(Adam adds $\lambda\theta$ to the gradient and then divides by $\sqrt{\hat v}$, so parameters with large gradients are barely decayed (block C5: shrink $10^{-16}$ for the coordinate with gradient 100). AdamW decays every weight by $\eta\lambda\theta$ regardless of its gradient history.)*
6. Post-LN, no warmup, $\eta=10^{-2}$ ended at loss 2.440 with gradient norm 0.093 and no NaNs. Did it diverge? *(Yes, in the practical sense: 2.440 is within 0.01 of the unigram floor 2.447, exact match 0%, and the gradient has shrunk because it sits in a trivial flat basin. Divergence need not look like an explosion.)*
7. A 48-layer GPT-2 has $N=96$ residual additions. By what factor are the residual output projections scaled at init, and what would the residual-stream variance be after 96 unit-variance additions without it? *($1/\sqrt{96}\approx0.102$; without it, roughly $1+96=97$, i.e. std ≈ 10. Our 24-block measurement: std 3.86 unscaled vs 1.14 scaled.)*
8. Why does bf16 training not need loss scaling while fp16 does, and why must the master weights be fp32 in both cases? *(bf16 has fp32's 8-bit exponent: $10^{-8}$ gradients and $70{,}000$ activations are both fine; fp16 underflows the first to 0 and overflows the second to inf, so the loss is scaled up to move gradients into range. Master weights: an update of $10^{-3}$ to a weight of 1.0 is below half the bf16 spacing just below 1.0 ($2^{-8}=0.0039$, half is 0.0020) and rounds to nothing; 100 such updates left the bf16 weight at exactly 1.0000.)*

## Sources

All URLs were opened on 2026-12-08; the claim-by-claim record is in runs/review_20261208/cite-c/sources_checked_18_optimization.md (local/historical artifact omitted). Every measured number (blocks A–H, the warmup, layer-gradient, initialization and precision tables, the paired-seed runs) is this repository's own run and was not rechecked. The `torch.finfo` values in §18.9 and the arithmetic for the peak rates were recomputed here and agree.

**Primary sources**

1. Ashish Vaswani et al., "Attention Is All You Need" (2017), <https://arxiv.org/abs/1706.03762> (§3.4: "In the embedding layers, we multiply those weights by √d_model"; §5.1: batches of "approximately 25000 source tokens and 25000 target tokens"; §5.2: base models trained for "100,000 steps"; §5.3: Adam with β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹, Eq. 3, `warmup_steps = 4000`; §5.4: P_drop = 0.1; Table 3 row D: BLEU 24.6 with dropout 0.0 against 25.8 for the base model). The paper's text does not name an initializer; the authors' Tensor2Tensor code sets `initializer = "uniform_unit_scaling"` with `initializer_gain = 1.0` in `transformer_base`, which `optimize.py` maps to variance scaling with `mode="fan_avg", distribution="uniform"`, that is Xavier uniform: <https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py>, <https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/utils/optimize.py>.
2. Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization" (ICLR 2015), <https://arxiv.org/abs/1412.6980> (Algorithm 1: the two moment estimates, both bias corrections and ε outside the square root; "Good default settings ... are α = 0.001, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸").
3. Ilya Loshchilov and Frank Hutter, "Decoupled Weight Decay Regularization" (ICLR 2019), <https://arxiv.org/abs/1711.05101> (the weight decay "described by Hanson & Pratt (1988)"; Proposition 2, "Weight decay ≠ L2 reg for adaptive gradients"; Algorithm 2, line 12, the decoupled decay term of AdamW).
4. John Duchi, Elad Hazan and Yoram Singer, "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization", *Journal of Machine Learning Research* 12 (2011) 2121–2159, <https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf> (Adagrad).
5. Geoffrey Hinton with Nitish Srivastava and Kevin Swersky, "Neural Networks for Machine Learning", lecture 6 slides, <https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf> ("rmsprop: Keep a moving average of the squared gradient for each weight"; MeanSquare(w, t) = 0.9 MeanSquare(w, t−1) + 0.1 (∂E/∂w)²). RMSProp has no paper; these slides are its source.
6. Priya Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (2017), <https://arxiv.org/abs/1706.02677> ("Linear Scaling Rule: When the minibatch size is multiplied by k, multiply the learning rate by k", with a warmup phase).
7. Sam McCandlish et al., "An Empirical Model of Large-Batch Training" (2018), <https://arxiv.org/abs/1812.06162> (Eq. 2.9, the simple noise scale B_simple = tr(Σ)/|G|²; training "should parallelize almost linearly up to a batch size equal to the noise scale"; "the noise scale should increase during training").
8. Tom B. Brown et al., "Language Models are Few-Shot Learners" (GPT-3, 2020), <https://arxiv.org/abs/2005.14165> (§2.3: "We measure the gradient noise scale during training and use it to guide our choice of batch size"; Table 2.1: learning rates 6.0 × 10⁻⁴ for 125M down to 0.6 × 10⁻⁴ for 175B, batch sizes 0.5M to 3.2M; Appendix B: Adam with β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸, global-norm clipping at 1.0, cosine decay to 10% over 260 billion tokens, warmup over 375 million tokens, batch ramped from 32k tokens, weight decay 0.1; 300 billion training tokens).
9. Hugo Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023), <https://arxiv.org/abs/2302.13971> (§2.2: pre-normalization with RMSNorm; §2.3: AdamW with β₁ = 0.9, β₂ = 0.95, cosine schedule to 10% of the peak, weight decay 0.1, gradient clipping 1.0, 2,000 warmup steps; Table 2: learning rates 3.0e−4 and 1.5e−4, batch 4M tokens, 1.0T and 1.4T tokens).
10. Alec Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019), <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf> (§2.3: layer normalization moved to the input of each sub-block and one added after the final block; "We scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of residual layers"; context 1024 tokens, batch size 512; learning rate "manually tuned"; the largest model has 48 layers. The paper does not name its optimizer).
11. Ruibin Xiong et al., "On Layer Normalization in the Transformer Architecture" (ICML 2020), <https://arxiv.org/abs/2002.04745> (Lemma 1: E‖ReLU(X)‖² = ½σ²d; Lemma 2: (1 + l/2)d ≤ E‖x_l‖² ≤ (1 + 3l/2)d for Pre-LN; Theorem 1: last-layer gradient O(d√(ln d)) for Post-LN and O(d√(ln d / L)) for Pre-LN; Figure 3, gradient norms by layer in the 6-6 Transformer; §3.2: "the benefit of the warm-up stage may be not for a particular optimizer", from the SGD runs).
12. Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks" (AISTATS 2010), <https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf> (the "normalized initialization", uniform on ±√6/√(n_j + n_(j+1))).
13. Kaiming He et al., "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification" (2015), <https://arxiv.org/abs/1502.01852> (zero-mean Gaussian weights with standard deviation √(2/n_l) for ReLU layers).
14. Paulius Micikevicius et al., "Mixed Precision Training" (ICLR 2018), <https://arxiv.org/abs/1710.03740> (§3.1, "FP32 master copy of weights"; loss scaling against gradient underflow in half precision).
15. Preetum Nakkiran et al., "Deep Double Descent: Where Bigger Models and More Data Hurt" (2019), <https://arxiv.org/abs/1912.02292> (model-wise and epoch-wise double descent).
16. PyTorch documentation, version 2.15: [`torch.optim.SGD`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html) (the velocity form used in §18.3, which the page says "subtly differs from Sutskever et al."); [`torch.optim.Adam`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html) ("weight decay (L2 penalty)"); [`torch.optim.AdamW`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) ("weight decay does not accumulate in the momentum nor variance"); [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html) (norm "computed over the norms of the individual gradients of all parameters, as if ... concatenated into a single vector"; returns the "Total norm of the parameter gradients"); [`torch.nn.init`](https://docs.pytorch.org/docs/2.15/nn.init.html) (`xavier_uniform_` bound gain × √(6/(fan_in + fan_out))); [`torch.amp`](https://docs.pytorch.org/docs/2.15/amp.html) (autocast "ops run in an op-specific dtype chosen by autocast"; `GradScaler(init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000)`); [per-parameter options](https://docs.pytorch.org/docs/2.15/optim.html) (parameter groups).

**Secondary sources to expand with**

- Gabriel Goh, "Why Momentum Really Works", *Distill* (2017), <https://distill.pub/2017/momentum/>: the quadratic analysis behind §18.2, including the gradient-descent condition 0 < αλ_i < 2 and the momentum condition 0 < αλ_i < 2 + 2β.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press), Chapter 8, "Optimization for Training Deep Models", <https://www.deeplearningbook.org/contents/optimization.html>: SGD, momentum, Adagrad, RMSProp, Adam and initialization in one textbook treatment.
- Aston Zhang et al., *Dive into Deep Learning*, "Optimization Algorithms", <https://d2l.ai/chapter_optimization/index.html>: each optimizer with runnable code.
- The repository's explainers for [Adam](../paper/explainers/kingma_adam_1412.6980.md) and [Xiong et al.](../paper/explainers/xiong_on_layer_normalization_2002.04745.md), which this chapter already links.

**Unverified claims**

- Hanson & Pratt (1988) as the origin of weight decay (§18.3e): taken from Loshchilov and Hutter's citation; the 1988 paper itself was not opened.
- "Hinton, 2012" for RMSProp (§18.3c): the slides opened carry no date of their own; the year is the usual one given for the Coursera lecture.
- The heavy-ball amplitude decaying by √β per step in the oscillating regime (§18.2): confirmed here numerically (both eigenvalues of the update matrix have modulus 0.9487 at ηλ = 1.9, β = 0.9), not against a quoted sentence.
- "Some papers put ε inside the square root" (§18.3d): no specific paper was opened.
- The decay-exclusion conventions for biases, LayerNorm parameters and embeddings (§18.7), "Modern LLMs use AdamW" and "nearly every modern LLM is pre-norm" (§18.3e, §18.5), and "bf16 is the default on hardware that supports it" (§18.9): statements about common practice; GPT-3 and LLaMA (entries 8, 9) are the two recipes actually checked.
- The causes given for loss spikes and plateaus in §18.10 (a bad batch, an attention-logit blow-up, induction heads): practitioner lore, no source opened.
- The rationale for ε = 10⁻⁸ in low precision (§18.11): already labelled unverified in the text.
- `clip_grad_norm_` making the norm "exactly c" (§18.6): the documentation states the rescaling but not the small constant the implementation adds to the denominator, so the clipped norm can be very slightly below c; not checked against the source code.

Next: [Chapter 19: LAB: build a modern GPT from scratch (decoder-only, Llama-style) →](19_build_a_modern_gpt.md)
