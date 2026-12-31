# Chapter 41: Quantization and deployment: int8, int4 and NVFP4 on the Spark

> **Level:** 301–401, Part V (Going deeper). Assumes Chapters 1–26 and Part III, especially Chapters 11, 17, 22.11, 25, 28.9/28.12, 32.12 and 33.
> **Goal:** Quantize a real layer by hand, understand what the errors mean, use packed quantization tools, and choose a deployment format from measured quality, speed and memory.
> **Code:** `code/quant/quantize_basics.py`, `gptq_toy.py`, `perplexity_eval.py`, `bench_decode_quant.py`, `test_quant.py`. Evidence: `runs/41/` · notebook: [notebooks/nb41_quantization.ipynb](../notebooks/nb41_quantization.ipynb)

---

Quantization stores values on a smaller set of levels. It saves bytes but changes the computed function. We will measure those consequences separately.

All local outputs are **[run on the Spark]**, including CPU runs. **[expected]** labels predictions or unexecuted workflows; **[from docs]** labels primary-source product facts. Excerpts are marked. Full logs and commands are retained under `runs/41/`.

Commands start in `~/file.transformer`; the sources live in `code/quant/`.

### 🧠 Think: the question behind this chapter

Should compression minimize weight error or the errors that inputs actually expose? [Frantar and colleagues](../paper/explainers/frantar_gptq_2210.17323.md) asked how to compress large pretrained models without full retraining. Independent nearest rounding was the simple baseline; GPTQ compensates correlated output errors using calibration inputs. Our question is whether its local advantage survives a deliberately changed input scale. A calibration win alone cannot answer that deployment question.

Prediction: ____ (write it in your log before continuing). Write toy GPTQ's held-out output error as a fraction of round-to-nearest's (1.0 means no gain), then the same fraction after alternating input channels are multiplied by eight without recalibrating. Say whether the stress will push the fraction above 1.0, which would reverse the ordering.

## 41.1 Why bytes per generated token matter

> **Mental model — what**
>
> ```text
> prompt -> tokenizer -> prefill -> KV cache
> previous token -> every layer reads weights + old KV -> logits -> next token
>                         ^
>                 shared LPDDR memory bus
> ```
>
> **Why it clicks:** Single-stream decoding repeatedly brings a large model past a small amount of new input.
>
> **Misconception replaced:** A large tensor-core FLOP number guarantees fast chat generation.
>
> **How to prove it:** The inventory experiment below identifies the actual runtime; the arithmetic experiment converts bytes per step into a bandwidth ceiling. Compare its result with Chapter 32.12's measured decode step.

The CPU inventory reads host and package metadata. It establishes versions, not kernel support.

**[run on the Spark]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/41/inventory.py
```
```text
host example-gpu-host machine aarch64 python 3.12.3
torch 2.14.1+cu130
numpy 2.5.2
transformers 5.18.0
bitsandbytes 0.50.2
torchao 0.18.0
gguf 0.19.0
pytest 9.1.1
accelerate 1.15.0
nvidia-cusparselt-cu13 0.8.1
cmake /usr/bin/cmake gcc /usr/bin/gcc
abeada335e2e78bd3fe63febafab7e900ce75810
MemTotal MemTotal:       127598768 kB
torch CUDA runtime 13.0
chapter40 present False
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

What happens: Bash finds the explicitly named Python executable; that interpreter uses the shared venv's package paths; `import torch` loads its extension libraries; `importlib.metadata` reads installed distribution records; the script reads `/proc/meminfo` and asks the cloned repository for its commit. 

**Bandwidth** is bytes moved per second. Decode repeatedly traverses dense weights; Chapter 22.11 derives its memory limit. Chapter 25.4 similarly connects attention performance to traffic.

Let $N$ be the number of parameters read for one decode step, $b_w$ the stored bytes per weight, $C(T)$ the cache bytes read at context length $T$, and $\beta$ the attainable memory bandwidth in bytes per second. The simplest lower bound on time $t$ and upper bound on rate $r$ are

$$t\ge\frac{Nb_w+C(T)}{\beta},\qquad r=\frac{1}{t}\le\frac{\beta}{Nb_w+C(T)}.$$

This assumes one sequence. It ignores launches, nonlinear operations, unpacking, temporary buffers and imperfect reuse. It is a ceiling, not a prediction of the next benchmark's exact result. With a batch, several sequences can reuse the same weight read; their caches still grow separately. This is why Chapter 33.4 distinguishes aggregate throughput from one person's response speed.

The CPU arithmetic uses the **prior measured** reduction bandwidth from Chapter 28.4, rounded as in Chapter 28.12; it does not remeasure bandwidth.

**[run on the Spark; excerpt]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/quantize_basics.py --mode tables
```
```text
7B payload and ideal bandwidth ceiling, decimal GB, reference bandwidth=262 GB/s
fp16/bf16            weights=14.0000 GB ceiling=18.7143 tok/s
int8                 weights=7.0000 GB ceiling=37.4286 tok/s
int4/plain-fp4       weights=3.5000 GB ceiling=74.8571 tok/s
NVFP4+block-scale    weights=3.9375 GB ceiling=66.5397 tok/s
Ch32 exact shape: 6476697600 bf16 parameters; measured 70.497 ms -> 14.1850 tok/s; 262 GB/s weight-only ceiling=20.2264
```

For the nominal model, $N=7\times10^9$, $b_w=2$ and $\beta=262\times10^9$ give $t\ge14/262$ seconds, equivalently $r\le18.7143$ tokens/s. Changing $b_w$ changes the bytes, not the parameter count. Here is the same calculation in a comparison table.

| Nominal 7B representation | Weight payload, decimal GB | Weight-only ceiling at reference 262 GB/s |
|---|---:|---:|
| fp16 or bf16 | 14.0000 | 18.7143 tok/s |
| int8, no metadata | 7.0000 | 37.4286 tok/s |
| int4, no metadata | 3.5000 | 74.8571 tok/s |
| plain fp4, no metadata | 3.5000 | 74.8571 tok/s |
| NVFP4 including block scales | 3.9375 | 66.5397 tok/s |

**[expected: weight-only ceilings, calculated above]** Cache and non-quantized tensors are omitted. The format basis for the last row is [NVIDIA's NVFP4 description](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). Section 41.8 explains why that row differs from plain fp4.

The prior **14 tok/s bf16** result in [Chapter 32.12](32_profiling_and_optimization.md#3212-inference-profiling) used a specific random-weight architecture. Its `70.497 ms` step gives `14.1850 tok/s`; the exact parameter count gives a reference ceiling `20.2264 tok/s`. Neither is a newly measured quantized model. Compare identical architectures before claiming speedup.

Physically, the CPU submits operations through PyTorch; kernels on a CUDA stream read weights from unified memory, compute the next hidden states, read the attention cache, and write the new cache entries and logits. The CPU selects the next token and repeats. **Unified memory** means CPU and GPU share the physical memory pool on this system. It does not mean every repeated weight read is free, or that CPU offload gives another independent pool. Quantization works on the bytes flowing through this path.

## 41.2 Uniform quantization from scratch

> **Mental model — what**
>
> ```text
> real weights -> choose ranges -> integer codes + scales (+ zero points)
>                                              |
> input -> reconstruct approximate weights -> matrix multiply -> changed output
> ```
>
> **Why it clicks:** A quantized value is a location on a chosen grid, plus the information needed to interpret that grid.
>
> **Misconception replaced:** Casting a weight to an integer preserves its meaning, or rounding alone makes a low-bit kernel.
>
> **How to prove it:** Run the small grid experiment, then the actual-layer experiment. The first exposes reconstruction error; the second shows that choosing separate grids changes the output error.

The grid command runs deterministic NumPy examples on the CPU. It also samples the rounding-error distribution, so the variance derivation below has an observable counterpart.

**[run on the Spark]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/quantize_basics.py --mode demo
```
```text
affine: scale [0.28571429] zero [4.] codes [0 3 5 7] reconstruction [-1.142857 -0.285714  0.285714  0.857143]
symmetric: scale [0.33333333] codes [-3 -1  1  3] reconstruction [-1.       -0.333333  0.333333  1.      ]
Delta=0.25, analytic variance=0.00520833, sampled variance=0.00521258
int4 packed bytes plus fp16 scales per weight: [(32, 0.5625), (64, 0.53125), (128, 0.515625)]
MSE example 0.010000000000000018
cosine example 0.9981310335652204
```

### Affine: a spacing and an origin

An **affine** map scales a value and shifts its origin. Let $w$ be an original weight, $s>0$ its **scale**, $z$ an integer **zero-point**, and $q$ its stored integer code. A zero-point is the code representing the real value zero. Let $q_{\min}$ and $q_{\max}$ be the permitted integer endpoints. Quantization and reconstruction are

$$q=\operatorname{clip}\!\left(\operatorname{round}(w/s)+z,q_{\min},q_{\max}\right),\qquad \hat w=s(q-z).$$

`round` selects a nearest integer; `clip` limits codes to the endpoints. These implementations use ties-to-even rounding.

For an unsigned $b$-bit grid, $q_{\min}=0$ and $q_{\max}=2^b-1$. Our implementation expands the measured range to include zero, then sets

$$s=\frac{w_{\max}-w_{\min}}{q_{\max}-q_{\min}},\qquad
z=\operatorname{clip}\!\left(\operatorname{round}(-w_{\min}/s),q_{\min},q_{\max}\right).$$

$w_{\min}$ and $w_{\max}$ denote those expanded endpoints. Including zero matters for positive-only or negative-only arrays; a zero-point should still mean zero. An all-zero array gets a positive fallback scale and zero codes, avoiding division by zero.

In the executed example, $w=[-1,-0.4,0.2,1]$ and $b=3$. The code endpoints are zero and seven, $s=2/7$, and the rounded zero-point is four. The reconstructed array printed above differs from the endpoints: forcing the zero-point to be an integer shifts the grid. For $w=0.2$, the code is five and $\hat w=(2/7)(5-4)=0.285714\ldots$. Read the reconstruction rather than assuming both real endpoints remain exactly representable.

### Symmetric: zero stays at the centre

A **symmetric** quantizer uses $z=0$ and a grid centred on zero. Define $Q=2^{b-1}-1$, $a=\max_i|w_i|$, and $s=a/Q$. Then

$$q=\operatorname{clip}(\operatorname{round}(w/s),-Q,Q),\qquad \hat w=sq.$$

The symbol $i$ indexes values sharing one scale. This implementation deliberately leaves the most negative signed code unused so the positive and negative endpoints match. At int4 it uses codes from minus seven to seven. Other implementations use asymmetric signed endpoints; check the convention before comparing quantizers.

For the same example with $b=3$, $Q=3$ and $s=1/3$. The printed codes are `[-3 -1 1 3]`. The small positive weight becomes one-third, while the largest magnitudes reconstruct exactly. Affine and symmetric quantizers are alternative range choices, not two ways to spell the same code.

### Why the rounding-error variance is $\Delta^2/12$

Let $\Delta=s$ be the grid spacing and $e=\hat w-w$ the rounding error. Away from clipping, nearest rounding implies $|e|\le\Delta/2$. To estimate an average error, assume the position inside a grid cell is uniformly distributed. This is an approximation about the data, not a law applying to every trained weight.

The uniform density is $1/\Delta$ on $[-\Delta/2,\Delta/2]$. Symmetry gives $\mathbb E[e]=0$. Integrating the squared error gives

$$\operatorname{Var}(e)=\mathbb E[e^2]
=\frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2}e^2\,de
=\frac{1}{\Delta}\left[\frac{e^3}{3}\right]_{-\Delta/2}^{\Delta/2}
=\frac{\Delta^2}{12}.$$

$\mathbb E$ means expectation, or an average weighted by probability. `Var` means variance. The script uses $\Delta=0.25$ and samples the assumed distribution: analytic variance `0.00520833`, sampled variance `0.00521258`. Their difference is sampling error. It does not validate the uniform assumption for this model. Clipped outliers can have much larger errors; exact grid points have zero error. Errors can also correlate with inputs, which will matter in GPTQ.

### A short implementation you can rebuild

This is the symmetric per-output-channel core used in the NumPy implementation. `w` is a matrix with shape `(out, in)`; each row produces one output feature. The full file adds validation, padding for groups, affine ranges and zero handling.

```python
hi = 2 ** (bits - 1) - 1
scale = np.max(np.abs(w), axis=-1, keepdims=True) / hi  # (out, 1)
scale = np.where(scale == 0, 1.0, scale)               # (out, 1)
codes = np.clip(np.rint(w / scale), -hi, hi)           # (out, in)
w_hat = codes * scale                                 # (out, in)
```

The lines choose an endpoint, compute row scales with a retained broadcast axis, guard zero rows, round and clip dimensionless codes, then restore weight units. The executed demo uses these operations.

`quantize_torch` implements the same symmetric idea with PyTorch operations. It accepts a group size, pads the last input group with zeros, reshapes to `(out, groups, group_size)`, computes a maximum per group, rounds and casts to `int8`, reconstructs in fp32, and removes padding. The numerical tests compare it against NumPy. Those `int8` containers hold unpacked codes even for int4 and int3. They are teaching representations. Actual int4 packing stores multiple codes per byte and needs a compatible kernel.

### Per tensor, per channel, per group

**Per-tensor** means one scale for the entire weight matrix. **Per-channel** here means one scale for each output row of a PyTorch `Linear` layer. **Per-group** splits each row along its input dimension into contiguous groups; every group gets a scale. Channel can mean a different axis in another library. Always identify the matrix layout and the reduced axis.

An **outlier** is a value unusually large compared with most of the distribution. One outlier enlarges a shared scale, increasing the spacing for all its neighbours. A per-row grid confines that effect to its row. Smaller groups confine it further. They also cost more metadata and may execute less efficiently.

With packed int4 codes and one fp16 scale per group of $g$ weights, approximate bytes per weight are $b_w=0.5+2/g$. Here $g$ is group size, the half byte is the code payload, and the two bytes are the scale. The demo printed `0.5625`, `0.53125` and `0.515625` for groups of 32, 64 and 128. Zero-points, alignment and special tensors can add more. Do not quote these numbers as a complete checkpoint size.

Now run the real-layer command. It reads the cached model locally, runs a CPU forward pass on a fixed WikiText prefix, captures the first query projection's inputs, then quantizes its actual trained weights. It saves those inputs for the next section and draws the weight histogram.

**[run on the Spark; warnings omitted, numerical output intact]**
```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1 \
  .venv/bin/python code/quant/quantize_basics.py --mode layer
```
```text
real layer=model.layers.0.self_attn.q_proj; weights (896, 896) activations (256, 896)
weight absmax=1.226562, median abs=0.026978; activation absmax=2.915894
bits layout weight_MSE output_MSE mean_output_cosine
8 tensor     7.7651475e-06 9.4786599e-05 0.99989688
8 channel    4.7489638e-07 5.5736623e-06 0.99999404
8 group32    1.5642641e-07 1.6936663e-06 0.99999815
8 group64    2.0672573e-07 2.2385991e-06 0.99999750
8 group128   2.6377586e-07 2.9537721e-06 0.99999660
4 tensor     0.0015273389 0.039868053 0.96236300
4 channel    0.00015499996 0.0020235663 0.99784040
4 group32    5.1948136e-05 0.0005939728 0.99934471
4 group64    6.8363734e-05 0.00081734732 0.99910700
4 group128   8.6925829e-05 0.0010457864 0.99886626
3 tensor     0.0030563881 0.1851767 0.82063913
3 channel    0.00079100212 0.0093924562 0.98951566
3 group32    0.00027576601 0.003344743 0.99626613
3 group64    0.00036090348 0.0039600092 0.99555176
3 group128   0.00045772095 0.0053673158 0.99387288
saved runs/41/layer.pt and tutorial/figures/quant41_weights.png
```

What actually happens: `AutoTokenizer` reads the snapshot's vocabulary and tokenizer configuration; `AutoModelForCausalLM` reads the model configuration and safetensors checkpoint into CPU tensors. `local_files_only=True` prevents a model download. A **forward pre-hook**, a function called just before a module executes, records the input to `model.layers.0.self_attn.q_proj`. We remove the hook after the forward pass. The comparison uses $Y=XW^\top$ and $\hat Y=X\hat W^\top$ with identical $X$. It deliberately omits the projection bias from both sides, isolating the weight contribution. This is a layer reconstruction experiment, not a complete language-model quality evaluation.

**Mean squared error**, MSE, is the average squared difference between corresponding values. For $m$ compared values, $\mathrm{MSE}=m^{-1}\sum_{i=1}^m(u_i-v_i)^2$. The demo's arrays `[1,2]` and `[1.1,1.9]` give `0.010000000000000018`. **Cosine similarity** measures direction: $\cos(u,v)=u^\top v/(\|u\|_2\|v\|_2)$, where $\|u\|_2$ is Euclidean length. Those same arrays give `0.9981310335652204`. The layer table averages output cosine across token rows. A high cosine does not guarantee unchanged magnitude, logits, or decisions.

![Actual Qwen query-projection weight histogram and row maxima](figures/quant41_weights.png)

The log-count histogram exposes rare large weights; row maxima expose different ranges. Grouped int3 even beats tensor-wide int4 here. Range choice can matter as much as bit width, without guaranteeing the same ranking on every layer.

## 41.3 Activation outliers: what is quantized during a request?

> **Mental model — what**
>
> ```text
> checkpoint -> static weights W
> tokens -> changing hidden states X -> X W^T -> next hidden states
>                       |
>                optional activation quantizer
> ```
>
> **Why it clicks:** Weight errors are fixed after conversion; activation ranges are produced again by each request.
>
> **Misconception replaced:** A small weight histogram proves that all intermediate values can use the same low precision.
>
> **How to prove it:** The activation experiment below puts a large and a small input channel together, then moves scale between inputs and weights without changing the full-precision function.

This command multiplies small CPU arrays. Its deliberately constructed outlier lets us observe the mechanism without attributing that particular activation distribution to Qwen.

**[run on the Spark]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/quantize_basics.py --mode activations
```
```text
X [[1.0, 100.0], [2.0, -100.0]] W [[0.5, 0.02]] baseline [ 2.5 -1. ]
int8 per-tensor X [[0.7874015748031497, 100.0], [2.362204724409449, -100.0]] output [ 2.39370079 -0.81889764]
SmoothQuant identity [ 2.5 -1. ] smoothed int8 output [ 2.51968504 -1.01574803]
AWQ identity max error 0.0
```

An **activation** is a value produced as the network runs, such as a hidden-state coordinate. **Weight-only** quantization compresses the static matrices. The inputs and many operations still use bf16 or fp16. A kernel may unpack weights into registers and multiply them with those floating inputs. **Weight-and-activation** quantization also reduces the input precision for selected matrix multiplications. It can use low-precision tensor cores, but now input-range errors join weight errors.

W4A16 denotes four-bit weights and sixteen-bit activations for selected operations. Norms, softmax and logits can stay wider. **Accumulation**, adding dot-product terms, can use a different precision from the operands.

The experiment's $X$ has rows `[1,100]` and `[2,-100]`, while $W$ has the row `[0.5,0.02]`. One per-tensor activation scale must accommodate the large channel. The first channel's reconstructed values become approximately `0.787402` and `2.362205`. Its modest-looking errors matter because that channel is multiplied by the larger weight. The printed output shifts away from `[2.5,-1]`.

**LLM.int8()** addresses troublesome activation channels by splitting the calculation. In conceptual notation, partition input features into ordinary set $R$ and outlier set $O$:

$$Y=X_R W_R^\top+X_O W_O^\top.$$

$X_R$ and $W_R$ contain the same selected ordinary columns; $X_O$ and $W_O$ contain the outlier columns. The two products must cover matching features. In our example, $R$ is the first channel and $O$ the second: the ordinary contributions are `[0.5,1]`, the outlier contributions `[2,-2]`, and their sums are the printed reference outputs. **[from docs]** LLM.int8() combines vector-wise int8 computation with a higher-precision outlier path, rather than demanding that all activations fit one int8 representation. See the [LLM.int8() paper](https://arxiv.org/abs/2208.07339). Our two-channel arithmetic demonstrates the decomposition, not the library's full kernel.

**SmoothQuant** changes the range problem using an equivalent transformation. Choose positive input-channel scales $s_j$ and put them on the diagonal of matrix $S$. Then

$$XW^\top=(XS^{-1})(WS)^\top.$$

$S^{-1}$ divides each input column by its scale; $WS$ multiplies the matching weight columns by the same scales. Because these operations cancel inside each product, the floating-point function is preserved, up to numerical roundoff. The quantized approximations are not identical: the grids see different ranges.

The example chooses $s=[1,100]$. The transformed inputs have a much smaller disparity, and the second weight changes from `0.02` to `2`. The script prints identical unquantized outputs and a closer activation-only int8 output. In that toy, the transformed weights remain floating point. It does **not** prove a complete W8A8 recipe would have the same error.

**[from docs]** SmoothQuant uses calibration statistics to migrate part of the activation-range difficulty into weights before weight-and-activation quantization. **Calibration** means collecting representative inputs and statistics before deployment; it is not ordinary gradient training. See the [SmoothQuant paper](https://arxiv.org/abs/2211.10438). Its balancing procedure is more careful than our chosen diagonal scale. Use representative text, lengths and prompt templates: a range measured on one corpus need not cover every deployment request.

Step by step, the central command creates $X$ and $W$, computes the reference product, chooses an activation scale, rounds and reconstructs $X$, and observes the changed product. It then constructs $S$, divides the input columns, multiplies the weight columns, proves the unquantized identity, and repeats activation rounding. The right diagnostic lever is changing ranges while preserving the original product: it separates the exact transformation from the later approximation.

## 41.4 GPTQ and AWQ: optimize the effect, not just the weight error

> **Mental model — what**
>
> ```text
> calibration text -> layer inputs X -> correlations / channel importance
>                                      |
> original W -> round selected values -> compensate or rescale -> quantized W
> held-out inputs -> reference output vs quantized output -> reconstruction test
> ```
>
> **Why it clicks:** A weight error matters through the input directions that actually multiply it.
>
> **Misconception replaced:** The nearest weight, considered alone, always gives the nearest layer output.
>
> **How to prove it:** Run the toy GPTQ command. First inspect the constrained two-weight update; then compare calibration and held-out output errors on a real-layer submatrix.

The command is CPU-only. It uses `layer.pt` from Section 41.2, so its calibration activations are trained-model values rather than independent Gaussian noise.

**[run on the Spark]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/gptq_toy.py
```
```text
H= [[2.0, 1.0], [1.0, 2.0]] H_inverse= [[0.6666666666666666, -0.1234567890053333], [-0.1234567890053333, 0.6666666666666666]]
w= [0.3 0.4] q0= 0.25 delta= [-0.05   0.025] new= [0.25  0.425]
quadratic loss cost= 0.001874999999999999 predicted= 0.001874999999999999
without compensation cost= 0.0024999999999999988
actual layer submatrix (64, 128) calibration (128, 128) held-out (128, 128)
RTN: weight_MSE=5.2476062e-05, calibration_output_MSE=0.0001312801, heldout_output_MSE=0.00011312605
toy-GPTQ: weight_MSE=0.00022751201, calibration_output_MSE=1.346506e-05, heldout_output_MSE=4.9616979e-05
```

### Deriving the one-row compensation update

Chapter 17.6 compressed a matrix by dropping singular directions. Quantization keeps the matrix shape but constrains its entries to grids. Both need a definition of “close.” Plain **round-to-nearest**, RTN, minimizes a local weight distance. GPTQ instead uses a layer reconstruction objective.

Let $X\in\mathbb R^{n\times d}$ contain $n$ calibration input rows, each with $d$ features. Let $w\in\mathbb R^d$ be one output row written as a column vector. Its output is $Xw$. If we change the row by $\delta$, squared output error is

$$L(\delta)=\frac{1}{n}\|X\delta\|_2^2
=\frac12\delta^\top H\delta,\qquad H=\frac{2}{n}X^\top X.$$

$H$ is the **Hessian**, the matrix of second derivatives of this quadratic objective. Its diagonal measures the squared activity of each feature; off-diagonal entries record feature correlations. The factor of two follows from differentiating the squared loss. Changing the loss convention changes that factor, but not the compensation direction.

Suppose we commit coordinate $j$ to its grid value $q_j$. Define $e=w_j-q_j$, so the required change is $\delta_j=-e$. Let $a_j$ be the coordinate basis vector, with one at position $j$ and zero elsewhere. Minimize the quadratic subject to $a_j^\top\delta=-e$. With Lagrange multiplier $\lambda$, the constrained expression is

$$\mathcal L=\frac12\delta^\top H\delta+\lambda(a_j^\top\delta+e).$$

Differentiation with respect to $\delta$ gives $H\delta+\lambda a_j=0$, hence $\delta=-\lambda H^{-1}a_j$. Enforcing the constraint gives $\lambda=e/(H^{-1})_{jj}$. Therefore

$$\boxed{\delta=-\frac{e}{(H^{-1})_{jj}}H^{-1}_{:,j}},\qquad
L_{\min}=\frac{e^2}{2(H^{-1})_{jj}}.$$

The subscript `:,j` means the whole column. The constrained coordinate reaches its rounded value. Other coordinates move to cancel some output change. This is the **Optimal Brain Surgeon**, OBS, compensation idea applied to a quantization constraint. “Second order” refers to curvature information from $H$, not a second training pass.

The printed worked example uses $H=[[2,1],[1,2]]$, $w=[0.3,0.4]$ and $q_0=0.25$. The error $e=0.05$ leads to $\delta=[-0.05,0.025]$, so the updated row is `[0.25,0.425]`. The quadratic cost becomes approximately `0.001875`, compared with `0.0025` when only the rounded coordinate moves. Both enforce the same rounded first weight. The correlated second feature absorbs some of its effect.

Previously committed coordinates must remain fixed. Our toy carries the inverse Hessian on the still-adjustable coordinates. After committing its first coordinate, the remaining inverse is

$$A_{\text{next}}=A_{rr}-\frac{A_{r0}A_{0r}}{A_{00}},\qquad A=H_{\text{active}}^{-1}.$$

$r$ means all active coordinates after the first. For the printed inverse, the remaining scalar becomes $2/3-(-1/3)^2/(2/3)=1/2$, the inverse of the remaining Hessian entry two. This inverse downdate prevents compensation from reopening a previously fixed decision.

### What our toy implements, and what production GPTQ adds

`obs_round` freezes a symmetric grid per row, computes a damped Hessian, inverts it, then sequentially rounds a column and compensates every active row. **Damping** adds a positive multiple of the identity to stabilize an inverse when calibration features are redundant or insufficient. Here the multiple is the code's `damping` fraction times the mean Hessian diagonal, with a tiny fallback for zero inputs. The default fraction and fallback are explicit algorithm settings in the executed file; they are not measurements of model quality.

The central loop is short enough to trace:

```python
rounded = np.clip(np.rint(work[:, j:j+1] / scale), -hi, hi) * scale  # (out, 1)
error = work[:, j:j+1] - rounded                                    # (out, 1)
q[:, j:j+1] = rounded                                               # (out, 1)
work[:, j:] -= error * inv[0:1, :] / inv[0, 0]                        # (out, active)
inv = inv[1:, 1:] - np.outer(inv[1:, 0], inv[0, 1:]) / inv[0, 0]      # (active-1, active-1)
```

The first line rounds the **currently compensated** weights. The second measures the new rounding discrepancy. The third commits it. The fourth adjusts the active coordinates. The last removes the committed coordinate from the inverse problem; the full implementation guards the final scalar case. The emitted toy result runs this exact loop.

The submatrix dimensions and calibration/held-out split are printed above. Omitted columns are omitted from both products. Both halves come from the same sequence, so this is a weak generalization test.

Notice that toy GPTQ's **weight** MSE rises while its output errors fall. The objective predicted that possibility. This is the 🧠 question answered for one layer: should compression minimize weight error or the error that inputs expose? The two printed rows are the measurement. GPTQ's weight MSE is about 4.3 times RTN's, yet its held-out output MSE is about 0.44 times RTN's (4.9616979e-05 against 0.00011312605). That rules out "the smaller weight error gives the better layer" for this matrix. It does not rule out a different ordering on inputs unlike the calibration half, which is what the 🔬 block's stress test probes. It does not promise improvement for every held-out distribution, or for full-model perplexity. Our implementation is deliberately small and computationally expensive; forming a dense inverse for every huge layer this way is unsuitable for a deployment converter.

**[from docs]** Production GPTQ scales this idea with efficient blocked second-order updates: see the [paper](https://arxiv.org/abs/2210.17323) and [original implementation](https://github.com/IST-DASLab/gptq). The full library is **unverified here**. Its checkpoint still needs a compatible packed kernel.

### AWQ: protect important channels by rescaling

**Activation-aware Weight Quantization**, AWQ, uses activation information to decide which weight channels deserve protection. A weight multiplying frequently large inputs can affect the output more than an equally sized weight on a quiet channel. AWQ searches scaling choices before rounding, rather than using our sequential inverse-Hessian update.

The algebra is the same exact identity from Section 41.3: $XW^\top=(XS^{-1})(WS)^\top$. If a sensitive weight column is scaled up before quantization, dividing its corresponding activation column can reduce the **effective** output error after rounding. However, the shared weight scale can also change; multiplying every weight by the same constant does not magically improve a uniformly rescaled grid. Relative channel scales and the group structure matter.

The earlier experiment printed `AWQ identity max error 0.0`. That proves the reversible rescaling, not an AWQ calibration search or a quality improvement from AWQ. **[from docs]** The [AWQ paper](https://arxiv.org/abs/2306.00978) and [author implementation](https://github.com/mit-han-lab/llm-awq) describe activation-guided scaling and deployment. The full AWQ library is **unverified here**. Keep calibration text separate from the evaluation slice when using either full method. Otherwise you are measuring how well the converter adapted to its own examples.

## 41.5 Tools on the Spark: representation meets execution

> **Mental model — what**
>
> ```text
> HF files -> converter / quantizer -> packed tensors or GGUF file
> prompt -> runtime -> dispatch -> matching unpack / low-precision kernels -> GPU
>                       ^
>               architecture + dtype + layout
> ```
>
> **Why it clicks:** A compressed checkpoint is a contract between its converter and its executing runtime.
>
> **Misconception replaced:** A package importing successfully, or an aarch64 wheel existing, proves every GB10 kernel works.
>
> **How to prove it:** The lock experiment proves serialized access; the bounded model experiments below prove that the selected representation executes, and measure whether it helps.

Before GPU work, the short locked probe queried compute processes and CUDA device properties. A graphics desktop differs from competing compute work.

**[run on the Spark]**
```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  .venv/bin/python runs/41/gpu_probe.py
```
```text
pid, process_name
GPU NVIDIA GB10 capability 12 1 total_memory_bytes 130661138432
12:58:27 up  4:41,  3 users,  load average: 7.39, 3.79, 1.55
```

`flock` acquires an **advisory lock**, a kernel-maintained agreement attached to an opened file. Other cooperating jobs opening this lock file wait until the holder releases it. `timeout` starts only after `flock` has acquired the lock. Putting it inside is intentional: its runtime cap applies to the job, not to time spent waiting in the queue.

This CPU helper holds its own separate proof lock, tries a nonblocking competitor, waits for its child, and tries again. `-n` returns immediately instead of waiting.

**[run on the Spark]**
```bash
.venv/bin/python runs/41/lock_proof.py
```
```text
holder acquired advisory lock
second nonblocking flock exit= 1
holder exit= 0
after holder exits flock exit= 0
```

Nonzero exit means the second caller could not acquire the lock; closing the holder releases it. Never unlink the shared lock during work: a new inode could break mutual exclusion.

### Packages and bitsandbytes

We attempted the authorized installation using `uv` in the sandboxed shell first; the Snap wrapper failed before installing. Running the same scoped install on the host succeeded. This is a shell distinction, not evidence that the host driver needs reinstalling.

This resolves allowed packages into the shared venv, placing downloads under `UV_CACHE_DIR`. It requests no torch upgrade.

**[run on the Spark]**
```bash
UV_CACHE_DIR=$PWD/runs/41/uv_cache /snap/bin/uv pip install \
  --python .venv/bin/python torchao bitsandbytes gguf
```
```text
Resolved 41 packages in 407ms
Downloading bitsandbytes (22.7MiB)
Downloading nvidia-cusparselt-cu13 (210.8MiB)
 Downloaded bitsandbytes
 Downloaded nvidia-cusparselt-cu13
Prepared 2 packages in 3.35s
Uninstalled 1 package in 0.82ms
Installed 2 packages in 3ms
 + bitsandbytes==0.50.2
 ~ nvidia-cusparselt-cu13==0.8.1
```

What happens: the resolver compares requested packages with installed distribution metadata; it selects compatible wheel tags for this Python and aarch64 platform; the installer downloads missing distributions to its cache and installs their files into the specified venv. The recorded inventory before and after confirms torch's version. `torchao` and `gguf` were already present. `bitsandbytes` was added; its existing cuSPARSELt dependency was reinstalled at the same recorded version. The full failure and successful installation logs are preserved in the report.

**bitsandbytes** replaces selected Hugging Face linear modules with its quantized implementations. The actual loader in our benchmark uses `BitsAndBytesConfig(load_in_8bit=True)` for `bnb8`, and `load_in_4bit=True` with `bnb_4bit_quant_type='nf4'` for `bnb4`. The latter uses **NF4**, a nonuniform codebook designed around a normalized weight distribution; it is not uniform int4 and it is not NVIDIA NVFP4. BF16 remains its selected computation dtype. The additional `bnb8_fp16` case supplies FP16 input tensors; its baseline is recorded too.

**[from docs]** See the [Hugging Face integration](https://huggingface.co/docs/transformers/quantization/bitsandbytes) and [bitsandbytes platform requirements](https://huggingface.co/docs/bitsandbytes/main/en/installation). Those describe the interface and support expectations. The measured result below is the evidence for this exact wheel, checkpoint and compute capability; a different layer shape can still take a different path.

### torchao: replace the weight representation

**torchao** is PyTorch's quantization toolkit. We call `quantize_` with `Int8WeightOnlyConfig()` or `Int4WeightOnlyConfig(group_size=128)`, filtering to linear modules except `lm_head`. A **tensor subclass** can change how operations dispatch. The reported weight type and real forward pass check the selected path.

**[from docs]** The [torchao inference guide](https://docs.pytorch.org/ao/stable/workflows/inference.html) distinguishes these weight-only configurations from activation quantization. Here the installed version's source was also inspected: its int4 default packing is `PLAIN`, and unsupported group dimensions can be skipped. Therefore count actual transformed modules and inspect a weight; merely choosing the configuration is insufficient. Our table uses eager execution, without claiming a compiler-tuned result.

The entry point loads the cached model, prefills, warms and times decode, evaluates WikiText, and writes JSON. Execution success and steady performance are separate checks.

**[run on the Spark; result record, warnings in the full log]**
```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python \
  code/quant/bench_decode_quant.py --mode bf16 --device cuda
```
```text
{"block": 256, "decode_repeats": [152.0689192688902, 153.2058146755523], "decode_steps": 32, "device": "cuda", "linear_weight_type": "Parameter", "mode": "bf16", "nll": 3.1652011646943934, "ppl": 23.693509851126137, "prompt_tokens": 10, "scored_tokens": 1020, "snapshot": "7ae557604adf67be50417f59c2c2f167def9a775", "status": "ok", "storage_bytes": 988065792, "text_sha256": "c3364d97d33129a5bd5247cc8d9e0d3116d4fd36feb0fa0e49f41c101353ca7b", "tok_s": 152.63736697222123, "token_sha256": "f20fba98c5f79e69ef05a770128e2ba12f302fa51acb0e4d181700edb4758264"}
```

The bounded helper skips saved cases and runs missing modes using the same implementation. Results in Section 41.6 come from its JSON records.

**[run on the Spark; batch completion output]**
```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  HF_HUB_DISABLE_PROGRESS_BARS=1 TORCHINDUCTOR_CACHE_DIR=$PWD/runs/41/inductor \
  TRITON_CACHE_DIR=$PWD/runs/41/triton .venv/bin/python runs/41/run_tools.py
```
```text
PRESERVED bnb8 ok
PRESERVED bnb4 ok
PRESERVED ao8 ok
PRESERVED ao4 failed
START ao4_tile
END ao4_tile seconds 4.51
START fake8
END fake8 seconds 1.32
START fake4
END fake4 seconds 1.31
START fake3
END fake3 seconds 1.29
```

The default torchao int4 case failed with `ImportError: Requires mslk >= 1.0.0`; this path is **unverified**. The installed `TILE_PACKED_TO_4D` alternative executed and has its own row. No extra package was installed. Bitsandbytes int8/4 both executed on capability 12.1. Its BF16 int8-input run emitted repeated casts to fp16. A separate FP16-input check removed that warning but remained slower than the FP16 baseline; the warning alone does not explain the result.

For every case, Python constructs the model, the quantizer changes selected weight objects, and forward calls enter PyTorch dispatch. The chosen kernel must interpret packed codes and metadata correctly. The benchmark keeps its cache between single-token forwards. GPU execution is asynchronous, so it synchronizes before and after timing. It excludes model loading, prompt prefill and initial decode warmup. The result is a narrow eager decode measure, not end-to-end server latency or tokens delivered over a network.

### llama.cpp: a standalone runtime and a portable file

**GGUF** is a container format holding tensor data, tensor types and model/tokenizer metadata. **llama.cpp** is a C/C++ inference runtime that can read those files and execute them with backends such as CUDA. Conversion changes names, layouts and file organization; quantization subsequently changes tensor representation. Keeping those steps separate preserves an unquantized baseline.

The runtime clone stays under `runs/41/`, with its commit recorded. The build helper selects the existing CUDA compiler and architecture, limits CPU parallelism, and builds the listed targets without installing system packages.

**[run on the Spark; selected configuration/completion lines]**
```bash
timeout 600 bash runs/41/build.sh
```
```text
-- CMAKE_SYSTEM_PROCESSOR: aarch64
-- Found CUDAToolkit: /usr/local/cuda/targets/sbsa-linux/include (found version "13.0.88") 
-- Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a
-- Using CMAKE_CUDA_ARCHITECTURES=121a CMAKE_CUDA_ARCHITECTURES_NATIVE=No CUDA devices found.-real
[100%] Built target llama-cli-impl
[100%] Built target llama-cli
[ 98%] Built target llama-bench-impl
[100%] Built target llama-bench
[100%] Built target llama-quantize-impl
[100%] Built target llama-quantize
[100%] Built target llama-perplexity-impl
[100%] Built target llama-perplexity
```

CMake generates instructions; host compilers build C/C++; `nvcc` builds CUDA code; linking produces executables and libraries. The sandboxed build shell could not detect the GPU, so the explicit architecture avoids native-detection ambiguity.

The CPU converter maps Qwen tensors and vocabulary into GGUF. Subsequent CPU quantizers write separate files, preserving the F16 baseline.

**[run on the Spark; selected real log lines]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/41/llama.cpp/convert_hf_to_gguf.py \
  runs/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --outfile runs/41/qwen-f16.gguf --outtype f16
```
```text
INFO:hf-to-gguf:Model architecture: Qwen2ForCausalLM
INFO:gguf.gguf_writer:runs/41/qwen-f16.gguf: n_tensors = 290, total_size = 988.2M
INFO:hf-to-gguf:Model successfully exported to runs/41/qwen-f16.gguf
```

These CPU quantization commands select Q8_0 and Q4_K_M recipes. The CUDA-linked binary probes its backend in the sandboxed shell, reports no device, and performs conversion with CPU threads. No CUDA model inference occurs in these commands.

**[run on the Spark; selected size/warning lines]**
```bash
timeout 120 runs/41/llama.cpp/build/bin/llama-quantize \
  runs/41/qwen-f16.gguf runs/41/qwen-q8_0.gguf Q8_0 4
timeout 120 runs/41/llama.cpp/build/bin/llama-quantize \
  runs/41/qwen-f16.gguf runs/41/qwen-q4_k_m.gguf Q4_K_M 4
```
```text
Q8_0:
llama_model_quantize_impl: model size  =   942.43 MiB (16.00 BPW)
llama_model_quantize_impl: quant size  =   500.79 MiB (8.50 BPW)
Q4_K_M:
llama_model_quantize_impl: model size  =   942.43 MiB (16.00 BPW)
llama_model_quantize_impl: quant size  =   373.71 MiB (6.35 BPW)
llama_model_quantize_impl: WARNING: 144 of 290 tensor(s) required fallback quantization
```

Q4 is a recipe, not a guarantee that every tensor uses four bits. This checkpoint has incompatible block dimensions; fallback types raise effective bits per weight. Report warnings and actual file bytes.

This helper runs the three files through `llama-bench` and `llama-perplexity`, then attempts short CLI generation. It requests GPU offload and records CUDA backend selection, with individual and outer timeouts.

**[run on the Spark]**
```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  .venv/bin/python runs/41/llama_jobs.py
```
```text
START f16_bench
END f16_bench exit 0 elapsed 3.2034912449998956
START f16_ppl
END f16_ppl exit 0 elapsed 1.214032263000263
START q8_bench
END q8_bench exit 0 elapsed 1.4521835039995494
START q8_ppl
END q8_ppl exit 0 elapsed 0.9718640409992076
START q4_bench
END q4_bench exit 0 elapsed 1.1080433520000952
START q4_ppl
END q4_ppl exit 0 elapsed 0.8663940219994402
CLI exit 1
```

All benchmark/perplexity cases succeeded. The initial CLI flags failed (`error: invalid argument: --no-conversation`); the corrected short command below succeeded. These are preserved separate logs, not a hidden successful retry.

Inference reads GGUF metadata, builds the model, loads packed CUDA buffers, allocates cache, tokenizes input and schedules graph operations. Kernels interpret codes and scales; logits select the next token. The synthetic benchmark and CLI answer are separate workloads.

The corrected command removes the unsupported flags while preserving the short prompt and generation cap. Its single-turn setting exits after the response.

**[run on the Spark; CLI excerpt]**
```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  runs/41/llama.cpp/build/bin/llama-cli -m runs/41/qwen-q4_k_m.gguf \
  -ngl 99 -p 'Explain why quantization saves memory.' -n 32 -t 4 --single-turn --temp 0
```
```text
> Explain why quantization saves memory.
Quantization is a technique used in machine learning and deep learning to reduce the number of bits required to represent data, thereby reducing the amount of memory needed for storage

[ Prompt: 1770.1 t/s | Generation: 292.2 t/s ]


Exiting...
```

**TensorRT-LLM/NIM [from docs, unverified here].** [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) consumes Model Optimizer checkpoints; [NIM](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) lists GB10 for selected profiles. Check model and hardware rows together. No container or existing vLLM image was run. Chapter 33 and `code/nvidia/export_notes.md` explain these serving layers.

## 41.6 Quality: perplexity, size and speed on the same evidence

> **Mental model — what**
>
> ```text
> fixed test text -> fixed token IDs -> reference / quantized model logits
> ground-truth next IDs ---------------------------> summed negative log likelihood
> fixed scored-token count ------------------------> mean loss -> exp -> perplexity
> ```
>
> **Why it clicks:** Quantization quality is a comparison of probabilities on identical targets under an identical scoring policy.
>
> **Misconception replaced:** Similar-looking generated paragraphs, or incomparable perplexity numbers, prove a conversion is lossless.
>
> **How to prove it:** Run the CPU baseline evaluator and the evidence-summary command. Inspect the scored-token count and compare deltas within each evaluator family.

**Perplexity**, introduced in Chapters 10 and 16, is the exponential of mean negative log probability assigned to the real next tokens. Let $p_i$ be the probability assigned to target token $i$ and $M$ the number of scored targets. Then

$$\mathrm{NLL}=-\frac{1}{M}\sum_{i=1}^M\log p_i,\qquad \mathrm{PPL}=\exp(\mathrm{NLL}),\qquad
\Delta\mathrm{PPL}=\mathrm{PPL}_{q}-\mathrm{PPL}_{\text{baseline}}.$$

The logarithm is natural, so loss is measured in **nats**, the natural-log unit of information. PPL is dimensionless. Higher probability on the actual targets means smaller NLL and PPL. The arithmetic script's example, mean NLL two, gives `7.38905609893065`; increasing mean NLL to `2.01` adds `0.07426124838854253` to PPL. Delta PPL is not the same quantity as delta NLL.

Our test text is a fixed character prefix from WikiText-2 raw test data. **[from docs]** The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) describes the dataset. The data helper saves its text checksum. The Hugging Face evaluator takes the first token prefix specified in the script, with no chat template and no additional special tokens. It evaluates full disjoint blocks and intentionally omits cross-block prediction targets.

This is a reproducible short slice, **not standard full WikiText perplexity**. Encyclopedia continuation is also distinct from chat quality.

This CPU fp32 evaluator verifies the scoring path. GPU quantized deltas use the GPU baseline, avoiding fp32/BF16 comparison drift.

**[run on the Spark; result record, warnings in the full log]**
```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= HF_HUB_DISABLE_PROGRESS_BARS=1 \
  .venv/bin/python code/quant/perplexity_eval.py --device cpu
```
```text
{"block": 256, "nll": 3.1642101811427694, "ppl": 23.670041602828036, "scored_tokens": 1020}
```

`shifted_nll` implements the essential alignment:

```python
prediction = logits[:, :-1].float().reshape(-1, logits.shape[-1])  # (B*(T-1), V)
target = ids[:, 1:].reshape(-1)                                   # (B*(T-1),)
loss_sum = F.cross_entropy(prediction, target, reduction="sum")   # scalar
```

Here $B$ is batch size, $T$ block length and $V$ vocabulary size. The lines remove unpaired final logits, pair each earlier prediction with the next token, and sum losses. Dividing by total targets weights positions correctly. Full blocks avoid padding and partial-block ambiguity.

Execution loads tokenizer and model, slices input blocks, obtains logits without a cache, aligns next-token targets, sums fp32 cross-entropy, divides by target count, and exponentiates. `inference_mode` disables gradient tracking; parameters never update.

The summary reads saved records and computes deltas without launching a model.

**[run on the Spark]**
```bash
.venv/bin/python runs/41/summarize.py
```
```text
HF: identical text/token hashes; block=256; scored_targets=1020; deltas vs CUDA bf16
mode                 tracked_MB   decode_tok_s      PPL     delta_PPL
bf16                    988.066        152.637  23.6935      +0.0000
fp16                    988.066        145.969  23.6635      -0.0300
fake8                   988.066        135.594  23.7966      +0.1030
fake4                   988.066        134.799  32.1219      +8.4284
fake3                   988.066        132.545 391.5805    +367.8870
bnb8                    630.239         34.326  23.9269      +0.2334
bnb8_fp16               630.239         38.682  23.8423      +0.1488
bnb4                    451.326        136.623  26.9474      +3.2539
ao8                     631.760        116.587  23.7654      +0.0719
ao4 FAILED: ImportError: Requires mslk >= 1.0.0
ao4_tile                484.651        102.204  30.4548      +6.7613
GGUF: separate native scoring, context=512; chunks=2; scored_targets=510; deltas vs native F16
format               file_bytes  decode_tok_s      PPL    delta_PPL
f16                   994157056        218.120  14.2540      +0.0000
q8                    531068416        337.524  14.2450      -0.0090
q4                    397808128        395.019  14.5263      +0.2723
```

**[run on the Spark]** The summary above is the precision × size × decode rate × PPL × delta table. “tracked_MB” uses decimal megabytes; `fake` rows still store BF16 weights. GGUF sizes are filesystem bytes. The two tables have separate baselines and cannot be merged into one delta column.

The Hugging Face size column reports tracked backing tensor storage, not process RSS or total GPU memory. **RSS** is resident memory attributed to a process; it includes more than weights. The counter follows torchao tensor subclasses and deduplicates tied storage. It counts registered parameters and buffers; unregistered bitsandbytes state can add bytes, so its size is a lower bound. Temporary workspaces, library allocations and the cache add memory on top. The GGUF column is an actual on-disk byte count, including metadata and tokenizer content. These definitions are deliberately different: do not compare them as if they were identical measurements.

`fake8/4/3` reconstruct rounded groupwise weights into dense BF16 parameters. They test quality, not packed-kernel acceleration; timing variation is not integer speedup. Embeddings, head, norms and biases stay at baseline precision.

GGUF perplexity uses the same saved text but a different scoring policy. In the inspected llama.cpp source, default perplexity scores the later half of each context chunk. Our run uses the context and chunk settings recorded above; the summary reports the resulting scored count. Its F16 baseline is the comparison point for Q8_0 and Q4_K_M. Different context exposure, tokenization conventions and precision mean its PPL must not be subtracted from Hugging Face's baseline. A shared filename alone does not make the evaluations equivalent.

**The deployment question this table answers.** The chapter's practical question is which format to deploy on the Spark at what quality cost. The measurement is the delta column against each table's own baseline: on this 1,020-target slice, 8-bit variants stay within +0.24 PPL of BF16 (bnb8 +0.2334, the smallest ao8 +0.0719), while 4-bit Hugging Face variants cost +3.25 to +8.43, and GGUF Q4_K_M costs +0.2723 against its own F16. That rules out "every 4-bit path costs the same quality": within the Hugging Face table alone, bnb4 (+3.2539) and fake4 (+8.4284) differ by a factor of about 2.6, and the GGUF delta cannot be compared with either because its baseline differs. It does not settle which is better for your use: the slice is short, the two tables have different baselines, and one run per row gives no interval. Chapter 42 supplies the uncertainty.

“Lossless” needs a stated meaning. Integer grid rounding is generally mathematically lossy: different original values can map to one code, so reconstruction cannot recover all originals. In deployment discussions, **effectively lossless** usually means the tested tasks stay within an accepted quality tolerance. It is a claim about evidence and requirements, not bitwise identity. An observed negative delta on a short slice also does not establish an overall improvement; rounding can help that slice by chance.

Choose tolerances first. Include your languages, long prompts, structured output, code and numerical tasks. Chapter 42 expands this evaluation.

## 41.7 KV-cache quantization: a separate growing memory bill

> **Mental model — what**
>
> ```text
> weights: fixed after load
> request -> each layer creates K and V -> append to this sequence's cache
> next token query -> read old K/V -> attention -> append again
> ```
>
> **Why it clicks:** Weight compression reduces a fixed cost; cache compression reduces a cost that grows with context and concurrent sequences.
>
> **Misconception replaced:** An int4 checkpoint means the runtime's KV cache is also int4.
>
> **How to prove it:** The table experiment computes the cache independently of weight precision; compare its combined-memory rows.

This CPU command repeats the saved arithmetic from Section 41.1; the following excerpt isolates cache accounting. It writes no model tensors.

**[run on the Spark; excerpt]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/quantize_basics.py --mode tables
```
```text
GQA KV: bytes/value=2 B/token=131072 context=32768 total=4.294967296 GB
GQA KV: bytes/value=1 B/token=65536 context=32768 total=2.147483648 GB
7B combined @32768 context: weight GB | bf16 KV GB | int8/fp8 KV GB
bf16 14.000000 18.294967 16.147484
int8 7.000000 11.294967 9.147484
int4 3.500000 7.794967 5.647484
NVFP4 3.937500 8.232467 6.084984
MHA KV @32768, 32 KV heads bf16 GB= 17.179869184
```

Let $L$ be layer count, $H_{kv}$ the number of key/value heads, $D_k$ the width of each head, $b_{kv}$ bytes per cache value, $T$ cached tokens per sequence, and $B$ the number of sequences. Ignoring scales, alignment and paging, stored cache bytes are

$$C_{\text{stored}}=2LH_{kv}D_kb_{kv}TB.$$

The leading two counts keys and values. **Grouped-query attention**, GQA, shares KV heads among several query heads; use KV head count, not query head count. In the executed hypothetical 7B GQA example, $L=32$, $H_{kv}=8$, $D_k=128$, $T=32768$ and $B=1$. BF16 uses $b_{kv}=2$, giving `131072 B/token` and `4.294967296 GB` of cache. Int8 or fp8 payload uses one byte, giving `65536 B/token` and `2.147483648 GB`. Scales and runtime bookkeeping make actual allocation larger.

| Nominal 7B weight format | Weight payload GB | Weights + BF16 KV GB | Weights + int8/fp8 KV payload GB |
|---|---:|---:|---:|
| bf16 | 14.000000 | 18.294967 | 16.147484 |
| int8 | 7.000000 | 11.294967 | 9.147484 |
| int4 | 3.500000 | 7.794967 | 5.647484 |
| NVFP4 with block scales | 3.937500 | 8.232467 | 6.084984 |

**[expected: arithmetic above, one GQA sequence at the stated context]** This uses Chapter 22.4's architecture formula, not an observed allocation. Runtime precision choices are documented in [TensorRT-LLM's quantization guide](https://nvidia.github.io/TensorRT-LLM/features/quantization.html). These low-precision KV paths are **unverified here**.

The Chapter 32 7B-shaped benchmark instead has full multi-head KV: using the script's alternate KV-head count gives `17.179869184 GB` at the same context. Model size alone does not determine cache size. Extra sequences multiply cache demand; they do not multiply the shared weight allocation.

With quantized KV, each new token's keys and values are scaled and encoded when appended. Later attention reads their codes and scales and reconstructs values inside a compatible kernel. Errors in keys alter attention scores and hence softmax weights; errors in values alter what gets averaged. A small perplexity delta at short context cannot establish that long-context retrieval remains accurate. Section 41.3's activation-range concerns return here because KV entries are activations, not static checkpoint weights.

Fp8 and int8 share a payload width but have different value sets and scaling. Both cache writes and attention reads need compatible kernels. Stored cache bytes are not an exact measurement of attention traffic.

## 41.8 NVFP4 on Blackwell: a codebook with two levels of scale

> **Mental model — what**
>
> ```text
> floating values -> tensor scale -> short blocks -> block scales + E2M1 codes
> runtime -> read codes and both scales -> supported Blackwell kernel -> output
> ```
>
> **Why it clicks:** The small floating codebook gets usable range from its surrounding scales.
>
> **Misconception replaced:** FP4 is simply int4 renamed, or a dtype name alone supplies a fast matrix multiply.
>
> **How to prove it:** The CPU arithmetic experiment enumerates the positive codebook and accounts for block-scale bytes. Its reconstruction example is conceptual, not a native NVFP4 kernel test.

**[run on the Spark; excerpt]**
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/quant/quantize_basics.py --mode tables
```
```text
E2M1 positive levels [0.  0.5 1.  1.5 2.  3.  4.  6. ] example [0.7 1.7 2.6 5.4] -> [0.5 1.5 3.  6. ]
NVFP4 block bytes= 9.0 bytes/weight= 0.5625 7B storage with tensor scale= 3937500004.0
```

[Chapter 57 §57.3](57_nemotron.md#573-formats-and-execution-on-gb10) checks NVFP4's 4.5 bits per weight byte for byte, and separates NVFP4 storage from Marlin W4A16 execution on GB10.

**[from docs]** NVFP4 uses E2M1 element codes: a sign bit, exponent bits and a fraction bit. It associates an E4M3 scale with each block of sixteen values and an additional fp32 tensor scale. Blackwell has hardware support, but an executing stack must support the model and packing. See [NVIDIA's format explanation](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). Chapter 28.9 introduced the format; [Chapter 40.7](40_numerics_and_mixed_precision.md#407-fp4-and-nvfp4-two-layers-of-scale) illustrates its decoding scales.

E2M1 spacing is nonuniform. The printed positive levels are not an evenly spaced integer grid. In the unscaled codebook example, `0.7` selects `0.5`, `1.7` selects `1.5`, `2.6` selects `3`, and `5.4` selects `6`. These values were rounded by a CPU nearest-level lookup. Negative values use the corresponding sign. This demonstration does not implement scale calibration, hardware packing or an NVFP4 GEMM.

For an element code $c_i$, block scale $s_b$ and tensor scale $s_t$, conceptual reconstruction is $\hat w_i=c_i s_b s_t$. Here $i$ identifies an element and $b$ identifies its block. With both scales set to one, the printed codebook example is also a worked reconstruction example. Scales let the same small codebook describe blocks at different magnitudes.

Our byte arithmetic counts a block's code payload plus its scale: `9.0` bytes per block and `0.5625` bytes per weight. For nominal 7B weights, adding a tensor scale gives the printed `3937500004.0` bytes in the deliberately single-tensor abstraction. Real models have many tensors, padding, and wider-precision exceptions. This explains why a plain half-byte weight estimate overstates compression.

**[expected]** The reference-bandwidth weight-only ceiling is `66.5397 tok/s` for that nominal scaled payload. It is a capacity/traffic estimate, not measured Spark NVFP4 decode. [TensorRT-LLM's hardware matrix](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) lists NVFP4 for client Blackwell, but does not list sm121 separately; compatibility of any selected model/runtime combination remains **unverified here**.

**[from docs]** [NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/guides/1_quantization.html) inserts quantizers, calibrates on representative inputs, and exports deployment representations. It also offers training-based refinement for quantization error. Producing a checkpoint and consuming it are distinct stages. We did not install Model Optimizer, execute NVFP4 kernels, or measure NVFP4 quality on this Spark.

The conversion path is load → choose recipe → calibrate → encode → export → load in a supporting runtime → evaluate held-out quality and latency. Scale, packing and scheduling choices all matter.

## 41.9 Choosing and deploying on the Spark

> **Mental model — what**
>
> ```text
> application requirements -> representative evaluation -> format + runtime
> actual weights + cache + workspace + OS -> fit check
> prompt / template -> measured latency and quality -> deploy / reject
> ```
>
> **Why it clicks:** Deployment is accepting a tested combination under a memory and latency budget.
>
> **Misconception replaced:** If weight bytes fit in total RAM, the model is deployable with any context and batch.
>
> **How to prove it:** Run the architecture accounting and CPU tests below. Their outputs expose the missing cache term and check the numerical mechanisms before selecting a runtime.

The architecture command adds cache bytes to grouped-int4 weight estimates. These are explicit illustrative architectures, not specifications inferred from the parameter label. It is the right first capacity check because the weight-only table misses a request-dependent allocation.

**[run on the Spark]**
```bash
.venv/bin/python runs/41/extra_arithmetic.py
```
```text
7B GQA example int4-g128 weights GB= 3.609375 bf16 KV GB= 4.294967296 total GB= 7.904342296
14B GQA example int4-g128 weights GB= 7.21875 bf16 KV GB= 6.442450944 total GB= 13.661200944
70B GQA example int4-g128 weights GB= 36.09375 bf16 KV GB= 10.73741824 total GB= 46.83116824
H inverse remaining: 2/3 - (1/3)^2/(2/3)= 0.5
4 blocks of 256 HF scored targets= 1020 2 chunks of 512 llama default scored= 510
```

| Nominal dense model | bf16 weights GB | int8 payload GB | int4 with fp16 group-128 scales GB | NVFP4 block-scaled GB |
|---|---:|---:|---:|---:|
| 7B | 14.000 | 7.000 | 3.609 | 3.938 |
| 14B | 28.000 | 14.000 | 7.219 | 7.875 |
| 70B | 140.000 | 70.000 | 36.094 | 39.375 |

**[expected: weight-only arithmetic from `--mode tables`]** Format accounting follows the earlier derivations and [NVIDIA's NVFP4 documentation](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). These are not actual file sizes or runtime peaks for selected chat models.

Use the commonly quoted **121 GB** (the figure `free -g` shows) as a conservative decimal planning budget, not another independent GPU-memory pool. The initial inventory prints actual `MemTotal`, and the arithmetic demonstrates that **121 GiB** would be `129.922760704` decimal GB. GB means powers of one thousand; GiB means powers of 1024. Many tools display a binary quantity while casually saying GB. Keep units explicit when deciding whether a workload fits.

For 7B, start with BF16 when quality and measured latency meet the need; evaluate supported low-bit formats when traffic dominates. For 14B, compression leaves more request headroom. For 70B, BF16 weights exceed the planning budget, so a supported low-bit checkpoint is a practical starting point. These are capacity choices, not speed claims for untested chat models.

The combined examples specify their architectures. Runtime workspace, CPU allocations and other applications still compete for the same pool; measure peak allocation before increasing concurrency.

A deployment checklist should answer concrete questions:

- Which checkpoint revision, tokenizer and prompt template were tested? Save identifiers and file checksums.
- Which tensors actually changed precision? Inspect types, skipped layers and fallback warnings.
- Which runtime and kernel path executed on GB10? Record versions and actual offload, not just requested flags.
- What were context length, concurrent sequence count and cache dtype? Account for each explicitly.
- What quality tolerance did the application accept? Retain the original model for paired evaluation.
- Which speed was measured: prefill, cached decode, end-to-end latency, or aggregate throughput? Match the deployment workload.
- Did the entire request fit with headroom? Weight bytes alone cannot establish that.
- Are launch limits and the advisory GPU lock present? Leave no background workload after the bounded measurement.

### Troubleshooting by evidence

| Symptom | What it usually means | Right diagnostic lever |
|---|---|---|
| Wheel installs, kernel fails | Python/platform compatibility differs from architecture/operator support | Preserve the actual exception, device capability and weight shape |
| `Requires mslk >= 1.0.0` | The installed torchao default int4 path needs another dependency | Preserve the failure; test an already available packing path, or leave it unverified |
| Smaller weights, slower decode | Kernel overhead, unpacking, casts or small-model launch costs dominate | Compare synchronized cached decode under the same prompt and evaluator |
| Q4 recipe yields more than four bits/weight | Mixed tensor types, metadata or shape fallback | Read the quantizer warning and actual byte count |
| High cosine but worse PPL | Local directions survived, but full-model probability changes accumulated | Evaluate shifted logits on identical held-out IDs |
| GGUF and HF PPL disagree | Context exposure, target policy or numerical backend differs | Compute deltas against each evaluator's own baseline |
| CUDA absent only in sandboxed shell | Device visibility differs across surfaces | Compare read-only host evidence before changing installed packages |
| Long-context request exhausts memory | Cache/workspace or concurrent sequences exceed the remaining pool | Recompute KV bytes from the actual architecture and request |

Finally, run the CPU tests. They check error bounds, padding, constant arrays, affine reconstruction, torch/NumPy agreement, the compensation constraint, and target alignment. They do not require cached models, download data, or initialize CUDA.

**[run on the Spark]**
```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
  .venv/bin/python -m pytest code/quant/test_quant.py -q
```
```text
...................                                                      [100%]
19 passed in 0.62s
```

Pytest constructs tiny CPU arrays and checks numerical mechanisms. Integration evidence comes from the separate measured runs and preserved failures.

### 🔬 Do: an experiment, end to end

**Research move: a controlled comparison with a stress ablation, held to a replication tolerance.** Both quantizers see identical frozen weights and inputs, so the method is the only variable; switching the ×8 channel stress on is the ablation that tests whether the advantage depends on the input distribution.

**Hypothesis.** calibration-aware compensation (toy GPTQ) gives lower held-out output error than round-to-nearest even though its weight error is larger, and the advantage shrinks when held-out inputs move away from the calibration distribution. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch41/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/quant/quantize_basics.py` and `gptq_toy.py`, reading Chapter 41's saved `runs/41/layer.pt` on CPU. If that file is missing, complete §41.2 first; no silent synthetic replacement occurs in the reference run. Use the same 64-by-128 trained-weight submatrix, first activation half for calibration and second half for held-out evaluation. Quantize once with rowwise int4 RTN and once with toy GPTQ. Then multiply alternating held-out input channels by eight without recalibrating either method. Seeds do not vary: weights and activations are frozen and hashed. The stress is constructed, and both halves originate in one text sequence.

**Run it** **[run here]** (CPU, under a second, after §41.2 has saved `runs/41/layer.pt`). Your output goes to `work/chapters/ch41/mine/`. The tracked files directly under `runs/research/reference/ch41/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch41_calibration_shift.py --out work/chapters/ch41/mine
```

The driver records the SHA-256 of the `layer.pt` it read. If yours matches the reference hash in `runs/research/reference/ch41/results.json`, you are replicating; if your §41.2 run saved a different file, you are running a new instance of the experiment. Both are fine, but say which in the log.

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch41/`.

```text
method weight_MSE calibration_output_MSE held_output_MSE shifted_output_MSE
RTN 5.2476064e-05 0.00013122038 0.00011309358 0.0045483938
GPTQ 0.00022751201 1.346506e-05 4.9616979e-05 0.0038255377
```

**Metric:** held-out output MSE of each method, and the ratio GPTQ ÷ RTN on ordinary and on stressed inputs (1.0 means no gain). The reference ratios are 0.439 and 0.841. **Error bar / variance source:** nothing is sampled: inputs are frozen and there is no seed. What can move is the computation path, and this chapter shows how much. The same rowwise int4 RTN on the same matrix gave held-out MSE 0.00011312605 in §41.4 and 0.00011309358 here, a relative difference of 2.9e-4: `gptq_toy.py` computes RTN in float32, the driver in float64 (toy GPTQ agrees exactly because `obs_round` converts to float64 itself). Use 1e-3 relative as the replication tolerance for a same-hash rerun. The variation that matters for deployment — across layers, sequences and models — is not measured at all, which is why the claim is scoped to one layer. **What would change your mind:** an ordinary-input ratio above 1.0 (RTN wins) refutes the calibration-aware claim for your layer; a stressed ratio above 1.0 means the stress reversed the ordering, and your abstract must say "reversed", not "narrowed". With the reference hash, any MSE more than 1e-3 relative away from the reference means the code path changed; find out how before interpreting anything. **What this does not show:** packed-kernel speed, full-model perplexity (§41.6 measures that separately) or production GPTQ. Both halves come from one text sequence, so the held-out half is only weakly independent.

Fill this table in your log from `work/chapters/ch41/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Method | Weight MSE | Calibration MSE | Held-out MSE | Stressed held-out MSE | Held-out ratio to RTN | Stressed ratio to RTN |
|---|---:|---:|---:|---:|---:|---:|

Does the smaller weight error choose the better layer reconstruction? Did the stress overturn the ordering, or merely narrow the advantage? Do not invent a reversal because the hypothesis permits one.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
41-trial1 (exit 0):
method weight_MSE calibration_output_MSE held_output_MSE shifted_output_MSE
RTN 5.2476064e-05 0.00013122038 0.00011309358 0.0045483938
GPTQ 0.00022751201 1.346506e-05 4.9616979e-05 0.0038255377
```

### 🛠 Build: the artefact

Keep in `work/chapters/ch41/`: the driver output in `mine/`; a `scope.md` calibration-scope note with your table, the `layer.pt` hash, one sentence naming the constructed ×8 stress, and one sentence on the same-sequence holdout limitation; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch41/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch41')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
assert [x['method'] for x in r['rows']] == ['RTN', 'GPTQ'] and 'sha256' in r['source']
assert all(math.isfinite(x[k]) and x[k] >= 0 for x in r['rows'] for k in ('weight_mse', 'calibration', 'held', 'shifted'))
note = (d / 'scope.md').read_text().lower()
assert 'same sequence' in note and 'stress' in note, 'scope.md: name the stress and the holdout limitation'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We compared rowwise int4 nearest rounding with the chapter" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 41 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 41 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `scope.md` names the constructed stress and the same-sequence holdout. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — for this layer, minimizing input-weighted output error beat minimizing weight error; **why** — output error is X(W−Ŵ)ᵀ, so correlated input directions decide which rounding errors matter; **evidence** — your two ratios, ordinary and stressed; **caveat** — one layer, one sequence, a constructed stress. Fill the transitions with your own numbers from `work/chapters/ch41/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: derive output error as X(W−Ŵ)ᵀ and explain why its squared norm weights directions through XᵀX. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch41/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We compared rowwise int4 nearest rounding with the chapter's sequential GPTQ toy on a saved trained query-projection submatrix. Calibration used the first half of recorded activations; evaluation used the second half without updating the quantizers. RTN yielded held-out output MSE 0.00011309358, while GPTQ yielded 0.000049616979 despite having larger weight MSE. Multiplying alternating held-out channels by eight raised errors to 0.0045483938 and 0.0038255377 respectively. The constructed scale shift narrowed the relative advantage but did not reverse the ordering. These results support calibration-aware reconstruction for these inputs while illustrating that its apparent benefit depends on the evaluated activation distribution. They do not measure production GPTQ, packed storage, decoding speed or full-model quality. Both activation subsets came from one sequence, so the holdout offers limited distributional independence. A separately collected deployment sample, with quantizers frozen before inspection, is the next test of whether the observed ordering transfers beyond this bounded layer-level stress experiment.

Research discussion:

- “Why not recalibrate on the stressed inputs?” *That would test adaptation to the shift. Freezing calibration tests transfer, a different decision.*
- “Can a smaller output MSE guarantee unchanged tokens?” *No. Later layers and small logit margins can turn modest perturbations into different decisions.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your stressed ratio moved toward 1. At what multiplier would it cross 1, and would you deploy GPTQ if real traffic sat there?” *A good answer says the experiment measured one point of a curve, proposes measuring the ratio at several multipliers (copy the driver and change its `*= 8` line), and ties the deployment decision to activations sampled from real traffic rather than to the constructed stress.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch41/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch41/mine/environment.json`), result (every arm, with a link to `work/chapters/ch41/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if you predicted an ordinary ratio below 1 and correctly said whether the stressed ratio stays below 1, **near** if both directions were right but either ratio was off by more than 0.2, **miss** if you predicted RTN would win on ordinary inputs or predicted a reversal that did not happen. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [Which evaluation protocol would expose downstream harm?](42_evaluation.md)
- [Would activation-aware scaling transfer differently?](../paper/explainers/lin_awq_2306.00978.md)
- [How many layers, from how many sequences, would you measure before claiming a model-level preference?](49_reproducing_papers.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch41/log.md ABSTRACT=work/chapters/ch41/abstract.md \
  RESULTS=work/chapters/ch41/scope.md RAW=work/chapters/ch41/mine/raw.txt \
  > work/chapters/ch41/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why can reducing weight bytes help a bandwidth-bound decoder? *Each step reads less weight payload through the same bus; the benefit stops when other traffic or execution overhead dominates.*
2. What does the zero-point represent? *The integer code corresponding to real zero; reconstruction subtracts it before multiplying by the scale.*
3. When is the uniform-error variance formula appropriate? *For unclipped nearest rounding when positions inside grid cells are approximately uniform; it is an assumption about errors, not a guarantee for every weight.*
4. Why can per-channel quantization beat one tensor scale? *A large value in one output row no longer enlarges the grid spacing in all other rows.*
5. Why can GPTQ increase weight MSE yet reduce output MSE? *Its calibration objective weights error by input activity and correlations; compensating changes can cancel at the output.*
6. Does an int4 checkpoint imply int4 activations or KV cache? *No. Weight representation, activation computation and cache representation are separate runtime choices.*
7. What does our bitsandbytes or torchao timing establish? *Execution and speed for this checkpoint, precision path and eager workload; it does not establish a universal large-model speedup.*
8. Why should Q4 GGUF delta PPL use the GGUF F16 baseline? *That keeps tokenizer/context/scoring policy and runtime aligned; the HF evaluator scores a different set of targets.*

## Sources

All URLs were opened on 2026-12-08, including every documentation link already in the chapter (all of them still resolve); the supporting phrases are recorded in `runs/review_20261208/cite-e/sources_checked_41_quantization.md` (local/historical artifact omitted). No factual correction was needed. The chapter's own measurements, and its statements about the installed torchao and llama.cpp source, were not re-checked: they are the repository's recorded results.

**Primary sources**

1. E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh, “GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers”, ICLR 2023, <https://arxiv.org/abs/2210.17323> (one-shot quantization without retraining; the layer objective with Hessian $2XX^\top$; its equation (2), the compensation update $-\frac{w_q-\mathrm{quant}(w_q)}{[H^{-1}]_{qq}}H^{-1}_{:,q}$; lazy batch updates and the Cholesky form; the 🧠 block, §41.4), and the authors' code at <https://github.com/IST-DASLab/gptq>. The paper writes the Hessian without the $1/n$ this chapter uses; the update is the same.
2. B. Hassibi and D. G. Stork, “Second order derivatives for network pruning: Optimal Brain Surgeon”, *Advances in Neural Information Processing Systems* 5 (NIPS 1992), <https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html> (the second-order pruning framework that the GPTQ paper names as the origin of its update; §41.4).
3. T. Dettmers, M. Lewis, Y. Belkada and L. Zettlemoyer, “LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale”, NeurIPS 2022, <https://arxiv.org/abs/2208.07339> (vector-wise quantization plus a 16-bit path for outlier feature dimensions, with more than 99.9% of values still multiplied in 8-bit; §41.3).
4. G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth and S. Han, “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models”, ICML 2023, <https://arxiv.org/abs/2211.10438> (offline migration of quantization difficulty from activations to weights by a mathematically equivalent per-channel scaling; §41.3).
5. J. Lin, J. Tang, H. Tang and seven co-authors, “AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration”, MLSys 2024, <https://arxiv.org/abs/2306.00978> (salient weight channels chosen by activation statistics and protected by an equivalent scaling, with no backpropagation or reconstruction; §41.4), and the authors' code at <https://github.com/mit-han-lab/llm-awq>.
6. T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs”, 2023, <https://arxiv.org/abs/2305.14314> (4-bit NormalFloat, NF4, built on quantile quantization for normally distributed weights; §41.5).
7. Hugging Face documentation: [Bitsandbytes in Transformers](https://huggingface.co/docs/transformers/quantization/bitsandbytes) (`load_in_8bit`, `load_in_4bit`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_compute_dtype`; §41.5) and [bitsandbytes installation](https://huggingface.co/docs/bitsandbytes/main/en/installation) (the platform table, which lists Linux aarch64 with `sm121`; §41.5).
8. PyTorch, *torchao* documentation, “Inference workflows”, <https://docs.pytorch.org/ao/stable/workflows/inference.html> (`Int8WeightOnlyConfig`, per channel; `Int4WeightOnlyConfig`, groupwise with group sizes 256, 128, 64, 32; the separate activation configurations; §41.5).
9. ggml-org, *GGUF* specification, <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md> (a binary file format for models with key-value metadata; §41.5), and *llama.cpp*, <https://github.com/ggml-org/llama.cpp> (“LLM inference in C/C++”; its `docs/build.md` has the CUDA backend; §41.5).
10. NVIDIA documentation: [TensorRT-LLM quantization](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) (pre-quantized Model Optimizer checkpoints, the FP8 KV cache, and the hardware matrix with NVFP4 on `Blackwell(sm120)` and no `sm121` row; §41.5, §41.7, §41.8); [NIM support matrix](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) (GB10 listed for some profiles; §41.5); [Model Optimizer quantization guide](https://nvidia.github.io/Model-Optimizer/guides/1_quantization.html) and its “Basic Concepts” page (simulated quantization, calibration, export to TensorRT-LLM, quantization-aware training; §41.8); [the NVFP4 article](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (E2M1 codes, one E4M3 scale per 16 values, one FP32 scale per tensor; §41.1, §41.8, §41.9).
11. Salesforce, *WikiText* dataset card, <https://huggingface.co/datasets/Salesforce/wikitext> (the `wikitext-2-raw-v1` configuration with its 4.36k-row test split; §41.6).

**Secondary sources to expand with**

- E. Frantar, S. P. Singh and D. Alistarh, “Optimal Brain Compression: A framework for accurate post-training quantization and pruning”, arXiv:2208.11580, 2022, as listed in the GPTQ paper's references: the Optimal Brain Quantization method GPTQ builds on, the step between sources 2 and 1. Its own page was not opened here.
- P. Micikevicius and fourteen co-authors, “FP8 Formats for Deep Learning”, 2022, <https://arxiv.org/abs/2209.05433>: the 8-bit floating formats behind the scale tensors of §41.8 (read for Chapter 40).

**Unverified claims**

- The $\Delta^2/12$ rounding-error variance (§41.2) is derived in the chapter and needs no source; no textbook page was opened for it.
- “In the inspected llama.cpp source, default perplexity scores the later half of each context chunk” (§41.6) and the torchao statements “its int4 default packing is `PLAIN`, and unsupported group dimensions can be skipped” (§41.5) are the repository's own reading of the installed source; they were not checked against upstream.
- “Blackwell has hardware support” for NVFP4 (§41.8): the NVFP4 article says “NVIDIA Blackwell introduces NVFP4”; nothing opened says it for the GB10 specifically, which is why the chapter already marks Spark NVFP4 execution as unverified.

Previous: [Chapter 40: Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4 ←](40_numerics_and_mixed_precision.md)

Next: [Chapter 42: Evaluation: how do you know a model is good? →](42_evaluation.md)
