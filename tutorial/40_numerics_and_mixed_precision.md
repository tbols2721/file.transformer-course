# Chapter 40: Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4

> **Level:** 301–401, Part V: Going deeper. Assumes Chapters 2, 18, 19, 22 and Part III.
> **Goal:** Explain what a number format preserves, locate where a training step rounds, and choose precision using measured error, loss, time and memory.
> **Code:** `code/numerics/{float_formats.py,error_experiments.py,mixed_precision_train.py,nan_hunter.py,test_numerics.py,worked_examples.py}` · notebook: [notebooks/nb40_numerics.ipynb](../notebooks/nb40_numerics.ipynb)

---

Chapter 2 introduced dot products, exponentials, variance and softmax over mathematical real numbers. Computers store a finite selection. This chapter connects Chapter 18.9’s mixed precision and §18.10’s loss curves to Chapter 22’s memory model and the Spark measurements in Chapters 28.9, 30.7, 31 and 32.9.

Everything marked **[run on the Spark]** below was run on `example-gpu-host`, including CPU experiments. **[from docs]** identifies documented hardware or software behavior with its URL. **[expected]** means a recipe or capability that was not measured here; it is also marked **unverified**. A CPU experiment on this host is still “on the Spark”; it does not claim GPU execution.

GPU commands use the shared `.venv`, an advisory lock and a timeout. An **advisory lock** coordinates processes that cooperate; it cannot stop programs that ignore it. `flock` stays outside `timeout`, so the job limit begins after lock acquisition. `OMP_NUM_THREADS=4` limits CPU workers; the explicit Python path selects the shared environment.

During authoring, a restricted (sandboxed) shell could import the CUDA wheel but could not access the GPU. The host shell succeeded. Installed CUDA software and device visibility are separate claims; this is the successful host probe:

**[run on the Spark]**

```bash
flock ~/file.transformer/.gpu.lock timeout 600 bash -c 'hostname; uname -m; uptime;
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv;
  OMP_NUM_THREADS=4 .venv/bin/python -c "import sys, torch; print(sys.version.split()[0]); print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_properties(0)); print(\"tf32 matmul/cudnn\",torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)"'
```
**[run on the Spark]**

```text
example-gpu-host
aarch64
 12:53:48 up  4:37,  3 users,  load average: 0.72, 0.29, 0.14
name, driver_version, memory.total [MiB]
NVIDIA GB10, 595.91.07, [N/A]
pid, process_name
3.12.3
2.14.1+cu130
True
_CudaDeviceProperties(name='NVIDIA GB10', major=12, minor=1, total_memory=124608MB, multi_processor_count=48, uuid=406acb4e-ef50-eaf1-1eac-b139b367dbee, pci_bus_id=1, pci_device_id=0, pci_domain_id=15, L2_cache_size=24MB)
tf32 matmul/cudnn False True
```

`hostname` and `uname` identify the surface; `uptime` checks load. `nvidia-smi` queries the driver; torch queries CUDA properties. The empty compute-client list is a momentary observation. `[N/A]` is the real driver reply, not an invented memory figure.

---

### 🧠 Think: the question behind this chapter

Which rounding boundaries can be changed without losing the behavior you need? [Micikevicius and colleagues](../paper/explainers/micikevicius_mixed_precision_1710.03740.md) sought lower training cost while addressing vanished gradients and rounded-away updates. A naive prior treats a format change as changing every tensor. Their mixed-precision approach preserves wider state where necessary. Our question is narrower: do the chapter's operation-level policies preserve this short GPT loss trajectory, and does the same run actually get faster?

Prediction: ____ (write it in your log before continuing). For the 60-update GPT run in §40.4, write (a) the largest final-loss gap, in nats, that you expect between fp32 and either mixed-precision arm, and whether it will be below 0.02; and (b) whether bf16 autocast will be faster or slower than fp32 per step on the Spark GPU, and by how many milliseconds.

## 40.1 How a float is stored: range and resolution are different

> **Mental model — what / why / how**
> 
> ```text
> Python value -> conversion to requested dtype -> sign | exponent | fraction
>              -> bytes in tensor storage -> decode to a nearby real number
> ```
> 
> **What:** A float is a signed measuring ruler whose spacing grows with magnitude.
> **Why:** The exponent moves the ruler; fraction bits determine its tick spacing.
> **Misconception replaced:** More exponent range does not mean more precision.
> **How to prove it:** Print the format limits, then decode the same value in fp32 and bf16.

The command inspects CPU representations without allocating CUDA tensors. Format limits and bit layouts can be checked independently of training.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/float_formats.py
```
**[run on the Spark]**

```text
format bits eps tiny(normal) max
fp32 32 1.1920929e-07 1.17549435e-38 3.40282347e+38
bf16 16 0.0078125 1.17549435e-38 3.38953139e+38
fp16 16 0.0009765625 6.10351562e-05 65504
fp8_e4m3fn 8 0.125 0.015625 448
fp8_e5m2 8 0.25 6.10351562e-05 57344
tf32: no torch dtype/finfo; fp32 storage; documented arithmetic eps = 0.0009765625
fp4 dtype: torch.float4_e2m1fn_x2
fp4 finfo: fp4 finfo unavailable: TypeError bad argument type for built-in operation
fp4 e2m1 simulated levels: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
torch.float32 6.5 fields: 0 10000001 10100000000000000000000
decode = 6.5
torch.bfloat16 6.5 fields: 0 10000001 1010000
decode = 6.5
torch.float32 nextafter(1)= 1.0000001192092896 smallest_subnormal= 1.401298464324817e-45
torch.bfloat16 nextafter(1)= 1.0078125 smallest_subnormal= 9.183549615799121e-41
torch.float16 nextafter(1)= 1.0009765625 smallest_subnormal= 5.960464477539063e-08
bf16 number line: [0.9921875, 0.99609375, 1.0, 1.0078125, 1.015625]
worked rounding 1.003 -> bf16: 1.0
worked abs/relative: 0.0029999999999998916 0.0029910269192421654
layout s/e/f: [(1, 8, 23), (1, 8, 10), (1, 8, 7), (1, 5, 10), (1, 4, 3), (1, 5, 2), (1, 2, 1)]
normal example s/E/bias/f: 0 129 127 0.625
bf16 rounding unit: 0.00390625 fp32 rounding unit: 5.960464477539063e-08
```

A **bit** is a binary digit. The **sign bit** selects positive or negative. The **exponent** chooses a power of two. The stored **fraction**, often loosely called the mantissa, supplies the digits following the binary point. The complete significant part is the **significand**, including the leading digit that normal numbers do not need to store.

For an ordinary, normal binary float, read the equation as “sign times a leading one plus the fraction, times a power of two”:

$$x=(-1)^s(1+f)2^{E-b}.$$

Here $x$ is the represented value, $s$ is the sign bit, $f$ is the fractional part, $E$ is the stored exponent interpreted as an unsigned integer, and $b$ is the exponent **bias**, the offset that permits negative powers without storing a signed exponent. This equation describes normal fp32 and bf16 values. Special encodings, including zeros, subnormals, infinities and NaNs, require separate rules; do not apply it blindly to every fp8 or fp4 bit pattern.

**Worked example [run on the Spark].** The script's value is $6.5$. For fp32 its fields are `0 | 10000001 | 10100000000000000000000`. For bf16 they are `0 | 10000001 | 1010000`. In both, $s=0$, $E=129$, $b=127$, and $f=.5+.125=.625$. Therefore $x=(1+.625)2^2=6.5$. The fraction positions mean halves, quarters, eighths, and progressively smaller powers. Both formats encode this value exactly because the necessary fraction fits in both. bf16 loses distinctions only when additional fraction positions are needed.

Python converts the value into each dtype. The bf16 `view(torch.int16)` reinterprets existing bits without numerical conversion; fp32 uses `struct` with explicit byte order. The script splits and prints those bits. No tensor-core operation occurs.

| format | sign / exponent / stored fraction | what the allocation buys |
|---|---|---|
| fp32 | 1 / 8 / 23 | broad range and fine spacing |
| TF32 arithmetic | 1 / 8 / 10 | fp32 storage with coarser matmul input significands |
| bf16 | 1 / 8 / 7 | broad range, coarse spacing |
| fp16 | 1 / 5 / 10 | narrower range, finer spacing than bf16 |
| fp8 E4M3 | 1 / 4 / 3 | more fraction precision than E5M2 |
| fp8 E5M2 | 1 / 5 / 2 | more exponent range than E4M3 |
| fp4 E2M1 payload | 1 / 2 / 1 | very few levels; scales carry the range |

**[run on the Spark]** The script prints the bit allocations and the actual `torch.finfo` rows. **[from docs]** TF32's arithmetic layout is described in [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html); NVFP4's payload layout and scaling are described in the [NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). TF32 is not a tensor storage dtype. Calling `torch.finfo` for it would misrepresent what is happening. The fp4 dtype exists here, but its `finfo` call raises `TypeError`; the printed level list is our documented-format simulation, not a successfully queried fp4 limit table.

The columns answer different questions. **Maximum** is the largest finite representable value. **`tiny`** is the smallest positive *normal* value. **Machine epsilon**, `eps`, is the gap between the representable value one and the next larger value. Epsilon is not the smallest positive float, and `tiny` is not necessarily the threshold below which every value vanishes.

An **ulp**, a unit in the last place, is the local gap between neighboring values in a particular exponent interval. Think of epsilon as the ulp immediately above one. Moving to the next exponent interval doubles the gap. The number line below uses values printed by the experiment:

```text
bf16 near one [run on the Spark]
.9921875 -- .99609375 -- 1.0000000 ---- 1.0078125 ---- 1.015625
     spacing below one: .00390625   spacing above one: .0078125
                          ^ exponent interval changes here
```

A **subnormal** omits the implicit leading one in the smallest exponent interval, filling the gap to zero with poorer relative precision. The CPU `nextafter(0,1)` outputs measure the smallest representable positives. Some hardware kernels flush subnormals to zero; this CPU probe does not establish every CUDA kernel’s behavior.

---

## 40.2 Rounding and error: where the information disappears

> **Mental model — what / why / how**
> 
> ```text
> real inputs -> stored rounded inputs -> products -> reduction tree -> output cast
>                     error A              error B       error C       error D
> ```
> 
> **What:** Every rounding boundary can discard information; later high precision cannot restore it.
> **Why:** Compare against the same stored inputs to isolate accumulation from input conversion.
> **Misconception replaced:** A bf16 output does not prove a bf16 accumulator.
> **How to prove it:** Run serial dots, wide reductions, and unstable formulas on identical inputs.

The CPU script explicitly rounds each serial addition where requested, then compares library reductions separately. It also reproduces softmax and variance failures. This targets numerical causes without involving training randomness.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/error_experiments.py errors
```
**[run on the Spark]**

```text
dot: n bf16_abs fp32_abs fp32_gamma_n_times_sumabs
16 0.0004306259 4.1947341e-08 1.3417429e-05
64 0.061588123 1.7425279e-06 0.00013894145
256 0.20917968 2.6631213e-06 0.0024841974
1024 2.476643 1.1800834e-05 0.039211814
bound worked n/u/sumabs/gamma/bound: 16 5.960464477539063e-08 16.0 9.536752259018191e-07 1.5258803614429106e-05
sum million bf16-stored .001: represented reference= 999.45068359375
bf16 output= 1000.0 fp32 output= 999.45068359375 Kahan fp32= 999.45068359375
fp32-stored .001: ref= 1000.0000474974513 sum= 1000.0 Kahan= 1000.0000610351562
explicit serial bf16 first 4096 additions= 0.5
softmax logits= [100.0, 101.0] naive= [nan, nan] stable= [0.2689414322376251, 0.7310585975646973]
variance E[x2]-E[x]2= 0.0 centered= 0.6666666865348816 fp64= 0.6666666666666666
variance components: 100020000.0 100020000.0
range/rounding torch.float32 [70000.0, 9.99999993922529e-09, 1.0010000467300415]
range/rounding torch.bfloat16 [70144.0, 1.0011717677116394e-08, 1.0]
range/rounding torch.float16 [inf, 0.0, 1.0009765625]
100 weight updates torch.float32 0.9000012874603271
100 weight updates torch.bfloat16 1.0
scale worked g/S/Sg/unscaled: 1e-08 65536.0 0.00065536 9.997165761888027e-09
clip worked g/norm/max/coefficient/result: [3, 4] 5 1 0.2 [0.6, 0.8]
nonassociative: 1.0 0.0
```

fp64 (`torch.float64`) is the wider reference format used here. For reference $x$ and approximation $\hat x$, **absolute error** is distance in original units; **relative error** divides that distance by reference magnitude:

$$e_{\mathrm{abs}}=|\hat x-x|,\qquad e_{\mathrm{rel}}=\frac{|\hat x-x|}{|x|}\quad(x\ne0).$$

The hat marks the approximation; bars mean absolute value. **Worked example [run on the Spark]:** bf16 stores $1.003$ as one, giving approximately $.003$ absolute and $.002991$ relative error. At zero, relative error is undefined; near zero, use absolute or whole-tensor norm error.

For matrix errors, $D=C-R$ means computed result minus fp64 reference. “L2 relative” is the norm of all flattened error entries divided by the reference norm, also called the Frobenius-norm ratio. `maxabs/refmax` divides largest absolute error by largest absolute reference entry. Neither is maximum entrywise relative error.

### The dot-product bound: a guarantee with assumptions

Chapter 2.3's dot product is $d=\sum_{i=1}^n a_i b_i$, with length $n$, entries $a_i,b_i$, and index $i$. Under round-to-nearest, with no overflow or harmful underflow, a conventional sequential product-and-sum calculation satisfies the standard forward-error bound

$$|\hat d-d|\le\gamma_n\sum_{i=1}^n|a_i b_i|,\qquad
\gamma_n=\frac{nu}{1-nu},\quad nu<1.$$

Here $u$ is **unit roundoff**, half the gap above one for these binary round-to-nearest formats. $\gamma_n$ collects the effects of successive roundings. The bound treats $a_i,b_i$ as the exactly represented inputs, not the real values before conversion. It applies to the conventional sequential algorithm under its assumptions; GPU tiled, fused or reduced-precision paths need their own analysis. It is a worst-case guarantee, not a prediction that every input reaches it.

**Worked example [run on the Spark].** For $n=16$, fp32 $u=2^{-24}$, and $\sum|a_i b_i|=16$, our script calculates $\gamma_n=9.536752259018191\times10^{-7}$ and bound $1.5258803614429106\times10^{-5}$. This arithmetic is printed above. Read the guarantee as “the computed sum is within this absolute distance,” not “the relative error is always small.” If positive and negative products nearly cancel, $d$ can be tiny while the sum of product magnitudes is large.

These tested serial dots show growing error; arbitrary samples need not grow monotonically. fp32 errors satisfy the printed bounds. bf16 additionally rounds the inputs, products and total, so the fp32 bound does not apply to it. For long bf16 sums, the required condition on $nu$ fails.

The command creates seeded CPU inputs. `serial_dot` explicitly casts each pair, multiplies, adds and rounds the running total. The fp64 reference uses the original fp32-stored inputs. A parallel tree reduction follows a different addition order and therefore has different rounding behavior.

### A million terms: storage, accumulator and output

The bf16-stored million-term tensor has represented reference sum `999.45068359375`. bf16 output returns `1000.0`; fp32 output and Kahan agree with the represented reference. The original decimal ideal is different: accumulation cannot recover digits lost on input conversion.

The explicit serial bf16 experiment stalls at `.5` while adding its first tested sequence of terms. At that magnitude, the next increment is too small relative to the tick spacing. This demonstrates why rounding every partial sum to bf16 is dangerous. It does **not** show that `torch.sum` uses that same algorithm internally: its result is plainly different. Use wide accumulation and request a sufficiently wide output when you need to retain the reduced result.

**Kahan summation** saves a compensation for the last addition’s discarded rounding. `adjusted` subtracts that compensation from the next term; `updated` adds it; the new compensation estimates the loss. State is fp32. It improves accumulation without undoing input quantization or eliminating final rounding.

A runnable stable-softmax excerpt, also executed by `worked_examples.py`, shows the arithmetic directly:

```python
import torch
x = torch.tensor([100., 101.])  # (2,)
y = (x - x.max()).exp()         # (2,)
print((y / y.sum()).tolist())   # (2,)
```

**[run on the Spark]**

```text
[0.2689414322376251, 0.7310585975646973]
```

The first tensor retains the finite logits. Subtraction removes their common large offset before exponentiation. Division normalizes the resulting positive weights. These lines allocate CPU tensors and do not change global precision settings.

### Catastrophic cancellation and stable reformulations

**Catastrophic cancellation** occurs when large nearly equal quantities are subtracted and their small difference contains few trustworthy digits. The variance example computes the population variance, using the mean over all observations:

$$v=E[x^2]-E[x]^2=E[(x-\mu)^2],\qquad \mu=E[x].$$

$E$ here means the arithmetic mean over the supplied data, $\mu$ is that mean, and $v$ is variance. The identities are algebraically equivalent over real numbers. **Worked example [run on the Spark]:** for `[10000,10001,10002]`, the two fp32 moment terms both round to `100020000.0`, so their difference is zero. Centering first gives approximately `.6666666865`, agreeing closely with the fp64 `.6666666667`. Subtract the large common offset *before squaring*. For streaming data, use an incremental centered-variance algorithm rather than raw moments.

The naive softmax fails by overflow: exponentiating the printed large logits yields infinities, and their ratios become NaN. Let $z_i$ be logits, $m=\max_i z_i$ their maximum, and $p_i$ the probabilities. Then

$$p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}.$$

The common factor $e^{-m}$ cancels algebraically. **Worked example [run on the Spark]:** subtracting the maximum of `[100,101]` makes the largest shifted logit zero, and the measured probabilities are `[.2689414322,.7310585976]`. Chapter 2.9 proved this shift invariance. The safe version prevents large positive exponentials; it does not repair already-infinite logits or a row whose every entry was masked out.

---

## 40.3 Overflow, underflow and loss scaling

> **Mental model — what / why / how**
> 
> ```text
> forward activations -> fp16 matmul output -> loss
>                                            |
>                                       multiply by S
>                                            v
> backward small gradients -> scaled gradients -> finite check -> divide by S
>                                                              -> fp32 update
> ```
> 
> **What:** Loss scaling moves backward values into a useful range while preserving the intended update.
> **Why:** Scaling must happen before a small gradient is rounded away.
> **Misconception replaced:** A scaler cannot repair a forward activation that already overflowed.
> **How to prove it:** Overflow a small matmul, then compare a teaching scaler with PyTorch's scaler.

This command uses CUDA only for the overflow and autocast probes. The lock protects this job from cooperating GPU jobs; the timeout caps its lifetime. The small matrices deliberately test the output range, rather than pushing the machine's memory capacity.

**[run on the Spark]**

```bash
flock ~/file.transformer/.gpu.lock timeout 600 bash -c 'nvidia-smi --query-compute-apps=pid,process_name --format=csv;
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/error_experiments.py overflow --device cuda;
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/error_experiments.py autocast --device cuda'
```
**[run on the Spark]**

```text
pid, process_name
200*200+200*200 torch.float32 [[80000.0, 80000.0], [80000.0, 80000.0]]
200*200+200*200 torch.float16 [[inf, inf], [inf, inf]]
200*200+200*200 torch.bfloat16 [[79872.0, 79872.0], [79872.0, 79872.0]]
256 matmul L2_relative torch.float32 1.4910570373894217e-07
256 matmul L2_relative torch.float16 0.00035752390737110485
256 matmul L2_relative torch.bfloat16 0.0028755506287755244
```

**Overflow** means a result is outside a format's finite range. **Underflow** means its magnitude enters the subnormal region or rounds to zero. `inf` is an infinity encoding. `NaN`, “not a number,” represents an invalid numerical result, such as an indeterminate ratio. Neither is a trainable finite quantity.

**Worked example [run on the Spark].** A row of `[200,200]` dotted with a column of the same values gives $200\times200+200\times200=80000$. fp16's printed ceiling is `65504`; the stored matmul output is infinity. fp32 returns `80000`, and bf16 returns `79872`. Even an fp32 internal accumulator cannot place the final result into a finite fp16 output. A higher-precision output or a different scale is needed at that boundary.

The random matmul below the overflow rows compares the same inputs against fp64. fp16 is more accurate than bf16 in this experiment because it has more fraction bits. bf16 remains finite over a much wider exponent range. These are independent axes: do not pick a format using only its bit count.

### Derive the scaler before implementing it

Let $L(\theta)$ be the loss as a function of parameter vector $\theta$. Let $g=\nabla_\theta L$ be its gradient and $S$ a positive scale that is treated as constant during this backward pass. Then

$$\nabla_\theta(SL)=Sg,\qquad g=(Sg)/S.$$

The first equality follows from linearity of differentiation, introduced in Chapter 15. This keeps the mathematical update unchanged if we divide in wide precision before applying it. Scaling the final `.grad` *after* underflow is too late; multiplying zero still gives zero. Multiplying the learning rate instead is not equivalent either: the problem happens while backward intermediates are being represented.

**Worked example [run on the Spark].** The script uses $g=10^{-8}$ and $S=65536$. Their product is `.00065536`, which survives conversion to fp16. Unscaling in fp32 yields `9.997165761888027e-09`; unscaled fp16 storage of the original gradient gave zero. Rounding still introduces a small error. We rescued useful information rather than achieving exact arithmetic.

A **dynamic scaler** adjusts $S$ based on whether gradients remain finite. On overflow it skips the optimizer update and reduces $S$. After a run of finite steps, it increases $S$. This balances small-gradient preservation against scaled-gradient overflow. PyTorch's scaler can reduce its scale below one; a model whose activations fundamentally require bf16's range may still be unsuitable for fp16. **[from docs]** See the [gradient-scaling notes](https://docs.pytorch.org/docs/2.9/amp.html#gradient-scaling).

The next command stays on CPU. It injects an infinite gradient intentionally so the decision can be inspected without relying on an accidental training failure.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/mixed_precision_train.py --scaler-demo
```
**[run on the Spark]**

```text
tiny step 0 injected_inf False applied True scale 128.0 weight 0.8999999761581421
tiny step 1 injected_inf False applied True scale 256.0 weight 0.8100000023841858
tiny step 2 injected_inf True applied False scale 128.0 weight 0.8100000023841858
tiny step 3 injected_inf False applied True scale 128.0 weight 0.7289999723434448
torch step 0 injected_inf False applied True scale 128.0 weight 0.8999999761581421
torch step 1 injected_inf False applied True scale 256.0 weight 0.8100000023841858
torch step 2 injected_inf True applied False scale 128.0 weight 0.8100000023841858
torch step 3 injected_inf False applied True scale 128.0 weight 0.7289999723434448
```

Read one iteration step by step. The program creates an fp32 scalar parameter and an SGD optimizer. It computes the scalar quadratic loss, multiplies by the current scale and calls backward. On the injected step, it overwrites the gradient with infinity. `TinyDynamicScaler.step` checks every present gradient, skips the update if any is nonfinite, otherwise divides gradients by the scale and calls the optimizer. A finite-step counter controls scale growth. The teaching schedule uses the printed small growth interval so its decisions are visible immediately.

The traces agree on weights, scale growth, backoff and skipping. The teaching scaler assumes one optimizer and synchronizes for Python checks. It omits production handling for multiple optimizers, accumulation and sparse gradients; use PyTorch’s scaler for training.

Lowering the scale changes backward arithmetic, not the forward `inf`. Repair the first failing operation with bf16, a sensitive fp32 computation, appropriate input rescaling or a fix to exploding values.

---

## 40.4 Autocast, master weights and a complete GPT step

> **Mental model — what / why / how**
> 
> ```text
> Python model call -> torch dispatcher -> autocast policy -> eligible op casts
>                                                    -> CUDA library kernels
>                                                    -> stream -> GB10 / shared DRAM
> fp32 parameters <- AdamW fp32 moments <- unscaled, clipped fp32 parameter grads
> ```
> 
> **What:** Mixed precision is a policy for individual operations inside an fp32 training state.
> **Why:** Fast low-precision matmuls and accurate persistent updates solve different problems.
> **Misconception replaced:** Entering autocast does not convert the whole model to bf16.
> **How to prove it:** Inspect operation outputs and parameter state, then run the same GPT in each mode.

The probe command already executed in §40.3 also printed the following dtype observations. These are the remaining lines of that same saved output, rather than a second benchmark.

**[run on the Spark]**

```text
autocast torch.bfloat16 linear torch.bfloat16 softmax torch.float32 sum torch.float32 loss torch.float32
weight/grad/exp_avg/exp_avg_sq: torch.float32 torch.float32 torch.float32 torch.float32
autocast torch.float16 linear torch.float16 softmax torch.float32 sum torch.float32 loss torch.float32
weight/grad/exp_avg/exp_avg_sq: torch.float32 torch.float32 torch.float32 torch.float32
```

The **dispatcher** routes torch operations to implementations. **Autocast** adds an operation-specific dtype policy. An **activation** is a forward intermediate; a **master weight** is the persistent high-precision parameter updated by the optimizer. Our ordinary fp32 parameters are the masters; no separate hand-managed master model exists.

**[from docs]** This is a selected CUDA policy list, not a claim about every operation. The versioned [PyTorch autocast reference](https://docs.pytorch.org/docs/2.14/amp.html#cuda-op-specific-behavior) lists matmul, linear and convolution families for lower precision; softmax, logarithms, norms and losses for fp32; and multi-input operations such as `dot` and `addcmul` for widest-input promotion. Explicit `dtype`, in-place and `out=` operations have eligibility exceptions.

| CUDA operation examples | policy category | numerical reason to care |
|---|---|---|
| `mm`, `matmul`, `bmm`, `linear`, convolutions | requested lower precision | large regular arithmetic can use tensor cores |
| `softmax`, `log_softmax`, `exp`, `log` | fp32 | exponential and logarithmic range |
| `layer_norm`, `norm`, `sum` | fp32 | reductions can lose small contributions |
| `cross_entropy`, `mse_loss` | fp32 | stable loss evaluation |
| `dot`, `addcmul`, `scatter_add` | widest-input promotion | multiple inputs require compatible computation |

The probe establishes output dtypes in this build, not every internal accumulator. CPU policies differ. Custom algebra is not automatically stabilized: Chapter 19’s RMSNorm explicitly casts its reduction inputs to fp32.

### Why the optimizer stays wide

The experiment in §40.2 repeatedly subtracts a small update from a unit-size weight. fp32 moves to approximately `.9000012875`; bf16 remains exactly one. The update repeatedly disappears at the bf16 rounding boundary. Keeping an fp32 master retains those changes; the temporary bf16 matmul copy can then reflect accumulated changes when they become representable.

AdamW, introduced in Chapter 18.3, keeps moving averages of gradients and squared gradients. Those are **optimizer state**, not temporary activations. Small changes to the averages influence future updates. Our probe and GPT run both print fp32 parameters, parameter gradients and both Adam moments. Intermediate backward tensors may still use lower precision; a final fp32 `.grad` does not prove every internal gradient was safe.

**Gradient-norm clipping** rescales the entire gradient vector when its norm is too large. If $g$ is the unscaled gradient, $c$ the maximum permitted norm, and $\|g\|_2$ its Euclidean norm, the idealized operation is

$$g'=g\min\left(1,\frac{c}{\|g\|_2}\right).$$

Here $g'$ is the gradient passed to the optimizer. At a zero norm the coefficient is defined as one. Implementations use a small stabilizing denominator offset. **Worked example [run on the Spark]:** for $g=[3,4]$, norm five and $c=1$, the ideal coefficient is `.2`, giving `[.6,.8]`. The runnable example prints torch's approximately `[.5999999046,.7999998331]`, with fp32 storage. Unscale first, then clip; clipping scaled gradients at the ordinary threshold would silently change the intended update.

The clipping expression below is the excerpt executed by `worked_examples.py` in §40.6. It allocates CPU state and applies clipping in fp32.

```python
import torch
p = torch.nn.Parameter(torch.zeros(2))  # (2,)
p.grad = torch.tensor([3., 4.])          # (2,)
print('norm', torch.nn.utils.clip_grad_norm_([p], 1.).item(),
      'gradient', p.grad.tolist(), 'dtype', p.grad.dtype)
```

**[run on the Spark]**

```text
norm 5.0 gradient [0.5999999046325684, 0.7999998331069946] dtype torch.float32
```

The parameter creates the optimizer-facing storage. Assigning `.grad` supplies a known vector. The clipping call measures its norm, rescales that buffer in place, and returns the original norm; printing the dtype confirms the buffer remains fp32.

### The measured training run

The central command trains the unchanged Chapter 19 GPT on character windows from the paper text. It uses identical model initialization and a precomputed identical batch schedule for each mode. No downloads, compilation or full capstone training occur. The output records its deliberately small configuration. Warm-up steps update the model in each mode; plotted losses begin after those updates.

**[run on the Spark]**

```bash
flock ~/file.transformer/.gpu.lock timeout 600 /usr/bin/time -f 'job_wall_seconds=%e' env \
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/mixed_precision_train.py --device cuda --steps 60
```
**[run on the Spark]**

```text
device= cuda vocab= 106 B=8 T=64 d=128 layers=2 steps= 60 warmup=3
fp32 params= 382848 first= 3.500506 last= 2.555847 ms/step= 5.833 peak_MiB= 82.483 skipped= 0 scale= 1.0
parameter/gradient/Adam moments: torch.float32 torch.float32 torch.float32 torch.float32
bf16 params= 382848 first= 3.500854 last= 2.556800 ms/step= 5.697 peak_MiB= 79.891 skipped= 0 scale= 1.0
parameter/gradient/Adam moments: torch.float32 torch.float32 torch.float32 torch.float32
fp16 params= 382848 first= 3.500589 last= 2.556976 ms/step= 5.607 peak_MiB= 79.893 skipped= 0 scale= 128.0
parameter/gradient/Adam moments: torch.float32 torch.float32 torch.float32 torch.float32
saved /home/learner/file.transformer/runs/40/training.json and /home/learner/file.transformer/tutorial/figures/ch40_precision_losses.png
job_wall_seconds=4.11
```

![The three precision modes give closely overlaid losses for this short fixed-batch GPT experiment](figures/ch40_precision_losses.png)

**[run on the Spark]** These are per-batch training losses, not validation losses or a convergence study. Different windows account for much of the visible variation. All tested modes stayed finite and had no skipped steps. Similar curves are evidence for this configuration and short horizon; they do not certify every larger model or dataset.

| mode | measured ms/step | peak allocated MiB | last measured loss |
|---|---:|---:|---:|
| fp32 | 5.833 | 82.483 | 2.555847 |
| bf16 autocast | 5.697 | 79.891 | 2.556800 |
| fp16 + scaler | 5.607 | 79.893 | 2.556976 |

**[run on the Spark]** `peak_MiB` uses CUDA's maximum *allocated* tensor memory after warm-up. It includes persistent model state and inputs, not only activations. It excludes memory reserved but unused by torch's allocator and allocations external to that allocator. On the Spark this pool shares physical DRAM with CPU activity; the number is not total machine RAM consumption. The times synchronize before and after the timed steps and include finite-check synchronizations, unscaling, clipping and optimizer updates. They exclude data preparation and initial warm-up.

Launches, casts and wide operations limit this small model. Chapter 32.9 separates bf16, SDPA and compilation at a larger size. Autocast does not halve all memory.

**The 🧠 question, answered in two halves.** The chapter asked whether these operation-level precision policies preserve the loss trajectory, and whether the same run gets faster. The last-loss column answers the first half for this workload: all three arms end within `0.001129` nats of each other (2.555847 to 2.556976), with no skipped update. That rules out a precision-induced divergence at this size and horizon. The time column cannot answer the second half. It holds one trial per mode, and the 🔬 replay of the identical workload below recorded the opposite ordering (fp32 fastest, at 5.321 against 6.019 and 6.111 ms) with the same final losses. A sub-millisecond difference here sits inside trial-to-trial variation, which is why the 🔬 block runs the comparison twice.

### What happens during one step

First Python selects token and target tensors already on the device. The optimizer clears previous gradients. The autocast context installs the requested policy in the dispatcher. Embeddings produce the residual stream; each block applies RMSNorm, projection matmuls, RoPE, attention and SwiGLU. Eligible matmuls receive cast inputs, while sensitive work retains or selects fp32. The dispatcher routes CUDA operations to implementations such as cuBLAS or torch kernels; the CUDA runtime enqueues them onto a stream, an ordered queue of GPU work. The GB10 reads and writes their allocated regions in the shared physical memory pool. Unified physical memory does not erase dtype conversions, allocations or ordering requirements.

Next, the loss computation produces a scalar. Python leaves autocast and asks autograd to run backward. Saved forward tensors and the chosen forward dtypes determine backward computations. The fp16 mode scales before backward, checks gradients while unscaling, clips the unscaled fp32 parameter gradients and applies or skips AdamW. bf16 and fp32 use a disabled scaler, so those calls act as ordinary backward and stepping. AdamW updates fp32 weights and moments. Finally, synchronization ensures the timing includes GPU execution rather than just queued launches.

The CPU default of the same script remains runnable for practicing the control flow; the CPU policy and its timing are separate experiments. CUDA mode is explicit so an innocent CPU lesson does not claim the shared GPU.

---

## 40.5 TF32: changing arithmetic without changing storage

> **Mental model — what / why / how**
> 
> ```text
> fp32 tensor bytes -> matmul precision policy -> input significand rounding
>                                            -> tensor-core multiply
>                                            -> wide accumulation -> fp32 output
> ```
> 
> **What:** TF32 permits coarser matmul input arithmetic while tensors remain fp32.
> **Why:** It accelerates eligible arithmetic without changing the Python model's dtype.
> **Misconception replaced:** A tensor reporting `float32` does not guarantee full fp32 multiplication.
> **How to prove it:** Hold input tensors fixed and compare both policies against the same fp64 result.

The command below uses $n=4096$. It computes the reference once from the same fp32-stored inputs converted to fp64. It warms each tested kernel before recording CUDA-event times. It also runs the fp8 and TE probes discussed next; all belong to this one short protected job.

[Chapter 30 §30.7](30_containers_and_ngc.md#307-working-inside-the-container) shows the NGC container turning TF32 on by default (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`).

**[run on the Spark]**

```bash
flock ~/file.transformer/.gpu.lock timeout 600 /usr/bin/time -f 'job_wall_seconds=%e' env \
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/error_experiments.py matmuls --device cuda --n 4096
```
**[run on the Spark]**

```text
matmul n= 4096 FLOPs= 137438953472
entry allow_tf32 matmul/cudnn: False True
fp64 reference seconds: 0.47
highest allow_tf32= False ms= 7.6528 TFLOPS= 17.959 L2_rel= 1.1455131e-06 maxabs/refmax= 3.3988068e-06
high allow_tf32= True ms= 3.6649 TFLOPS= 37.502 L2_rel= 0.00029375419 maxabs/refmax= 0.00030726378
fp8_e4m3 scaled_mm scales= 0.012038164772093296 0.012222658842802048 ms= 0.7583 TFLOPS= 181.242 L2_rel= 0.037500299 maxabs/refmax= 0.037209224
TE Linear ms= 0.08476160168647766 L2_rel= 0.041189044713974
job_wall_seconds=3.11
```

A **tensor core** specializes in matrix arithmetic; **GEMM** means general matrix multiplication. TF32 shortens eligible input significands while retaining broad range and fp32 storage. Its printed near-one spacing is `0.0009765625`. “Error around $10^{-3}$” describes rough precision, not a universal matrix-error bound.

**[run on the Spark]** Here `highest` had L2 relative error `1.1455131e-06`; `high` had `0.00029375419`. The latter traded measured accuracy for a shorter runtime. Both return fp32 tensors. The result's dtype alone cannot tell you which path was used. The fp64 comparison itself is still a finite-precision calculation; it is a much wider reference for these inputs, not an oracle for unrepresented real data.

Read this table as an answer to a specific question: what does allowing TF32 buy on this GPU, and at what accuracy cost, for one 4096³ product? The measurement is the pair of rows: about 2.1× less time (7.6528 to 3.6649 ms) for about 256× more relative error (1.1e-6 to 2.9e-4). That rules out "TF32 is free" and "TF32 is too inaccurate to matter" as general statements; whether 2.9e-4 is acceptable depends on what consumes the product, which this benchmark does not test. One shape, one run and random inputs set its scope.

To interpret the throughput column, let $n$ be the common matrix dimension and $t$ elapsed seconds per product. The conventional GEMM work count is approximately $2n^3$, counting a multiply and add as separate floating-point operations:

$$\text{TFLOP/s}=\frac{2n^3}{t\,10^{12}}.$$

**Worked example [run on the Spark].** The script prints $n=4096$ and `137438953472` counted operations. Its TF32 row measured `3.6649` milliseconds and `37.502` TFLOP/s. This counts useful matrix arithmetic under the conventional approximation, rather than Python instructions, conversions or every machine instruction. CUDA events time the kernel loop; fp8 quantization is outside its timed loop. End-to-end training includes much more than this number.

### Which switch controls what

The script toggles `torch.set_float32_matmul_precision` between `highest` and `high` and prints the legacy `matmul.allow_tf32` flag. The separate `cudnn.allow_tf32` setting principally affects convolution; the host probe reported matmul disabled and cuDNN enabled.

**[from docs]** Newer torch releases also expose backend-specific `fp32_precision` settings; the legacy `allow_tf32` interface is being deprecated. Use one coherent control family rather than mixing old and new settings. The policy distinction and reduced-precision accumulation caveats are documented in [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html).

`high` permits a faster internal algorithm; it is a policy request, not a command that every possible shape must use TF32. Eligible shape, backend and architecture influence selection. Our measured combination of the policy flag, time and error supports the intended path on this device; we did not inspect individual assembly instructions.

Chapter 30.7 found a different default in the NGC PyTorch environment. **[from docs]** NVIDIA's [PyTorch release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel_22-06.html) document TF32 defaults for cuBLAS and cuDNN. Container environment variables may override matmul policy. A venv and an NGC container are different execution environments even when both use the same host GPU. No container was started for this chapter; the NGC comparison is a cross-reference to that earlier measured chapter, not a fresh container measurement.

Python sets the policy, dispatches `a @ b`, and CUDA selects an eligible implementation. Hardware reads inputs, computes and accumulates products, then writes fp32 output. A later policy change affects later calls. The script restores `highest`; no system-wide mode changes.

---

## 40.6 fp8: the scale is part of the number

> **Mental model — what / why / how**
> 
> ```text
> fp32/bf16 values -> choose scale -> divide -> E4M3/E5M2 payload
>                                         -> scaled GEMM -> bf16/fp32 output
> previous maxima -> next scale (delayed recipe) -> persistent recipe state
> ```
> 
> **What:** An fp8 tensor used for useful arithmetic is a payload plus a scale and a recipe.
> **Why:** The small payload alone cannot cover the tensor's evolving magnitude distribution.
> **Misconception replaced:** Casting a whole model to fp8 is not an fp8 training recipe.
> **How to prove it:** Decode a scaled CPU payload, then inspect the actual scaled-matmul measurement.

The following CPU command prints several short worked examples, including an fp8 payload whose original maximum exceeds the raw format's ceiling. It is the right lever for seeing the scale's role without concealing it inside a library.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/worked_examples.py
```
**[run on the Spark]**

```text
versions
torch 2.14.1+cu130
numpy 2.5.2
matplotlib 3.11.2
pytest 9.1.1
transformer-engine 2.20.2
transformer-engine-torch 2.20.2
decode bits
0 10000001 10100000000000000000000
0 10000001 1010000
stable softmax
[0.2689414322376251, 0.7310585975646973]
fp32 gradient clipping
norm 5.0 gradient [0.5999999046325684, 0.7999998331069946] dtype torch.float32
fp8 scale decode
scale 2.232142925262451 payload [0.04296875, 0.875, 448.0] decoded [0.0959123894572258, 1.953125, 1000.0]
Kahan three terms
10000.0
ULP example at 1 and 2
0.0078125 0.015625
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**E4M3** names exponent and fraction widths. `float8_e4m3fn` specifies a particular finite encoding; **E5M2** trades fraction precision for exponent range. Section 40.1 prints their ceilings and epsilons. Infinity/NaN encodings differ, so a nickname alone is insufficient.

Let $x$ be a real-valued tensor entry, $s$ a positive decoding scale, $q$ the stored low-precision payload and $\hat x$ the reconstructed value. A per-tensor recipe can be written

$$s=\frac{\max_i|x_i|}{F_{\max}},\qquad
q_i=\operatorname{round}_{\mathrm{fp8}}(x_i/s),\qquad \hat x_i=sq_i.$$

$F_{\max}$ is the selected payload format's largest finite magnitude; $i$ indexes entries; `round` includes the format conversion. A zero tensor needs a nonzero safe scale instead of division by zero. Real production recipes may deliberately leave headroom, restrict scale choices or use a history; this formula describes our simple current per-tensor scaling.

**Worked example [run on the Spark].** For `[.1,2,1000]`, E4M3's ceiling gives scale `2.232142925262451`. The printed payload's largest entry is `448`, and decoding returns `1000` there. The smaller entries reconstruct as approximately `.0959123895` and `1.953125`. A shared scale keeps the large entry in range but cannot simultaneously grant every small entry fine relative resolution. Outliers, unusually large values within a tensor, can dictate a scale that harms the rest.

For matrices $A,B$, payloads $A_q,B_q$ and decoding scales $s_A,s_B$, the conceptual result is $\hat C=s_As_B(A_qB_q)$, approximating $AB$. Section 40.5 prints both scales and the measured reconstruction error for this worked matrix example.

$$\hat C=s_As_B(A_qB_q).$$

$\hat C$ approximates $AB$; each product requires both input scales. As a scalar worked subcase, use the printed maximum payload `448` and its scale from the previous example: decoding a unit-valued other factor preserves the reconstructed `1000`. For the actual matrix calculation, §40.5 prints the selected two scales and the measured error rather than substituting invented matrix output.

`torch._scaled_mm` is a version-sensitive underscore API. Our right operand uses `.t().contiguous().t()` to preserve its mathematical values while creating column-major strides, the mapping from indices to storage positions required by the backend. One transpose alone would change the product.

In the measured call, Python finds each maximum, divides inputs by their scales, converts to E4M3, constructs the required layouts and dispatches `_scaled_mm`. The backend interprets the payloads with the supplied decoding factors, executes the GPU kernel and writes bf16 output. An fp64 reference checks the combined input-conversion, arithmetic and output-rounding error. CUDA events time only the warmed scaled-matmul call; computing maxima, converting and rearranging inputs is excluded. This explains what the fp8 throughput can and cannot establish.

**[run on the Spark]** The measured fp8 row is `181.242` TFLOP/s with L2 relative error `0.037500299`. Chapter 31.14 measured another fp8 configuration; this fresh result does not replace its benchmark or imply identical conditions. fp8 won the matrix throughput comparison while introducing larger reconstruction error. That is evidence for using a carefully evaluated recipe, rather than evidence that accuracy is free.

### Transformer Engine: forward, backward and scale history

**Transformer Engine**, TE, supplies low-precision-aware layers and scaling policies. It was already installed here; the version print above records both distributions. Its small `Linear` forward probe succeeded and §40.5 reports its time and error against the same layer's wider-weight matmul. This is a forward probe, not an fp8 GPT training run or a measurement of TE's backward accuracy.

**[from docs]** The TE `Format.HYBRID` recipe uses E4M3 for forward tensors and E5M2 for backward tensors. Read “backward tensors” as the gradient-side representation; backward weight operands are not universally converted to E5M2. See the [TE recipe API](https://nvidia.github.io/TransformerEngine/api/common.html).

**[from docs]** **Delayed scaling** uses previously recorded absolute maxima to select a scale for later work, while collecting new maxima for a future update. This avoids making every quantization depend on an immediately completed current maximum reduction. A history policy and margin determine how conservatively it handles changing magnitudes. See [TE delayed scaling](https://nvidia.github.io/TransformerEngine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html).

Conceptually, model weights, activations, gradient payloads and scale history form a coupled state. A sudden magnitude jump may exceed a delayed scale's assumed range. Inspect clipping, maxima and quality alongside throughput. The tested TE function explicitly selects `DelayedScaling(fp8_format=Format.HYBRID)`; it does not assume the library's architecture-dependent default recipe. Its wider parameter storage and chosen low-precision calculation are separate, just as they were in autocast.

---

## 40.7 fp4 and NVFP4: two layers of scale

> **Mental model — what / why / how**
> 
> ```text
> original tensor -> tensor fp32 scale -> local block E4M3 scale
>                                     -> E2M1 payloads packed in bytes
> decode: payload x block scale x tensor scale -> reconstructed values -> GEMM
> ```
> 
> **What:** NVFP4's tiny payload stores position on a local ruler, while scales set that ruler's size.
> **Why:** Local scaling protects small values from distant outliers better than one tensor-wide scale.
> **Misconception replaced:** A four-bit dtype object alone provides neither an accurate quantizer nor a fast model.
> **How to prove it:** Decode an explicit block with visible scales and inspect the storage dtype separately.

The next command executes a CPU simulation of the documented level set and scale hierarchy. It is deliberately a decoder illustration, not an NVFP4 GPU kernel benchmark. No package is installed and no production checkpoint is altered.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/float_formats.py --fp4
```
**[run on the Spark]**

```text
tensor_scale=2 block_scale=.25 product=.5 block_values=16
original: [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
e2m1: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
decoded: [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
max_abs_error: 0.0
illustrative 0.6 normalized/rounded/restored/error: 1.2 1.0 0.5 0.09999999999999998
scale .25 E4M3 round trip: 0.25
bytes per block payload/scales: 8.0 1.0 bits/value: 4.5
fp16 ratio excluding tensor scale: 3.5555555555555554
PFLOP decimal operations/sec: 1000000000000000
```

**[from docs]** NVFP4 combines an E2M1 payload, one E4M3 block scale for each group of sixteen values, and an additional fp32 tensor scale. Its signed payload magnitudes are the small level set illustrated above. See the [NVIDIA NVFP4 explanation](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). The block scale is not merely an integer power of two. It is itself a rounded floating-point value, so scale precision matters too.

With block index $b$, within-block index $i$, payload $q_{b,i}$, E4M3 decoding scale $s_b$, and global fp32 decoding scale $S$, the conceptual reconstruction is

$$\hat x_{b,i}=q_{b,i}s_bS.$$

$\hat x$ is the decoded approximation. Some APIs store reciprocal encoding scales; inspect their contract before multiplying by a variable simply named `scale`. This chapter consistently uses *decoding* scales in the equations.

**Worked example [run on the Spark].** Our block uses $S=2$, $s_b=.25$, so its local ruler has size `.5`. The maximum source value `3` becomes payload `6` and decodes back to `3`. A source value `.75` becomes payload `1.5` and also reconstructs exactly. Every value in this deliberately chosen block lies on its scaled level set, giving the printed zero error. The additional `.6` example normalizes to `1.2`, rounds to payload `1`, and decodes to `.5`: absolute error approximately `.1`. The scale did not eliminate rounding; it relocated the available levels.

The simulation divides by the combined scale, picks the nearest nonnegative level and decodes. These examples have no ties. It omits signed packing, saturation, scale selection and layout, so it is not a production encoder.

### What is stored, and what is executed

`torch.float4_e2m1fn_x2` exists in this wheel. The `x2` spelling indicates packed pairs in a byte. The `finfo` failure in §40.1 is real; an available **shell dtype**, a dtype whose operations have limited support, does not imply that `torch.matmul` accepts it with the necessary NVFP4 scale metadata. **[expected, unverified]** A production NVFP4 matmul and a quantized GPT quality study were not run here. The [TE fp8/fp4 primer](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html) describes separate low-precision recipes and additional training techniques.

The explicit byte calculation helps explain storage overhead. Sixteen four-bit payloads occupy eight bytes; the block's fp8 scale adds one byte. Ignoring the tensor-wide scale and padding, that is `4.5` bits per value, printed by the experiment. Compare fp16's payload cost against this effective block cost: the script calculates a ratio approximately `3.5556`, rather than a naive ratio based solely on the payload bit widths. Small tensors, alignment and additional metadata reduce practical savings further.

### Read “one PFLOP” as a qualified peak

**[from docs]** NVIDIA's [Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) qualifies its advertised FP4 throughput with **sparsity**. A petaFLOP is the decimal operation-rate unit printed by our script. Sparsity means an approved pattern of zero entries allows hardware to skip work; the marketing rate uses that qualifying arithmetic convention. It is not a dense fp32 training rate, and it is not a promise for a Python GPT step.

Software must supply supported payloads, scales, shape and sparsity. Launches or memory traffic may limit a model instead; Chapter 31.3 explains the roofline. We did not measure the advertised sparse FP4 peak.

Nor should we describe NVFP4 as categorically “inference only.” **[from docs]** The current [TE primer](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html) includes an NVFP4 training recipe with additional safeguards. This chapter's safe practical boundary is narrower: we measured the encoding illustration and existing fp8 layer, while NVFP4 training and deployment quality remain unverified here.

---

## 40.8 Deterministic versus fast math, and choosing each tensor's format

> **Mental model — what / why / how**
> 
> ```text
> same inputs -> parallel partial sums -> scheduling / atomic update order
>                                     -> rounded totals -> potentially different bits
> strict algorithm request -> fixed supported path, or an error
> ```
> 
> **What:** Determinism controls repeatability of an algorithm's order, not its exactness over real numbers.
> **Why:** Reordering floating-point additions can change their answer.
> **Misconception replaced:** A fixed random seed does not prescribe GPU thread scheduling.
> **How to prove it:** Request deterministic mode, repeat a fixed-input sum, and inspect the executed non-associativity example.

An **atomic operation** updates a shared value indivisibly, so overlapping threads do not lose an update. That guarantee does not specify which thread arrives first. A **reduction** combines many entries into a smaller result, such as a sum. Atomic additions can produce a valid reduction while changing the rounding order.

Exact replay holds only on one machine: [Chapter 62 §62.4](62_project_test_and_eval_suite_for_this_repo.md#624-make-cache-and-checkpoint-regressions-explainable) measures the ulp-level cross-CPU drift of the lab-GPT goldens (at most 1.67e-6).

The CPU command exercises the deterministic flag and a repeated fixed-input sum. The rounding-order example in §40.2 proves why addition order matters; neither CPU result establishes GPU scheduling behavior.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/error_experiments.py determinism
```
**[run on the Spark]**

```text
deterministic enabled: True
CPU repeat sum equal: True
deterministic restored: False
```

The tiny arithmetic example in §40.2 makes the cause visible without parallel hardware. **[run on the Spark]** For fp32 values representing `[1e8,-1e8,1]`, one grouping returns one, and the other returns zero. Adding the small final term after cancellation preserves it; adding it to a large magnitude first rounds it away. Thus addition is not **associative** in floating point: changing parentheses can change results.

**[expected, unverified]** The optional GPU scatter comparison remained queued behind other chapters and was canceled before a GPU child started. `error_experiments.py determinism --device cuda` implements it for a later protected run. Chapter 29.8 provides earlier measured GPU reduction evidence; see also [PyTorch reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html).

**[from docs]** `torch.use_deterministic_algorithms(True)` selects deterministic implementations where supported and raises when no permitted implementation exists. Some CUDA matrix operations also require `CUBLAS_WORKSPACE_CONFIG` to be set before CUDA initialization. Reproducibility across versions and platforms is not guaranteed. See [PyTorch reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html) and the [deterministic-algorithms API](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html).

### A practical format-by-use decision table

“Safe” below means a starting point for the measured or cited recipe, not a guarantee for arbitrary values. **W** means persistent weights, **A** activations, **G** gradients, **O** optimizer state, and **KV** inference key/value cache. Parameter storage, temporary matmul operands and accumulation are separate columns in your mental model even when a table cell abbreviates them.

| format | W | A | G | O | KV | safe starting interpretation |
|---|---|---|---|---|---|---|
| fp32 | masters: yes | sensitive work: yes | parameter grads: yes | yes | valid, larger storage | measured baseline; finite range still needs monitoring |
| TF32 | fp32 storage | eligible fp32 matmul arithmetic | eligible backward matmul arithmetic | retain fp32 updates | no distinct cache dtype | test quality under permitted arithmetic policy |
| bf16 | compute copies; masters stay fp32 here | matmul outputs: yes | intermediates in AMP; masters' grads fp32 | fp32 here | plausible inference default | measured AMP recipe; precision loss remains |
| fp16 | compute copies | check range | use loss scaling for AMP | fp32 here | range-dependent | measured small GPT; forward overflow still possible |
| fp8 | scaled temporary operands | scaled recipe | gradient-side recipe required | fp32 here | specialized scaled cache only | forward GEMM measured; full training/cache quality unverified |
| NVFP4 | calibrated/scaled payloads | block-scaled kernels | specialized training recipe | fp32 here | specialized implementation only | decoder illustration measured; model quality unverified |

Cache cells are **[expected, unverified]** possibilities: a backend needs separate cache support and quality validation. The [TE overview](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html) describes arithmetic recipes, not support for our cache. A **KV cache** retains past attention keys and values, as Chapter 22.4 explains.

---

## 40.9 Troubleshooting: stop at the first nonfinite value

> **Mental model — what / why / how**
> 
> ```text
> batch -> layer inputs -> layer outputs -> logits -> loss -> backward -> grads
>              finite checkpoints                anomaly traceback
> first failing boundary -> inspect operation and magnitude -> targeted repair
> ```
> 
> **What:** Locate the first invalid boundary; the final NaN loss is often only a downstream symptom.
> **Why:** A bad value can spread through the residual stream and optimizer state.
> **Misconception replaced:** Lowering the learning rate is not a diagnosis of every NaN.
> **How to prove it:** Trigger a bad forward log and a bad backward division, then catch each locally.

The CPU debugging command deliberately creates invalid values and catches the resulting exceptions. It installs temporary hooks, removes them after the experiment, and leaves no training process running.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/numerics/nan_hunter.py
```
**[run on the Spark]**

```text
hook caught: 1 output: nonfinite tensor shape=(2,) dtype=torch.float32
anomaly caught: Function 'DivBackward0' returned nan values in its 1th output.
hook handles removed: 2
```

A **hook** is a callback invoked at a defined execution boundary. `install_hooks` attaches forward callbacks to leaf modules, modules without child modules. Each callback checks inputs and outputs with `torch.isfinite`, which returns a Boolean tensor marking values that are neither infinity nor NaN. Our recursive checker also examines lists, tuples and dictionaries. It raises with the module label, tensor shape and dtype at the first boundary it observes.

When the command runs, the `BadLog` module receives a zero input and computes `log(0)`, giving negative infinity. The output hook detects it immediately. The `finally` block removes every registered handle. The program then enters `torch.autograd.detect_anomaly` around a separate forward/backward division experiment. The backward implementation raises for its NaN result. The demo suppresses verbose warning text to keep the pasted output short; when investigating a real model, leave warnings visible to obtain the forward-origin traceback.

**[from docs]** Anomaly detection adds backward checks and traceback information; it is a temporary debugging tool, not a general numerical repair. See [torch autograd anomaly detection](https://docs.pytorch.org/docs/2.14/autograd.html#debugging-and-anomaly-detection). It does not replace explicit finite checks of forward activations, losses and gradients.

Hooks cannot see every functional expression inside a module. Insert explicit finite checks around a suspect expression. Python decisions on CUDA checks synchronize the device; remove intensive checks after diagnosis.

### Attention and loss deserve special care

Attention logits are dot products before softmax. Large query/key magnitudes can overflow a low-precision matmul output even if the subsequent softmax is stable and fp32. Check the unmasked logits, the scale and the normalization path. The max-subtraction trick cannot recover finite values from logits that already contain positive infinity.

An attention mask intentionally inserts negative infinity at forbidden locations. A blanket finite hook placed on the masked scores will therefore report an intentional value. Check *unmasked* allowed entries, verify each query has at least one permitted key, and then check the post-softmax probabilities. A fully masked row makes the maximum negative infinity and can produce an invalid subtraction or normalization. The numerical symptom is real, but changing float format does not fix the mask.

For classification losses, pass logits to the stable combined cross-entropy or log-softmax path. Manually taking a softmax, rounding small probabilities to zero and then applying `log` introduces a preventable failure boundary. 

| symptom | first useful evidence | likely targeted lever |
|---|---|---|
| fp16 linear/attention output is `inf` | finite inputs, magnitude of output before softmax | bf16 or fp32 island; inspect exploding values |
| loss finite, gradients nonfinite only with scaling | unscaled gradient check and scale history | scaler backoff and skipped step; investigate repeated failures |
| tiny gradients become zero | compare a wider backward path, not just final dtype | scale before backward; bf16 or wide sensitive computation |
| bf16 weights do not change | compare intended update with local spacing | retain fp32 masters and optimizer moments |
| variance is zero or negative unexpectedly | print raw moment terms and centered reference | centered or incremental variance |
| NaN appears at attention normalization | mask coverage and allowed logits | fix empty rows; stabilize finite logits |
| fp32 matrix results differ between surfaces | active matmul policy and process environment | match precision settings before comparing |
| fp8 clipping or error jumps | maxima, scale recipe, history and outliers | adjust recipe or keep sensitive tensors wider |
| deterministic mode raises | exact operation and requirement in exception | supported algorithm or documented workspace setup |
| GPU unavailable only in one shell | same host, wheel, device visibility and CUDA probe | use the authorized device-visible surface |

### What to preserve when a step fails

Preserve the config, precision policy, seed, batch identifiers, scale, first failing statistics and exception. After a bad update, parameters and moments may be contaminated: resume a known-good checkpoint. Scaler skipping protects detected nonfinite gradients, not every forward operation.

Our CPU tests check format decoding, the accumulation bound's assumptions, Kahan's small-term recovery, the deliberate stability failures, output-range behavior, scaler skipping/growth, scaled fp4 decoding, temporary hooks and preserved small master-weight updates. This command writes pytest's cache inside the assigned run directory and keeps bytecode generation disabled.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -o cache_dir=work/chapters/ch40/pytest_cache code/numerics/test_numerics.py -q
```
**[run on the Spark]**

```text
..........                                                               [100%]
10 passed in 1.99s
```

CPU tests establish their numerical contracts. GPU logs establish the measured kernels and short training behavior. Full fp8 training, sparse FP4 peak, long-horizon convergence and quantized-cache quality remain **[expected, unverified]**; §§40.6–40.8 link their documentation.

---

### 🔬 Do: an experiment, end to end

**Research move: a controlled comparison read against its own replication noise.** The three precision arms share initialization, batches and update count, so precision is the only variable; running the whole comparison twice gives a second timing trial, which is the only way to tell a timing difference from trial-to-trial variation.

**Hypothesis.** fp32 persistent state with bf16 or fp16 autocast keeps the 60-update loss trajectory within 0.02 nats of fp32, while any per-step speed difference at this tiny size is smaller than the run-to-run timing variation. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch40/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** The driver calls `code/numerics/mixed_precision_train.py:run` unchanged, redirecting its figure into the portfolio. Compare fp32, bf16 autocast and fp16 with a scaler at seed zero. Initialization, precomputed character batches, model dimensions, optimizer and update count match. There are three warmup updates followed by sixty measured updates. These are training-batch losses, not validation. Synchronization brackets timed execution; allocated peak memory excludes unused reserved memory. Each run gives one timing trial per mode, so a single run cannot establish a stable hardware ranking; that is why you run it twice. CPU replay supports only the original CPU modes and remains available by omitting `--device cuda`.

**Run it** **[run on the Spark]** (GPU; each run is a few seconds of work under the lock; run it twice). Your output goes to `work/chapters/ch40/mine/` and `work/chapters/ch40/mine_b/`. The tracked files directly under `runs/research/reference/ch40/` (`raw.txt`, `results.json`, `environment.json`, `precision.png`, `training.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
  .venv/bin/python code/research/experiments/ch40_precision_replay.py --device cuda --out work/chapters/ch40/mine
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
  .venv/bin/python code/research/experiments/ch40_precision_replay.py --device cuda --out work/chapters/ch40/mine_b
```

Without a GPU, drop `flock … timeout 300` and `--device cuda`: the CPU replay runs the fp32 and bf16 arms only, in about ten seconds per run. The second run, `mine_b`, is your replication trial.

**[run on the Spark]** — CUDA reference summary from this driver; full records in `runs/research/reference/ch40/`.

```text
mode steps first_loss last_loss ms_per_step peak_MiB skipped
fp32 60 3.500506 2.555847 5.321 82.48291015625 0
bf16 60 3.500854 2.556800 6.019 79.89111328125 0
fp16 60 3.500589 2.556976 6.111 79.892578125 0
```

**[run here]** Two earlier observations already show why the second trial matters. The CPU replay on an x86 laptop ended at fp32 2.555846 and bf16 2.556478 nats, at 8.919 and 6.128 ms per step: its fp32 trajectory matched the Spark GPU's to within 2.2e-6 nats at every step, yet on that CPU bf16 was the *faster* arm. And §40.4's earlier run of this workload on the Spark recorded 5.833, 5.697 and 5.607 ms per step for fp32, bf16 and fp16, the opposite ordering from the reference above, with identical final losses.

**Metric:** final training cross-entropy (nats) after 60 measured updates per arm; synchronized milliseconds per step and peak allocated MiB, reported separately. **Error bar / variance source:** two sources, measured separately. For loss: the replication gap, the difference between your `mine` and `mine_b` final losses within one arm. For timing: the trial-to-trial difference within one arm across your two runs. Seeds are fixed, so neither is seed variance; say so in the log. **What would change your mind:** for the numerical claim, any nonfinite loss, any skipped update, or a final-loss gap to fp32 of 0.02 nats or more. For a speed claim, a bf16-minus-fp32 time difference smaller than the difference between your two fp32 trials means there is no ordering to report; an ordering that flips between `mine` and `mine_b` withdraws any sentence ranking the modes by speed. **What this does not show:** generalization, long-horizon stability, or behavior at a size where matrix multiplies dominate (Chapter 32.9 measures that regime). Peak allocated memory is not total memory: fp32 parameters and Adam moments persist in every arm.

Fill this table in your log from `work/chapters/ch40/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Mode | Run | Final training CE (nats) | Gap to fp32 (nats) | ms/step | Peak allocated MiB | Skipped updates |
|---|---|---:|---:|---:|---:|---:|

Does the loss prediction survive while the intuition that fewer bits must be faster fails? Put the largest between-arm loss gap beside the within-arm replication gap: is the precision effect larger than the replication noise? Then do the same for time. Separate saved memory from elapsed time.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.1455 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
40-trial1 (exit 0):
mode steps first_loss last_loss ms_per_step peak_MiB skipped
fp32 60 3.500506 2.555847 4.618 82.48291015625 0
bf16 60 3.500854 2.556800 4.876 79.89111328125 0
fp16 60 3.500589 2.556976 4.963 79.892578125 0
40-trial2 (exit 0):
mode steps first_loss last_loss ms_per_step peak_MiB skipped
fp32 60 3.500506 2.555847 5.320 82.48291015625 0
bf16 60 3.500854 2.556800 6.072 79.89111328125 0
fp16 60 3.500589 2.556976 4.903 79.892578125 0
```

### 🛠 Build: the artefact

Keep in `work/chapters/ch40/`: both driver outputs (`mine/` and `mine_b/`, each with `precision.png`, `results.json` and `raw.txt`); a `decision.md` note with three separate sections — numerical behavior (loss gaps against the 0.02-nat threshold), memory (allocated MiB and what it excludes) and timing (both trials, and whether any ordering survives); and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch40/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch40')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
for run in ('mine', 'mine_b'):
    t = json.loads((d / run / 'results.json').read_text())
    assert not t['smoke'] and len(t['results']) >= 2, run + ': full run with at least two modes'
    for mode, v in t['results'].items():
        assert len(v['losses']) == 60 and all(math.isfinite(x) for x in v['losses']), run + ' ' + mode
        assert v['skipped'] == 0, run + ' ' + mode + ' skipped updates'
note = (d / 'decision.md').read_text().lower()
assert 'nats' in note and 'ms' in note and 'trial' in note, 'decision.md: loss, timing and trials kept separate'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We replayed the chapter's fixed-batch GPT experiment" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 40 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 40 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `decision.md` keeps the loss, memory and timing claims apart. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — this precision policy preserved the short loss trajectory, and the timing did not establish a speedup; **why** — fp32 master weights and Adam state keep small updates that bf16 would round away, while launches and casts dominate a 382,848-parameter model; **evidence** — your largest loss gap against 0.02 nats, and your two timing trials per arm; **caveat** — 60 training-batch updates, one seed, one tiny model. Fill the transitions with your own numbers from `work/chapters/ch40/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: draw parameter → autocast copy → forward output → scaled backward → unscale → clip → fp32 Adam state; mark where lost digits cannot be recovered. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch40/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We replayed the chapter's fixed-batch GPT experiment on the Spark GPU using fp32, bf16 autocast and fp16 autocast with gradient scaling. After three warmup updates, each arm completed sixty measured updates without skipping an optimizer step. Final training losses were 2.555847, 2.556800 and 2.556976 nats respectively. Peak allocated memory was approximately 82.48 MiB for fp32 and 79.89 MiB for each mixed-precision arm. The measured step times were 5.321, 6.019 and 6.111 milliseconds, so lower precision did not accelerate this trial. The loss agreement supports these precision policies for the observed short trajectory; it does not establish equivalent generalization or long-run stability. Timing includes synchronization and checks and has only one trial per mode. Persistent parameters and optimizer moments remain fp32, limiting total memory savings. Repeated alternating-order measurements would test whether the timing ordering persists, while longer held-out evaluation would address a separate numerical-quality claim beyond these controlled training batches alone.

Research discussion:

- “Why not choose the fastest row immediately?” *One trial has no timing uncertainty estimate. Repeat alternating orders with the same warmup and record variability before choosing.*
- “What could explain the slower mixed-precision rows?” *Launches, casts, checks and measurement variation are candidates. This table has no profile that isolates their contributions.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your loss gap is about a thousandth of a nat. How big is the gap between two fp32 runs of the same thing?” *A good answer puts the effect next to its noise floor: quotes the `mine` versus `mine_b` fp32 difference (or the 2.2e-6 cross-machine figure above) and says whether the precision gap is clearly above it. Without that comparison, "small" has no scale.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch40/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch40/mine/environment.json`), result (every arm, with a link to `work/chapters/ch40/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: score the loss half and the speed half separately: **hit** if your loss prediction landed on the right side of 0.02 nats *and* your speed prediction matched what survived both trials (including "no ordering"), **near** if one half was right, **miss** if neither was. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [When do quantization errors affect held-out predictions?](41_quantization_and_deployment.md)
- [Which precision boundary fails first in a divergent run?](44_debugging_training_runs.md)
- [At what model size does bf16 autocast start saving time on the Spark, and what sets the crossover?](32_profiling_and_optimization.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch40/log.md ABSTRACT=work/chapters/ch40/abstract.md \
  RESULTS=work/chapters/ch40/decision.md RAW=work/chapters/ch40/mine/raw.txt \
  > work/chapters/ch40/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. A bf16 tensor and an fp32 tensor have similarly broad ranges. Why can the bf16 weight still ignore small updates? *(Its fraction has fewer bits and therefore larger local tick spacing. Keep persistent weights and updates wide; exponent range alone does not preserve small changes.)*
2. What is the difference between epsilon, `tiny` and an ulp? *(Epsilon is the next gap above one; `tiny` is the smallest positive normal; an ulp is local spacing. Subnormals can be positive below `tiny`.)*
3. Does `x.sum()` returning bf16 prove a bf16 internal accumulator? *(No. Storage, accumulation and output conversion are distinct. Our explicitly serial bf16 sum and library reduction had different results.)*
4. Why does subtracting the softmax maximum help, and when is it too late? *(It shifts finite logits without changing the real probabilities and prevents positive exponential overflow. It cannot repair already-infinite logits or a fully masked row.)*
5. Why must clipping follow unscaling in fp16 AMP? *(The threshold applies to the intended gradient. Clipping scaled gradients first changes the update; unscale, clip and then let the scaler apply or skip the step.)*
6. Why can a tensor report fp32 while its matmul differs from the full fp32 reference? *(TF32 changes eligible internal input arithmetic while keeping fp32 storage and output. Inspect the precision policy as well as the dtype.)*
7. What additional information makes an fp4 payload meaningful in NVFP4? *(Its block decoding scale, tensor decoding scale, packing/layout and quantization recipe. A dtype object alone does not supply those.)*
8. Do deterministic algorithms guarantee the most accurate answer? *(No. They constrain repeatability of a supported algorithm, while format, rounding and mathematical stability determine accuracy. A repeatable wrong result remains wrong.)*

## Sources

All URLs were opened on 2026-12-08, including every documentation link already in the chapter; the supporting phrases are recorded in `runs/review_20261208/cite-e/sources_checked_40_numerics.md` (local/historical artifact omitted). One link was dead and was replaced (the Transformer Engine recipe API in §40.6). The format limits were also re-run on this laptop with PyTorch 2.15. The chapter's own measurements were not re-checked: they are the repository's recorded results.

**Primary sources**

1. P. Micikevicius and ten co-authors, “Mixed Precision Training”, ICLR 2018, <https://arxiv.org/abs/1710.03740> (an FP32 master copy of the weights, loss scaling against gradients that become zero in FP16, skipping an update on overflow; the 🧠 block, §40.3, §40.4).
2. D. Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *ACM Computing Surveys*, March 1991, reprinted at <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html> (the IEEE 754 single format: 24 significand bits, 8 exponent bits, 32 bits; ulps and machine epsilon; denormalized numbers, infinities and NaNs; Theorem 8, the Kahan summation formula; the failure of the associative law with $10^{30}$, $-10^{30}$ and 1; §40.1, §40.2, §40.8).
3. T. Ogita, S. M. Rump and S. Oishi, “Accurate Sum and Dot Product”, *SIAM Journal on Scientific Computing* 26(6), 2005, pp. 1955–1988, author's copy at <https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf> (the definition $\gamma_n = n\,\mathrm{eps}/(1-n\,\mathrm{eps})$ with $n\,\mathrm{eps}<1$, and the summation bound with $\gamma_{n-1}$ that it quotes from Higham; §40.2).
4. G. Henry, P. T. P. Tang and A. Heinecke, “Leveraging the bfloat16 Artificial Intelligence Datatype For Higher-Precision Computations”, ARITH 2019, <https://arxiv.org/abs/1904.06376> (FP32 has 8 exponent bits and a 24-bit significand with one bit implicit; bf16 keeps the exponent and cuts 16 significand bits; FP16 has 10 explicit bits and a 5-bit exponent; §40.1).
5. P. Micikevicius and fourteen co-authors, “FP8 Formats for Deep Learning”, 2022, <https://arxiv.org/abs/2209.05433> (E4M3 with largest normal value 448 and no infinities; E5M2 with largest normal value 57,344 and IEEE-style special values; §40.1, §40.6).
6. PyTorch documentation, version 2.14 unless noted: [Numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html) (TF32 reads only the first 10 bits of the input mantissa, is off for matrix multiplication and on for convolution by default, and `allow_tf32` is to be deprecated in favour of `fp32_precision`; §40.1, §40.5); [`torch.set_float32_matmul_precision`](https://docs.pytorch.org/docs/2.14/generated/torch.set_float32_matmul_precision.html) (`highest` and `high`; §40.5); [Automatic mixed precision](https://docs.pytorch.org/docs/2.14/amp.html) (the three CUDA operation lists and the eligibility rules; §40.4) and its [2.9 edition](https://docs.pytorch.org/docs/2.9/amp.html#gradient-scaling) (gradient scaling; §40.3); [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.clip_grad_norm_.html) (returns the total norm; §40.4); [Reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html) and [`torch.use_deterministic_algorithms`](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html) (no guarantee across releases or platforms; an error when no deterministic implementation exists; `CUBLAS_WORKSPACE_CONFIG`; §40.8); [Anomaly detection](https://docs.pytorch.org/docs/2.14/autograd.html#debugging-and-anomaly-detection) (forward traceback, an error on NaN in backward, for debugging only; §40.9).
7. NVIDIA, Transformer Engine documentation: [Common API](https://nvidia.github.io/TransformerEngine/api/common.html) (`Format.HYBRID`: e4m3 in the forward pass, e5m2 in the backward pass; `DelayedScaling` with its margin and amax history; §40.6); [FP8 delayed scaling](https://nvidia.github.io/TransformerEngine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html) (the scale comes from stored earlier maxima; §40.6); [the FP8 and FP4 primer](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html) (an NVFP4 training recipe with stochastic rounding; §40.7, §40.8).
8. NVIDIA, “Introducing NVFP4 for Efficient and Accurate Low-Precision Inference”, <https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/> (E2M1 with levels 0, 0.5, 1, 1.5, 2, 3, 4, 6; one FP8 E4M3 scale per 16 values, 4.5 bits per value; one FP32 scale per tensor; about 3.5× smaller than FP16; §40.1, §40.7).
9. NVIDIA, *DGX Spark User Guide*, “Hardware overview”, <https://docs.nvidia.com/dgx/dgx-spark/hardware.html> (“up to 1 PFLOP (petaFLOP) at FP4 precision with sparsity”; §40.7).
10. NVIDIA, *PyTorch Release Notes*, release 22.06, <https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel_22-06.html> (TF32 enabled by default for cuBLAS and cuDNN operations in the container from 22.06; §40.5).

**Secondary sources to expand with**

- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, second edition, SIAM, 2002, <https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/>: the standard reference for the $\gamma_n$ notation and the error analysis of sums and inner products in §40.2 (only the author's page for the book was opened, not its text).
- IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*: the defining document for binary16 and binary32. Its page at standards.ieee.org refused the request, so no URL is given.

**Unverified claims**

- The inner-product bound of §40.2 with $\gamma_n$ is the one usually cited from Higham's book, whose text could not be opened (epubs.siam.org refused the request). It follows from source 3's summation bound with $\gamma_{n-1}$ plus one rounding for each product, so the sentence was left as it is.
- “The `x2` spelling indicates packed pairs in a byte” (§40.7): no PyTorch documentation page for `torch.float4_e2m1fn_x2` was found.
- “Some hardware kernels flush subnormals to zero” (§40.1): no source was opened.
- “PyTorch's scaler can reduce its scale below one” (§40.3) is not stated in the documentation; it was confirmed by running `torch.amp.GradScaler` here (2.0 to 1.0, 0.5, 0.25 on three steps with an infinite gradient). Likewise the “small stabilizing denominator offset” in clipping (§40.4) is the `1e-6` in the formula of the function's docstring, read from the installed source.

Previous: [Chapter 39: Data engineering for pre-training: from raw text to a training-ready corpus ←](39_data_engineering.md)

Next: [Chapter 41: Quantization and deployment: int8, int4 and NVFP4 on the Spark →](41_quantization_and_deployment.md)
