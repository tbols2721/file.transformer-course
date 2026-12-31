# Mixed Precision Training
**Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, Hao Wu, 2017; ICLR 2018** · arXiv 1710.03740 · `paper/02_architecture/micikevicius_mixed_precision_1710.03740.pdf`
**Read this when you reach:** Chapter 18 (understand smaller numeric formats before GPU training) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
Neural-network training stores activations, gradients, and parameters and repeatedly multiplies large matrices. Using fewer bits per number can reduce memory traffic and accelerate arithmetic. But changing everything from single precision to half precision can damage training.

**Single precision**, or FP32, uses a floating-point representation with thirty-two bits. **Half precision**, or FP16, uses sixteen. Floating-point numbers represent a sign, an exponent that controls magnitude, and a significand that controls detail. FP16 has a narrower range and less detail than FP32. Small gradients can disappear, and small updates can round away when added to larger weights.

## The key idea, in plain words
Use the cheaper format where it helps, but preserve crucial computations in the more accurate format. The paper combines FP16 forward and backward work with FP32 master weights, FP32 accumulation, and loss scaling when needed.

A **master weight** is the more accurate copy that receives optimizer updates. **Accumulation** means summing many products, as in a matrix multiplication. **Loss scaling** temporarily enlarges the loss and therefore its gradients, then removes that multiplier before the optimizer update.

## The method, step by step
The scaling identity and simplified weight update are:

\[
\widetilde L=SL,\qquad
\widetilde g=\nabla_w\widetilde L=S\nabla_w L,\qquad
w_{32}\leftarrow w_{32}-\eta\frac{\widetilde g}{S}.
\]

- \(L\): original training loss.
- \(S\): positive loss-scale factor.
- \(\widetilde L\): scaled loss used for backpropagation.
- \(w\): model weights with respect to which derivatives are taken.
- \(\widetilde g\): gradient of the scaled loss.
- \(w_{32}\): FP32 master weights.
- \(\eta\): learning rate for this simplified gradient-descent update.
- \(\nabla_w\): derivative with respect to weights.

The optimizer can be Adam rather than gradient descent; the important requirement is to unscale gradients before feeding them to the intended optimizer calculation. Otherwise scaling changes the update rule. Unscale before gradient clipping too, so the clipping threshold remains in the intended units.

First make an FP16 working copy of the master weights. Run forward computation, keeping sensitive reductions and accumulations sufficiently accurate. Scale the loss if gradients need it. Run backward, unscale the resulting gradients, and update the FP32 master weights. Refresh the working copy for the next iteration.

Teaching example: let an illustrative gradient be \(2^{-25}\), below the paper's cited smallest FP16 representable magnitude \(2^{-24}\). Multiplying by a scale of eight gives \(2^{-22}\), moving it into the representable range. After backward computation, divide by eight in sufficiently accurate arithmetic. These chosen powers explain the mechanism; they are not a training result. Scaling too far can instead cause **overflow**, a number exceeding the format's range.

A second toy issue concerns weight updates. If a parameter is near one and its update is much smaller than FP16's spacing there, repeatedly updating its FP16 copy can leave it unchanged. Updating a master FP32 copy lets many small changes accumulate until the next rounded FP16 copy differs. Loss scaling and master weights therefore solve related but distinct problems.

```python
# Historical recipe sketch; modern frameworks automate much of this.
working_weights = master_weights.to(torch.float16)
scaled_loss = loss_using(working_weights) * loss_scale
scaled_loss.backward()
true_gradient = working_weights.grad.float() / loss_scale
update_master_in_fp32(master_weights, true_gradient)
```

This omits overflow detection and framework details. Modern **automatic mixed precision** selects formats operation by operation. The tutorial also uses BF16, a different sixteen-bit format with a wider exponent range. BF16 is not the FP16 format evaluated by this paper, so do not transfer every FP16 numerical requirement unchanged.

## What they showed (numbers)
Table 1 compares FP32 baseline and mixed-precision ImageNet classification accuracy. AlexNet scores **56.77%** versus **56.93%**; Inception v3 **73.85%** versus **74.13%**; ResNet50 **75.92%** versus **76.04%**. Top-1 accuracy means the model's highest-scoring class matches the label. These close numbers support accuracy preservation, not a claim that reduced precision reliably improves accuracy.

The table's classification runs did not require loss scaling but did use FP32 master weights. Figure 2's Mandarin speech ablation shows the importance of those master weights: updating FP16 weights leads to **80% relative accuracy loss** in the authors' description, while the master-weight recipe matches the FP32 run. Other models with small gradients motivate loss scaling.

The conclusion reports **2–6×** speedups for individual DeepBench operations on Volta when limited by memory or arithmetic bandwidth. It explicitly distinguishes those from full-network speedups, which depend on libraries and framework support. “Half the bits” also does not mean all optimizer state and total training memory halve.

## Why it matters and what came after
[AdamW](loshchilov_hutter_adamw_1711.05101.md) explains the optimizer whose updates must remain accurate. [Megatron-LM](https://arxiv.org/pdf/1909.08053) places reduced-precision training in a larger Transformer system. [FlashAttention](https://arxiv.org/pdf/2205.14135) tackles additional memory costs through attention execution. Numerical format and algorithmic memory use are separate axes of efficiency.

## Where it shows up in this tutorial
[Chapter 18.9](../../tutorial/18_optimization_deep_dive.md) explores mixed precision in `code/12_optimization_experiments.py`. Chapter 22 develops the GPU training workflow around the lab GPT. `code/lab_gpt/train_gpt.py` supplies the model-training context; the NVIDIA chapters measure actual hardware behavior. This paper establishes the recipe's origin rather than predicting performance on the DGX Spark.

## How to read the paper
Read Figure 1 and Sections 3.1–3.3 first, followed by Table 1, the master-weight ablation, and the conclusion. Skip individual vision-model descriptions initially. Compute a scaled small gradient by hand, then check why dividing before the optimizer restores its intended magnitude.

## Common misreadings
Mixed precision does not mean all operations and state are FP16. Loss scaling is not a permanent increase in learning rate. Master weights do not rescue a gradient that already vanished during backward computation. Operation-level speedups are not end-to-end training guarantees.

## ✅ Check yourself (3 questions, answers in italics)
1. Why keep master weights? *To retain updates that would round away in FP16.*
2. When should gradients be unscaled? *Before clipping and the intended optimizer update.*
3. Can excessive scaling fail? *Yes. It can overflow the reduced-precision format.*
