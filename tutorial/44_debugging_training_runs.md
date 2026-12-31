# Chapter 44: Debugging training runs: a bug gallery with reproductions

> **Level:** 301. Assumes Chapters 15, 18, 19, and Part III; Chapter 36 supplies the run contract and distributed vocabulary.
> **Goal:** Recognize training failures, reproduce them cheaply, locate the first broken assumption, and verify a fix with a controlled rerun.
> **Code:** `code/debug/diagnostics.py`, `code/debug/bug_gallery.py`, and CPU-only `code/debug/test_debug.py`. Evidence: `runs/44/`; figure: `tutorial/figures/44_loss_curves.png`. · notebook: [notebooks/nb44_debugging_training.ipynb](../notebooks/nb44_debugging_training.ipynb)

---

A training run is a chain of agreements. The tokenizer agrees with the embedding rows. The input agrees with the target. The loss agrees with the supervised positions. Autograd agrees with the mathematical derivative. The optimizer agrees with the current model parameters. The schedule agrees with the number of completed updates. Distributed workers agree about which collective comes next. A plausible-looking loss proves surprisingly few of these agreements.

We deliberately break these agreements. A **reproduction** reliably exposes a failure; a **diagnostic** distinguishes it from other explanations; an **intervention** changes a suspected cause while holding the rest steady. A falling curve is an observation, not proof of a diagnosis.

All recorded experiments ran on Linux `example-gpu-host`, an `aarch64` DGX Spark, using the shared `.venv` and PyTorch `2.14.1+cu130`. GPU output identifies `NVIDIA GB10`. The restricted authoring shell could not see NVIDIA device nodes; the host execution surface could. This was an execution-surface distinction, not evidence of a broken host driver. CPU tests and CPU distributed runs used the restricted Spark shell. No packages were installed.

**[run on the Spark]** means observed output, sometimes an explicitly marked excerpt from a longer log. **[from docs]** identifies documented behavior with a URL. **[expected] (unverified)** identifies a behavior we did not measure. Timings describe these bounded experiments, not the throughput of a production training recipe.

The main fixture is Chapter 19's lab GPT: Chapter 32's roughly **1.1M** configuration with a short context and small batch. It learns one fixed random token batch without downloads. This **overfit test** asks whether the model can memorize examples. It is not a language-model benchmark; fresh random targets should remain difficult.

### 🧠 Think: the question behind this chapter

What state makes the next update reproducible? [Kingma and Ba](../paper/explainers/kingma_adam_1412.6980.md) addressed noisy gradients with persistent moment estimates. Those estimates make weight-only restoration incomplete. A second, software-level issue is which tensor objects the optimizer owns. The tempting prior is that loaded weights plus a successful backward call establish a working resume. We separate missing moments from stale parameter ownership instead of explaining both as a generic resume failure.

Prediction: ____ (write it in your log before continuing). The 🔬 block resumes training three ways: an optimizer still attached to the old model object; the right model with fresh Adam moments; the right model with restored moments. For each, write whether the loaded weights move on the next step, and whether that step matches uninterrupted training exactly, approximately or not at all.

## 44.1 The diagnostic toolkit: observe the whole update

> **Mental model — what:** A training step changes state along the entire path below; the loss is only one observation near its middle.

```text
shell -> advisory GPU lock -> timeout -> Python
       -> token IDs -> embeddings -> residual blocks -> logits -> loss
       -> autograd -> parameter gradients -> optimizer state -> new weights
            |               |                  |                  |
       activation stats   finite/norm       lr and moments     actual delta
```

> **Why it clicks:** Debugging means finding the first violated agreement along this path, rather than explaining the last bad number.
>
> **Misconception replaced:** “If the loss is finite and falling, the training step must be correct.”
>
> **How to prove it:** Run the gallery once. Its first experiment prints a hook-based dashboard and an anomaly caught during backward; later experiments show finite, falling losses with broken targets and masking.

The following command uses the existing environment; it neither activates nor modifies it. `OMP_NUM_THREADS=4` limits CPU arithmetic threads. `PYTHONDONTWRITEBYTECODE=1` avoids creating import caches beside other chapters' code. `flock` opens the shared lock file and asks the kernel for an advisory exclusive lock: participating jobs wait for the same inode. It does not stop a program that ignores the convention. The lock remains held while its child runs. `timeout` is **inside** the lock so its countdown applies to the job after acquisition, not time spent waiting for another author's job. It limits this child and its descendants, not unrelated training processes.

**[run on the Spark]** The shell redirects the complete standard output and standard error to the evidence file. The chapter pastes its actual sections below. `--out work/chapters/ch44` sends your JSON records, `anomaly.txt`, the resume checkpoint and the figure to your chapter folder. Without it the script writes the author's evidence paths `runs/44/` and `tutorial/figures/`, which the transcripts below show.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python -u code/debug/bug_gallery.py --bug all --device cuda --out work/chapters/ch44 > work/chapters/ch44/gallery_final.log 2>&1
```

**[run on the Spark]** First experiment, excerpt:

```text
host=example-gpu-host arch=aarch64 torch=2.14.1+cu130 gpu=NVIDIA GB10
params=1119104 B=4 T=32 V=90
step=0 loss=4.5149 lr=0.003 |g|=4.0995 tok/s=332.1 allocated=85475840 reserved=117440512 peak=94270464
  embed: mean=-0.0005 std=0.0199 max=0.0728 finite=True dtype=torch.float32 backward_max=0.0719 update/weight=0.1495
  blocks.0.attn.wq: mean=-0.0018 std=0.2261 max=0.8310 finite=True dtype=torch.float32 backward_max=0.0001 update/weight=0.1504
  head: mean=0.0199 std=0.2988 max=2.3038 finite=True dtype=torch.float32 backward_max=0.0078 update/weight=nan
hooked_forward=57 hooked_backward=57 ratio_layers=56
noise_example={"noise": 4.0, "signal": 6.0, "scale": 1.1234567890053333}
noise_measured={"noise": 8.245896784146863, "signal": 0.5690198015967285, "scale": 57.96562271476685}
anomaly=Function 'DivBackward0' returned nan values in its 1th output.
elapsed_seconds=0.985
```

Here is what actually happens after the lock is acquired. The kernel starts the chosen Python executable. Python imports PyTorch and the unchanged Chapter 19 model. The script fixes the Torch seed, constructs the model, and places its tensors on CUDA. Python calls `model(x)`. PyTorch's dispatcher selects implementations for the operations and queues CUDA kernels onto the current stream. Matrix multiplications and pointwise operations produce embeddings, attention outputs, feed-forward outputs, and logits. This fixture uses ordinary fp32 training except in the dedicated precision probes.

The loss reduces token cross-entropies to a scalar. `backward()` traverses the recorded dependency graph in reverse and adds derivatives to parameter `.grad` buffers. The optimizer reads those buffers, updates its moment estimates, and changes its parameter tensors. The dashboard requests host-visible scalars; those requests wait for the relevant device work. Spark unified memory is shared physical capacity, but Torch still distinguishes CPU tensors from CUDA tensors and the CUDA allocator still tracks device allocations. Shared capacity does not make asynchronous device results instantly available to Python.

### What to log, and why

**Loss** measures the objective actually supplied. Log its reduction, supervised-token count, and whether it is measured before or after the update. Cross-entropy here is in **nats**, units based on natural logarithms. **Learning rate**, abbreviated LR, is the optimizer's step-size setting. Record it from every parameter group after assigning the schedule, rather than from a configuration file that might no longer match execution.

**Gradient norm** measures the size of the current derivative vector. If $g_i$ is the derivative for scalar parameter $i$, its Euclidean norm is

$$\|g\|_2=\sqrt{\sum_i g_i^2}.$$

The index $i$ spans all scalar parameters, including different layers. The worked example in `protocol()` uses $g=(6,8)$ and prints norm `10.000000`: square both coordinates, add them, and take the square root. A global norm detects an overall explosion, while per-layer measurements identify where it begins. Log the norm **before** clipping; otherwise a capped value hides the very event you need to investigate.

**Update/weight ratio** measures what the optimizer actually did. For module $\ell$, concatenate its parameter tensors into $w_\ell$ and concatenate their actual changes into $\Delta w_\ell$. Define

$$r_\ell=\frac{\|\Delta w_\ell\|_2}{\max(\|w_\ell\|_2,\varepsilon)}.$$

Here $r_\ell$ is dimensionless; $\varepsilon$ prevents division by a zero reference norm. The implementation uses a small numerical guard, not a claim about a healthy ratio. The worked example uses $w=(3,4)$, $g=(6,8)$, and an SGD learning rate of `0.01`. The actual change is $\Delta w=-0.01g$. The printed ratio is `0.020000`. Read it as the length of the parameter change relative to the previous parameter vector's length. Adam's update depends on its moments and decay, so substituting LR times gradient norm would measure a different quantity.

The dashboard clones weights immediately before `opt.step()`, compares immediately afterward, aggregates by module name, and then clears the clones. This is a debugging cost. The embedding and output head share one weight tensor. `named_parameters()` counts that tensor once under `embed.weight`; the displayed head ratio is therefore `nan`, meaning “no separate parameter measurement,” not numerical corruption in its logits. Repeatedly cloning a large production model would be expensive; sample selected layers or infrequent updates there.

**Activation statistics** summarize intermediate tensors: their mean, population standard deviation, maximum absolute finite value, original dtype, and whether every entry is finite. Population standard deviation measures spread across the observed tensor elements without a sample-size correction. A maximum over finite values alone can look innocent when the tensor also contains infinity, so always display the finite flag beside it. **Throughput** is processed tokens divided by elapsed seconds. **Allocated**, **reserved**, and **peak** memory describe live Torch allocations, memory held by its caching allocator, and the high-water mark. They are bytes here. Chapter 32.8 explains why they need not match a driver-level memory report.

### Hooks: where the measurements enter

A **hook** is a callback registered to run when a specified event occurs. `Diagnostics` installs a forward hook on each leaf module, meaning a module without child modules. Each callback receives the module's output and immediately converts detached tensor summaries into Python numbers. **Detach** disconnects a tensor from autograd history for the summary calculation. It does not alter the original model output.

If that output requires gradients, the callback also registers a tensor backward hook. That hook receives the derivative of the loss with respect to this output. It records a scalar summary and returns `None`, preserving the propagated gradient. This is an activation-gradient observation, not a parameter-gradient norm. The latter comes from parameter `.grad` buffers after backward. Keeping these meanings separate prevents confusing a small output derivative with a small weight update.

The context manager removes persistent module hooks on exit. The CPU test compares a hooked model's gradients with an identical unhooked model and requires equality. Diagnostics retain no activation tensors or gradient tensors in their summary dictionaries. The model's existing attention-inspection attribute is separate; Chapter 32.8 already explains its memory cost. Hooks, finite checks, weight snapshots, and scalar printing deliberately synchronize this tiny experiment. Disable them when benchmarking a normal asynchronous training loop.

### Finite checks and anomaly detection

`torch.isfinite` distinguishes ordinary values from infinity and **NaN**, “not a number.” `require_finite(name, tensor)` raises with the supplied name when any entry fails. Put checks at successive boundaries: input floating features, normalized activations, unmasked attention scores, logits, loss, and unscaled gradients. A causal mask intentionally inserts negative infinity into forbidden attention scores; checking those masked scores without allowing the mask would be a false alarm.

`torch.autograd.detect_anomaly()` records extra information about backward operations. Enclose **both** the forward calculation and backward call so a failing backward operation can identify its corresponding forward call. The toolkit deliberately divides a differentiable scalar zero by itself. The observed error names `DivBackward0`; its captured forward traceback is in `runs/44/anomaly.txt`. This proves the tool works. It does not prove anomaly detection catches finite target leakage, wrong schedules, or every infinity. **[from docs]** It adds runtime overhead and checks backward failures, including NaN outputs when enabled: [PyTorch autograd anomaly detection](https://docs.pytorch.org/docs/2.14/autograd.html#debugging-and-anomaly-detection).

### Gradient-noise scale: an estimate, not an alarm threshold

**Gradient noise** is variation from sampling different examples while holding the weights fixed. A batch-mean gradient averages the derivatives from its examples. The **gradient-noise scale** compares variation with the size of the average direction, in units related to batch size ([McCandlish et al., 2018](https://arxiv.org/abs/1812.06162), Eq. 2.9). The toolkit obtains two independent microbatch gradients at unchanged weights. It does not compare gradients before and after an optimizer update, which would mix data variation with model movement.

For equal microbatch size $b$, let $g_1,g_2$ be the flattened mean gradients. Our small estimator computes

$$n=\tfrac12\|g_1-g_2\|^2,\qquad
s=\left\|\tfrac{g_1+g_2}{2}\right\|^2-\tfrac n2,\qquad
\widehat B_\text{noise}=b\,n/s.$$

$n$ estimates the summed coordinate variance of a microbatch gradient; $s$ corrects the squared average direction for sampling noise. $\widehat B_\text{noise}$ is the estimated scale. The formula is a local sampling model, not a universal LR rule. Its hand-checkable input is $g_1=(1,3)$, $g_2=(3,1)$, $b=2$. Their mean is $(2,2)$; the squared difference is `8`, the mean's squared norm is `8`, so the script prints $n=4$, $s=6$, and scale `1.1234567890053333`. The actual model measurement is also printed above. Two draws are noisy: if corrected signal is nonpositive, the helper returns `nan` instead of inventing a meaningful ratio. Gather more independent samples before using it to select a batch size.

### The first 100 steps checklist

Use this as a bounded observation period, not a requirement to run every experiment for exactly that many updates. Before starting, record source revision or source hash, command, resolved configuration, tokenizer vocabulary order, split identities, seeds, device, dtype, and optimizer groups. Inspect decoded input/target pairs and supervised-token counts. Verify that causal predictions cannot see later input positions.

During the initial updates, inspect loss, actual LR, pre-clip gradient norm, selected activation stats, update ratios, memory, and time. Confirm weights move. Check that the scheduler advances per **optimizer update**, including when microbatches accumulate gradients. Check that validation enters evaluation mode and disables autograd, then restores the previous mode. Save a checkpoint and compare its next update with an uninterrupted continuation. Before blaming hardware or increasing model size, perform the one-batch and tiny-model tests in §44.6.

## 44.2 The gallery: symptom, diagnostic, fix, rerun

> **Mental model — what:** An experiment has fixed state plus one deliberately changed assumption.

```text
same initialization + same batch + same objective
                    |
             controlled intervention
                 /         \
             broken       corrected
                 \         /
             logs + state comparisons
```

> **Why it clicks:** A diagnosis becomes credible when changing its proposed cause changes the predicted symptom.
>
> **Misconception replaced:** “A curve shape uniquely identifies a bug.”
>
> **How to prove it:** Read the LR experiment already executed by the command in §44.1; its identical starting losses make the subsequent differences interpretable.

This command only reads the captured log. `sed` prints from the LR marker through the next marker; it neither trains nor uses the GPU.

**[run on the Spark]**

```bash
sed -n '/--- lr ---/,/--- warmup ---/p' work/chapters/ch44/gallery_final.log
```

```text
--- lr ---
high: first=4.5149 final=2.0484 max=7.8875 max_grad=29.8799
low: first=4.5149 final=4.5047 max=4.5149 max_grad=4.0995
fixed: first=4.5149 final=0.1665 max=4.5149 max_grad=7.7426
elapsed_seconds=1.853
--- warmup ---
```

Each subcase is a function exposed through `--bug NAME`. The locked command ran them all; excerpts follow. Each measured duration is preserved in the log and JSON. Replaying one name selects only that experiment.

### (a) LR too high, and LR too low — `lr`

The large LR creates a spike above the starting loss and a much larger maximum gradient norm. Its final loss does eventually improve, so “large LR” here means an unstable and inferior trajectory, not inevitable permanent NaN. The extremely small LR barely changes the loss. The corrected run memorizes the batch much better. All start from the same model and target batch; only the LR differs.

That last sentence is the gallery's research move in miniature. The question "is the learning rate the cause?" is answered by a controlled comparison: one start (loss 4.5149), one batch, one variable. The measurement is the three rows: high LR peaks at 7.8875 with maximum gradient norm 29.8799 and ends at 2.0484; low LR ends at 4.5047; the fixed setting ends at 0.1665. That rules out "any of these rates would get there given this budget". It does not identify an optimal rate, or say anything about another batch, seed or model, which is why the fix is "the measured middle setting" and not a recommendation.

The diagnostic is the combination of recorded LR, early loss, gradient norm, and actual update ratio. A finite loss with tiny progress could also mean frozen parameters or an optimizer pointing at another model. Confirm a nonzero delta before calling it slow optimization. The fix here is the measured middle setting, not a universal learning rate recommendation. A production batch, architecture, optimizer state, or loss scale can change the useful setting.

An oversized update leaves the region where the current derivative describes local behavior; a tiny update barely moves. Valid derivatives alone guarantee neither useful outcome.

### (b) No warmup with post-LN — `warmup`

**[run on the Spark]**

```text
no_warmup: first=4.5830 final=4.0133 max=4.8722 max_grad=79.1745
warmup_only: first=4.5830 final=3.9562 max=4.5830 max_grad=18.4251
fixed: first=4.5830 final=0.0960 max=4.5830 max_grad=5.2486
intervention=post-residual LayerNorm; Ch19 decoder scaffold, not Ch18's reversal task
elapsed_seconds=2.805
```

**Post-LN**, post-layer normalization, normalizes after adding each residual branch. The gallery locally replaces the lab block's normalization order and uses LayerNorm, leaving the other chapters' files untouched. This is the lab decoder scaffold, not Chapter 18.4's encoder-decoder reversal task. That distinction matters when comparing curves.

The aggressive no-warmup run stalls near the random-token objective's trivial solution. The warmup-only run tests whether gradually introducing the same peak LR is enough. The fixed run combines the ramp with a lower peak. Read all three observations: warmup helps manage early changes but cannot guarantee a safe later LR.

Inspect the flat loss, schedule, and gradients together. Normalization on the residual path changes downstream values and derivatives; early Adam moments reflect little history. Clipping alone cannot establish a useful direction. Chapter 18.5 explains gradient placement; this rerun tests the changed LR path without claiming its earlier task's exact numbers.

### (c) fp16 overflow and loss scaling — `fp16`

**[run on the Spark]**

```text
forward_overflow: logits_finite=False loss=nan
scaler step=0 scale=1048576 grad_finite=False updated=False
scaler step=1 scale=524288 grad_finite=True updated=True
scaler step=2 scale=524288 grad_finite=True updated=True
scaler step=3 scale=524288 grad_finite=False updated=False
scaler step=4 scale=262144 grad_finite=True updated=True
scaler step=5 scale=262144 grad_finite=True updated=True
scaler step=6 scale=262144 grad_finite=True updated=True
scaler step=7 scale=262144 grad_finite=True updated=True
elapsed_seconds=0.463
```

**fp16** is a floating-point format with a smaller finite range than fp32. The first probe multiplies actual lab logits by a deliberately huge factor while they are fp16. They become nonfinite and cross-entropy becomes NaN. This is **forward overflow**. No loss scaler can reconstruct values already lost in the forward computation. The forward fix removes that injected scale; in a real model, inspect the first overflowing operation and choose a sound activation scale or a wider computation there.

The second probe uses finite normal logits and an initially large **loss scale**. Scaling multiplies the loss before backward; unscaling later divides the parameter gradients by that same scale. The large scale exposes a separate **backward overflow**. `GradScaler` detects nonfinite gradients, skips the optimizer update, and backs its scale down. The log's `updated=False` is verified by comparing embedding weights, not inferred from a return value.

Use scaled backward → unscale → inspect/clip → scaler step → scaler update. Log skipped updates for the scheduler. [Chapter 40.3](40_numerics_and_mixed_precision.md#403-overflow-underflow-and-loss-scaling) derives scaling. **[from docs]** Scaling also addresses gradient underflow: [PyTorch AMP](https://docs.pytorch.org/docs/2.14/amp.html). It cannot repair forward overflow.

### (d) bf16 attention logits at longer context — `bf16`

**[run on the Spark]**

```text
T=32 normal_scores_finite=True maxabs=0.2012
T=512 normal_scores_finite=True maxabs=0.2441
injected_runaway: bf16_finite=False fp32_finite=False softmax_finite=False
fixed_original_scale: finite=True
elapsed_seconds=0.184
```

**bf16** has fewer precision bits than fp32 but a similarly wide exponent range. A longer sequence adds more attention comparisons; it does not, by itself, multiply each dot product by sequence length. The normal lab projections remain finite at both tested context lengths. This negative result prevents a false mental model: long context is not intrinsically a bf16-overflow switch.

The failure probe amplifies the actual query and key projections before their matrix product. Both bf16 and fp32 products then fail. Softmax cannot repair an input row containing these infinities: subtracting an infinite maximum can create NaN. The diagnostic checks unmasked score finiteness and query/key magnitudes **before** softmax. The fixed calculation restores the original projection scale and computes the score product in fp32.

The fix is supported for this injected runaway scale. It is not proof that casting alone rescues arbitrary magnitudes; the fp32 failure demonstrates otherwise. **[expected] (unverified)** A production long-context NaN may instead involve a custom attention kernel, invalid mask row, or positional extrapolation; isolate that implementation before attributing it to context length. Numerical caveats: [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html).

### (e) Wrong masking and shifted targets — `masking`

**[run on the Spark]**

```text
self_target: first=2.7467 final=0.0048 max=2.7467 max_grad=11.5419
fixed_shift: first=4.5149 final=0.1665 max=4.5149 max_grad=7.7426
mask_wrong_denominator=0.021645 fixed=0.173161 supervised=16 total=128
x_prefix=[77, 75, 42, 67, 42] y_prefix=[75, 42, 67, 42, 65]
elapsed_seconds=1.030
```

An autoregressive decoder predicts the **next** token from visible preceding tokens. The bug supplies the current input as its target. With tied input/output embeddings, even the starting self-target loss is suspiciously favorable, and training quickly solves copying. The causal mask remains correct: the answer is already present at the permitted current position. A correct attention implementation cannot fix a wrongly posed task.

The diagnostic decodes paired windows and checks that each target is the following stream token. The printed prefixes expose the shift directly. The fix uses the next-token target and reruns the same model. Its loss is harder and more meaningful for the intended objective. Also perturb future inputs and require earlier logits to remain unchanged; the CPU test checks this separate causal guarantee.

The masking probe supervises only the last part of each window. Multiplying token losses by a boolean mask and averaging over **all** positions divides by the wrong count. The corrected helper selects supervised losses before averaging. Here the printed counts explain the exact discrepancy. Define the supervised average as total counted loss divided by counted tokens; ignored positions must not enlarge the denominator. Reject an entirely unsupervised batch rather than returning a misleading zero.

### (f) Train/validation leakage — `leakage`

**[run on the Spark]**

```text
fresh_train_loss=7.8423 leaked_val_loss=0.1579 bad_overlap=128 fixed_overlap=0
fixed_disjoint_val_loss=7.8423 (same fresh batch as control)
elapsed_seconds=0.516
```

**Data leakage** means evaluation uses information that should have been held out. We train on the fixed random batch, evaluate that same batch under the label “validation,” and compare fresh random examples. The leaked score is much lower because the model memorized its supposed exam. The corrected split is disjoint and uses the fresh batch as a control.

The decisive diagnostic is the overlap in example identities, not merely `val < train`. Validation can legitimately look easier because dropout is disabled, augmentation is absent, or its data distribution differs. Record document identities before constructing overlapping token windows; disjoint row numbers created after windowing can hide shared content. For real corpora, inspect hashes, source documents, adjacent windows, and near-duplicates.

Autograd does not know which examples are held out. Split upstream, freeze the split, and rerun. The repaired score can become worse because evaluation has become honest.

### (g) Forgetting `train()` or `eval()` with dropout — `modes`

**[run on the Spark]**

```text
forgot_eval_equal=False fixed_eval_equal=True eval_requires_grad=True
forgot_train_dropout_active=False
fixed_train_dropout_active=True
elapsed_seconds=0.028
```

**Dropout** randomly suppresses activations during training. Chapter 19's base model has none, so this reproduction explicitly attaches dropout after its embedding; claiming a mode bug in the unchanged dropout-free model would be misleading. Two forward passes in training mode differ even inside `no_grad()`. Two evaluation-mode passes agree, while still requiring gradients when autograd is enabled.

The diagnostic records both the module's `.training` flag and the output's `.requires_grad`. These answer different questions. `eval()` recursively switches mode-dependent layers; `no_grad()` prevents recording the derivative graph. Neither implies the other. Forgetting `eval()` adds unwanted validation randomness. Forgetting `train()` after evaluation silently disables the intended training regularizer.

Enter the intended mode and restore the previous mode after evaluation, including for already-evaluating callers. These flags establish the distinction, not cross-hardware reproducibility.

### (h) Missing `zero_grad` — `zero_grad`

**[run on the Spark]**

```text
first_norm=4.099501 accumulated_norm=8.199002 fixed_norm=4.099501 ratio=2.000000
elapsed_seconds=0.040
```

Autograd **adds** derivatives into parameter gradient buffers. It does not replace them on each backward call. The experiment leaves the weights unchanged and differentiates exactly the same batch twice. The norm doubles. Clearing the buffers and repeating the calculation restores the original norm, providing a clean mechanism test without optimizer movement as a confounder.

The diagnostic inspects `.grad` at the start of an optimizer update and counts backward calls since the last clear. The fix places `zero_grad(set_to_none=True)` at the intended update boundary. `None` means no gradient buffer currently exists; the next backward creates it. A zero-valued buffer is still an existing gradient, a distinction that also matters for weight decay.

**Gradient accumulation** intentionally sums microbatch derivatives. For equal-sized microbatches, divide mean losses by the microbatch count to produce a combined mean; otherwise weight by supervised-token counts. Clear at completed-update boundaries, not between intended contributions.

### (i) Exploding gradient norm and clipping — `clipping`

**[run on the Spark]**

```text
injected_loss_multiplier=10000 before=40995.0117 clip_return=40995.0117 after=1.000000
elapsed_seconds=0.034
```

The controlled injection multiplies the objective before backward. The gradient becomes large without changing the forward logits. **Gradient clipping** caps its norm while preserving its direction. For threshold $c$, finite nonzero gradient $g$ becomes

$$g'=g\min(1,c/\|g\|_2).$$

$g'$ is the clipped vector; $c$ is the requested maximum norm. The log prints the measured pre-clip norm, the helper's return value, and the measured post-clip norm. The CPU worked example uses $(6,8)$ with norm `10` and threshold `1`, producing a norm of `1` while retaining the coordinate ratio. Its test checks both the direction and the returned pre-clip value.

The diagnostic first requires finite unscaled gradients. Infinity multiplied by zero is not a numerical repair, so clip with `error_if_nonfinite=True` when debugging. Clipping prevents one enormous finite step from dominating; it does not correct target leakage, a poisonous learning rate, or an invalid loss. Remove the injected loss multiplier and inspect why a real derivative became excessive, then keep clipping as a justified update safeguard.

### (j) Degenerate heads and collapsed softmax — `heads`

**[run on the Spark]**

```text
temperature=1e-05 entropy=0.000009 maxprob=1.000000
temperature=1 entropy=3.464419 maxprob=0.037771
temperature=1000 entropy=3.465736 maxprob=0.031256
score_gradient_norm cold=0.000234 fixed=6.531568
zero_query_heads_std_across_keys=0.000000
elapsed_seconds=0.028
```

An attention **head** is one query/key/value comparison channel. A **degenerate** head in this probe cannot distinguish keys because its query projection is zero. A **collapsed softmax** assigns essentially all weight to one available position. Neither diagnosis follows from a single pretty heatmap: causal early rows legitimately have few choices, and specialized heads can legitimately concentrate.

The probe examines the final row, where every context position is visible. **Temperature** divides scores before softmax. For scores $z_j$, temperature $\tau>0$ gives $p_j=\exp(z_j/\tau)/\sum_k\exp(z_k/\tau)$. $j,k$ index available keys; $p_j$ is the corresponding attention weight. Its entropy is $H=-\sum_jp_j\ln p_j$. The printed entropies and maximum probabilities are worked evaluations on actual lab attention rows at the three stated temperatures.

The cold case demonstrates saturation; the hot case approaches uniform weights. The readout-gradient comparison differentiates a nonconstant weighted value sum with respect to scores. Zeroing the query projection separately makes each final attention row uniform. Diagnose across varied inputs, exclude forced mask positions, inspect projection gradients, and test head ablation. The correction here restores normal temperature and projection behavior. Uniform attention alone does not prove an unused head; its values and output projection may still contribute.

For a hand-checkable row, this CPU snippet evaluates the same formula and the earlier noise example. It creates no model or GPU work. `sys.path.insert` finds this chapter's helper; `scores` defines two key scores. The loop divides by temperature, normalizes exponentials through softmax, and sums probability-weighted negative log-probabilities. The last line reproduces the noise estimator's numeric example.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - <<'PY' > work/chapters/ch44/worked_examples.log
import sys, torch
sys.path.insert(0, 'code/debug')
from diagnostics import noise_scale
scores = torch.tensor([0., 2.], dtype=torch.float64)  # (2,) key scores
for temperature in (1., 2.):
    p = (scores / temperature).softmax(0)  # (2,) probabilities
    entropy = -(p * p.log()).sum()  # () entropy in nats
    print(f'temperature={temperature:g} p={p.tolist()} entropy={float(entropy):.6f}')
print(noise_scale(torch.tensor([1., 3.]), torch.tensor([3., 1.]), 2))
PY
```

```text
temperature=1 p=[0.11920292202211755, 0.8807970779778823] entropy=0.365334
temperature=2 p=[0.26894142136999516, 0.7310585786300049] entropy=0.582203
{'noise': 4.0, 'signal': 6.0, 'scale': 1.1234567890053333}
```

### (k) Train/inference tokenizer mismatch — `tokenizer`

**[run on the Spark]**

```text
train_ids=[77, 75, 42, 67, 42] wrong_ids=[12, 14, 47, 22, 47] train_decode='nlKdK' wrong_decode='-/P7P'
next_good='K' next_wrong='7'
fixed_ids=[77, 75, 42, 67, 42] match=True
elapsed_seconds=0.520
```

A **tokenizer vocabulary** is an ordered mapping between text symbols and integer IDs, not an unordered set. The reproduction keeps the same symbols and reverses their order. Every produced ID remains within the model's vocabulary range, so the embedding lookup succeeds. It retrieves the wrong learned rows, and decoding interprets the output rows under the wrong names.

Compare vocabulary order, special-token IDs, normalization, and known encodings with the training artifact. The wrong-vocabulary round-trip exposes corruption even if one generated symbol coincidentally matches.

The fix restores the saved vocabulary order, and the encoded IDs match exactly. In a larger tokenizer, save the complete tokenizer artifact and its hash with the checkpoint. Reconstructing “the same vocabulary” by sorting a set can silently change IDs. Chapter 19's checkpoint already stores its ordered character list; use that rather than rebuilding a tokenizer from new inference text.

### (l) Schedule reaches zero early — `schedule`

**[run on the Spark]**

```text
early_zero: first=4.5149 final=3.6683 max=4.5149 max_grad=5.7693
early_zero: lr[0,8,30,59]=[0.003, 0.0, 0.0, 0.0]
fixed: first=4.5149 final=0.0295 max=4.5149 max_grad=6.9911
fixed: lr[0,8,30,59]=[0.000375, 0.003, 0.001973076146788203, 0.00030246300179852134]
elapsed_seconds=1.025
```

A **learning-rate schedule** maps a training progress counter to the LR used for an update. The broken schedule mistakes the warmup-sized interval for the full decay horizon. It reaches zero early; thereafter backward still computes gradients, but AdamW has zero step size and cannot change weights through either its gradient update or LR-scaled decay.

The diagnostic logs the optimizer's actual LR and compares it against the completed-update index and planned horizon. The printed values at several indices expose the error. The corrected run calls Chapter 19's `lr_at` with the full update horizon and a nonzero minimum rate. Its rerun keeps improving after the broken run freezes.

The Python loop computes a number and writes it into optimizer groups. Define whether progress counts tokens, microbatches, attempted updates, or successful updates. Persist that convention; advancing per accumulated microbatch accidentally shortens an update-based schedule.

### (m) Decay applied to norms and embeddings — `decay`

**[run on the Spark]**

```text
all_parameters: norm_ratio=0.904610 embedding_ratio=0.904611
fixed_groups: norm_ratio=1.000000 embedding_ratio=1.000000
zero gradients isolate decay; grad=None would skip AdamW for that parameter
elapsed_seconds=0.052
```

**Weight decay** in AdamW contracts a parameter independently of its data-gradient direction. Chapter 19's recipe excludes norm gains and the tied embedding from decay. This is a recipe choice, not a universal prohibition on decaying embeddings. The reproduction assigns explicit zero gradients, isolating decay from learning, and compares all-parameter decay with those existing parameter groups.

With constant LR $\eta$, decay coefficient $\lambda$, and $S$ such steps, a parameter receiving zero gradients changes by factor $(1-\eta\lambda)^S$. Every symbol is operational: $\eta$ is the assigned LR, $\lambda$ is the group's decay setting, and $S$ counts optimizer calls. Here `protocol()` computes the factor from the same settings and step count, printing `0.904610`; the all-parameter norm measurement agrees. The excluded gains and embedding retain factor `1.000000`.

The diagnostic enumerates group membership by parameter identity, verifies complete coverage without duplicates, and checks intended exclusions. A tied tensor must appear once. A gradient of `None` would skip that parameter in AdamW and would not isolate the same decay behavior. The fix uses `make_optimizer`'s groups and verifies the contraction experimentally rather than assuming a configuration string applied correctly.

### (n) Seed/determinism mismatch — `determinism`

**[run on the Spark]**

```text
torch_seed_only: starts_a=[331, 970, 154, 404] starts_b=[666, 49, 74, 840] losses=4.545935,4.577048 grad_equal=False
fixed_python_and_torch: starts_equal=True loss_equal=True grad_equal=True
elapsed_seconds=0.080
```

A **random-number generator**, RNG, is stateful: producing a sample advances its state. Resetting Torch's seed recreates the model, but does not reset Python's separate RNG. This probe draws data-window choices with Python's `random` module. The two supposedly identical runs therefore see different inputs and produce different derivatives. Resetting both sources restores the sampled choices and observed gradient equality.

Compare inputs before kernels: record starts, batch hashes, dropout, and RNG states. Reset NumPy too when used. Checkpoint current generator states for continuation, not merely the original seed.

The fix here addresses a specific RNG omission. **[from docs]** Identical seeds do not guarantee identical results across releases, platforms, or all GPU implementations; deterministic algorithm controls can choose supported alternatives or raise: [PyTorch reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html). Chapter 29.8 covers those environment controls. This chapter's equality claim is the observed same-surface rerun, not a cross-platform guarantee.

### (o) DataLoader workers repeat random windows — `workers`

**[run on the Spark]**

```text
duplicated: worker0=[12382, 19789, 59102, 68610] worker1=[12382, 19789, 59102, 68610] equal=True
fixed_seed: worker0=[12382, 19789, 59102, 68610] worker1=[45294, 33276, 75633, 90215] equal=False
elapsed_seconds=1.585
```

A **DataLoader worker** is a child process that prepares examples. An **iterable dataset** produces examples from its own iterator rather than accepting an externally selected row index. Each worker receives its own dataset instance. Our buggy iterator constructs a private Torch generator with the same literal seed in every worker. The logged starts therefore match exactly even though Torch's worker bootstrap can seed its own RNG separately.

The diagnostic logs worker ID plus window start, not only the final batch loss. The fix incorporates worker identity into this private generator's seed; the rerun produces different streams. The loader uses `spawn`, which starts fresh Python processes and imports the guarded script, avoiding inheriting an initialized CUDA context by forking the GPU process. The workers themselves perform CPU-only sampling.

Different seeds do not guarantee disjoint windows, and iterator reseeding can repeat epochs. Shard canonical example identities or include explicit epoch progress. **[from docs]** Handle iterable replicas explicitly: [PyTorch data loading](https://docs.pytorch.org/docs/2.14/data.html). See Chapter 36.7 for canonical batches.

### (p) Evaluation OOM without `no_grad` — `eval_memory`

**[run on the Spark]**

```text
eval_without_no_grad: saved_tensor_bytes_total=67454992 loss_has_graph=True
fixed_no_grad: saved_tensor_bytes_total=0 retained_python_scalars=4
actual_global_OOM=not_attempted; saved bytes count references, not unique allocator bytes
allocator_cap_bytes=268435456 missing_no_grad_OOM=True fixed_eval_batches=30
elapsed_seconds=0.167
```

**OOM**, out of memory, means an allocation cannot be satisfied under the active budget. Calling `eval()` does not disable autograd. Appending losses that still have `grad_fn` retains their dependency graphs and saved intermediates across validation batches. The first probe counts saved tensor references using autograd's saved-tensor hooks; those byte totals are not unique allocator bytes because references can share storage.

The second GPU probe deliberately caps **this process's** Torch allocator, accumulates evaluation graphs, and catches a real `torch.OutOfMemoryError`. It does not exhaust the Spark's global unified memory. After releasing graphs, it evaluates under `no_grad()` within the same cap and records completed batches. The cap is restored for later experiments. This is a bounded OOM reproduction, not a claim about the maximum global evaluation batch size.

The diagnostic checks graph-bearing objects retained across iterations and live allocation growth. The fix disables autograd around the forward **and** loss computation, stores scalar metrics, and avoids retaining unnecessary outputs. Detached GPU tensors still consume memory if saved indefinitely. Also inspect the lab's stored attention weights, as Chapter 32.8 does; graph retention and persistent inspection tensors are separate costs.

### (q) Silent promotion to fp32 — `promotion`

**[run on the Spark]**

```text
projection=torch.bfloat16 bad_add=torch.float32 fixed_add=torch.bfloat16 bad_bytes=65536 fixed_bytes=32768
elapsed_seconds=0.015
```

**Dtype promotion** chooses a result format that accommodates its operands. Here a lab projection under bf16 autocast produces bf16 activations. Adding a vector explicitly created in fp32 promotes the result to fp32. Autocast is a per-operation policy, not a promise that every floating tensor in its lexical scope has the same dtype.

Record operation output dtypes, not merely autocast settings. The byte counts show the storage consequence. Later matrix-operation autocast may choose bf16 again, so this does not establish an all-fp32 model or an overall slowdown.

The local fix converts the added vector to the activation dtype, producing the intended result format. Apply it only when that operation is meant to use the narrower format. Norm reductions and cross-entropy may intentionally remain fp32 for accuracy. The CPU test checks the mechanism; §44.4 and Chapter 32 provide the measurement discipline for proving a performance consequence.

### (r) Resume restarts the schedule — `resume`

**[run on the Spark]**

```text
/home/learner/file.transformer/code/debug/bug_gallery.py:488: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  maxdiff=max(float((a-b).abs().max()) for a,b in zip(model.parameters(),restored.parameters()))
resume_step=12 restarted_lr=0.00037500 restored_lr=0.00296077 fixed_next_update_maxdiff=0.00000000
Ch19_resume_order: optimizer_matches_loaded_model=False; fixed_order=True
elapsed_seconds=0.190
```

A **checkpoint resume** is restoration of a computation's state, not just its weights. The fixture trains, saves optimizer moments and completed-update count, reconstructs a model, and restores the optimizer attached to that model. Restarting the counter at the beginning assigns a different LR. Continuing from the saved global update assigns the same LR as uninterrupted execution. The verified next parameter update matches after restoring the correct counter and optimizer state.

This was also a concrete integration bug in the Chapter 19 trainer as inspected when this chapter was written: it built an optimizer, then replaced `model` with the newly loaded checkpoint model. The optimizer still owned references to the first model's parameter tensors. Its state load does not rebind those references. The gallery reproduces the ownership mismatch by comparing parameter identities, independently of `train_gpt.py`. The correct order is load/reconstruct the model, build the optimizer on that model, then load optimizer state; `code/lab_gpt/train_gpt.py` has since been corrected to that order.

This is where the 🧠 question (what state makes the next update reproducible?) gets its first answer. The measurement is the printed line: restarting the counter assigns LR 0.00037500 where uninterrupted training would use 0.00296077, and with the counter, moments and ownership restored the next update matches exactly (`fixed_next_update_maxdiff=0.00000000`). That rules out "weights alone restore a run". It does not separate the causes this entry bundles together; the 🔬 block removes ownership and moments one at a time.

Restore schedule configuration and progress, tokenizer, RNG states, and sampler progress as appropriate. The fixture's fixed batch avoids sampling-state ambiguity. Its replay test demonstrates one-step equivalence in that controlled setting, not universal exact restart of a streaming or multiprocess loader.

## 44.3 Reading curves: use a shape to choose a test

> **Mental model — what:** A curve is a projection of a much larger changing state.

```text
data + weights + gradients + optimizer + schedule + numerical format
                              |
                     one scalar per update
                              |
                     loss curve and clues
                              |
                     next discriminating test
```

> **Why it clicks:** A shape suggests where to look; independent state measurements decide which explanation survives.
>
> **Misconception replaced:** “Smooth means correct, noisy means broken.”
>
> **How to prove it:** Plot the recorded losses. The self-target bug descends attractively while solving the wrong task; the high-LR case spikes while remaining finite.

The next command performs CPU-only figure generation. It reads the JSON records from the GPU experiments, extracts the raw per-update losses, and asks Matplotlib to draw them. It does not train again. The points are unsmoothed so the early spikes and plateaus remain visible.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/debug/bug_gallery.py --bug curves --device cpu --out work/chapters/ch44
```

```text
--- curves ---
figure=tutorial/figures/44_loss_curves.png
elapsed_seconds=1.249
```

![Raw measured losses for LR, post-LN warmup, target shift, and schedule failures](figures/44_loss_curves.png)

| Observed shape or relationship | Candidate cause | Observation that distinguishes it |
|---|---|---|
| Early spike followed by unstable progress | Oversized update; bad activation scale | Actual LR, update ratios, first nonfinite boundary; §44.2(a–d) |
| Almost flat from the start | Tiny LR, disconnected gradients, stale optimizer | Gradients plus actual parameter delta; §44.2(a,r) |
| Flat after initially improving | LR reached zero; insufficient task signal | Actual schedule and target diversity; §44.2(l) |
| Post-LN settles near a trivial baseline | Unsettled early updates or excessive later LR | Warmup-only and lower-peak controls; §44.2(b) |
| Implausibly easy training objective | Current-token targets or wrong loss denominator | Decode pairs and count supervised positions; §44.2(e) |
| Held-out score far below training | Leakage, easier data, dropout difference | Identity overlap and matched modes; §44.2(f,g) |
| Change precisely at a resume boundary | Schedule, optimizer, RNG, or sampler restoration | Compare the next update with uninterrupted continuation; §44.2(r) |
| NaN appears suddenly | Overflow, invalid operation, mask pathology | First failing finite check, anomaly traceback; §44.1 and §44.2(c,d) |

These are candidate explanations, not diagnoses guaranteed by geometry. A random-token held-out baseline and a natural-language validation baseline differ because their conditional structure differs. A model can reach a loss plateau while still learning rare cases, and a stochastic training curve can be noisy while its fixed validation score improves. Compare the same objective, token counts, modes, and examples before comparing numerical levels.

Annotate LR, data, precision, accumulation, and checkpoint changes; compare them with norms, updates, and timing. Preserve raw values: smoothing can hide the failing step.

## 44.4 Performance bugs: slow but correct

> **Mental model — what:** The critical path includes CPU preparation and synchronization, not just device arithmetic.

```text
CPU iterator -> preprocessing -> transfer/placement -> launch GPU work
      ^                                                |
      |                                         asynchronous kernels
      +---- Python waits for a scalar or completion <--+
```

> **Why it clicks:** Faster kernels cannot recover time during which the CPU has not supplied work, or Python waits unnecessarily for completion.
>
> **Misconception replaced:** “A slow step means the GPU arithmetic is slow.”
>
> **How to prove it:** Keep the model and supplied batch structure fixed, add real CPU preprocessing arithmetic, and compare with cached batches.

The CPU command below runs the same training code with either a Python arithmetic loop and per-row stacking or a prepared batch. It measures real CPU work; there is no artificial sleep in this final reproduction. The arithmetic stands in for unnecessary per-batch preprocessing and does not change the tokens. Warmup calls occur before timing. The cached path then reuses prepared tensors. Because weights continue changing between the timing trials, use this as a critical-path demonstration, not a paired accuracy benchmark.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 timeout 60 .venv/bin/python code/debug/bug_gallery.py --bug performance --device cpu --out work/chapters/ch44 > work/chapters/ch44/performance_cpu.log 2>&1
```

```text
--- performance ---
controlled_loader_wait: slow_seconds=0.726504 cached_seconds=0.472526 ratio=1.537
base_stride=(128, 1) transpose_stride=(1, 128) transpose_contiguous=False fixed_contiguous=True
elapsed_seconds=2.704
```

**[run on the Spark]** GPU measurement from the locked gallery:

```text
controlled_loader_wait: slow_seconds=0.361364 cached_seconds=0.115545 ratio=3.127
base_stride=(128, 1) transpose_stride=(1, 128) transpose_contiguous=False fixed_contiguous=True
elapsed_seconds=0.553
```

What happens step by step: Python generates window starts, assembles token windows, and prepares the input and shifted target. The slow branch performs extra integer arithmetic on the CPU before each optimizer update. During this work the next model invocation cannot launch. The fast branch already has the same kind of tensors available. On CUDA, the timer explicitly synchronizes before and after the measured interval so the duration includes completion rather than only enqueueing commands. On CPU, the calls complete synchronously.

Other correct-but-slow mistakes share this path. Calling `.item()` on every intermediate CUDA statistic creates **synchronization points**, where the host waits for device results. A tiny batch can make launch and Python overhead a large fraction of the step. Increasing a batch changes the optimization experiment as well as throughput, so compare a controlled effective batch or deliberately report that change. A **non-contiguous tensor** is a view whose elements do not occupy storage in the simple row-major order expected by some operations. The printed strides, distances in storage between adjacent index positions, show how transpose changes the view without moving data. `.contiguous()` creates the simple layout when needed, potentially copying elements.

Non-contiguity is not automatically slow. Matrix multiplication can handle many transposed layouts efficiently; a premature copy can make it slower. Look for copies or unfavorable kernels in the profiler before adding `.contiguous()`. Likewise, extra DataLoader workers can increase overhead on tiny in-memory fixtures. Diagnose the observed bottleneck, then measure the full step after the intervention.

Chapter 32.3–32.6 covers profiler traces; Chapter 32.10 covers loading and sync points. This experiment measures removing CPU work. The synchronous dashboard is not a throughput ceiling, and the dtype probe measures format and storage only.

## 44.5 Distributed bugs without multiple GPUs

> **Mental model — what:** Each rank is an independent process; collective calls are a shared ordered protocol.

```text
torchrun launcher -> rank 0: data -> forward -> backward -> collective
                 -> rank 1: data -> forward -> backward -> collective
                                                   |
                                matching participation and weighting
                                                   |
                                     one consistent update meaning
```

> **Why it clicks:** Processes must agree about both communication order and the mathematical objective being combined.
>
> **Misconception replaced:** “Launching another rank automatically preserves the single-process experiment.”
>
> **How to prove it:** Run the two CPU cases below: one violates collective participation, and one gives unequal local batches the wrong global weighting.

**Rank** is a process's identifier within the distributed group. **World size** is the number of ranks. **Gloo** is the CPU-capable communication backend used here. **torchrun** is the launcher provided by `torch.distributed.run`. It starts child interpreters, supplies rank environment variables, and establishes a rendezvous through which they form a process group. These commands run on CPU and do not acquire the GPU lock. `timeout` bounds the launcher and its children.

### A missing collective — `dist_hang`

An **all-reduce** combines a tensor across participating ranks and gives the result to each. The command first proves a correctly matched sum. It then makes only one rank call the next all-reduce while the other waits. The process group's short timeout turns the hang into a caught failure. A poisoned group is not reused; the script ends after the failure. To fix the failing branch, make every rank execute the matching call in the same order, as demonstrated by the earlier healthy collective.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 timeout 60 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 code/debug/bug_gallery.py --bug dist_hang > work/chapters/ch44/dist_hang_fixed.log 2>&1
```

```text
fixed_collective_sum=3.000000
rank0 missing_collective=RuntimeError (peer did not participate)
```

The request path is shell → timeout → launcher → two Python processes → rank bootstrap → Gloo group → CPU tensors → collective work → completion or failure. The runtime cannot infer that an absent rank “has no useful work.” A rank-dependent early return, evaluation branch, exception, or exhausted iterator can leave its peers waiting. Log rank, progress counter, and intended collective immediately before calling it. A “slow GPU” explanation is irrelevant to this CPU reproduction.

### Unequal local means — `dist_mean`

**DistributedDataParallel**, DDP, coordinates model gradient communication. Our scalar regression model begins with weight zero and predicts the same scalar for each unit input. One rank receives a target of `1`; the other receives three targets of `3`. Squared error has derivative $2(w-y)$ with respect to weight $w$ for target $y$ and unit input. Thus the printed local-mean derivatives are combined into a DDP derivative that differs from the true global-example mean.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 code/debug/bug_gallery.py --bug dist_mean > work/chapters/ch44/dist_mean.log 2>&1
```

```text
unequal_local_mean_ddp_grad=-4.000000 fixed_global_token_mean_grad=-5.000000 single_process_reference=-5.000000
```

The hand calculation is also a CPU test: the local means are `-2` and `-6`; their equal-rank mean is `-4`. The example-weighted mean is `(-2 + 3 × -6) / 4 = -5`. All of these values are produced by the test and the real two-process run. A rank's local mean is not automatically the global token mean when counts differ.

The fix reduces the total example count and scales each rank's **summed** local loss by world size divided by total count before backward. DDP's gradient averaging then yields the intended global mean. For language modeling, count supervised tokens, not merely sequences. Every rank must participate in the count reduction too. **[from docs]** Collective participation and DDP gradient-reduction behavior are documented in [PyTorch distributed communication](https://docs.pytorch.org/docs/2.14/distributed.html) and [DDP](https://docs.pytorch.org/docs/2.14/generated/torch.nn.parallel.DistributedDataParallel.html).

World-size comparisons also require matched samples, effective batch, accumulation, and progress counters; see Chapter 36.7's canonical batches. These probes establish CPU communication and weighting. **[expected] (unverified)** NCCL-specific hangs require multi-GPU traces: [PyTorch distributed documentation](https://docs.pytorch.org/docs/2.14/distributed.html).

## 44.6 A debugging protocol: bisect the assumptions

> **Mental model — what:** Freeze a failing computation and remove components until the smallest failing boundary remains.

```text
data -> model -> objective -> gradients -> optimizer -> execution environment
 |        |         |            |            |                 |
decoded  tiny     counted      finite       actual delta      single process
pairs    fixture  tokens       differences  and resume        / CPU control
```

> **Why it clicks:** A smaller experiment answers a specific question with fewer competing explanations.
>
> **Misconception replaced:** “Debugging means trying many hyperparameters until one run looks better.”
>
> **How to prove it:** Overfit one unchanged batch, then perform the same test with a much smaller version of the model.

This command uses CPU-only execution and keeps its output separate from GPU records. It constructs the lab model, measures its initial objective, trains on one fixed batch, then constructs the tiny fixture and repeats. It also prints the numeric examples used for gradient norm, relative update, and isolated decay.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 timeout 60 .venv/bin/python code/debug/bug_gallery.py --bug protocol --device cpu --out work/chapters/ch44 > work/chapters/ch44/cpu_protocol.log 2>&1
```

```text
--- protocol ---
uniform_ln_vocab=4.499810 initial_random_target_loss=4.514880
overfit_one_batch: first=4.5149 final=0.1415 max=4.5149 max_grad=7.7626
tiny_params=13728 first=4.508432 final=0.001395
norm_example=10.000000 update_ratio_example=0.020000
decay_example=0.904610
elapsed_seconds=5.463
```

### First, determine what the loss should mean

For vocabulary size $V$, uniformly assigned probabilities have next-token cross-entropy $-\ln(1/V)=\ln V$. $V$ counts possible token IDs; $\ln$ is the natural logarithm. With this fixture's `V=90`, the script computes `4.499810`. The random-target model's initial loss is near that baseline, but not equal: its logits are not exactly uniform. A tied-embedding self-target objective can be much easier immediately, as §44.2(e) demonstrates. Therefore compare the baseline against the task actually supplied, not merely the architecture's vocabulary size.

Natural-language structure permits loss below the uniform baseline. Masking, smoothing, and units change interpretation too. Sequence means, counted-token means, and sums differ; establish which the program returns before changing LR.

### Data → model → loss → optimizer → infrastructure

Begin with the **data** boundary. Decode a batch, inspect special tokens and padding, print the target shift, count supervised tokens, and inspect example identities across splits and workers. Replace the stream with a fixed batch. If the failure disappears, investigate sampling and preprocessing before rewriting attention.

At the **model** boundary, use the tiny fixture and a single process. Confirm shapes, causal behavior, finite activations, parameter connectivity, and intended mode. Perturb one input feature or a future position and check the predicted dependency. Chapter 15.10's finite-difference gradient checking is the right tool when a custom backward rule is suspect. Autograd can faithfully differentiate a wrongly implemented forward computation; correct differentiation does not imply the forward matches the intended formula.

At the **loss** boundary, explicitly compute the per-token terms and their denominator. Confirm the model predicts the intended target and ignored positions contribute neither loss nor gradient. The CPU tests check that ignored positions receive zero derivative. Freeze weights while comparing repeated backward calls so data and model movement do not obscure gradient-buffer behavior.

At the **optimizer** boundary, inspect parameter identities, gradient existence, LR, clipping order, and actual parameter changes. Verify parameter groups and optimizer state restoration. A model whose loss computes and backpropagates correctly can still fail to learn when its optimizer updates some other tensor objects. Compare a checkpoint's next update against uninterrupted continuation before trusting a long resumed run.

Then investigate **infrastructure**: device visibility, dtype, loaders, collectives, memory, and timing. Try a single-process CPU control when it preserves the mechanism. State what it removes; success cannot validate CUDA-specific or multi-rank behavior.

### What the overfit and tiny-model tests prove

The **overfit-one-batch test** asks whether repeated training on fixed examples can substantially reduce their objective. It removes data-order randomness and any need to generalize. Its observed decrease confirms that this fixture connects inputs, objective, derivatives, and parameter updates sufficiently to memorize. It does not establish a correct held-out split or language-model quality. Target leakage can pass it brilliantly; inspect targets first.

The **tiny-model test** retains the same conceptual operations while reducing parameter count and depth. If the tiny version fails, you can inspect its entire graph and gradient path cheaply. If it succeeds while the large run fails, compare the introduced differences: scale, initialization, normalization placement, precision, memory, or execution strategy. Do not assume size itself is the cause. The printed parameter count and loss decrease are measured, not a universal parameter-count threshold for learning.

Preserve a regression fixture: inputs, generator states, failing boundary, and corrected result. Test meaningful invariants such as optimizer ownership or ignored-position gradients; preserve actual curves in logs instead of asserting arbitrary stochastic losses.

## 44.7 Troubleshooting index

> **Mental model — what:** An index routes a symptom to a falsifiable question, and a test verifies the measuring tool itself.

```text
symptom -> candidate boundary -> small reproduction -> diagnostic invariant
                                                       |
                                             fix -> rerun -> evidence
```

> **Why it clicks:** A useful debugging notebook links each symptom to the next observation that could disprove your guess.
>
> **Misconception replaced:** “Passing tests proves a full training run is healthy.”
>
> **How to prove it:** Run the CPU invariants below, then notice that the gallery still contains intentionally broken training objectives and schedules.

The command runs only this chapter's CPU tests. It does not probe CUDA or install anything. `-p no:cacheprovider` avoids writing pytest's cache outside the assigned output area. The tests verify hook transparency, finite guards, mask gradients, noise arithmetic, gradient accumulation and clipping, optimizer groups, resume ownership and next-update equivalence, modes, worker sampling, tokenizer order, causality, and distributed weighting arithmetic.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest code/debug/test_debug.py -q -p no:cacheprovider > work/chapters/ch44/pytest.log 2>&1
```

```text
........................                                                 [100%]
24 passed in 4.22s
```

| Symptom | First question / lever | Section |
|---|---|---|
| NaN or infinity | Which boundary first became nonfinite? | 44.1; 44.2(c,d) |
| Finite loss spikes | Did the actual weight change become excessive? | 44.2(a,b,i) |
| Implausibly low loss | Are targets shifted and tokens counted correctly? | 44.2(e) |
| Validation seems too easy | Are identities disjoint and modes matched? | 44.2(f,g) |
| Gradient norm grows across repeated batches | Were buffers cleared at update boundaries? | 44.2(h) |
| Attention looks uniform or one-hot | Is it forced by masks, scale, or zero projections? | 44.2(j) |
| Good training, scrambled inference | Does the tokenizer artifact match exactly? | 44.2(k) |
| Learning stops early | What LR was actually assigned? | 44.2(l) |
| Norm gains shrink unexpectedly | Which optimizer group owns them? | 44.2(m) |
| Identical seeds give different results | Are input/RNG states actually identical? | 44.2(n,o) |
| Evaluation memory climbs | What graph-bearing objects remain live? | 44.2(p) |
| Mixed precision uses unexpected memory | Where did the first dtype promotion occur? | 44.2(q) |
| Resume changes behavior | Are optimizer ownership and progress restored? | 44.2(r) |
| Correct but slow | Where is the critical-path wait or copy? | 44.4; Chapter 32 |
| Ranks hang or disagree | Do collectives and global token weighting match? | 44.5; Chapter 36.7 |

Record the verified scope: matching one resumed update does not establish complete streaming replay, and differing worker samples do not guarantee disjointness. `runs/44/REPORT.md` preserves commands, outputs, GPU budget, unverified extensions, and integrator fixes.

### 🔬 Do: an experiment, end to end

**Research move: an ablation: remove one necessary condition at a time.** Each arm breaks exactly one piece of resume state (parameter ownership, then Adam moments) while checkpoint, batch and learning rate stay fixed, so a difference between arms belongs to the piece removed.

**Hypothesis.** optimizer ownership and Adam moments are separate necessary conditions. Without ownership the loaded weights do not move; with ownership but fresh moments they move by the wrong amount; only both together reproduce the uninterrupted update exactly. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch44/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/debug/bug_gallery.py`'s model builder, fixed batch, loss and optimizer helper. After twelve CPU updates, deep-copy and serialize weights and Adam state. Continue once as the reference. Restore three arms: optimizer attached to an unrelated old model, optimizer attached correctly but with fresh moments, and correctly attached optimizer with restored moments. Hold the checkpoint, input batch, constant LR .003 and execution mode fixed. Constant LR intentionally removes the schedule as a competing cause; dropout is absent. Compare actual maximum weight movement and maximum error against the uninterrupted update. Clearing both models' gradients prevents accidental accumulation from disguising ownership.

**Run it** **[run here]** (CPU, about a second). Your output goes to `work/chapters/ch44/mine/`. The tracked files directly under `runs/research/reference/ch44/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch44_resume_intervention.py --out work/chapters/ch44/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch44/`.

```text
arm owner_matches actual_max_delta replay_max_error
stale_owner False 0.000000000 0.003009405
fresh_moments True 0.003000021 0.005593918
restored True 0.003009405 0.000000000
```

**[run here]** On an x86 laptop the nonzero replay errors differed from the Spark's in the eighth significant figure (0.003009424 versus 0.003009405; 0.005593907 versus 0.005593918), while the restored arm's replay error and the stale arm's weight movement were exactly zero on both machines. Exact zeros replicate across hardware; nonzero floats replicate only to a tolerance.

**Metric:** maximum absolute weight movement of the loaded model, and maximum absolute difference between the resumed and the uninterrupted next update (replay error). **Error bar / variance source:** nothing is sampled: one fixed batch, a constant learning rate, no dropout, deterministic CPU arithmetic. The replication tolerance on nonzero errors is the cross-machine figure above, about 2e-8; the claims that matter are exact zeros, which need no tolerance. **What would change your mind:** a nonzero weight movement in the stale-owner arm, or a nonzero replay error in the restored arm, would mean ownership and moments are not the whole story; inspect shared tensor identity and any state the checkpoint omits before trusting a resume. **What this does not show:** that resume is reproducible with a streaming sampler, dropout RNG, a learning-rate schedule or distributed workers; each adds state that this replay deliberately removed.

Fill this table in your log from `work/chapters/ch44/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Arm | Optimizer owns loaded tensors | Max weight movement | Replay error vs uninterrupted | Condition removed |
|---|---|---:|---:|---|

Which measurement distinguishes a zero update from a wrong nonzero update? Explain, using your fresh-moments row, why ownership is necessary but not sufficient.

### 🛠 Build: the artefact

Keep in `work/chapters/ch44/`: the driver output in `mine/`; an `incident.md` minimal resume incident report with the symptom, your three-arm table, the root cause per arm (ownership versus moments), the fix order from §44.2 (r), and what the replay does not certify; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch44/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch44')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
stale, fresh, restored = r['rows']
assert (stale['arm'], fresh['arm'], restored['arm']) == ('stale_owner', 'fresh_moments', 'restored')
assert not stale['owner_matches'] and stale['actual_delta'] == 0 and restored['replay_max_error'] == 0
note = (d / 'incident.md').read_text().lower()
assert 'ownership' in note and 'moment' in note, 'incident.md: separate the two causes'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We isolated two resume failures using the chapter" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 44 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 44 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `incident.md` separates the ownership failure from the missing-moments failure. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — a resume can fail in two distinct ways that the loss alone cannot tell apart; **why** — an optimizer updates the tensors it holds, using the moments it holds; **evidence** — your three rows: zero movement, wrong movement, exact match; **caveat** — one fixed batch at a constant learning rate. Fill the transitions with your own numbers from `work/chapters/ch44/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: draw Python model objects, their parameter tensors, optimizer references and moment buffers before and after loading; mark the correct reconstruction order. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch44/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We isolated two resume failures using the chapter's GPT fixture, a fixed batch and a constant learning rate. After twelve updates, we saved weights and Adam state and compared three reconstructed next updates with uninterrupted training. An optimizer attached to stale parameter objects produced no movement in the loaded model and a replay error of 0.003009405. Correct ownership with fresh moments produced a nonzero update but a larger replay error of 0.005593918. Correct ownership with restored moments matched the reference exactly. These interventions distinguish an inactive optimizer path from an active path using different training history. Loss and gradient computation alone cannot establish that the intended parameters received the intended update. The experiment disables data-order and schedule variation, so its equality result concerns one controlled continuation. Streaming samplers, dropout generators and distributed execution require additional state checks. The next diagnostic should restore whichever state is implicated by an observed mismatch.

Research discussion:

- “Why not compare only the resumed loss?” *Different updates can have similar scalar losses. Parameter deltas directly test the continuation being claimed.*
- “Could a correct optimizer still make no update?” *Yes: zero LR, absent gradients or skipped scaling can do that. Ownership plus this controlled intervention identifies this cause.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your restored arm matched for one step. How many steps would you replay before trusting a resume in a real run, and what would you compare?” *A good answer replaces "one step" with a multi-step check under the real schedule and sampler: replay N steps from the checkpoint and compare parameters, learning rates and sampler positions with the uninterrupted run, with a tolerance stated in advance for floats and exact equality for counters.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch44/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch44/mine/environment.json`), result (every arm, with a link to `work/chapters/ch44/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if you predicted all three arms correctly in both columns (moves or not; exact, approximate or no match), **near** if the stale and restored arms were right but you expected fresh moments to match, **miss** if you expected the stale arm to move the loaded weights. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [How do production model classes own mutable state?](45_reading_real_code.md)
- [What evidence makes a reproduction complete?](49_reproducing_papers.md)
- [Which state would a streamed, multi-worker resume add to this checkpoint, and how would you test each piece?](36_experiments_one_gpu_to_many.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch44/log.md ABSTRACT=work/chapters/ch44/abstract.md \
  RESULTS=work/chapters/ch44/incident.md RAW=work/chapters/ch44/mine/raw.txt \
  > work/chapters/ch44/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why can next-token loss be suspiciously low even with a correct causal mask? *If the target is the current input token, the answer is already visible. Causality does not repair an off-by-one objective.*
2. Does `model.eval()` prevent evaluation OOM caused by saved graphs? *No. It changes mode-dependent layers. Disable autograd and avoid retaining unnecessary tensors or losses with graphs.*
3. Why measure actual update/weight ratio instead of LR times gradient norm? *Adaptive optimizer moments, decay, and clipping change the actual update; the parameter delta measures what occurred.*
4. Why can loss scaling skip an update but fail to cure forward NaN? *It can detect nonfinite backward gradients and adjust the backward scale, but cannot reconstruct values already overflowed in the forward pass.*
5. Does longer context intrinsically overflow bf16 attention products? *No. The measured normal projections stayed finite; runaway query/key magnitude was a separate injected failure.*
6. Why can two workers repeat windows despite framework worker seeding? *The dataset can create its own identically seeded private generators; inspect and control those streams or shard canonical identities.*
7. What must match when checking a resumed optimizer update? *The restored model tensors, optimizer moments and ownership, schedule configuration and global counter, inputs, and any relevant RNG state.*
8. Why did unequal local batch means give the wrong DDP result? *Equal-rank averaging gave each rank equal weight; the intended global-example objective required weighting by its supervised-example count.*

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_ch44_debugging.md` (local/historical artifact omitted). The chapter links the PyTorch 2.14 pages because its recorded runs used PyTorch 2.14.1 on the Spark; those are the pages checked. Number formats, dtype promotion, the softmax of an infinite score and the uniform baseline ln 90 were also confirmed by running PyTorch 2.15 on the laptop. The chapter's own outputs were not re-checked.

**Primary sources**

1. *PyTorch 2.14 documentation*, PyTorch Foundation, [Automatic differentiation package](https://docs.pytorch.org/docs/2.14/autograd.html#debugging-and-anomaly-detection): `detect_anomaly` prints the forward traceback of the failing backward function, raises on a “nan” value when `check_nan` is true, and “should be enabled only for debugging” because it slows execution (§44.1). [`Tensor.register_hook`](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.register_hook.html) and [`Module.register_forward_hook`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html): a backward hook may return `None` and “should not modify its argument” (§44.1). [Autograd mechanics](https://docs.pytorch.org/docs/2.14/notes/autograd.html): `module.eval()` is “completely orthogonal to no-grad mode” (§44.2 g and p, ✅ 2). Accessed 2026-12-08.
2. *PyTorch 2.14 documentation*, [Automatic Mixed Precision package](https://docs.pytorch.org/docs/2.14/amp.html): small float16 gradients “flush to zero (‘underflow’)” and gradient scaling prevents it; the fp16 maximum 65504; autocast chooses a dtype per operation, and some operations promote to the widest input type (§44.2 c and q). The skip-and-back-off rule of `GradScaler.step` and `GradScaler.update` was read from the docstrings of the installed PyTorch 2.15 (§44.2 c, ✅ 4). [Numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html): intermediate results may overflow the range of the datatype (§44.2 d). Accessed 2026-12-08.
3. *PyTorch 2.14 documentation*, [`Optimizer.zero_grad`](https://docs.pytorch.org/docs/2.14/generated/torch.optim.Optimizer.zero_grad.html): optimizers behave differently for a gradient of 0 and of `None`, “in one case it does the step with a gradient of 0 and in the other it skips the step altogether” (§44.2 h and m). [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.clip_grad_norm_.html): returns the total norm before clipping; `error_if_nonfinite` (§44.2 i). [`AdamW`](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html): the decoupled decay step (§44.2 l and m). Accessed 2026-12-08.
4. *PyTorch 2.14 documentation*, [Reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html): “Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms”; `torch.use_deterministic_algorithms` (§44.2 n). [`torch.utils.data`](https://docs.pytorch.org/docs/2.14/data.html): each worker has its own copy of an iterable dataset, which can return duplicate data; the worker seed is `base_seed + worker_id` (§44.2 o, ✅ 6). [Multiprocessing best practices](https://docs.pytorch.org/docs/2.14/notes/multiprocessing.html): CUDA in subprocesses needs the `spawn` or `forkserver` start method (§44.2 o). Accessed 2026-12-08.
5. *PyTorch 2.14 documentation*, [Distributed communication package](https://docs.pytorch.org/docs/2.14/distributed.html) (backends, Gloo on CPU, collectives), [torchrun](https://docs.pytorch.org/docs/2.14/elastic/run.html) (“equivalent to invoking `python -m torch.distributed.run`”) and [`DistributedDataParallel`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.parallel.DistributedDataParallel.html) (“the gradients between different nodes are averaged”) (§44.5, ✅ 8). Accessed 2026-12-08.
6. Diederik P. Kingma and Jimmy Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, arXiv:1412.6980, <https://arxiv.org/abs/1412.6980>: “adaptive estimates of lower-order moments” (🧠 Think, §44.2 r, 🔬 Do). Accessed 2026-12-08.
7. Sam McCandlish, Jared Kaplan, Dario Amodei and the OpenAI Dota Team, “An Empirical Model of Large-Batch Training”, arXiv:1812.06162, 2018, <https://arxiv.org/abs/1812.06162>: the simple noise scale, Eq. 2.9, the summed variance of the gradient components divided by the squared norm of the gradient, and its measurement from batches in Appendix A.1 (§44.1). The chapter's two-microbatch estimator targets this quantity; its exact form is the chapter's own and is tested in `code/debug/test_debug.py`. Accessed 2026-12-08.
8. Ilya Loshchilov and Frank Hutter, “Decoupled Weight Decay Regularization”, ICLR 2019, arXiv:1711.05101, <https://arxiv.org/abs/1711.05101>: the paper the PyTorch `AdamW` page names for its algorithm (§44.2 m). Only the abstract page was opened. Accessed 2026-12-08.
9. *Linux man-pages*: [flock(2)](https://man7.org/linux/man-pages/man2/flock.2.html) (“places advisory locks only … a process is free to ignore the use of flock()”), [flock(1)](https://man7.org/linux/man-pages/man1/flock.1.html) (wraps the lock around the execution of a command) and [timeout(1)](https://man7.org/linux/man-pages/man1/timeout.1.html) (“Start COMMAND, and kill it if still running after DURATION”; with `--foreground`, “children of COMMAND will not be timed out”) (§44.1, §44.5). Accessed 2026-12-08.

**Secondary sources to expand with**

- Andrej Karpathy, [“A Recipe for Training Neural Networks”](https://karpathy.github.io/2019/04/25/recipe/) (2019): the same habits as §44.1 and §44.6 from a practitioner, including “verify loss @ init” and “overfit one batch”.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), [Chapter 11: Practical Methodology](https://www.deeplearningbook.org/contents/guidelines.html): a textbook treatment of choosing metrics, baselines and debugging strategies.
- Varun Godbole, George E. Dahl, Justin Gilmer, Christopher J. Shallue and Zachary Nado, [*Deep Learning Tuning Playbook*](https://github.com/google-research/tuning_playbook): a procedure for learning-rate, batch-size and schedule decisions once the bugs in this chapter are ruled out.
- Ruibin Xiong and 9 co-authors, “On Layer Normalization in the Transformer Architecture”, arXiv:2002.04745, 2020, <https://arxiv.org/abs/2002.04745>: why the warm-up stage matters for post-LN Transformers (background for §44.2 b; only the abstract was read).

**Unverified claims**

- The post-LN warmup entry (§44.2 b) rests on the chapter's own three runs. The Xiong et al. paper above studies the same question, but its results were not compared with these runs.
- “`timeout` … limits this child and its descendants” (§44.1): the man page implies it (children are not timed out only with `--foreground`), but the signal-delivery rule itself is in the GNU coreutils manual, which was not opened.
- The two statements the chapter itself labels **[expected] (unverified)** (§44.2 d, §44.5) remain so.

Previous: [Chapter 43: Reinforcement learning for post-training: from policy gradient to PPO and GRPO ←](43_rl_for_post_training.md)

Next: [Chapter 45: Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built →](45_reading_real_code.md)
