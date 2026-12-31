# AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration
**Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han, 2023** · arXiv 2306.00978 · `paper/05_efficiency_and_systems/lin_awq_2306.00978.pdf`
**Read this when you reach:** Chapter 22 (protect sensitive weight channels with reversible scaling) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Low-bit weight storage can make a language model fit on a smaller device, but rounding every weight equally can hurt prediction quality. A weight's influence depends on the activation multiplied by it. An activation is a layer input or intermediate output, not another stored model parameter.

The paper finds that a small fraction of activation-sensitive weight channels matter disproportionately. A channel is one feature dimension across token inputs. Keeping special weights in higher precision helps quality, but mixed-precision exceptions complicate efficient kernels. AWQ asks how to protect important channels while keeping a uniform low-bit weight format.

## The key idea, in plain words

Scale important weight channels up before quantization and scale their corresponding input activations down. Before rounding, those changes cancel exactly. After rounding, important channels can receive smaller effective errors.

Activation statistics from calibration examples guide the scale search. The deployed weights remain uniformly quantized; AWQ does not simply keep a permanent special one-percent subset in FP16. The paper also presents TinyChat, an execution system that turns compressed weights into measured speedups. The compression algorithm and the inference implementation are separate contributions.

## The method, step by step

For a linear map, the equivalent transformation is
\[
Wx=(W\operatorname{diag}(s))(\operatorname{diag}(s)^{-1}x),\qquad
\widehat y=Q(W\operatorname{diag}(s))\operatorname{diag}(s)^{-1}x.
\]

- \(W\): original weight matrix; \(x\): layer-input feature vector.
- \(s\): positive scale vector, one scale per input channel.
- \(\operatorname{diag}(s)\): diagonal matrix holding these scales.
- \(Q\): weight quantizer; it is not the Transformer query matrix.
- \(\widehat y\): approximate output after quantization.

Scaling columns of \(W\) matches scaling input channels. In a Transformer, this applies to linear projections of representations with width \(d_{\text{model}}\) or \(d_{\text{ff}}\), depending on the layer.

The scalar analysis in Equations (2)–(3) explains the local benefit:
\[
Q(ws)(x/s)-wx=\frac{\Delta'}{s}\,\epsilon\,x.
\]

- \(w\): one weight; \(x\): its corresponding activation.
- \(s\): positive channel scale.
- \(\Delta'\): quantization step after rescaling.
- \(\epsilon\): signed rounding error measured in grid-step units.

If the group's step stays similar, dividing by a larger scale reduces the effective error. But a large rescaled weight can enlarge the group's range and increase \(\Delta'\), harming other channels. That is why the paper searches for a scale rather than maximizing it.

A **toy example** holds the group step at one and uses weight 0.3 with activation ten. Direct rounding gives zero, so output error is minus three. Scaling the weight by two and activation by one-half gives 0.6 and five; rounding 0.6 to one gives output five, error plus two. Before rounding, both outputs were three. This is illustrative, not a guarantee: changing the scale might change the real group's quantization grid.

The algorithm gathers input activation magnitudes, searches channel scales to reduce quantized output error, and includes clipping, restricting extreme weight ranges before quantization where helpful. These are offline calibration operations. There is no gradient-based full-model retraining. TinyChat then packs low-bit weights efficiently and fuses operations to reduce memory traffic and kernel-launch overhead.

## What they showed (numbers)

This local PDF is revision v6 dated April 2026; the header keeps the original 2023 paper year. Table numbers and later model coverage refer to this downloaded revision.

Table 4 gives Llama-2-7B WikiText perplexity at three bits with group size 128: FP16 5.47, RTN 6.66, GPTQ 6.43, and AWQ 6.24. At four bits AWQ is 5.60 versus RTN 5.73 and GPTQ 5.69. Lower perplexity is better; these are not lossless conversions.

The revealing ablation is Table 1 on OPT-6.7B. Three-bit RTN gives perplexity 23.54. Keeping one percent in FP16 based on activation sensitivity gives 11.39, while selecting by weight magnitude gives 22.37. This motivates activation-aware channel selection. Table 2 shows scaling too far worsens the result: scale two gives 11.92, scale four 12.36.

The runtime discussion reports TinyChat's 2.7–3.9× speedup on RTX 4090 over HuggingFace FP16. These measurements include execution optimizations and must not be attributed entirely to the scale-search algorithm.

## Why it matters and what came after

[GPTQ](frantar_gptq_2210.17323.md) supplies a different calibration-based correction. [QLoRA](dettmers_qlora_2305.14314.md) explains training adapters on a quantized base. [FlashAttention-3](shah_flashattention3_2407.08608.md) studies lower precision inside attention itself.

AWQ teaches that parameter error alone is not the right quality measure: the inputs determine how that error propagates into outputs. Its hardware-friendly format also shows why a mathematically accurate compression scheme needs an efficient execution path.

## Where it shows up in this tutorial

[Chapter 22.11](../../tutorial/22_scaling_and_systems.md#2211-inference-systems) names AWQ and its activation-channel scaling. `code/15_systems_memory_and_flops.py` demonstrates naive low-bit rounding as a baseline, not AWQ calibration or TinyChat. The later NVIDIA serving chapter supplies context for practical quantized inference stacks.

## How to read the paper

Read Tables 1–3 and the scale-error derivation first. Then read Table 4 and the TinyChat runtime section. Skip multimodal benchmark details on your first pass. Work through one scaled weight and activation, checking exact cancellation before quantization and the changed error afterward.

## Common misreadings

Activation-aware weight quantization does not necessarily quantize activations. The one-percent FP16 experiment motivates the method but is not its final uniform-format implementation. Scaling does not improve every channel independently because group ranges interact. The current PDF contains later additions beyond the original submission.

## ✅ Check yourself (3 questions, answers in italics)

1. Why inspect activations? *They determine how weight errors affect layer outputs.*
2. What cancels before rounding? *Weight-channel multiplication and inverse input-channel scaling.*
3. Why not use an arbitrarily large scale? *It can enlarge group steps and damage other channels.*
