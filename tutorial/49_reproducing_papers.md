# Chapter 49: Reproducing papers: the fastest way to learn, and your first public work

> **Level:** 301–401. Assumes Chapters 18–20, 36 and 42; use Chapters 24, 41 and 43 for the optional projects.
> **Goal:** Turn one paper claim into a bounded experiment, explain discrepancies, and produce a public report whose evidence another person can inspect.
> **Code:** [`scaling49.py`](../code/research/scaling49.py), [`run_scaling49.py`](../code/research/run_scaling49.py), [plan template](../code/research/repro_plan_template.md), [CPU tests](../code/research/test_research_49.py), [repository skeleton](../code/research/repro_repo_skeleton/README.md). · notebook: [notebooks/nb49_reproducing_papers.ipynb](../notebooks/nb49_reproducing_papers.ipynb)

---

You have built a transformer and watched it learn. The next problem is deciding what an experiment establishes. A paper gives you an unusually useful training environment: an existing question, a proposed explanation, a method, and evidence against which you can compare your own work. Reproduction puts pressure on every link. You must understand the mathematics well enough to implement it, understand the implementation well enough to measure it, and understand the measurement well enough to avoid overstating it.

Here, “fastest” means high learning density, not a measured ranking of educational methods. A failed reproduction can teach more than a successful command, provided you identify what failed. A command that exits normally proves execution. It does not prove the scientific claim.

This chapter actually runs a small scaling experiment. All measured outputs are **[run on the Spark]**, including CPU checks executed on the Spark. The live environment was `example-gpu-host`, aarch64, NVIDIA GB10, Python 3.12.3 and PyTorch `2.14.1+cu130`. No packages were installed. The study had a thirty-minute GPU ceiling; it did not consume thirty minutes. Its measured jobs totalled 50.79 seconds, with 63.14 seconds including launcher/process overhead. Short training is a limitation, not something to disguise.

The local [paper library](../paper/README.md) supplies the case studies. When the study ran, the Spark checkout lacked `paper/explainers/`, Chapters 37, 38 and 47, and `code/data/`. The study therefore used the existing PDFs and chapter explanations and supplied the required log fields locally. Those files are present in the current repository; the [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md) and [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) explainers were not consulted by the study itself. Existing Chapter 39 output shards did not substitute for the missing data-loader and tokenizer contract.

### 🧠 Think: the question behind this chapter

The scaling question is: given a training-compute budget, how should you divide it between model size and training data? [Kaplan et al. (2020)](../paper/explainers/kaplan_scaling_laws_2001.08361.md) and [Hoffmann et al. (2022), "Chinchilla"](../paper/explainers/hoffmann_chinchilla_2203.15556.md) asked the same question and reported different allocations; the second team found that part of the first answer came from the training recipe, not from scale itself. **[from docs]** ([Kaplan](https://arxiv.org/abs/2001.08361), [Chinchilla](https://arxiv.org/abs/2203.15556); PDFs: [Kaplan](https://arxiv.org/pdf/2001.08361), [Chinchilla](https://arxiv.org/pdf/2203.15556).) That disagreement is why reproduction is a live research activity rather than homework: [Raff (2019)](../paper/explainers/raff_independent_reproducibility_1909.06674.md) independently reproduced 162 of the 255 papers he attempted (63.5%), excluding any paper whose released source code he had already read **[from docs: [Raff 2019](https://arxiv.org/abs/1909.06674)]**, and the field still argues about how much a reported number depends on hardware, precision and seed.

Write a prediction before seeing the table. Prediction: ____ (write it in your log before continuing). Answer two parts: (a) will longer training improve every model size, and will the largest model always win? (b) When you rerun some of the chapter's GPU points on your own CPU in float32, rather than the Spark's bfloat16, will every rerun land within `0.01` nats/byte of the published loss? Keep the prediction even if you change your mind. Its purpose is to expose your model of the process, not to award points for guessing the eventual plot.

## 49.1 Why reproduction teaches research

For reproducibility design and reporting, read [Pineau et al.](../paper/explainers/pineau_reproducibility_2003.12206.md), [Henderson et al.](../paper/explainers/henderson_deep_rl_matters_1709.06560.md), [Bouthillier et al.](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md), [Gundersen and Kjensmo](../paper/explainers/gundersen_reproducibility_ai_2018.md).

> **Mental model**
>
> ```text
> paper claim -> your interpretation -> executable comparison
>             -> observations -> discrepancy -> revised explanation
> ```
>
> **Model:** Reproduction makes your interpretation answerable to measurements.
> **Misconception replaced:** Understanding every sentence means understanding the experiment.
> **Prove it now:** Select one paper figure and explain what each plotted point required someone to do.

### What actually happens, step by step

First, translate the claim into a comparison. “This method is efficient” is incomplete. Efficient in elapsed time, memory, training FLOPs, labelled examples, or inference energy? Against which baseline, at what quality, and under which hardware conditions? Write the dependent variable—the thing measured—and the independent variable—the thing deliberately changed. Then name the conditions held fixed.

Second, reconstruct the measurement procedure. A reported loss depends on tokenization, target masking, context length, data split, and averaging. A speed figure depends on initialization, synchronization, batch size, and whether preprocessing was timed. A parameter count depends on whether tied weights are counted once and whether embeddings are included. These are part of the result's meaning.

Third, locate the assumptions that are not encoded in an equation. An optimizer formula does not specify parameter groups. An architecture diagram does not specify padding behavior. A pseudocode sampler may omit a stopping condition. Turn each ambiguity into a question with an observable consequence. For example: if an evaluation script averages batch means equally despite unequal batch lengths, would the result change when the batch boundaries change?

Fourth, execute a comparison small enough to inspect. Inspect one batch before a sweep. Decode its inputs and targets. Confirm that the target is the next token and that validation data cannot enter the training sampler. Compare the initial and final losses. These actions connect the algorithm to the objects actually being processed.

Finally, explain the gap. The result is not merely “I reproduced it” or “I failed.” It is a statement about which claim survived which changes, with a record of the evidence. This forces mathematical understanding, debugging, experimental design, and communication into the same loop. That concentration of feedback is the learning density we want.

### The reproducibility problem without invented statistics

**[from docs]** The [ML Reproducibility Challenge](https://reproml.org/) explicitly supports investigation of reproducibility and generalizability. The [reproducibility checklist](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) asks for experimental details such as hyperparameters, data, compute and variation across runs. These are concrete responses to the problem often called the ML reproducibility crisis. Neither source justifies inventing a percentage of papers that fail to reproduce.

**[from docs]** The challenge site links historical editions hosted by Papers with Code. The fetched [Papers with Code 2022 challenge URL](https://paperswithcode.com/rc2022) redirected to Hugging Face trending papers during authoring. Do not describe the old page as a currently functioning submission portal. A link in an old tutorial can remain historically meaningful while failing operationally. Record the original identifier and find a current primary source.

Missing code is only one reproducibility obstacle. Released code may depend on undocumented data, a changed package, an unavailable model checkpoint, or an evaluation convention absent from the paper. Conversely, a well-described method can be independently implemented without the original repository. Code availability and claim validity are different questions.

### Say which meaning of “reproduced” you intend

| Meaning | What you actually establish | What remains open |
|---|---|---|
| Execution repeat | The released procedure runs in a specified environment | Whether the implementation measures the claimed effect |
| Numerical match | A specified metric agrees within a declared tolerance under comparable conditions | Robustness to seeds, datasets and implementation changes |
| Conclusion reproduction | A controlled comparison supports the same practical inference | Whether the original absolute numbers transfer |
| Trend reproduction | A directional relationship appears under a declared scale-down | Whether the original coefficients or operating regime transfer |
| Independent implementation | A separately constructed implementation yields relevant evidence | Whether shared assumptions or data explain agreement |

These are operational definitions for this chapter. Different communities use reproduction and replication differently. Define the experiment instead of relying on the word.

Our scaling study targets a trend and a trade-off: more training can lower loss, while spending the budget on a larger model can be inferior to training a smaller model longer. It does not target the original perplexity or a universal formula for model size. Its deliverable can be complete even if the predicted trend is absent. Scientific success and completion of the investigation are separate criteria.

A useful public sentence has four parts: “Under these conditions, changing this variable produced this observation, which supports this limited conclusion.” If you cannot fill the conditions and the comparison, the sentence is premature. Practise writing it before launching the job; it often reveals the missing control.

## 49.2 Choosing a paper at Spark scale

> **Mental model**
>
> ```text
> candidate claim -> accessible data? -> mechanism survives scaling?
>                 -> measurable contrast? -> affordable diagnostic run?
> ```
>
> **Model:** Choose an identifiable effect, then find the smallest setting that can expose it.
> **Misconception replaced:** A reproduction must match the paper's largest model or headline score.
> **Prove it now:** State what would remain meaningful if you reduced both model and dataset size.

### What actually happens, step by step

Start from a claim that interests you, then inspect its dependencies. Open data means you can obtain and use the required material under its terms; it does not mean a URL once existed. A small model regime means the effect has a plausible mechanism at a size you can train or evaluate. A clear metric means another person could implement its calculation from your description. A useful trend means the comparison can succeed without matching a state-of-the-art leaderboard number.

Next, identify the scale-sensitive assumption. Some effects require enough training for a representation to develop. Others require sufficient sequence length for a memory bottleneck to dominate. A distributed systems result requires an actual communication path. Scaling everything down indiscriminately can remove the mechanism you hoped to study.

Then define a pilot as a feasibility measurement, not a miniature final result. Does the model learn the task at all? Does the evaluator distinguish a deliberately broken baseline? Does a memory measurement include live tensors or cached allocations? Can the intended kernel execute on this hardware? A pilot that answers those questions can prevent an expensive but uninterpretable sweep.

Finally, budget the entire investigation: data preparation, initial failures, analysis, repeated seeds, and writing. The table gives proposed bounded probes, not measured completion times. Each time allowance is **[expected] (my estimate)**; none authorizes longer unattended work. Run sequential jobs under the shared lock and the applicable chapter limits. Only the scaling row was executed here.

### Ten feasible projects from the library

| Project and local reading | Small-scale comparison and control | What to measure and what not to claim | Initial compute allowance |
|---|---|---|---|
| Compute allocation: [Chinchilla](https://arxiv.org/pdf/2203.15556), [Kaplan](https://arxiv.org/pdf/2001.08361) | Roughly 1M–30M lab GPTs; vary token presentations; same tokenizer and validation windows | Held-out loss against approximate compute; trend, not a published exponent | 12 jobs capped at 140 seconds; actual study below |
| Adaptation rank: [LoRA](https://arxiv.org/pdf/2106.09685), Chapter 17 | Freeze one small pretrained model; vary adapter rank and keep target modules/data fixed | Validation quality, trainable parameters and time; not the paper's task score | Four jobs of at most five minutes |
| Draft quality: [speculative decoding](https://arxiv.org/pdf/2211.17192), Chapter 25 | Fixed target and prompt set; compare compatible small drafts | Acceptance fraction and end-to-end tokens/s; high acceptance alone is not speedup | Three jobs of at most five minutes |
| Attention memory: [FlashAttention](https://arxiv.org/pdf/2205.14135), Chapter 25 | Fixed dtype, batch and head dimensions; increase sequence length; verify selected implementation | Peak allocated memory and numerical agreement; no claim about an unavailable kernel | One bounded five-minute sweep |
| Label smoothing: [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), Chapter 10 | Small translation task with the same train/eval protocol, smoothing off versus on | Unsmooth evaluation loss and translation quality separately | Two jobs of at most five minutes |
| Normalization and warmup: [Xiong](https://arxiv.org/pdf/2002.04745), Chapter 18 | Cross post/pre normalization with warmup/no warmup; same initialization recipe | Gradient norms, divergence and final loss; not guaranteed collapse without warmup | Four jobs of at most five minutes |
| Distributed training boundary: [ZeRO](https://arxiv.org/pdf/1910.02054), Chapter 36 | Spark single-GPU baseline; CPU-process DDP correctness check; real multi-GPU scaling deferred | Throughput and gradient equivalence; a CPU simulation cannot establish GPU speedup | Five-minute local probe; cloud cost unverified |
| Verifiable post-training: [GRPO](https://arxiv.org/pdf/2402.03300), [DPO](https://arxiv.org/pdf/2305.18290), Chapters 24/43 | Shared starting checkpoint and arithmetic checker; declared preference and rollout budgets | Held-out correctness, generation cost and update count; no general algorithm ranking | Two jobs of at most five minutes |
| Quantization: [GPTQ](https://arxiv.org/pdf/2210.17323), Chapter 41 | One small frozen model; compare bit widths with fixed calibration/evaluation text | Perplexity versus bits and actual memory; simulated rounding is not a packed deployment kernel | Four bounded five-minute evaluations |
| Circuit formation: [induction heads](https://arxiv.org/pdf/2209.11895), Chapter 20 | Small attention model; save intermediate checkpoints; use repeated-token probes and ablations | Induction score, task loss and intervention effect; attention patterns alone are not causal evidence | Three jobs of at most five minutes |

The time limits are design choices, not promises of statistical power. The DDP row is deliberately split: a Spark-only correctness exercise is feasible, but reproducing multi-GPU speed scaling requires multiple GPUs. Do not relabel the former as the latter. ZeRO is the library's related distributed-state case study, not a substitute citation for DDP. **[from docs]** The separate [PyTorch Distributed paper](https://arxiv.org/abs/2006.15704) describes data-parallel training; its GPU scaling claims require their own hardware conditions.

**[from docs]** The original method claims can be checked at the fetched [LoRA](https://arxiv.org/abs/2106.09685), [speculative decoding](https://arxiv.org/abs/2211.17192), [FlashAttention](https://arxiv.org/abs/2205.14135), [normalization](https://arxiv.org/abs/2002.04745), [GRPO](https://arxiv.org/abs/2402.03300), [DPO](https://arxiv.org/abs/2305.18290), [GPTQ](https://arxiv.org/abs/2210.17323), and [induction-head](https://arxiv.org/abs/2209.11895) papers. The scale-down designs above are our proposals, not configurations claimed by those sources.

For label smoothing, be unusually precise. **[from docs]** The original Transformer paper, §5.4, uses smoothing of 0.1 and distinguishes worse perplexity from improved accuracy and BLEU ([paper](https://arxiv.org/abs/1706.03762); also the local text). Therefore “smoothing improves quality” is too vague to reproduce. If your smaller task improves neither metric, report that result before changing the objective or seed.

Prefer a project whose failure would teach you something specific. If a LoRA rank sweep is flat, possible explanations include an easy task, insufficient adaptation, unsuitable target modules, or evaluation insensitivity. Those possibilities suggest different next experiments. If all you can say is “try a larger model,” the scope needs more thought.

## 49.3 Scope the claim before buying compute

> **Mental model**
>
> ```text
> paper experiment --preserve mechanism--> local comparison
>       | changed assumptions                     | budget + stop rule
>       +----------------> limits on conclusion <-+
> ```
>
> **Model:** A reproduction plan is a contract between the claim, its measurement, and available resources.
> **Misconception replaced:** A smaller configuration is automatically the same experiment.
> **Prove it now:** Write one invariant and one changed assumption that could reverse your conclusion.

### What actually happens, step by step

Open the [reproduction plan template](../code/research/repro_plan_template.md). Fill the claim and the figure before the command. A figure is a compact specification: axes identify variables and units; curves identify comparisons; error bars identify uncertainty; the caption identifies conditions. If the original figure lacks some of these, write an explicit local definition rather than silently guessing.

Map each major component. For this study, the model becomes the Chapter 19 GPT, with RMSNorm, rotary positions, grouped-query attention, SwiGLU and a tied output head. The data becomes the paper text plus a downloaded book. The tokenizer becomes UTF-8 bytes. The metric becomes validation cross-entropy in nats per byte. These are substantial changes. The preserved question is allocation between model size and training exposure, not architectural fidelity to either scaling paper.

Freeze the comparison next. We vary model configuration and training horizon while holding the training corpus, batch construction, optimizer recipe and validation windows fixed. The cosine schedule ends at each horizon. Consequently, “more tokens” also changes the schedule duration; this is a comparison of complete training recipes at different budgets, not a causal isolation of tokens alone.

Set success criteria at two levels. Scientific success means the predicted directional comparisons occur under the frozen protocol. Artifact completion means every attempted run has a status, every reported value traces to data, and limitations are stated even when the hypothesis fails. Never make a positive result a condition for publishing the investigation.

The exclusion field is not administrative decoration. We explicitly exclude original-data replication, matching paper exponents, identifying a universal tokens-per-parameter ratio, and estimating training-seed uncertainty. If a later paragraph implies one of those claims, the plan tells us to revise the paragraph.

### Mapping arithmetic you can inspect

Let $N$ denote trainable parameter count, counting tied weights once. Let $D$ denote training token presentations. A presentation is one target used in a training loss; the same corpus position can be presented repeatedly. For optimizer steps $S$, microbatch sequences $B$, context length $T$, gradient accumulation $A$, and data-parallel workers $W$,

$$D=SBT AW.$$

Here $A=W=1$. The space between factors has no mathematical significance. Batch means are taken over equally sized sequences, so each update contributes the same number of target presentations. Do not multiply by worker count when measuring one replicated evaluation batch; this formula describes training data processed across distinct workers.

For a rough dense-transformer training comparison, use

$$C\approx 6ND.$$

The approximation counts dominant parameter-matrix work in forward and backward passes. It does not measure wall time, and it omits important attention, optimizer and runtime details. Our $N$ includes tied embeddings and normalization weights; different papers use different counting conventions. Use this quantity as a declared proxy, not a hardware profiler.

The CPU arithmetic command constructs the real models rather than inferring sizes from their names:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python code/research/scaling49.py arithmetic
```

**[run on the Spark]**

```text
s params= 771200
m params= 3016960
l params= 9835392
xl params= 23339520
tokens: 32768 131072 524288
illustrative_20D_per_N: 600000000 tokens; steps= 585938
hypothetical_cloud: 1.6666666666666667 hours; 3.1234567890053335 USD at assumed $2/h; NOT a quote
```

The actual size range is below one million through approximately twenty-three million parameters, not exactly the proposed 1M–30M range. Actual counts replace planning labels. The step grid is 32, 128 and 512; multiplying each by eight sequences and 128 targets gives the printed token budgets.

For a separate **[expected] illustrative calculation**, assume a thirty-million-parameter model and twenty token presentations per parameter. That requires 600 million presentations and 585,938 updates at this tiny batch. The integer update count rounds upward. It is a different investigation from our short sweep. The “twenty” is an assumed planning ratio here, not a conclusion established by this chapter.

`numbers49.py` also computes the corresponding proxy as 108,000,000,000,000,000 FLOPs. To estimate wall time, measure tokens per second for the actual configuration and divide $D$ by that throughput. Do not divide by a hardware's peak advertised FLOPs and assume perfect utilization. Small-model overhead, evaluation, transfers and checkpoint writes can dominate.

### Spark versus a rented GPU

On the Spark, distinguish marginal rental cost from electricity, equipment and your time. This experiment rented no cloud machine. It did not measure energy, so it cannot attach a verified energy cost. It also did not establish a throughput ratio against any cloud GPU.

For a rented instance, let $q$ be measured training tokens per second, $h_0$ be setup and evaluation hours, and $r$ be the current quoted hourly price. Then an initial cost estimate is $r(D/(3600q)+h_0)$, with storage and other billed resources added separately. The printed arithmetic assumes a throughput of 100,000 tokens per second and a price of two dollars per hour purely to demonstrate units. Both are **[expected] hypothetical inputs (my estimate), not a Brev quote or benchmark**. Real approval needs a live quote and a bounded runtime plan, as Chapter 36 explains.

The useful comparison is cost to resolve the question. A faster GPU does not repair a confounded comparison. Nor does unified memory remove the need for a time budget: a model can fit and still be too expensive to train meaningfully. Complete a local feasibility check first, then decide whether a larger run changes what you can conclude.

## 49.4 A real end-to-end scaling study

> **Mental model**
>
> ```text
> hashed text -> disjoint byte ranges -> fixed grid of fresh GPTs
>             -> shared validation protocol -> all endpoints
>             -> observed frontier -> deliberately limited claim
> ```
>
> **Model:** Each point represents a complete training recipe and its recorded measurement.
> **Misconception replaced:** A smooth fitted line demonstrates a universal scaling law.
> **Prove it now:** Trace one plotted point to its config, result, source hashes and checkpoint.

### What actually happens, step by step

**Data.** This reproduction uses its own retained data-preparation path. `prepare` downloaded *Alice's Adventures in Wonderland*, retained the original file, removed the Gutenberg wrapper for training, and combined its role as a source with the local paper text. **[from docs]** The source is [Gutenberg ebook 11](https://www.gutenberg.org/ebooks/11), with [download URL](https://www.gutenberg.org/ebooks/11.txt.utf-8). The page identifies the book's United States copyright status; redistribution still needs the source terms and jurisdiction considered separately from your code license.

Each source is split contiguously into training, validation and test byte ranges before sampling. The proportions are 80/10/10, with integer boundaries. Windows stay inside one source and one split. This avoids a target crossing from training into validation or from the book into the paper. It does not prove semantic independence: adjacent passages and recurring phrases are related. We have not performed a document-level contamination audit.

The tokenizer maps each UTF-8 byte directly to an integer. Its vocabulary has 256 entries and requires no learned vocabulary. This avoids training-tokenizer leakage and unknown-character dropping. A non-ASCII character may occupy several bytes; a byte is not a word or a Unicode character. Loss cannot be compared numerically with a paper's subword loss without accounting for the different units and evaluation protocols.

**[run on the Spark]** The manifest reports 170,353 distinct training bytes and 21,294 validation bytes. Evaluation uses 16 fixed batches of eight sequences and 128 targets, or 16,384 target presentations. The largest training budget corresponds to 3.077656 presentations per distinct training byte in aggregate. Sampling is with replacement; this ratio is not a guarantee that every byte was seen three times. The untouched test split was saved but never scored.

**Models.** Each run constructs the existing lab GPT. The four configurations use width/layers/feed-forward width of 128/4/352, 256/4/704, 384/6/1024 and 512/8/1376. All use four query heads and two key/value heads. Width and depth both change; our independent variable is a model configuration, not a purified parameter-count intervention. The same seed does not make differently shaped models share equivalent initial functions.

**Training.** The optimizer is the lab's AdamW grouping: matrix weights decay, while the tied embedding and norm gains do not. Peak learning rate is 0.001, minimum rate 0.0001, weight decay 0.1, betas 0.9/0.95, and clipping threshold 1.0. Warmup lasts ten updates. Every horizon starts from a fresh initialization and ends its own cosine schedule. We did not take three checkpoints from one long schedule and pretend they were separately optimized budgets.

CUDA runs use bfloat16 autocast and compute cross-entropy on float logits. CPU mode uses ordinary full precision. There is no compilation or attention-kernel substitution: the lab model materializes its attention scores. Consequently, a runtime conclusion about a production optimized GPT would be unsupported.

The training-window generator uses NumPy seed zero separately from model initialization. This makes the stream of sampled data identical across sizes and prefix-matched across horizons. Evaluation has a separate fixed set of seeds and does not advance the training generator. This is a useful control, although it does not provide independent replications.

**Evaluation.** We call `eval()` and disable gradient recording, calculate next-byte cross-entropy, average equal-sized batch losses, and return to training mode. Final checkpoints are retained for independent scoring. The runner is not an exact-resume implementation: it saves final weights, not all state needed to reconstruct a mid-run optimizer trajectory. Chapter 36's stronger restart contract remains the reference for continuation experiments.

### 🔬 Do: an experiment, end to end

**The reference study.** Hypothesis: under this fixed small-corpus recipe, longer training reduces held-out byte loss for each size, and increasing model size is not always the best use of comparable compute. Prediction: the 512-step endpoint beats the 32-step endpoint for every size. Baseline: the smallest, shortest run. Variables: model configuration and training horizon. Controls: byte data, evaluation windows, batch, precision and optimizer recipe. Seeds: one training seed, with separate deterministic evaluation sampling; no seed confidence interval.

The reference ran on the Spark from the repository root with these entry points. It wrote to `runs/49/`; today the same commands default to `work/chapters/ch49/data` and `work/chapters/ch49/grid`, and `analyze` saves its figure as `work/chapters/ch49/frontier.png`. The tracked `tutorial/figures/49_scaling_frontier.png` changes only if you pass that path with `--figure`:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python code/research/scaling49.py prepare
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python code/research/run_scaling49.py
MPLCONFIGDIR="$PWD/work/chapters/ch49/mpl" OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python code/research/scaling49.py analyze
```

The launcher refuses an existing grid directory. A full GPU repeat writes to its default `work/chapters/ch49/grid`, which is also the default of `analyze --runs`. The launcher wraps **each** GPU job in `flock -w 60 ~/file.transformer/.gpu.lock timeout 140`; it stops at the first nonzero exit. Training also has an internal 120-second limit. The twelve external caps total 1,680 seconds, below thirty minutes. Lock waiting does not consume GPU time. Check `nvidia-smi` and `uptime` before launching; the lock coordinates cooperating jobs, not arbitrary processes.

Use the [plan template](../code/research/repro_plan_template.md) and [discrepancy table](../code/research/discrepancy49_template.md). The reference falsifiers: a failed longer-training comparison, an evaluation leak, or a reversal across new seeds would weaken the claim. Do not delete such evidence.

**[run on the Spark]** Reference output, generated from saved results:

```text
size params steps tokens val_loss seconds
 l   9835392 128 131072 1.785755 3.20
 l   9835392  32  32768 2.333859 1.62
 l   9835392 512 524288 1.360908 9.07
 m   3016960 128 131072 1.744580 2.27
 m   3016960  32  32768 2.287876 1.35
 m   3016960 512 524288 1.320017 5.36
 s    771200 128 131072 1.948392 2.05
 s    771200  32  32768 2.802846 1.29
 s    771200 512 524288 1.425495 4.68
xl  23339520 128 131072 1.744641 4.46
xl  23339520  32  32768 2.311050 2.11
xl  23339520 512 524288 1.384585 13.32
frontier_points=6 slope=-0.187625 R2=0.909322 seconds=50.79
```

The printed order follows directory names, not chronological step order; the figure sorts each curve by tokens. Ask: which nearby-compute pair most directly tests allocation? Which apparent tie is too small to interpret without uncertainty? Which result would survive replacing training loss with validation loss? Those questions matter more than the fitted line's visual neatness.

**Your experiment. Research move: a replication with a stated tolerance, then a seed-spread measurement that decides whether a tie is a tie.** The reference is one seed on one GPU in bfloat16. Before you build on any of its rankings you need to know two things it cannot tell you: how far its numbers move on different hardware and precision, and how far they move with the seed. You measure both on your CPU, on the two contrasts that carry the chapter's argument: the nearby-compute pair (`s-128` against `m-32`) and the apparent tie (`m-128` against `xl-128`, `1.744580` against `1.744641`).

**Hypothesis.** The allocation contrast is robust: the small, longer-trained model beats the medium, shorter one on any hardware and seed. The tie is noise: across seeds, neither `m-128` nor `xl-128` wins consistently. **Prediction.** Your 🧠 part (b) is already in `work/chapters/ch49/log.md`. Add a second `Prediction:` line now, having seen the table: across seeds 0, 1 and 2 on CPU, will `xl-128` minus `m-128` keep one sign, and will its mean exceed twice its seed SD? **Design.** The chapter's recipe and data unchanged; device CPU in float32 (so precision and hardware change together, which is the realistic reproduction condition); seeds 0, 1, 2 for the tie pair, seed 0 for the allocation pair. Seed changes both initialization and the training-window stream.

**[run here]** (CPU, about 4 minutes on an x86 laptop; the `xl` runs dominate). `prepare` downloads the Gutenberg book once (about 150 KB) and needs an **absolute** `--out` path; the CPU runs need `--seconds 900` because the default 120-second limit is a GPU budget.

```bash
D="$PWD/work/chapters/ch49/data"
OMP_NUM_THREADS=4 .venv/bin/python code/research/scaling49.py prepare --out "$D"
for job in s-128-0 m-32-0 m-128-0 xl-128-0 m-128-1 xl-128-1 m-128-2 xl-128-2; do
  IFS=- read size steps seed <<< "$job"
  OMP_NUM_THREADS=4 .venv/bin/python code/research/scaling49.py train --data "$D" --device cpu \
    --seconds 900 --size $size --steps $steps --seed $seed --out work/chapters/ch49/mine/$job > /dev/null
done
.venv/bin/python - <<'EOF' | tee work/chapters/ch49/mine/replication.txt
import json, pathlib, statistics as st
mine = pathlib.Path('work/chapters/ch49/mine'); ref = pathlib.Path('runs/49/grid')
v = lambda p: json.loads((p / 'result.json').read_text())['val_loss']
for job in ('s-128', 'm-32', 'm-128', 'xl-128'):
    a, b = v(mine / f'{job}-0'), v(ref / job)
    print(f'{job:7s} cpu_fp32={a:.6f} spark_bf16={b:.6f} deviation={a - b:+.6f} within_0.01={abs(a - b) <= 0.01}')
gaps = [v(mine / f'xl-128-{s}') - v(mine / f'm-128-{s}') for s in (0, 1, 2)]
print('tie gaps xl-m (seeds 0,1,2):', ' '.join(f'{g:+.6f}' for g in gaps))
print(f'mean={st.mean(gaps):+.6f} sd={st.stdev(gaps):.6f} resolved={abs(st.mean(gaps)) > 2 * st.stdev(gaps)}')
EOF
```

The reference grid under `runs/49/grid` is never written; your runs go to `work/chapters/ch49/mine/`. **Metric:** final validation cross-entropy in nats/byte; the deviation of each CPU rerun from its Spark value; the paired gap `xl − m` at 128 steps per seed. **Error bar / variance source:** hardware and precision (Part A, one seed) and training seed (Part B, three seeds, summarized by sample SD); evaluation windows are fixed, so data-sampling uncertainty in the validation set is not included. **Tolerance and what would change your mind:** a rerun within `0.01` nats/byte reproduces the reference point; one outside it means precision or hardware moves this configuration by more than the differences the chapter interprets, so any ranking that depends on it must be re-measured on one device before it is reported. If the `s-128` versus `m-32` contrast reverses on your CPU, the chapter's local allocation claim is wrong. If the tie gap keeps one sign with a mean above twice its SD, the "tie" was a real (if small) difference and the chapter's reading of it must change. **What this does not show:** an allocation law, a GPU result, or the behaviour of any configuration you did not rerun; three seeds estimate a spread crudely, and a single CPU type is one more machine, not a population of machines.

Fill this table in `work/chapters/ch49/results.md` from `replication.txt` (use the [discrepancy table](../code/research/discrepancy49_template.md) for any point outside tolerance):

| Point | Spark bf16 | Your CPU fp32 (seed 0) | Deviation | Within 0.01? | Seeds 1, 2 (tie pair only) |
|---|---:|---:|---:|---|---|
| s-128 | 1.948392 | | | | |
| m-32 | 2.287876 | | | | |
| m-128 | 1.744580 | | | | |
| xl-128 | 1.744641 | | | | |

### Read the frontier without fooling yourself

![All twelve endpoint losses, with an observed frontier fit and separate token-budget curves](figures/49_scaling_frontier.png)

The left panel plots loss against $6ND$; the right panel keeps the training-token axis explicit. Every model improves across the three horizons. The smallest model at 128 steps reaches 1.948392 nats/byte, while the medium model at 32 steps reaches 2.287876. Their compute proxies differ by a ratio of 1.022486. This is a nearby-compute comparison, not exact equality. It directly shows a case where a smaller, longer-trained model is preferable under the local recipe.

The medium model at 512 steps gives the best observed loss, 1.320017. The largest at the same token budget gives 1.384585 while using 7.736105 times its parameter-based compute proxy. That does not prove the larger model is intrinsically worse. It may need a different learning rate, schedule or amount of training; the single seed may matter. Those are explanations to test, not findings to announce.

**Framed as a research result:** the question was whether, at nearby compute, a smaller model trained longer can beat a larger one trained briefly under this recipe. The measurement that answers it is one pair of plotted points, `s-128` at `1.948392` against `m-32` at `2.287876`, with compute proxies within 2.3 percent of each other. That rules out "bigger is always the better use of compute" for this recipe and grid. It does not show how large the effect is relative to seed noise or hardware: both points are single runs on one device, which is exactly what the 🔬 block's CPU replication and seed spread measure.

A point is **dominated** if another observed point uses no more compute and obtains lower loss. The analysis sorts by compute and keeps strict improvements over the best loss seen so far. This is the observed nondominated frontier. It is not a search over every possible model, optimizer and training horizon.

Crucially, a running-minimum frontier is nonincreasing **by construction**. Drawing a downward envelope is not, by itself, a test of scaling. The meaningful evidence here is the actual improvement within each size and the contrasts among competing configurations. A dishonest analysis could hide all dominated points; ours plots them.

The fit is ordinary least squares on the six retained points:

$$\log L=a+b\log C.$$

The measured slope is $b=-0.187625$ with descriptive $R^2=0.909322$. The latter says how well the fitted line describes variation in log loss on these selected points. It is not a probability that the hypothesis is true. Selection of the best observations makes ordinary regression uncertainty especially easy to misinterpret. We report neither a confidence interval nor an extrapolation.

### Compare like quantities with the papers

**[from docs]** Kaplan's Eq. 1.3 reports an approximately 0.050 exponent for compute-efficient loss scaling ($L(C_\mathrm{min})\propto C_\mathrm{min}^{-0.050}$); its log-loss slope has the opposite sign. Its compute and model-counting conventions differ from ours ([paper PDF](https://arxiv.org/pdf/2001.08361)). Our steeper descriptive slope is therefore a discrepancy, not a correction to that law.

**[from docs]** Chinchilla Table 2 reports model/token allocation exponents near 0.50/0.50 for one approach and 0.49/0.51 for its IsoFLOP approach, contrasting with 0.73/0.27 for Kaplan ([§3 and Table 2](https://arxiv.org/html/2203.15556v1)). Its third approach, a parametric fit of the loss, gives 0.46/0.54. These describe $N_\mathrm{opt}(C)$ and $D_\mathrm{opt}(C)$, not the slope of loss against compute. Comparing our negative loss slope directly with a positive allocation exponent would be a category error.

To see the distinction, suppose loss has the illustrative form

$$L(N,D)=E+A_0N^{-\alpha}+B_0D^{-\beta},$$

where $E$ is an irreducible floor and the other terms represent reducible penalties. This is a modelling assumption, not a fit performed here. Substituting $D=C/(6N)$ lets you differentiate with respect to $N$. At a stationary point,

$$\alpha A_0N^{-\alpha}=\beta B_0(6N/C)^\beta,$$

so $N_\mathrm{opt}\propto C^{\beta/(\alpha+\beta)}$ and $D_\mathrm{opt}\propto C^{\alpha/(\alpha+\beta)}$. Equal exponents imply balanced growth: our arithmetic script confirms that quadrupling compute permits a factor of two in each variable. It does not say the loss halves.

Our study cannot identify $E$, both reducible exponents, and a trustworthy allocation curve from this sparse, single-seed grid. It uses a small repeated corpus and short training transients. Only the small and medium configurations enter the observed frontier. We have not bracketed an optimum across a broad range of compute budgets. The defensible result is a local qualitative shape and trade-off, not recovery of either paper's law.

### The research log was part of the experiment

The full research log (local/historical artifact omitted) preserves the entry written before GPU results and the later interpretation. This is an excerpt of the actual entries, shortened without changing their meaning:

**[run on the Spark]**

```text
Before: Loss at 512 steps will be below loss at 32 steps for each
of four model sizes. The largest model will not win at every
comparable compute budget.
Scope: No paper exponents, original corpus, or multi-seed uncertainty.
After: 12/12 jobs complete. All four 512-step losses below their
32-step losses. Medium model best observed validation loss:
1.320017 nats/byte. Six nondominated points; slope -0.187625.
Correction: a running-minimum envelope is nonincreasing by construction.
Next: repeat the nearby-compute pair across initialization seeds and
matched schedules before expanding the grid.
```

The important log entry is often the correction. Recording that the envelope is monotone by definition prevents an attractive plot from becoming circular evidence. Research craft includes noticing when your analysis guarantees the pattern you intended to test.

## 49.5 When the numbers disagree

> **Mental model**
>
> ```text
> discrepancy -> locate first differing boundary -> isolate one cause
>             -> predicted diagnostic outcome -> evidence -> revised claim
> ```
>
> **Model:** A discrepancy is a constrained debugging problem before it is a verdict on a paper.
> **Misconception replaced:** Different numbers mean either the paper is wrong or your work is worthless.
> **Prove it now:** Name the first intermediate value that should agree under the two protocols.

### What actually happens, step by step

First establish comparability. Loss in nats per byte and loss in nats per subword token do not have the same denominator. A score on a validation set used for model selection and a score on an untouched test set have different roles. Before investigating an optimizer, write the units and the population being evaluated.

Then construct the discrepancy table. Separate observed differences from proposed causes. “Learning rate too high” is a hypothesis unless changing it produces the predicted effect under a controlled comparison. Mark severity relative to the claim. Different tokenization is fatal to a raw perplexity match but may be acceptable for a carefully labelled qualitative allocation experiment.

| Quantity or condition | Paper target | Our observation or choice | Likely cause or implication | Severity |
|---|---|---|---|---|
| Loss-compute slope | Kaplan's approximately −0.050 under its protocol | −0.187625 descriptive selected-frontier fit | Different units, short transients, finite repeated data, sparse grid | Fatal to exponent reproduction |
| Optimal allocation | Chinchilla's model/token growth estimates | No validated allocation exponent | No broad set of bracketed equal-compute optima | Fatal to allocation-law claim |
| Dataset regime | Original paper training regime | Paper text plus one book, sampled repeatedly | Narrow domain, repeated exposures, related held-out passages | Material to generalization |
| Numerical recipe | Paper-specific architecture and optimization | Modern lab GPT, one shared optimizer recipe | Architecture and schedule changes | Material; requires ablation |
| Variability | A robust scientific comparison needs uncertainty | One training seed, fixed overlapping evaluation windows | Budget spent on grid coverage | Fatal to significance claims |
| Training exposure | Compare endpoint losses at declared budgets | All four sizes improve with longer horizons | Consistent with useful additional optimization | Supports only the local direction |

The paper facts in this table refer to the fetched sources in §49.4. Its causal explanations are hypotheses. Put the table near your results, not in a disclaimer detached from the claim.

**Framed as a research result:** the question this table answers is which parts of the papers' claims this study could have reproduced at all. The severity column is the measurement: two rows are fatal, so the study rules out any claim to have recovered an exponent or an allocation law, while the last row supports only a local direction. Your own discrepancy rows from the 🔬 block belong in the same table; a point that moves by more than the tolerance when only device and precision change is a "numerical recipe" row with a measured size, not a footnote.

### Bisect the pipeline, not the story

A useful diagnostic order is data, tokenization, initialization, optimization, evaluation. It follows the path by which the result is produced. This is “bisection” in the debugging sense: find the earliest boundary where expected agreement breaks, then narrow that region. It does not require a literal binary search over five items.

For data, compare raw hashes, example counts, filtering rules and split boundaries. Hash equality establishes byte identity, not equal sampling distributions. A sampler can overweight a short source while loading the same files. Our sampler weights sources by the number of valid window starts, which makes its mixture rule explicit.

For tokenization, inspect encoded and decoded examples, special tokens and shifted targets. If an unknown character is silently dropped, sequence alignment changes. If the vocabulary is trained on held-out text, the evaluation protocol changes even without training the model on that text. Our byte encoding avoids those specific issues but still needs boundary checks.

For initialization, compare parameter statistics and one deterministic forward pass before updates. Matching a seed is insufficient if code constructs layers in a different order. Matching distributions is insufficient if a normalization epsilon or residual scale differs. The question is which level of agreement your reproduction requires.

For optimization, inspect one update: the loss reduction, gradient norms, clipping, learning rate, decay groups and changed parameters. Only then inspect a long loss curve. An error in gradient accumulation can make the effective batch or learning rate different while producing a superficially plausible training trajectory.

For evaluation, freeze one checkpoint and compare predictions on the same targets. Sum token losses and target counts explicitly if batches have unequal sizes. Check `eval()` state and masking. If changing the evaluation batch size changes the reported score materially, investigate the scorer before blaming model quality. [Chapter 42](42_evaluation.md) develops these statistical and protocol distinctions.

### A troubleshooting table for the investigator

| Symptom | First useful check | Interpretation to avoid |
|---|---|---|
| Initial loss differs unexpectedly | Vocabulary, initialization and logit scale | “The optimizer is wrong” before an update occurred |
| Training loss improves, validation does not | Splits, overfitting and domain differences | “More compute always helps” |
| Larger models lose to smaller ones | Matched-budget comparisons and learning-rate sensitivity | “Large models are inherently worse” |
| Seed changes reverse the ranking | Repeat paired comparisons and report spread | Choose the seed that restores the story |
| A fit looks excellent | Plot all points; inspect selection and residuals | High $R^2$ proves mechanism or extrapolation |
| A job times out | Preserve incomplete status and last metrics | Treat the partial endpoint as the planned budget |
| CUDA unavailable only in one surface | Compare host/device visibility read-only | Reinstall the driver based on one sandbox error |

Evaluation uncertainty and training uncertainty are not interchangeable. Resampling fixed held-out items asks how sensitive a score is to the observed sample. Retraining asks how sensitive it is to initialization and optimization randomness. Our evaluation windows overlap, so treating every byte or window as independent would be optimistic. A future uncertainty analysis should use meaningful non-overlapping blocks or documents and separately repeat training seeds.

There is also selection uncertainty. We chose the best observed configuration using validation. Reporting the same value as an unbiased estimate of the selected model's future performance would be misleading. Keep a final test set untouched until the selection policy is frozen. This chapter deliberately does not consume that test set to decorate its report with another number.

Ethical reporting is operational. Keep failed directories. State changes to the plan. Distinguish an author self-audit from independent review. Do not imply the original authors made an error merely because your changed experiment behaves differently. Do not call a scale-down a full reproduction in the title and retreat to caveats only in the last paragraph. The scope belongs in the first result sentence.

## 49.6 Package the investigation as public work

> **Mental model**
>
> ```text
> reader's question -> README claim -> result row -> raw run
>                   -> config + sources -> command -> regenerated figure
> ```
>
> **Model:** A research repository is a traceable argument with executable evidence.
> **Misconception replaced:** A polished notebook or screenshot is enough for someone to verify your result.
> **Prove it now:** Ask whether a reader can trace one abstract sentence to an actual result file.

### What actually happens, step by step

Start the README with the narrow claim and the experiment's status. For this project: “A single-seed, byte-level lab-GPT study found lower validation loss with longer training at every tested size, and a smaller model beat a larger one at nearby compute.” Follow immediately with what it does not establish. The first screen should not require readers to infer whether the number is a reproduction, an illustration, or a proposal.

Next give the results table, figure, environment and exact commands. Include enough information to interpret a number before asking someone to run anything. Store machine-readable results alongside prose so a reviewer can check arithmetic without training. Keep raw logs separate from the summary so errors and incomplete attempts remain inspectable.

The [repository skeleton](../code/research/repro_repo_skeleton/README.md) supplies `requirements.txt`, `configs/`, `scripts/`, `results/`, `figures/`, and a license-choice note. It is a scaffold, not a claim that dependencies or redistribution rights disappear when files are copied. Its execution wrapper takes an explicit tutorial root because it reuses the lab GPT. A standalone release must include reviewed dependencies with their notices or document a pinned source checkout.

Pin the environment you actually used. A requirements file captures package versions, but a CUDA-enabled PyTorch build also depends on architecture and wheel availability. Do not instruct a reviewer to install a different build merely because its version string looks similar. This chapter used the existing environment and performed no installs. The skeleton's requirements are an environment record, not a promise that a generic installation command reproduces the Spark setup on every computer.

Record code identity. This copy did not provide a usable Git repository to the shell, so run configs store SHA-256 hashes of the experiment script and imported model/training helpers. Hashes identify content; they do not provide the content to someone who lacks the files. A public release should supply both the source and an immutable revision identifier when available.

Document data separately. The raw Gutenberg file and preprocessing manifest make our local preparation inspectable. The paper text has its own provenance and permissions, independent of the code. Avoid placing your code license over third-party datasets, PDFs or copied source files. **[from docs]** [Choose a License](https://choosealicense.com/) and its [MIT page](https://choosealicense.com/licenses/mit/) describe licensing choices and MIT's notice requirements. The skeleton leaves final ownership and third-party notices unresolved rather than manufacturing permission.

### The short report is part of the result

Read the completed WRITEUP.md (local/historical artifact omitted). It is a short report, not a diary of terminal commands. Its order is question, method, result, interpretation, limitations and next experiment. The figure appears next to the result it supports. Exact commands are linked where needed; they do not replace explanation.

A good discrepancy paragraph does not list every possible weakness. It explains the weaknesses that could change the conclusion. Here, a shared learning rate can disadvantage larger models, repeated data breaks the unlimited-data analogy, and one seed cannot establish a reliable ranking. Those limitations directly constrain the claim. The color of the plot does not.

The public contribution is the inspectable experiment and reasoning. It need not claim novelty. Before posting, a reader should be able to answer: what was attempted, what actually ran, what was measured, and what remains unresolved? A negative or inconclusive result can satisfy all four questions.

For publication channels, follow [Chapter 50](50_producing_public_work.md). A repository plus a short explanation is a reasonable first artifact. A venue submission needs that venue's current instructions and a stronger assessment of contribution. The [ML Reproducibility Challenge](https://reproml.org/) is a **[from docs]** example of a venue concerned with this work; this chapter makes no claim about your eligibility, deadlines or acceptance probability. No repository was published and no message was sent during authoring.

### 🛠 Build: the artefact

Keep in `work/chapters/ch49/`: `data/manifest.json` (its `split_sha256` values should equal those the reference run printed in `runs/49/prepare.log` (local/historical artifact omitted), which tells you the downloaded book is the same bytes; the reference's own `data/` folder is not tracked), `mine/` with all eight runs and `replication.txt`, `results.md` (the filled table, plus a discrepancy row for every point outside tolerance), `log.md`, `abstract.md`, and a README line linking claim to evidence (the [skeleton](../code/research/repro_repo_skeleton/README.md) has a portfolio note). Compare with the author's `runs/49/` (grid, `RESEARCH_LOG.md`, `WRITEUP.md`); compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch49')
rep = (d / 'mine/replication.txt').read_text()  # absent until you run 🔬
jobs = ['s-128-0', 'm-32-0', 'm-128-0', 'xl-128-0', 'm-128-1', 'xl-128-1', 'm-128-2', 'xl-128-2']
runs = {j: json.loads((d / f'mine/{j}/result.json').read_text()) for j in jobs}
assert all(r['status'] == 'complete' for r in runs.values()), 'all eight runs must complete'
res = (d / 'results.md').read_text()
for j in jobs[:4]:
    assert f"{runs[j]['val_loss']:.6f}" in res, f'results.md is missing your {j} loss'
assert 'resolved=' in rep and re.search(r'within|tolerance', res, re.I), 'results.md: say which points met the 0.01 tolerance'
log = (d / 'log.md').read_text()
assert len(re.findall(r'^Prediction:[ \t]*[^_\s]', log, re.M)) >= 2, 'log.md: both predictions, written before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score them'
ab = (d / 'abstract.md').read_text()
assert 120 <= len(ab.split()) <= 180, 'abstract.md should be about 150 words'
assert 'We investigated whether a bounded language modelling experiment' not in ab, 'write your own abstract'
print('Chapter 49 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 49 done-when: PASS`, and another reader can regenerate your table from the saved JSON without a GPU and name every assumption you changed (device, precision, seeds). On a fresh clone it fails at `mine/replication.txt`; it keeps failing until all eight runs completed, your table carries your own seed-0 losses and tolerance verdicts, both predictions are written and scored, and the abstract is yours.

The CPU-only tests exercise window boundaries, deterministic sampling, dominated-point rejection, CLI help, template fields and a real tiny training path. They do not assert that training must improve, which would bake the desired scientific outcome into a software test.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m pytest code/research/test_research_49.py \
  -q -o cache_dir=work/chapters/ch49/pytest-cache --basetemp=work/chapters/ch49/pytest-tmp
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run on the Spark]**

```text
.........                                                                [100%]
9 passed in 2.87s
```

Passing tests supports software behavior under those checks. It does not validate a scaling exponent or generalize the observed model ranking.

## 49.7 Scale the practice, then add one twist

> **Mental model**
>
> ```text
> bounded reproduction -> discrepancy worth explaining -> one ablation
>                      -> revised prediction -> stronger next question
> ```
>
> **Model:** Original work can begin with a controlled explanation of a reproduction's discrepancy.
> **Misconception replaced:** Research starts only after you invent an entirely new architecture.
> **Prove it now:** Propose one change whose two possible outcomes would favor different explanations.

### What actually happens, step by step

Use one reproduction a month as a planning cadence, not a measure of personal worth or a promise about research speed. Finish the reasoning loop before collecting another topic. The first part of the cycle is reading and identifying the claim; the next is feasibility and implementation; then measurement and discrepancy analysis; finally writing and external critique. Uneven difficulty means the calendar may change. The completed artifact and the question it resolves are the useful units of progress.

Increase difficulty along one dimension at a time. You might move from reproducing a loss trend to testing a causal intervention, from one data domain to a held-out domain, or from a local implementation to an upstream system. Increasing model size, changing dataset, rewriting the trainer and adding a new metric simultaneously makes it difficult to explain any change in the result.

A reproduction with a twist adds one justified ablation. An **ablation** removes or changes a component to test its role. The twist should discriminate between explanations, not merely create another result table. In this study, compare the nearby-compute small/medium pair across a modest, declared learning-rate grid and new seeds. If the ranking survives, the allocation observation becomes more credible. If it reverses after tuning, optimization mismatch was central to the original result.

That proposal must account for tuning compute. Giving the large model many trials and the small model one trial changes the comparison. Either equalize search budgets or report them as part of the methods. A claim about the best configuration after tuning differs from a claim about a shared default recipe.

Another possible twist changes data diversity at fixed token presentations. Repeated exposure and new examples are different interventions. If additional unique text helps more than additional passes over the same text, that tells you something about the finite-data regime. It still does not recover a universal scaling law; it motivates a more focused question about data reuse.

Decide what outcome would stop the line of investigation. Perhaps the effect disappears across seeds, the evaluator is too insensitive, or the mechanism requires a scale you cannot access. A written stop condition protects attention as well as compute. Publicly explaining why a proposed claim was not supported is preferable to indefinitely tuning until the original prediction reappears.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* reproduction using this skeleton: **claim**—which reference points you reproduced within `0.01` nats/byte, and whether the allocation contrast and the tie survived; **why**—a ranking is only worth building on if it survives a change of hardware, precision and seed; **evidence**—your `replication.txt` deviations and the three tie gaps with their mean and SD; **caveat**—hardware and precision changed together, three seeds, and the frontier fit stays descriptive. End with the smallest follow-up that could reverse your interpretation.

Whiteboard task: draw the full measurement pipeline from text bytes to validation loss, then derive the stationary-point balance in §49.4 from memory. Mark which quantities were measured, assumed, fitted, or never estimated.

Write a 150-word abstract of your own reproduction in `work/chapters/ch49/abstract.md`: what you reran, the tolerance, which points met it, what the seeds said about the tie, and the hedge. The author's abstract of the original study, in paper voice, models the structure; do not copy it:

> We investigated whether a bounded language modelling experiment exposes a trade-off between model size and training exposure. We trained twelve lab GPT configurations on byte-encoded paper text and a Gutenberg book, using four model sizes and three horizons. Validation windows and the optimizer recipe were fixed across configurations. Longer training reduced validation cross-entropy at every tested size. A smaller model trained longer outperformed a larger model at nearby approximate compute, and the medium model achieved the lowest observed endpoint loss. A descriptive fit to six nondominated observations had a negative log-loss versus log-compute slope. These results support a local allocation trade-off, but do not recover a compute-optimal scaling law. The experiment uses one seed, repeated data, short training, and a shared learning rate. Evaluation reuse and frontier selection limit inference. We propose repeating the nearby-compute comparison across seeds and matched optimization choices before estimating an allocation rule for larger runs.

“Why not fit the full loss surface?” *The grid does not constrain the irreducible floor and exponents reliably; more parameters would create apparent precision.* “What breaks the interpretation?” *A tokenization or split bug, or a ranking reversal after controlled optimization and seed checks.* “Why retain dominated points?” *They show which alternatives were tested and prevent the selected envelope from hiding the experiment's failures.*

**The senior-researcher follow-up** — the question a senior colleague asks after your two minutes: “On the Spark the medium and extra-large models tie at 128 steps; on your CPU the medium wins in every seed. Which result goes in the write-up?” *A good answer refuses to pick one: the ranking is conditional on device and precision, so both go in, labelled. It then separates the two causes it confounded, running the CPU with bfloat16 autocast or the Spark in float32 so that only one factor changes, and asks whether the larger model is more sensitive to bfloat16, a mechanism [Chapter 40](40_numerics_and_mixed_precision.md) gives you the tools to test.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch49/log.md` with the fields of [research_log_template.md](../code/research/research_log_template.md): date, question, both `Prediction:` lines, setup (data hashes from `data/manifest.json`, device, seeds, commands), result (link `mine/replication.txt`), surprise, decision and next. **Score each prediction** on a `Prediction score:` line: for the tolerance prediction, **hit** if your call on "every rerun within `0.01`" matched `replication.txt`, **miss** if not, and **near** if you predicted a tolerance failure but on a different point; for the tie prediction, **hit** if both your sign-consistency call and your resolved/unresolved call were right, **near** if one was, **miss** if neither. The reference study's own directional prediction scores as supported for its seed (all four longer-horizon comparisons improved), and recovery of a paper exponent as untested, not successful. Save the corrected claim alongside the original prediction.

**After scoring yours**, compare with the author's run of the same commands on an x86 laptop **[run here]**:

```text
s-128   cpu_fp32=1.949239 spark_bf16=1.948392 deviation=+0.000847 within_0.01=True
m-32    cpu_fp32=2.287027 spark_bf16=2.287876 deviation=-0.000849 within_0.01=True
m-128   cpu_fp32=1.737052 spark_bf16=1.744580 deviation=-0.007528 within_0.01=True
xl-128  cpu_fp32=1.760011 spark_bf16=1.744641 deviation=+0.015369 within_0.01=False
tie gaps xl-m (seeds 0,1,2): +0.022958 +0.046110 +0.035317
mean=+0.034795 sd=0.011585 resolved=True
```

The allocation contrast held, but the `xl-128` point moved by more than the tolerance and the "tie" became a consistent medium-model win on CPU. The Spark tie was a property of that device and precision at seed 0, not of the models.

Open questions: does bfloat16 penalize the larger model specifically, or does the hardware change matter more ([Chapter 40](40_numerics_and_mixed_precision.md))? Does tuning reverse the ranking ([Chapter 18](18_optimization_deep_dive.md))? Does independent text preserve it ([Chapter 42](42_evaluation.md))? Which broader grid could identify an allocation curve ([Chinchilla](https://arxiv.org/pdf/2203.15556))? The [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) is the companion reading; the original study did not consult it. How much should seed variance decide what you report? See the [Bouthillier explainer](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md).

**Submit for critique.** Render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch49/log.md ABSTRACT=work/chapters/ch49/abstract.md \
  RESULTS=work/chapters/ch49/results.md RAW=work/chapters/ch49/mine/replication.txt \
  > work/chapters/ch49/critique_prompt.txt
```

Record the critique and your evidence-based response in the log. A fluent review is another input to reasoning, not a certificate that the result is true.

## ✅ Check yourself

1. What must “reproduced” specify? *(The claim, measurement protocol, comparison conditions and intended level of agreement: execution, numbers, conclusion or trend.)*
2. Why is the downward observed frontier insufficient evidence of a scaling law? *(It retains successive minima, so monotonicity is built into its construction; inspect actual controlled comparisons and all points.)*
3. What does $D$ count in this experiment? *(Training target presentations, including repeated corpus positions, rather than distinct words or distinct bytes.)*
4. Why not compare our slope with Chinchilla's model-allocation exponent? *(They describe different dependent variables: loss versus compute, and optimal model size versus compute.)*
5. Why do fixed validation windows help without providing a seed confidence interval? *(They control evaluation sampling across configurations but do not measure variation from retraining.)*
6. What is wrong with diagnosing a bad learning rate from a changed initial loss? *(Before an optimizer update, initialization, vocabulary and forward computation must be checked first.)*
7. What can a Spark-only DDP correctness exercise establish? *(Correct behavior under its simulated or CPU-process setup, not a multi-GPU throughput scaling result.)*
8. When is a reproduction ready to write up despite missing the paper's numbers? *(When the attempted claim, actual procedure, complete evidence, discrepancies and limits are traceable, and the report does not imply stronger agreement than observed.)*

## Sources

Accessed 2026-12-08. The check notes are in `runs/review_20261208/aud-47-55/sources_checked_49_51.md`.

**Primary sources**

1. Kaplan et al., "Scaling Laws for Neural Language Models" (2020), <https://arxiv.org/abs/2001.08361>. Eq. 1.3, exponent ≈ 0.050. Used in the 🧠 block, §49.4 and §49.5.
2. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022), <https://arxiv.org/abs/2203.15556> (HTML: <https://arxiv.org/html/2203.15556v1>). Table 2 allocation exponents. Used in the 🧠 block, §49.4 and §49.5.
3. Raff, "A Step Toward Quantifying Independently Reproducible Machine Learning Research" (NeurIPS 2019), <https://arxiv.org/abs/1909.06674>. 255 papers attempted, 162 (63.5%) reproduced. Used in the 🧠 block.
4. Pineau et al., "Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)" (2020), <https://arxiv.org/abs/2003.12206>, and the checklist PDF <https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf>. Used in §49.1.
5. ML Reproducibility Challenge, <https://reproml.org/>. Used in §49.1 and §49.6.
6. Vaswani et al., "Attention Is All You Need" (2017), §5.4, <https://arxiv.org/abs/1706.03762>. Label smoothing 0.1. Used in §49.2.
7. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training" (2020), <https://arxiv.org/abs/2006.15704>. Used in §49.2.
8. Project Gutenberg, ebook 11, *Alice's Adventures in Wonderland*, <https://www.gutenberg.org/ebooks/11>. Used in §49.4.
9. Choose a License (GitHub), MIT License page, <https://choosealicense.com/licenses/mit/>. Used in §49.6.
10. The method papers listed in §49.2 (LoRA, speculative decoding, FlashAttention, Xiong et al., GRPO, DPO, GPTQ, induction heads), linked there by arXiv identifier. This audit confirmed that the links resolve; it did not re-read their claims.

**Secondary sources to expand with**

- Henderson et al., "Deep Reinforcement Learning that Matters" (2018): how seeds and implementation details move reported results.
- Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (2021): which sources of variation a comparison must sample.
- Gundersen and Kjensmo, "State of the Art: Reproducibility in Artificial Intelligence" (AAAI 2018): a taxonomy of what "reproducible" can mean.

**Unverified claims**

- The method-paper claims behind the ten project rows of §49.2 were not re-read in this audit.

Previous: [Chapter 48: Research taste: finding questions worth answering ←](48_research_taste.md)

Next: [Chapter 50: Producing public work: repos, write-ups, posts, talks →](50_producing_public_work.md)
