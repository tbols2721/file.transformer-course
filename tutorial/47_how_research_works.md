# Chapter 47: How research actually works: an experiment, end to end

> **Level:** 301–401. Part VI: Becoming a researcher. Assumes Chapters 19, 22, 36 and 37: you can train a model and preserve a run.
> **Goal:** Turn a curiosity into a falsifiable experiment, an auditable result, a bounded claim and a reviewable public write-up. Explain every decision between those endpoints.
> **Code:** [ch47_experiment.py](../code/research/ch47_experiment.py), [ch47_followup.py](../code/research/ch47_followup.py), [ch47_numbers.py](../code/research/ch47_numbers.py), [test_research_47.py](../code/research/test_research_47.py); templates in [code/research/](../code/research/). · notebook: [notebooks/nb47_how_research_works.ipynb](../notebooks/nb47_how_research_works.ipynb)

---

A training run produces weights. A research experiment produces evidence that changes a decision. The difference is not model size. It is whether someone can reconstruct what you asked, what could have contradicted you, what you measured and why your conclusion follows.

Our entire case study starts with “could this little GPT learn faster?” We narrow that to a learning-rate comparison, run it locally, keep the inconvenient seed, revise the claim and prepare the result for sharing. Every measurement below is **[run here]**, on the x86 workstation using CPU and `.venv/bin/python`. No Spark job was needed. **[expected]** identifies reader actions or unexecuted extensions; **[from docs]** identifies cited external evidence. The finished result note (local/historical artifact omitted) and thread draft (local/historical artifact omitted) are saved locally. They are **not posted externally**: no destination was supplied, and a local file is not a public URL. Section 47.8 takes the release through that explicit boundary.

### 🧠 Think: the question behind this chapter

How many training seeds does it take before a hyperparameter comparison means anything? This is a live question. [Melis et al. (2018)](../paper/explainers/melis_language_model_evaluation_1707.05589.md) found that a well-tuned older LSTM beat newer architectures, so published rankings had partly measured tuning effort; [Bouthillier et al. (2021)](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) showed that seed, data order and search luck routinely reorder two methods. Labs still choose recipes from two- or three-seed screens. Our case study is one such screen: does raising this lab GPT's peak learning rate from `0.001` to `0.003` help within 120 updates? The registered practical threshold is an improvement of at least `0.05` nats/character ([Chapter 16](16_probability_and_information_theory.md)'s cross-entropy unit) in **each** seed, a chosen threshold, not a law. Chapter 64 already showed you the two primary seeds, so you forecast seeds `7` and `8`, which nobody in this book has run.

Prediction: ____ (write it in your log before continuing). Write (a) your probability that `0.003` beats `0.001` by at least `0.05` nats/character in **both** seeds 7 and 8; (b) your predicted mean paired improvement over them, with a range; (c) the outcome that would make you abandon the inherited rate.

## 47.1 The research loop: a chain of accountable transformations

> **Mental model**
>
> ```text
> curiosity → question → hypothesis → prediction → experiment
>                ↑                                    ↓
>             review ← write-up ← claim ← analysis ← records
>                └──────── revise or stop ─────────────┘
> ```
>
> **Model:** Research turns uncertainty into a claim through records that another person can challenge.
> **Misconception replaced:** A good curve is already a discovery.
> **Do now:** Point to the file that contains your prediction before any result exists.

**What actually happens, step by step.** First describe an uncertainty. Next separate the question from a proposed explanation. A hypothesis is that explanation; a prediction is an observable consequence under stated conditions. Design the comparison so different outcomes imply different decisions. Execute it while preserving provenance: the information tying an output to its inputs and procedure. Analyze the observations, write the narrowest useful claim, and ask someone to try to break the argument. Review may return you to the metric definition rather than to more training.

Our question list is a real intermediate artefact, saved in the experiment pitch (local/historical artifact omitted):

| Candidate question | Why keep or defer it? |
|---|---|
| Can the tiny GPT learn faster? | Too vague until “faster” names a budget and endpoint. |
| Does peak LR change final validation loss at fixed updates? | Kept: cheap, measurable, and directly actionable. |
| Does the larger LR improve general language modeling? | Deferred: one paper's text cannot answer that. |
| Does label smoothing improve generated prose? | Deferred: different intervention and an undefined quality measure. |
| Is the inherited LR globally optimal? | Deferred: our grid cannot establish a global optimum. |

The pitch is short enough to argue about before spending compute: “Compare three peak learning rates for the same lab GPT after the same number of updates. Pair initialization and training batches by seed. If the higher LR reliably clears a practical loss threshold, test it on fresh seeds; otherwise retain the inherited recipe for this exercise. Publish the entire table, including failures of the prediction.” This pitch promises a decision, not novelty. The editable entry point is [ch47_experiment_template.md](../code/research/ch47_experiment_template.md).

Trace the same logical loop through two library papers. These traces reconstruct the arguments from the papers; they are not invented histories of what the authors privately believed.

| Loop stage | FlashAttention | Chinchilla |
|---|---|---|
| Question | Can exact attention run faster by reducing memory traffic? | How should fixed training compute be split between parameters and tokens? |
| Hypothesis | Moving large attention intermediates is a consequential bottleneck. | Some large models receive too few tokens for their compute allocation. |
| Prediction | Tiling and recomputation reduce traffic and improve relevant timings. | A smaller, longer-trained model can outperform a larger, shorter-trained one at comparable compute. |
| Experiment | Numerical, kernel and end-to-end comparisons. | Scaling fits and a large-model comparison informed by them. |
| Analysis | Separate exactness, memory movement and wall-clock behavior. | Compare allocation predictions with observed loss and downstream performance. |
| Claim boundary | Target algorithms, shapes and hardware. | Studied data, recipes and training-compute objective. |
| Write-up | Algorithm and IO argument alongside measured timings. | Allocation argument alongside fitted and measured results. |
| Review question we bring | Does the timing comparison isolate the proposed resource advantage? | Does the allocation prediction transfer beyond the fitted regime? |

**[from docs]** See the [FlashAttention record](https://arxiv.org/abs/2205.14135) and [explainer](../paper/explainers/dao_flashattention_2205.14135.md), and the [Chinchilla record](https://arxiv.org/abs/2203.15556) and [explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md). Neither establishes that our CPU learning-rate change should work.

The transferable craft is matching evidence to explanation: less memory traffic need not mean a faster job, a smaller model winning need not mean size hurts, and one higher-LR win is not a recipe. In a meeting, ask “which arrow is currently weakest?”: more seeds on the wrong endpoint tighten an answer to the wrong question; missing run identities call for better recording; an unscoped result calls for a better claim.

## 47.2 A paper is an argument with a navigation system

> **Mental model**
>
> ```text
> abstract: promise → introduction: reason → method: intervention
>                → results: evidence → limitations: boundary
> reader: claim ─────────────── evidence ─────────────── gap
> ```
>
> **Model:** Read to reconstruct and inspect an argument, then spend detail where your decision depends on it.
> **Misconception replaced:** Understanding means reading every sentence equally slowly.
> **Do now:** Attach one claim to one table and one limitation before taking more notes.

**What actually happens, step by step.** Locate the promise. Find the exact experiment supporting it. Follow that experiment backward into method details. Ask whether another explanation survives. Then decide whether understanding the proof or rebuilding the code would change your next action. Reading is complete for a purpose; it is not complete for all possible purposes.

| Paper component | Job it should perform | Question you bring |
|---|---|---|
| Title and abstract | State problem, approach and main result. | What claim am I being invited to believe? |
| Introduction | Explain why this uncertainty matters. | What decision changes if the claim is true? |
| Related work | Locate the difference from existing ideas. | What is genuinely different in the comparison? |
| Method | Specify the intervention and assumptions. | Could I reconstruct what was changed? |
| Theory | Establish a conditional mathematical statement. | What assumptions make this conclusion valid? |
| Experimental setup | Define measurement and comparison conditions. | Are data, compute and selection comparable? |
| Results and ablations | Supply evidence and isolate contributions. | Which row could have contradicted the story? |
| Limitations and appendix | Bound conclusions and expose details. | What must I not transfer to my setting? |

**[from docs]** The three-pass idea in [How to Read a Paper](https://cs.uwaterloo.ca/~brecht/courses/854-http-video-2012/readings/keshav-paper-reading.pdf) progresses from overview to careful reading to reconstruction. Our **15/60/180-minute budgets are teaching allocations (my estimate)**, not promised mastery times or quotations of that paper's schedule. Use three different outputs: a relevance decision, an evidence map, and a reconstruction with unresolved assumptions.

The research-craft shelf: [paper/explainers/_index_09.md](../paper/explainers/_index_09.md).

We applied the navigation pass to the actual [Attention Is All You Need PDF](https://arxiv.org/pdf/1706.03762). **[run here]**:

```bash
pdftotext -layout paper/attention_is_all_you_need_1706.03762.pdf work/chapters/ch47/attention_layout.txt
rg -n 'Label Smoothing|warmup_steps =|Transformer \(big\)' work/chapters/ch47/attention_layout.txt
```

The extracted file is saved here (local/historical artifact omitted). Selected exact lines, with whitespace shortened for readability:

```text
warmup_steps = 4000.
Transformer (big)                          28.4       41.8               2.3 · 1019
Label Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36]. This
```

In the overview pass, read the abstract, section headings, architecture figure and result-table captions. Our note: the paper proposes an attention-based sequence-to-sequence architecture; the central empirical evidence is translation performance with reported training cost (§6.1, Table 2). Decision: relevant to the tutorial's architecture and optimization history. Do not turn the title into a universal assertion that attention alone explains all learning behavior.

In the evidence-map pass, follow one result to its conditions. Table 2 reports test results, while Table 3 studies architectural variations on a development set (§6.2). Those rows cannot be swapped merely because both contain BLEU. Section 5.3 specifies the schedule, and §5.4 describes regularization. The paper says label smoothing hurts perplexity while improving accuracy and BLEU (§5.4). That observation is exactly why a proposed smoothing experiment needs a declared target metric: “helps” can reverse when the metric changes.

In the reconstruction pass, derive the schedule in §5.3 and cross-check masks and dimensions against [Chapter 7](07_transformer_architecture.md). We extracted and inspected these passages; we did **not** reproduce the translation results. A plan for a deep pass is not evidence that you completed it.

An extracted PDF is searchable, not infallible: superscripts flatten and table columns drift, so inspect the PDF when layout determines meaning. Preserve known discrepancies, such as §6.1's English–French prose versus Table 2 ([Chapter 21](21_the_annotated_paper.md)), rather than choosing the convenient version.

The critical-reading template is [paper_reading_template.md](../code/research/paper_reading_template.md). We filled it for FlashAttention in paper_reading_filled.md (local/historical artifact omitted), using the explainer and local PDF. Its core extraction is:

| Item | Filled reading note |
|---|---|
| Claim | Tiled exact attention can reduce HBM traffic and accelerate studied workloads. |
| Mechanism | Keep running row statistics; consume tiles; recompute intermediates in backward. |
| Evidence | Figure 1, Algorithm 1, §3 IO analysis and Tables 1–2. |
| Alternative explanation to inspect | Broader implementation differences can contribute to end-to-end timing gaps. |
| Gap relevant here | Those GPU measurements do not determine short-context CPU performance. |
| Verification limit | No independent GPU reproduction or complete lower-bound proof audit. |

**[from docs]** These locators refer to the [FlashAttention paper](https://arxiv.org/abs/2205.14135). Our alternative-explanation note is a reading question, not an allegation; check whether the appendix already answers an objection before publishing it.

The gap is not simply “something the paper did not do.” Every paper omits almost everything. A useful gap connects an untested assumption to your decision. For us, transferring GPU speedups to CPU would change an engineering choice, so hardware is a relevant gap. Asking FlashAttention to settle our learning-rate choice would be an irrelevant demand.

## 47.3 Hypotheses that can lose

> **Mental model**
>
> ```text
> explanation → predicted measurement → frozen decision threshold
>                                          ↓
>                         supports / contradicts / cannot decide
> ```
>
> **Model:** A useful hypothesis exposes itself to an observation you would accept as unfavorable.
> **Misconception replaced:** A flexible explanation becomes stronger when it fits every possible result.
> **Do now:** Finish “I would change my mind if …” without using “unless.”

**What actually happens, step by step.** Specify the intervention and comparison. Choose an endpoint and units. Say what population the claim concerns. Select a practical threshold before seeing the contrast. Record the design and possible decisions. Only then execute. This is a local pre-registration: a dated commitment to yourself. It improves discipline but is not independent proof that nobody saw earlier results.

Our pre-registration (local/historical artifact omitted) preceded the pilot and sweep. The mechanism conjecture was that larger updates might yield more progress within a short budget. The operational hypothesis was narrower: changing peak LR from `0.001` to `0.003` would reduce final validation negative log-likelihood, or **NLL**, by at least `0.05` nats/character in both primary seeds. NLL averages the negative natural logarithm of the probability assigned to the correct next character. Lower means better predictive probability on the specified targets.

Write the comparison explicitly:

$$d_s=L_{s,0.001}-L_{s,0.003}.$$

A positive $d_s$ favors the larger LR. Our prediction was $d_0\geq0.05$ and $d_1\geq0.05$. Choosing this conjunction makes the prediction easy to score. It does **not** make passing it a statistical guarantee about future seeds. Its job is to prevent us from declaring success after quietly changing the standard.

| Unfalsifiable or underspecified wording | Testable replacement for a particular study |
|---|---|
| Larger learning rates unlock better representations. | At the frozen budget, the paired final NLL improvement clears the declared threshold. |
| This optimizer is more robust. | Across the registered conditions, report nonfinite failures and the spread of final losses. |
| More data helps intelligence. | Under fixed preprocessing and training compute, the declared held-out metric improves. |
| The model understands syntax. | On specified controlled minimal pairs, its preference exceeds the declared baseline. |

The replacements still need actual thresholds and sample plans. They are sentence patterns, not completed designs. The file template forces you to fill those holes. “We can always tune it more” cannot rescue a failed fixed-budget claim; it proposes a different tuning-budget experiment.

A practical threshold answers “would I act on an effect this small?” A statistical threshold addresses a probability calculation under assumptions. They are different. **[run here, illustrative arithmetic]** `ch47_numbers.py` computes `exp(-0.05) = 0.951229`: reducing NLL by that amount multiplies perplexity by that ratio. This translates the scale without making it a universal useful gain. The cost of adopting a change and the relevance of the evaluation still matter.

“What would change my mind?” was: if either primary paired difference misses the threshold, abandon the claim of a consistent practical improvement in this screen. Nonfinite training would additionally stop the affected run. We did not promise to reject every use of the larger LR. Separate rejection of a stated prediction from rejection of an entire research direction.

If you discover a design bug after starting, amend the record: what you had already seen, what changed and why. A corrected experiment can be good research; a correction disguised as the original design damages the evidence trail.

## 47.4 Design the comparison before writing the launch command

> **Mental model**
>
> ```text
> same data + model + budget + paired randomness
>                     ├── control LR ─── measured loss
>                     └── changed LR ─── measured loss
>                       difference attributable within this setup
> ```
>
> **Model:** A control makes the counterfactual concrete: what happens when the proposed change is absent?
> **Misconception replaced:** Two runs with different scores automatically isolate the named intervention.
> **Do now:** Circle every setting that differs between your two configurations.

**What actually happens, step by step.** Fix the scientific question, then choose what resources should match. List the intervention and all known alternative causes of a difference. Select baselines with distinct roles. Define repetitions, failure handling and the endpoint. Pilot the machinery. Check the saved configurations against the design before reading a winner.

Our executed design table is also preserved in pitch.md (local/historical artifact omitted). These are configured choices, not recommended universal hyperparameters.

| Design item | Frozen choice | Why it matters |
|---|---|---|
| Model | Lab GPT: width 128, 6 layers, 4 query heads, 2 KV heads, FF width 352 | The same 1.1M-class implementation as the capstone small shape. |
| Measured size | 1,120,896 parameters, vocabulary 104 | Tied output/embedding weights counted once. |
| Data | Existing paper text; whitespace collapsed; contiguous 90/10 split | Fixed bytes and preprocessing across cells. |
| Intervention | Peak LR: `0.0003`, `0.001`, `0.003` | One intended change. |
| Budget | 120 updates; batch 16; context 64 | Equal prediction opportunities and model arithmetic. |
| Schedule | 12-step warmup, cosine decay toward peak/10 | Schedule shape fixed; LR scale changes. |
| Optimizer | AdamW, betas 0.9/0.95, decay 0.1, norm clip 1 | Imported lab parameter grouping. |
| Precision/device | float32 CPU, four threads | No silent hardware or precision substitution. |
| Repetition | Seeds 0 and 1; initialization and batch stream paired across LRs | Reduce irrelevant within-pair differences. |
| Primary endpoint | Final NLL on fixed non-overlapping validation windows | No best-checkpoint selection. |
| Stop | Nonfinite loss/gradient, wall timeout or CPU limit | Preserve incomplete runs; never count them as successful. |

**[run here]** Normalization produced `39,652` characters: `35,686` training and `3,966` validation. Evaluation scored `3,904` targets, excluding the incomplete tail. The alphabet is constructed from the whole text, so held-out character identities are visible; held-out sequences do not enter training batches. This is a declared **transductive alphabet choice**, not a pristine unknown-vocabulary test. The validation tail is largely references and later paper material, creating a distribution difference. We retain that limitation rather than describing it as general prose evaluation.

Three baselines serve three questions. The **trivial baseline** asks whether the machinery beats a cheap non-neural alternative. We use training character frequencies with additive smoothing; it ignores context. An untrained GPT also exposes initialization and metric failures. The **strong-known baseline** asks whether the proposal improves a credible inherited recipe. Here that is the lab's `0.001` peak, with the explicit caveat that it is not a thoroughly tuned optimum. The **your-method-ablated baseline** removes the proposed ingredient. Since our only ingredient is raising the peak, reverting to `0.001` supplies both the inherited and ablated roles. These are three logical roles, not an obligation to invent three distinct architectures.

An **ablation** removes or changes a component to test its contribution. For a multi-component proposal, compare the full method with individual components removed, while preserving other conditions. An ablation can reveal necessity within a recipe without proving a universal causal mechanism. Removing warmup while changing peak LR and update count would entangle several changes. The resulting run might be useful engineering exploration, but its label should say so.

A **confounder** is an alternative cause entangled with the intervention. Data ordering, tokenization, precision, checkpoint selection and tuning opportunity can all manufacture advantages. Pairing seeds helps here because each LR receives the same initialized weights and training batch stream for a given seed. Evaluation uses fixed windows and consumes no training RNG. A seed is not magic: if two code paths consume randomness differently, the same integer need not imply the same examples.

The formal comparison axis is training compute, approximated using [Chapter 22.5](22_scaling_and_systems.md). With parameter count $N$, processed tokens $D$, layers $L$, context $T$ and width $d$, our accounting uses

$$C\approx D(6N+12LTd).$$

**[run here, accounting estimate]** Each primary run processed `122,880` training tokens, giving `898,891,776,000` approximate training FLOPs. This is a model-based estimate calculated from executed settings, not a hardware counter. It excludes evaluation, optimizer details and process startup. Same architecture and tokens make this a reasonable comparison; equal wall time on a shared CPU would instead entangle scheduling noise. Doubling tokens at fixed model size roughly doubles the $6ND$ term; [ch47_numbers.py](../code/research/ch47_numbers.py) reproduces that illustrative ratio.

Tuning budget is another resource: the best of many candidates against an untuned rival answers “what did my search find?”, not “which method is better?” Record every candidate. Our grid and endpoint were fixed in advance and no final test set exists, so the result is a **screen**, not an unbiased estimate of a chosen procedure.

Climb a cheap-experiment ladder with a gate per rung: inspect tensors and metric code in minutes, repeat a promising comparison with stronger controls before spending hours, confirm on other data before spending days. Our pilot gate was finite outputs and complete artefacts; our screen gate was the prewritten paired threshold. A failed gate blocks promotion to bigger hardware, and a stopping rule blocks “just another seed until it works”. A timeout leaves an incomplete trial; a failed prediction leaves a completed negative result. You may change the project after either, provided the next protocol says what was learned and does not rewrite the earlier one.

## 47.5 The research log: preserve the decision, not just the terminal

> **Mental model**
>
> ```text
> before: question + prediction + setup
>                 ↓ run identity + raw records
> after: result + interpretation + decision + next
> ```
>
> **Model:** A log preserves why a measurement was made and what it changed.
> **Misconception replaced:** A metrics dashboard can reconstruct your reasoning afterward.
> **Do now:** Write the decision this run can change before pressing Enter.

**What actually happens, step by step.** Create a dated entry. Link the frozen setup. Start the process and record its identity. Preserve outputs as they arrive. Add interpretation only after the planned comparison is available. Record whether the result met the prediction and whether to continue, revise or stop. A timestamped automatic event is useful provenance; it is not a substitute for a human interpretation.

The shared [research_log_template.md](../code/research/research_log_template.md) includes date, question, prediction, setup, result, interpretation, surprise, decision and next. It also has a protocol-amendment field. The actual log (local/historical artifact omitted) links the pilot, all primary cells and the separately declared replication. events.jsonl (local/historical artifact omitted) records starts and finishes during the primary sweep. The interpretation below was added after reading the complete table; it is not presented as a contemporaneous thought after every optimizer update.

Our runner adapts the **Chapter 36.5 LR-grid pattern**, importing the lab GPT, batch sampler, schedule and optimizer, but not `nvidia.sweep` unchanged (that fixes a smaller model and writes to `runs/36`); see [Chapter 36.1](36_experiments_one_gpu_to_many.md) and [Chapter 37](37_capstone_training_runs.md).

| Preserved artefact | What a future reader can check |
|---|---|
| `config.json`, `env.json` | Settings, vocabulary, data/code hashes, Git state, interpreter and CPU environment. |
| `metrics.jsonl` | Every update's training loss, LR and pre-clipping gradient norm; scheduled validation observations. |
| `raw.json`, `window_losses.json` | Actual prediction examples and loss variation within the fixed evaluation. |
| `last.pt` | Final weights, optimizer, RNG states, step and configuration. |
| `done.json` | Completion and final metrics; absence does not imply a valid completed trial. |
| `events.jsonl`, stdout files | Launch/result ordering and diagnostic output. |

`seconds` is wall time for training, evaluation and checkpointing; `cpu_seconds` counts process CPU work across four threads. Neither is a hardware speed claim. The checkpoint holds restart ingredients, but the runner offers no resume, and existing trial directories cause an error: rerun into a fresh directory and keep the old one.

### 🔬 Do: an experiment, end to end

**Research move: a replication with a stated tolerance, then an out-of-sample test of a registered prediction.** Part A regenerates the reference screen; if you cannot, none of your comparisons with this chapter's numbers mean anything. Part B tests the registered prediction on seeds `7` and `8`, whose outcome nobody knows yet.

**Hypothesis.** `0.003` beats `0.001` by at least `0.05` nats/character in each seed. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch47/log.md` as a `Prediction:` line before running. **Design.** §47.4's table; the filled registration (local/historical artifact omitted) shows the form for your copy of the [template](../code/research/ch47_experiment_template.md). Fresh seeds change only the seed.

**Run it** **[run here]** (CPU; about 45 s for the sweep and 30 s for the fresh seeds on an x86 laptop). Your output goes to `work/chapters/ch47/mine/`; the reference under `runs/47/` came from the same commands, and the script refuses existing directories. `--figure` names your copy of the figure; without it `analyze` saves `lr_screen.png` inside `--out`. The chapter's own figure changes only if you pass `tutorial/figures/47_lr_screen.png`.

```bash
mkdir -p work/chapters/ch47/mine
OMP_NUM_THREADS=4 timeout 180 .venv/bin/python code/research/ch47_experiment.py train --out work/chapters/ch47/mine/pilot --seed 99 --steps 12
OMP_NUM_THREADS=4 timeout 1080 .venv/bin/python code/research/ch47_experiment.py sweep --out work/chapters/ch47/mine/sweep
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/ch47-mpl .venv/bin/python code/research/ch47_experiment.py analyze \
  --out work/chapters/ch47/mine/sweep --figure work/chapters/ch47/mine/lr_screen.png
# Part B: two fresh seeds, both rates (four runs)
for s in 7 8; do for lr in 0.001 0.003; do
  OMP_NUM_THREADS=4 timeout 180 .venv/bin/python code/research/ch47_experiment.py train \
    --out work/chapters/ch47/mine/fresh/lr$lr-s$s --seed $s --lr $lr > /dev/null
done; done
.venv/bin/python - <<'EOF' | tee work/chapters/ch47/mine/fresh.txt
import json, pathlib
d = pathlib.Path('work/chapters/ch47/mine/fresh')
for s in (7, 8):
    a, b = (json.loads((d / f'lr{lr}-s{s}/done.json').read_text())['final_val'] for lr in ('0.001', '0.003'))
    print(f'seed={s} lr0.001={a:.6f} lr0.003={b:.6f} improvement={a - b:+.6f} clears_0.05={a - b >= 0.05}')
EOF
```

The pilot is excluded from comparisons. **[run here]** It counted `1,120,896` parameters and returned finite NLL `3.667753` in `3.910184` CPU seconds; the six primary trials took `128.23` CPU seconds in total.

Reference output **[run here]**, rounded by the analysis script:

```text
lr       seed final_val initial_val unigram_val seconds cpu_seconds
0.0003      0 3.004109 4.655224 3.482840 5.11 21.85
0.001       0 2.719324 4.655224 3.482840 5.14 21.95
0.003       0 2.661727 4.655224 3.482840 5.02 21.43
0.0003      1 3.006916 4.731940 3.482840 5.16 21.97
0.001       1 2.706120 4.731940 3.482840 4.80 20.52
0.003       1 2.913595 4.731940 3.482840 4.79 20.50
```

**[run here]** Repeated from a fresh clone on an x86 laptop, the sweep reproduced all six `final_val` values to every printed digit (43 s wall). The fresh-seed results are not printed here; 📓 shows the author's after you score yours.

**Metric:** final validation NLL (nats/character) and the paired improvement `loss(0.001) − loss(0.003)` per seed. **Error bar / variance source:** the training seed (initialization and batch stream together, paired across rates); two seeds give a range, not an interval, and Chapter 64's seeds 4–6 are your prior on the spread. **What would change your mind:** in Part A, any cell more than `1e-4` nats/character from the reference means your environment differs (compare `env.json`), so your table governs and you report the deviation. In Part B, both fresh seeds clearing `0.05` supports the claim on new seeds and argues for a larger, prospectively fixed seed count (it cannot rescue the failed primary prediction); either missing keeps “consistently at least `0.05` better” rejected. **What this does not show:** other corpora, budgets or model sizes, a success rate from two seeds, or a test pooled across seeds 0–8, since pooling after seeing runs is exploratory.

Fill this table in `work/chapters/ch47/results.md` from `analysis.txt` and `fresh.txt`:

| Run set | Seed | 0.001 final_val | 0.003 final_val | Improvement | Clears 0.05? | Max deviation from reference |
|---|---:|---:|---:|---:|---|---|
| registered | 0, 1 | | | | | |
| fresh | 7, 8 | | | | | n/a |

The author's research_log.md (local/historical artifact omitted) is the model for yours: frozen threshold before running, every cell, the failed prediction stated as failed, and a "next" that is one cheap discriminating action. Its "seed-dependent" describes the contrast; because the seed changes initialization and batches together, it does not say which caused it.

## 47.6 Analysis: look at what the model did before naming the effect

> **Mental model**
>
> ```text
> raw predictions → per-window losses → all seed pairs → one figure
>       ↓                   ↓                ↓
> metric validity      data composition    effect and uncertainty
> ```
>
> **Model:** A summary metric compresses observations; analysis checks what that compression hides.
> **Misconception replaced:** More decimal places mean stronger evidence.
> **Do now:** Read a saved target/prediction pair and explain exactly what was scored.

**What actually happens, step by step.** Inspect raw examples for alignment and plausible behavior. Check whether the metric averages the intended units. Display every registered run, compute paired differences and investigate surprises. Only then choose the figure and claim. A plotting library cannot choose the correct inference unit for you.

From the seed-0, LR-0.003 raw output (local/historical artifact omitted), **[run here]**:

```text
context:  Szlam, Jason Weston, and Rob Fergus. End-to-end memory networks
target:  Szlam, Jason Weston, and Rob Fergus. End-to-end memory networks.
teacher_forced_argmax: t  ele [en f terti d and aedltor er  In eto trt tonede te  orme
loss: 2.7408008575439453
```

The context begins with a leading space. The target is the input shifted by one character; the displayed output is the most probable next character at **each position given the real preceding characters**. It is not an autoregressive continuation. Calling it generated prose would misdescribe the measurement. The model assigns better probabilities than the unigram while still making many incorrect top choices. A lower cross-entropy need not make a short argmax string readable.

Raw inspection also reveals bibliography-like evaluation material. That should narrow the claim's scope, not trigger quiet removal of hard windows; categories created after seeing results are exploratory.

Our one figure answers one question: how does final validation NLL vary across registered learning rates and seeds at the same update budget?

Final validation NLL across three peak learning rates, with paired seed lines and mean plus or minus sample standard deviation. (not included in public edition)

**[run here]** Black points are means and bars are **sample standard deviations across two training seeds**. The connecting lines expose the pairing; they do not imply measured values between grid points. These bars are neither confidence intervals nor uncertainty over corpora. The larger-LR spread matters visually because the improvement reverses sign across the primary seeds. The analysis output (local/historical artifact omitted) is the figure's numerical source:

```text
lr=0.0003 mean=3.005512 sample_sd=0.001984
lr=0.001 mean=2.712722 sample_sd=0.009337
lr=0.003 mean=2.787661 sample_sd=0.178097
paired improvement 0.003 vs 0.001: mean=-0.074939 sd=0.187434 differences=0.057597,-0.207475
```

**Framed as a research result:** the question was whether a two-seed screen can pick a learning rate at this budget. The answering measurement is the paired-improvement line, not the means: one seed clears `0.05`, the other reverses by four times that. This rules out the registered claim and rules out reading the `0.003` mean as "slightly worse", since the mean of two disagreeing pairs describes neither. It does not show that `0.003` is worse; it is the Melis and Bouthillier finding in miniature, on your machine.

For observations $x_s$, the sample mean is $\bar x=\sum_s x_s/S$ and sample standard deviation is $s_x=\sqrt{\sum_s(x_s-\bar x)^2/(S-1)}$. Apply this to paired differences when your question concerns a paired improvement. **[run here, invented arithmetic example]** losses `3.0` and `2.8` have mean `2.9` and sample SD `0.141421`; [ch47_numbers.py](../code/research/ch47_numbers.py) computes them. That spread describes these observations, not the probability that a new corpus favors either method.

An **effect size** states how much the measured quantity changes, with units. A **p-value** is a tail probability under a specified null model and sampling procedure; it is not the probability that your hypothesis is true. This screen reports effects and individual pairs, without a significance test. Treating thousands of correlated character losses as thousands of independent model-training replications would create false precision. The experimental unit for seed variation is a training run; the unit for corpus generalization might instead be an independently sampled document or dataset.

[Chapter 36.1](36_experiments_one_gpu_to_many.md) introduced seed spread; [Chapter 42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) adds standard errors, bootstrap intervals and the choice of resampling unit. Decide first whether you are sampling seeds, documents or both; no statistic repairs a wrongly chosen unit.

**Simpson's paradox** is an aggregate comparison reversing the direction seen within groups because group weights differ. Here is an invented evaluation example, calculated by `ch47_numbers.py`, not measured on our GPT:

| Method | Easy examples correct | Hard examples correct | Pooled accuracy |
|---|---:|---:|---:|
| A | 81/90 = 90% | 2/10 = 20% | 83% |
| B | 19/20 = 95% | 24/80 = 30% | 43% |

B is better in each group but appears worse overall because it was evaluated on more hard examples. With equal group weights, the calculated accuracies are `55.0%` and `62.5%`. The remedy is not automatically “average groups equally.” Choose weights matching the intended population and apply them consistently. In ML, filtering failed generations, changing prompt mixtures or silently omitting unsupported examples can change the population and create selection effects.

Selection also happens across experiments. Choosing the lowest loss among many candidates uses validation noise as part of selection. Reporting only the best seed or most flattering checkpoint makes the number optimistic for the selected procedure. Our fixed endpoint avoids one selection opportunity, but choosing a recipe using this validation set still requires a later untouched evaluation for a stronger performance claim.

When is a result “real”? Start by separating three meanings: reproducible from saved records, repeatable under fresh training randomness, and transferable to new data. We satisfied the first by regenerating the table and figure. We then declared a separate follow-up (local/historical artifact omitted), after seeing the primary results, and ran fresh seeds on the same corpus:

```bash
OMP_NUM_THREADS=4 timeout 720 .venv/bin/python code/research/ch47_followup.py --out work/chapters/ch47/replication
```

**[run here]**, from replication.stdout.txt (local/historical artifact omitted):

```text
lr=0.001 seed=2 final_val=2.697169 cpu_seconds=18.24
lr=0.003 seed=2 final_val=2.691436 cpu_seconds=18.23
lr=0.001 seed=3 final_val=2.701999 cpu_seconds=18.49
lr=0.003 seed=3 final_val=2.677567 cpu_seconds=21.48
seed=2 improvement=0.005733
seed=3 improvement=0.024432
```

Both fresh pairs favor the larger LR, but neither reaches the original practical threshold. This complicates a simplistic “larger LR is worse” story while leaving the failed primary prediction intact. We do not merge the follow-up into a retroactively registered four-seed test. No new-data replication was run. **[expected]** A stronger study would fix a separate corpus split and confirmation budget, then evaluate whether the local recipe decision transfers.

**Framed as a research result:** the follow-up asks whether the reversal is a property of seed 1 alone. Two more favourable pairs make "the larger rate is generally worse" untenable; their small size makes "consistently much better" untenable too. What remains is a seed spread large relative to the effect, the quantity a seed count must be planned from.

## 47.7 Negative results: stop the claim before it consumes the project

> **Mental model**
>
> ```text
> prediction fails → check validity → identify unresolved alternative
>                                      ├── decisive cheap test → revise
>                                      └── low decision value → archive/stop
> ```
>
> **Model:** A negative result closes or narrows a decision when the experiment was capable of testing it.
> **Misconception replaced:** A project earns more compute because it has already consumed effort.
> **Do now:** Write the condition under which you would archive this project today.

**What actually happens, step by step.** Confirm that failure is scientific rather than infrastructural. Check metric alignment, controls and completion. State exactly which prediction failed. Identify the cheapest observation that could distinguish a bug from a real limitation. If no worthwhile decision depends on that distinction, archive the result and stop.

Our result is negative relative to a prospective practical prediction. It is not a null result in the sense of “nothing happened”: the primary seed effects differ substantially. It is also not evidence of numerical divergence; all completed trials remained finite. The training logs do not support relabeling the unfavorable seed as a broken run. Excluding it would require an independently defensible failure criterion, not dislike of its score.

The **sunk-cost trap** is treating spent effort as a reason to continue. Future decisions should depend on prospective information and cost. In this case, fresh seeds were cheap enough to distinguish a uniformly harmful change from a mixed effect. They supported a more careful interpretation. After that, the teaching objective was complete. Scaling up merely to obtain a more impressive figure would answer no declared uncertainty.

A project-killing record is a useful deliverable. Ours says: close the claim of a consistent practically large improvement under this protocol; keep the inherited recipe for the exercise; retain all data; do not escalate to GPU training. Reopen only for a new question with meaningful external relevance, such as whether a larger corpus changes the short-budget ranking. That is a conditional invitation, not an indefinite backlog item.

| Symptom | Possible interpretation | Next discriminating action |
|---|---|---|
| Loss is nonfinite | Numerical or data failure | Preserve traceback and first bad step; inspect inputs and gradients. |
| Every model fails to beat trivial baseline | Too little training, misalignment, or unsuitable model | Check targets and overfit a tiny batch before scaling. |
| One seed wins, another loses | Variation or an interaction | Report both; separate initialization from data randomness if mechanism matters. |
| Training improves while validation worsens | Overfitting or distribution mismatch | Inspect fixed examples and split composition. |
| Outcome changes after selecting checkpoints | Selection procedure changed | Compare the registered endpoint and label exploratory minima. |
| Many trials produce no useful decision | Question may be poorly scoped | Rewrite the pitch or close the project. |

A good negative note says what was tried, why it was reasonable, what it rules out locally and what remains open; neither “X does not work” after one recipe nor “more research is needed”. State the consequence: our gate was not met, so we do not promote the change.

## 47.8 From result to claim, write-up and release

> **Mental model**
>
> ```text
> measurements + scope → claim → note + figure + reproduction files
>                              → review → public destination → corrections
> ```
>
> **Model:** A public result is an inspectable argument whose strength matches its evidence.
> **Misconception replaced:** Strong writing means replacing careful verbs with confident ones.
> **Do now:** Underline each phrase in your claim that requires evidence beyond your table.

**What actually happens, step by step.** State the observation with units and conditions. Separate the interpretation. Add the most consequential limitation beside the claim. Package the evidence so another person can inspect it. Ask for review, revise, then publish the same bounded claim with a stable artefact link. Keep a correction record after release.

[Chapter 54 §54.1](54_communicating_like_a_researcher.md#541-the-language-of-research-claims-precision-honest-hedges) turns this step into a habit: precise claims with honest hedges.

| Claim ladder | Appropriate use here |
|---|---|
| “We observed…” | Report the actual paired differences and setup. |
| “This suggests…” | Explain the local decision to retain the inherited LR. |
| “This shows…” | State that the registered both-seeds threshold was not met. |
| “This proves…” | Reserve for a mathematical conclusion established under explicit assumptions; not a finite sweep's universal superiority claim. |

Here is an intentionally over-claimed abstract opening: “We prove that aggressive learning rates destabilize transformers and that the standard rate is optimal. Our experiments establish a general recipe for efficient language modeling.” The repairs are substantive. “Prove” exceeds finite evidence. “Destabilize” invents a mechanism. “Optimal” exceeds a sparse grid. “General” exceeds one tiny corpus and budget. Merely adding “may” to every sentence would not fix those missing links.

Our replacement is the following **300-word write-up**, saved verbatim in result_note.md (local/historical artifact omitted). Its body length is checked by the chapter tests. All experiment values are **[run here]**:
We tested whether increasing peak learning rate improves a language model within a fixed training budget. The experiment used the repository's lab GPT with 1,120,896 parameters, trained on whitespace-normalized text from Attention Is All You Need. We compared peak rates 0.0003, 0.001, and 0.003 across two paired seeds, keeping architecture, data, optimizer settings, schedule shape, precision, and sampled training batches fixed within each seed.

Each run used 120 updates with batch size 16 and context length 64. The primary endpoint was final next-character negative log-likelihood on fixed validation windows. Before execution, we predicted that 0.003 would improve over 0.001 by at least 0.05 nats per character in both seeds. This practical threshold was chosen for the exercise, not inferred from the results.

The prediction failed. Paired improvements were 0.057597 and -0.207475 nats per character. The mean final losses were 2.712722 for 0.001 and 2.787661 for 0.003. Thus, reporting only the favorable seed would reverse the decision suggested by the complete primary table. A separately declared follow-up used fresh seeds with the same data and budget. Improvements were 0.005733 and 0.024432, both below the original practical threshold.

These observations support retaining the inherited learning rate for this exercise. They do not establish a globally optimal rate, a general instability mechanism, or performance on other corpora. The validation tail contains reference-heavy material, the alphabet was constructed from the complete text, and no untouched final test set was used. Fresh seeds repeat training randomness; they do not test data generalization.

We package configurations, source hashes, raw predictions, per-update metrics, per-window losses, and the plotting script alongside the result. The next test would use separately held-out text and a prospectively chosen confirmation budget. The present artifact is a completed local research note prepared for posting; external publication has not occurred in this authoring session.

The saved thread draft (local/historical artifact omitted), **not posted**, carries the same bounded claim in six short posts: question, design, the primary contrasts, the fresh-seed follow-up, scope, and a reproduction link with one question for readers.

For the **[expected]** posting step, publish the note, figure and reproduction files together, put the permalink into the thread, record URL and date in the log, and ask one specific review question. Do not write “released” until that release exists; [Chapter 50](50_producing_public_work.md) develops public packaging.

### 🛠 Build: the artefact

Keep in `work/chapters/ch47/`: `mine/` (your pilot, sweep, `fresh/`, `fresh.txt`, `lr_screen.png`), `results.md` (the table plus the max deviation from the reference), your registration, `log.md`, `abstract.md` and a `README.md` line per artefact. Compare with the author's records under `runs/47/`; compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d, J = pathlib.Path('work/chapters/ch47'), lambda f: json.loads(pathlib.Path(f).read_text())
ref = {(r['lr'], r['seed']): r['final_val'] for r in J('runs/47/sweep/summary.json')}
mine = {(r['lr'], r['seed']): r['final_val'] for r in J(d / 'mine/sweep/summary.json')}  # made by your 🔬 run
assert set(mine) == set(ref), 'your sweep needs all six registered cells'
fresh = [J(d / f'mine/fresh/lr{lr}-s{s}/done.json') for s in (7, 8) for lr in ('0.001', '0.003')]
res, log, ab = (open(d / f).read() for f in ('results.md', 'log.md', 'abstract.md'))
assert all(r['steps'] == 120 and f"{r['final_val']:.6f}" in res for r in fresh), 'results.md: four fresh losses'
assert 'deviation' in res.lower(), 'results.md: state the max deviation from the reference'
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md: the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score it'
assert 120 <= len(ab.split()) <= 180 and 'We evaluated peak learning rate in a fixed-budget' not in ab, 'abstract: your own, ~150 words'
print(f"Chapter 47 done-when: PASS (max deviation {max(abs(mine[k] - ref[k]) for k in ref):.1e})")
PY
```

**Done when:** that command prints `Chapter 47 done-when: PASS`. On a fresh clone it fails at `mine/sweep/summary.json`, which only your 🔬 run creates, and it keeps failing until `results.md` carries your four fresh-seed losses and the deviation, the log holds a pre-run prediction and its score, and the abstract is your own. The [hygiene checklist](../code/research/ch47_hygiene.md) is your release gate.

## 47.9 Collaboration and review: make disagreement productive

> **Mental model**
>
> ```text
> author: claim + evidence → reviewer: objection + locator + consequence
>             ↑                         ↓
>        revision ← response ← clarification or discriminating test
> ```
>
> **Model:** Review tests the connection between a claim and its evidence through explicit objections.
> **Misconception replaced:** Reviewing means deciding whether the author seems impressive.
> **Do now:** Write one objection that names the evidence which could resolve it.

**What actually happens, step by step.** Agree on the contribution being assessed. Read the evidence before judging it. Separate correctness, importance, clarity and missing information. Ask questions whose answers could change your assessment. The author answers with locators, corrections or bounded new evidence. Reviewers update their assessment, and a decision maker weighs the resulting record. Disagreement can survive an honest exchange.

For writing the review responses this section asks for, see [Chapter 54 §54.6](54_communicating_like_a_researcher.md#546-writing-for-other-researchers).

**[from docs]** The [NeurIPS 2025 reviewer guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines) and [ICLR 2025 reviewer guide](https://iclr.cc/Conferences/2025/ReviewerGuide) ask reviewers to substantiate concerns and judge whether claims are supported; they describe one year's process, not future policy.

For a collaboration, make ownership concrete: one person checks data provenance, another reproduces analysis, and someone verifies that the prose matches both. A small solo project can perform these roles at different times. Record which checks were actually independent. Re-reading your own plot is valuable, but it is not an independent replication.

We completed a practice review of the FlashAttention paper selected through the [explainer](../paper/explainers/dao_flashattention_2205.14135.md), using review_template.md (not included in public edition). The full review (local/historical artifact omitted) names what was read and what was not reproduced. Its central assessment is favorable to the mechanism: IO accounting connects a bottleneck to a concrete reorganization of attention. Its main transfer concern is whether end-to-end gains can all be attributed to the attention change, and whether target shapes behave similarly. Those concerns ask for matched evidence; they do not assert that no such evidence exists in the appendix.

A good review distinguishes a fatal validity problem from an interesting extension. “Your metric includes training examples” would threaten a held-out evaluation claim. “Please test every possible GPU” would usually be an extension beyond a bounded hardware claim. Marking every extension as mandatory creates an unfalsifiable acceptance standard, just as endlessly changing your own hypothesis does.

Here is a practice objection to our result: “Two seeds cannot establish that the higher learning rate is generally worse.” The useful response is: “Agreed. We narrowed the claim to failure of the registered practical criterion and separated the fresh-seed follow-up. Its effects favor the larger rate but remain below that criterion. General inferiority is not our conclusion.” This is a model response written for the exercise, not a quotation from an external reviewer.

When you disagree, expose the hinge: “That objection assumes the figure claims corpus generalization; the caption specifies training-seed SD. We nevertheless added the sampling unit to the abstract.” When a concern is correct, change the artefact, not only the reply. A response that says “clarified” should identify the actual sentence or method now present.

**PhD research.** How a doctoral programme handles disagreeing with an advisor and authorship is [PhD research 2 §P2.7–P2.8](00_phd_research_2_the_craft_of_doctoral_research.md#p27-feedback-critique-and-disagreeing-with-your-advisor); how AI venues run review, and a full worked review, is [PhD research 3 §P3.5–P3.7](00_phd_research_3_phd_research_in_ai.md#p35-what-reviewers-actually-check).

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* result: **claim**—the registered prediction failed on the primary seeds, and your fresh seeds did or did not repeat that; **why**—two-seed screens are how most recipes are chosen; **evidence**—the primary paired effects, your `fresh.txt` improvements and your replication deviation; **caveat**—one reference-heavy validation tail, no final test, and a seed that varies initialization and batch order together.

Whiteboard task: draw the paired experiment from memory, including training RNG, fixed validation windows, the final endpoint and the separate follow-up. Show where selecting only the favorable seed would enter the pipeline.

Write a 150-word abstract of your own result in `work/chapters/ch47/abstract.md`, with your fresh-seed numbers and the hedge. The author's below models structure; do not copy it.

The author's **150-word abstract**, also saved in abstract_150.md (local/historical artifact omitted), is:
We evaluated peak learning rate in a fixed-budget CPU experiment using a 1,120,896-parameter character-level GPT. Three rates were compared across two paired seeds with identical architecture, preprocessing, schedule shape, and training batches within each seed. The registered prediction required increasing the peak from 0.001 to 0.003 to reduce final validation negative log-likelihood by at least 0.05 nats per character in both seeds. Observed improvements were 0.057597 and -0.207475, so the prediction failed. A separately declared repetition with two fresh seeds produced improvements of 0.005733 and 0.024432, also below the practical threshold. These results suggest retaining the inherited rate for this short-budget exercise, while showing that a favorable seed is insufficient evidence of consistent improvement. The study uses one small, reference-heavy validation split and no untouched final test set. It therefore supports a local recipe decision rather than a general conclusion about optimal learning rates or behavior at larger training scales.

“Why not claim instability?” *Every run completed with finite values; our evidence concerns final loss variation, not a diagnosed numerical failure mechanism.*

“What breaks the pairing?” *Changing initialization or batch RNG consumption across arms; identical seed integers alone do not guarantee matching.*

“How would you test transfer?” *Freeze the selected procedure and compare it on independently held-out text; fresh seeds on this same tail do not supply that evidence.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Counting Chapter 64's runs and yours, you now have nine paired seeds. Why not pool them and test the mean?” *A good answer refuses the post hoc pool as a confirmatory test (the seeds were chosen and run at different times, under different predictions), then uses it honestly: the observed spread of the paired improvement sets how many seeds a new, prospectively fixed study needs to resolve a `0.05` effect. It adds that the seed confounds initialization with batch order, so a mechanism question would vary them separately.*

## 47.10 Research hygiene: make the next decision auditable

> **Mental model**
>
> ```text
> question → frozen protocol → identified runs → inspected evidence
>     → bounded claim → reviewed package → next decision or closure
> ```
>
> **Model:** Hygiene keeps the evidence chain intact while the project changes.
> **Misconception replaced:** Documentation is a cosmetic task after the scientific work.
> **Do now:** Follow one number in the abstract back to a raw completed run.

Return to the week plan in [Chapter 64 §64.10](64_ai_research_as_science.md#6410-how-parts-vi-and-vii-fit-together) to interleave the research and measurement chapters.

**What actually happens, step by step.** Use the one-page [research hygiene checklist](../code/research/ch47_hygiene.md) before compute, while running, before claiming and before sharing. It checks decisions rather than merely files: can the prediction fail, is the comparison fair, are uncertainty units stated, and can someone recover the result? A full directory is not proof of a valid design.

For this chapter the evidence chain is complete through local review and release preparation; external posting and new-data confirmation remain unexecuted, and the report (local/historical artifact omitted) keeps those boundaries. A provenance audit found concurrent edits to the shared trainer after our trials: all original source hashes agree, and a replay with current helpers reproduced one primary run exactly, but the original dirty trainer module is not recoverable from Git, so full archival recovery remains **(unverified)** (snapshot record (local/historical artifact omitted)). Save source bytes as well as hashes.

**[run here]** Verification includes CLI help, paired-effect arithmetic, artifact contracts, a checkpoint-based validation recomputation, exact write-up lengths and the source/replay audit:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_research_47.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
...........                                                              [100%]
11 passed in 0.58s
```

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch47/log.md` with the fields of [research_log_template.md](../code/research/research_log_template.md): date, question, prediction (written before running), setup (commands, `env.json` hashes), result (every arm, linking `mine/fresh.txt`), interpretation, surprise, decision, next. **Score the prediction** on a `Prediction score:` line: **hit** if your "both fresh seeds clear `0.05`" call was right and your mean was within `±0.03` of the measured mean; **near** if one held; **miss** if neither. Write your stated probability beside the outcome; Chapter 48 turns such pairs into a calibration record. The reference primary prediction **failed** (seed 1); its separately declared follow-up prediction, that a fresh seed would miss, was met. Do not average the two.

**After scoring yours**, compare with the author's run of the same fresh seeds **[run here]**: seed 7 `+0.081416`, seed 8 `+0.078997`, both above `0.05`. The same CPU type and PyTorch build are deterministic, so a mismatch is itself a finding to log.

Open questions:

- Does independent text change the ranking? See the distribution limits in the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md).
- Does separating initialization from batch order explain the seed-1 reversal? Use the variance decomposition of the [Bouthillier explainer](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md); a candidate for [Chapter 52](52_your_research_project.md).
- How many seeds would resolve a `0.05` effect at the spread you now see? Sample-size reasoning is in [Chapter 63](63_evaluating_research_claims.md).

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch47/log.md ABSTRACT=work/chapters/ch47/abstract.md \
  RESULTS=work/chapters/ch47/results.md RAW=work/chapters/ch47/mine/fresh.txt \
  > work/chapters/ch47/critique_prompt.txt
```

Keep the critique verbatim in the log, then respond to each point with accept, disagree (with evidence) or test.

**If you are weighing a PhD, or want to do research to that standard without one:** the [Day 0 primer: What a PhD is, in 90 minutes](00_primer_phd_research.md) starts the PhD research course; read it after this chapter.

## ✅ Check yourself

1. What separates a training run from a research experiment? *The experiment tests an explicit question through a comparison that can change a decision; it preserves the reasoning and evidence, not only weights.*
2. Why compare final loss instead of the best observed checkpoint here? *The registered question fixes the training endpoint; minima introduce checkpoint-selection opportunities and depend on evaluation frequency.*
3. Why can one baseline occupy two roles? *The inherited recipe and the method with its sole LR increase removed are identical in this design; the logical questions remain distinct.*
4. What exactly do the figure's error bars describe? *Sample standard deviation over the two primary training seeds at each LR, not confidence over datasets or a probability of superiority.*
5. Does the failed prediction show that the larger LR always hurts? *No. One primary seed and both fresh seeds favor it; the registered practical threshold nevertheless failed.*
6. Why inspect raw teacher-forced predictions? *They reveal target alignment, data composition and model behavior hidden by the average; they must not be mislabeled as free generation.*
7. How can a method improve every subgroup yet lose in aggregate? *Different subgroup weights can reverse the pooled comparison; match the evaluated population and declare weights.*
8. What evidence would strengthen the claim beyond this local decision? *A prospectively specified confirmation with appropriate fresh randomness and independent held-out data, preserving the same comparison and reporting all outcomes.*

## Sources

Checked on 2026-12-08. Open the page before you cite it; a page can change after this date.

**Primary sources**

1. Vaswani et al., "Attention Is All You Need" (2017). <https://arxiv.org/abs/1706.03762>. Used in §47.2: §5.3 (`warmup_steps = 4000`), §5.4 (label smoothing 0.1), Table 2 and Table 3. The quoted lines come from the local PDF through `pdftotext`.
2. Dao, Fu, Ermon, Rudra and Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (2022). <https://arxiv.org/abs/2205.14135>. Used in §47.1, §47.2 and §47.9.
3. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022). <https://arxiv.org/abs/2203.15556>. Used in §47.1.
4. Melis, Dyer and Blunsom, "On the State of the Art of Evaluation in Neural Language Models" (arXiv 2017; ICLR 2018). <https://arxiv.org/abs/1707.05589>. Used in 🧠 Think and §47.6: "standard LSTM architectures, when properly regularised, outperform more recent models".
5. Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (2021). <https://arxiv.org/abs/2103.03098>. Used in 🧠 Think, §47.6 and 📓 Act: variance from data sampling, parameter initialization and hyperparameter choice.
6. Keshav, "How to Read a Paper" (ACM SIGCOMM Computer Communication Review, 2007). <https://cs.uwaterloo.ca/~brecht/courses/854-http-video-2012/readings/keshav-paper-reading.pdf>. Used in §47.2: the three-pass method.
7. NeurIPS, "2025 Reviewer Guidelines". <https://neurips.cc/Conferences/2025/ReviewerGuidelines>. Used in §47.9: "Are claims well supported"; make the review "informative and substantiated".
8. ICLR, "ICLR 2025 Reviewer Guide". <https://iclr.cc/Conferences/2025/ReviewerGuide>. Used in §47.9: "Does the paper support the claims?"; "Provide supporting arguments for your recommendation."

The definitions in §47.6 (sample standard deviation, p-value, Simpson's paradox) are standard. This lesson checks its arithmetic with `ch47_numbers.py` instead of by citation.

**Secondary sources to expand with**

- Wasserman, *All of Statistics* (2004): sample statistics, tests and what a p-value is.
- Pearl, Glymour and Jewell, *Causal Inference in Statistics: A Primer* (2016), chapter 1: Simpson's paradox.
- Nosek et al., "The preregistration revolution" (PNAS, 2018): why to fix a prediction before the data.
- Platt, "Strong Inference" (Science, 1964): experiments that exclude a hypothesis; explainer in `paper/explainers/`.
- Chapter 42 and Chapter 63 of this book: intervals, resampling units and sample size.

**Unverified claims**

- Full recovery of the original trainer source for the archived runs (stated in §47.10).
- External posting of the result note: not done (stated in §47.8).

Previous: [Chapter 64: AI research as science — epistemics, measurement and the researcher's standards ←](64_ai_research_as_science.md)

Next: [Chapter 48: Research taste: finding questions worth answering →](48_research_taste.md)
