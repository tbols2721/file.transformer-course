# Chapter 64: AI research as science — epistemics, measurement and the researcher's standards

> **Level:** 301. Assumes Chapter 0, basic experiments from Chapter 36, and the statistics items in Math Foundations 4. Read this first in the research track; revisit the Chapter 47 case after running it.
> **Goal:** Treat an evaluation as a measuring instrument, distinguish observations from inferences, and adopt standards that make your research checkable and correctable.
> **Code:** [standards.md](../code/research/standards.md), [validity_audit_template.md](../code/research/validity_audit_template.md), [test_research_64.py](../code/research/test_research_64.py). Experiment: reuse [ch47_experiment.py](../code/research/ch47_experiment.py). · notebook: [notebooks/nb64_ai_research_as_science.ipynb](../notebooks/nb64_ai_research_as_science.ipynb)

---

Testing and evaluation belong inside the larger question of how to do science. Research craft chooses a question, designs a comparison, and communicates an answer. Measurement makes that answer accountable to observations. Neither is complete alone. A beautiful experiment with a broken scorer produces unreliable evidence; a perfect scorer applied to an ill-defined question produces an exact answer nobody knows how to interpret.

**Epistemics** means the practices by which we decide what we know, how strongly we know it, and what could make us revise it. In this tutorial those practices begin before the first training run. Every 🔬 block uses an instrument with error. Every statement that extends beyond the saved observations is an inference. The researcher is responsible for both.

This chapter frames Parts VI and VII as **Becoming a researcher: doing science in AI**. Its examples reach backward to experiments you may already have run and forward to the research track. You need not have completed Chapter 47 to understand its setup: compare learning rates in the same small language model, then inspect how the result changes across training seeds. Read the case here as an introduction; execute the full workflow there.

**[run here]** denotes this chapter's CPU measurements. **[historical repository evidence]** denotes inspected earlier records, not a new hardware run. **[from docs]** denotes retrieved external sources. **[expected]** marks reader work not performed for them. Chapters 58–63 form the measurement sequence of Part VII. Opinions are marked **(my view)**.

### 🧠 Think: the question behind this chapter

How much of an apparent improvement survives a new random training history? This is a live question, not a classroom one: [Bouthillier et al. (2021)](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) found substantial benchmark variation from data sampling and hyperparameter choice, so an interval over initialization seeds alone can understate the uncertainty behind a reported improvement, and [Dodge et al. (2019)](../paper/explainers/dodge_show_your_work_1909.03004.md) showed that a ranking can change with the tuning budget behind it. Chapter 47 asked the same question at small scale, whether a larger learning rate helps its short-budget GPT; the [Kaplan explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md) asks the broader question of predictable progress from resources. A tempting prior is that one favorable run identifies the better recipe. Earlier Chapter 47 evidence already challenges that prior, so our extension is not a blind first test.

Prediction: ____ (write it in your log before continuing). Predict the **sample standard deviation of the paired loss improvements** on three fresh seeds, in nats per character. Two terms first. The loss is the model's average negative log probability of the true next character, computed with the natural logarithm; its unit is the **nat**, so the loss is in **nats per character**, and lower is better (§64.2 treats this loss as the instrument's reading). **Paired** means both learning rates are trained with the same seed — the same initialization and batch order — and we subtract their losses within each seed before summarizing; that difference is the paired improvement (§64.3). Also predict whether every seed favors the larger rate. Your SD number becomes the threshold you register in the 🔬 block: the analysis script refuses to run without it, so choose it now, before you have seen any of the new seeds. The author's own threshold is compared with yours only in the 📓 block.

## 64.1 What makes an activity science?

> **Mental model**
>
> ```text
> question → vulnerable claim → observation → inference
>                  ↑                            ↓
>                  └──── public check and correction
> ```
>
> **One sentence:** Science builds claims that observations and other people can force us to change.
> **Misconception replaced:** A technical subject, expensive machine, or published paper automatically makes an activity scientific.
> **Do now:** Write an observation that would weaken your favorite current explanation.

A useful working definition has five commitments. Claims must be capable of being wrong. Measurement must connect them to observations. Inference must explain why those observations support the claim. Public checking must expose the connection to criticism. Cumulative correction must preserve what survives and revise what fails. This is a practical standard for this tutorial, not a settled philosophical definition separating every scientific activity from every other human activity.

A claim such as “this system is intelligent” is difficult to check until we specify tasks, conditions, and possible failures. “Under this prompt protocol, this checkpoint answers these held-out questions more accurately than that checkpoint” can lose to evidence. The narrower sentence is not less ambitious intellectually. It identifies where the ambition meets the world.

Measurement does not require a physical sensor. A program that scores next-token probabilities is an instrument. So is a human annotation procedure, a latency timer, or a task suite. Each transforms events into records using assumptions. Inference is the next step: deciding whether the records establish a local difference, support a general pattern, or distinguish explanations. A saved decimal and a causal explanation are different products.

**[from docs]** Popper emphasized exposing theories to possible falsification; the [Stanford Encyclopedia of Philosophy account](https://plato.stanford.edu/entries/popper/) also discusses problems with treating observation as a simple final arbiter. In practice, a failed prediction can implicate the model, the measuring procedure, or auxiliary assumptions. “One failure disproves the whole field” is not a useful reading of falsifiability.

**[from docs]** Kuhn's account of normal science emphasizes shared exemplars, accepted problems, and the community's standards for solving them. The [SEP summary](https://plato.stanford.edu/entries/thomas-kuhn/) explains both puzzle solving within a framework and changes of framework. This helps us notice how a benchmark can organize a field's attention. It does not imply that evidence is merely a popularity contest or that every surprising model is a scientific revolution.

These perspectives give practical questions. Which result threatens my claim? Which assumptions would I check if it occurred? Which problems does my community reward, and which does its benchmark hide? You can ask all three without choosing a philosophical camp. A researcher needs procedures for disagreement more urgently than a slogan about the scientific method.

**(my view)** Much contemporary empirical AI research is an empirical science with strong engineering, fast feedback, and comparatively weak predictive theory for complete trained systems. “Weak” is relative to the questions we ask: we have exact algebra for attention and substantial theories of optimization, probability, and learning, but usually cannot derive a deployed model's complete behavior from its training recipe. This is not a claim that theoretical machine learning lacks rigor.

Engineering makes experiments possible. A correct data pipeline, efficient kernel, and restartable trainer expand what can be tested. Scientific work adds a question whose answer changes our understanding, even when no new component is invented. Building a faster trainer can be both engineering and science if a controlled study tests why it is faster and where that explanation fails.

Fast feedback creates hazards as well as opportunities. You can generate many comparisons before articulating one hypothesis. You can inherit a convenient benchmark without asking what it measures. You can mistake a successful construction for an explanation of success. The remedy is not to slow every exploratory run. It is to separate discovery from checking and make both visible.

Public checking need not mean immediate unrestricted release of every datum. Privacy, permissions, and access constraints can limit sharing. It does mean describing the restriction and its evidential cost, providing what can be checked, and avoiding the claim that inaccessible evidence has received independent verification. Cumulative correction starts with preserving enough history that a changed conclusion can be understood.

## 64.2 Measurement: an evaluation is an instrument

> **Mental model**
>
> ```text
> desired property → task/sample → system → response → scorer → number
>                       bias         noise      parsing      aggregation
> ```
>
> **One sentence:** An evaluation measures a defined behavior through a procedure whose errors and blind spots travel with its score.
> **Misconception replaced:** A benchmark number is a direct reading of general capability.
> **Do now:** Name the property you care about separately from the score you can compute.

For the original account of construct validity, see [Cronbach and Meehl (1955), “Construct validity in psychological tests”](https://psychclassics.yorku.ca/Cronbach/construct.htm).

A thermometer can be repeatable while systematically wrong. An eval can do the same. **Reliability** concerns consistency under specified repetitions. **Validity** concerns whether evidence supports the interpretation and use of the measurement. **Resolution** concerns distinctions the instrument can represent or practically distinguish. **Bias** is a systematic distortion relative to the quantity we intend to estimate. **Error bars** summarize a specified uncertainty calculation; they do not cover every reason an interpretation could be wrong.

The target quantity matters. If the question is the exact fraction correct on a fixed finite list, counting it has no sampling uncertainty once responses and labels are fixed. If the same fraction estimates performance on future questions, the sample introduces uncertainty. If the model samples responses, repeated decoding introduces another source. If we retrain it, training randomness adds another. An error bar is meaningful only after saying which of these experiments it imagines repeating.

An **operational definition** turns an abstract property into a procedure. “Capability at answering factual questions” might become “fraction of sampled questions answered correctly under a frozen prompt, with no retrieval and one generated answer.” That operationalization omits verification with tools, interactive clarification, and abstention. Another procedure could include them. Neither score is the property itself; each provides evidence about a slice of behavior.

The formal picture is useful:

$$
\widehat m=M(f,D,P,G,J),
$$

where $f$ is the model or system, $D$ the evaluation data, $P$ the prompt protocol, $G$ the generation rule, and $J$ the judging procedure. $M$ includes aggregation. Change any argument and you may change the question being measured. A benchmark name alone does not identify the instrument.

For a small arithmetic example, imagine accuracy over `100` equally weighted questions. One answer changes the score by `0.01`. If `80` are correct and the questions are treated as independent draws, the binomial plug-in standard error is `0.04`. The score increment and statistical uncertainty are different quantities. **[run here, designed arithmetic fixture]** These values are reproduced by `test_research_64.py`; they are not observations from an LLM. [Chapter 42.1](42_evaluation.md) and [Math Foundations 4, items 22 and 25](00_math_foundations_4_probability_statistics_information.md) explain estimation and interval assumptions.

**Negative log-likelihood (NLL)** averages the negative log probability assigned to the observed target. With natural logarithms its unit is the nat; here the targets are characters. Lower NLL means the model assigns more probability to those targets on average.

For LLMs, **construct validity** asks whether the score supports the intended meaning of a construct such as reasoning, helpfulness, or factuality. Consider shortcut recognition instead of reasoning, memorized answers instead of novel problem solving, fluent style instead of factual correctness, or tool scaffolding instead of unaided model behavior. These are competing interpretations, not reasons to dismiss all benchmarks. Design variants that separate them.

Other threats live in the pipeline. An exact-match parser can penalize a correct answer with unexpected formatting. A model judge can prefer verbosity or familiar phrasing. A multiple-choice format can reveal answer cues. Refusal handling can conflate inability with a policy choice. Translation quality, language coverage, accessibility, and document provenance can make a sample unrepresentative. An average can conceal a subgroup failure even when its arithmetic is correct.

A useful calibration procedure checks known cases before unknown ones. Feed the scorer answers with independently established correctness, deliberate errors, alternative valid formats, and missing outputs. Examine disagreement rather than merely reporting agreement. A positive control should elicit a known detectable signal; a negative control should not. If the instrument cannot distinguish these, a ranking of new systems is premature.

Apply that vocabulary to earlier experiments:

| Experiment | Instrument and intended inference | Error, resolution, and validity limits |
|---|---|---|
| [Chapter 0 data-size study](00_foundations_ai_ml_deep_learning.md), `section_datasize` | MNIST accuracy for an MLP across training subsets and update budgets; asks how data availability affects this recipe. | Seeds change subset selection, initialization, and training draws. The chapter reports max–min spread, not a confidence interval. Accuracy has a finite test-set increment; saved rounding further limits displayed resolution. Fixed updates do not mean fixed passes through each subset. Transfer beyond MNIST is unmeasured. |
| [Chapter 36.8 DDP scaling](36_experiments_one_gpu_to_many.md) | Aggregate target tokens divided by elapsed loop time, across world sizes and per-device workloads. | Cumulative timing includes warmup but excludes setup before the loop. Host load and synchronization can vary. Integer token-rate output does not establish sensitivity to an equally small speed difference. Fixed local batch changes global batch with world size. Throughput is not time to matched model quality. |
| [Chapter 47 LR screen](47_how_research_works.md) | Final validation NLL after fixed updates, paired across initialization and batch seeds. | SD across training seeds measures one uncertainty source. Float precision is much finer than observed seed variation. A reference-heavy text tail, complete-text alphabet construction, and no untouched final test constrain validity. Fixed windows improve comparability without sampling new corpora. |

These are retrospective audits, not declarations that the exercises were worthless. Each teaches something within a scope. Chapter 0 separates data from training duration; Chapter 36 separates throughput regimes; Chapter 47 exposes a fragile recipe decision. Trouble begins when the lesson silently becomes broader than the instrument.

[Chapter 0.9](00_foundations_ai_ml_deep_learning.md) already describes capability as a task-dependent map. This chapter supplies the measurement interpretation of that map. Part VII then teaches the craft of building and maintaining its instruments: tasks, scorers, system boundaries, tests, infrastructure, and claim audits. We need that craft because reliability and validity must survive code changes, not only careful prose.

## 64.3 Inference: from measurement to claim

For competing explanations and reproducible inquiry, read [Platt](../paper/explainers/platt_strong_inference_1964.md), [Chamberlin](../paper/explainers/chamberlin_multiple_working_hypotheses_1890.md), [Munafò et al.](../paper/explainers/munafo_manifesto_2017.md).

> **Mental model**
>
> ```text
> H1 predicts A; H2 predicts B → choose separating condition → observe
>                         ↓
>             compare effects, uncertainty, alternatives, scope
> ```
>
> **One sentence:** Evidence is informative when plausible explanations would have predicted different observations.
> **Misconception replaced:** A favorable metric alone identifies why a method worked.
> **Do now:** Write two explanations for a result and a test on which they disagree.

A **hypothesis** is a proposed answer with observable implications. “A larger learning rate improves short-budget validation loss under this recipe” is a comparative hypothesis. “It helps because it escapes a particular optimization trap” is a mechanism hypothesis. The first can be tested by a controlled recipe comparison. The second needs additional evidence distinguishing that trap from other explanations.

**[from docs]** Platt's [“Strong Inference” (1964)](https://pages.cs.wisc.edu/~markhill/science64_strong_inference.pdf) advocates developing alternative hypotheses, devising experiments that exclude alternatives, and iterating. The useful habit is deliberate discrimination. It is not a promise that every complex phenomenon has a decisive single experiment or that all alternatives have been enumerated.

Suppose distributed training is slower than expected. One explanation is collective communication; another is host contention. A comparison of distributed training with independent jobs under comparable host load helps separate them. A profiler can test where time is spent. Neither a throughput table alone nor a bandwidth specification settles the mechanism. The experiment should make the rival explanation vulnerable, not merely produce another graph compatible with both.

A **confounder** is an alternative influence entangled with the comparison. If a candidate receives a longer tuning search, its advantage could reflect search effort. If distributed training changes global batch, final loss after the same update count can reflect more processed data. A **control** holds a relevant influence fixed or measures it separately. Controls follow the causal question; they are not a decorative baseline row.

The **effect size** states the size of a comparison in meaningful units. For Chapter 47 and this extension:

$$
d_s=\ell_{s,\,0.001}-\ell_{s,\,0.003},\qquad
\bar d=\frac{1}{S}\sum_s d_s,\qquad
s_d=\sqrt{\frac{\sum_s(d_s-\bar d)^2}{S-1}}.
$$

Here $s$ indexes a training seed, $S$ counts paired seeds, $\ell$ is final validation NLL, and positive $d_s$ favors the larger learning rate. $s_d$ describes the observed spread of paired effects. It is not the uncertainty of an individual token probability. Under independent comparable runs, $s_d/\sqrt S$ estimates the standard error of the mean; very small $S$ leaves that estimate uncertain too.

A checkable hand example uses paired effects `0.02`, `−0.01`, and `0.05` nats. Their mean is `0.02`; deviations are zero and opposite signed distances of `0.03`, yielding sample SD `0.03`. **[run here, designed fixture]** The accompanying script verifies this arithmetic. The example shows why subtracting paired observations before summarizing is different from comparing unrelated error bars.

**The 🧠 question, stated as two estimands.** The chapter opened by asking how much of an improvement survives a new training history. The formula above splits that into two quantities: $\bar d$ answers "which rate is better on average under this recipe", and $s_d$ answers "how far does that answer move when the random history changes". The 🔬 table is the measurement for both. If $s_d$ turns out comparable to $\bar d$, a single run's sign cannot be trusted, which rules out deciding the recipe from one seed. Neither number can say anything about a different text, budget or model size, because none of those varied; that is a validity limit, not a sampling one.

Seeds are convenient handles for random histories, not sampled universes. In Chapter 47 one seed controls initialization and the batch stream. Changing it varies both together. Separating their contributions requires separate generators and a crossed design. Repeating evaluation on the same checkpoint estimates something else. Choose the **experimental unit**, the independently varied entity, before counting how much evidence you have.

A p-value is a tail probability under a specified null model and analysis procedure. It is not the probability that the claim is false. A confidence interval describes the behavior of an interval-building procedure under repeated sampling assumptions; it does not include unknown contamination or an invalid construct. Statistical language cannot rescue an experiment whose effective sample size was inflated by counting correlated tokens as independent training runs.

**Multiple comparisons** occur when many candidate effects are considered before highlighting one. With `20` independent tests, each having false-positive probability `0.05` under its null, the probability of at least one false positive is `1 − 0.95²⁰ = 0.641514…`. **[run here, designed fixture]** This is arithmetic under stated assumptions, not an estimated false-discovery rate in ML. Dependence and selection change the calculation. The point is to account for the search that produced the headline.

The **garden of forking paths** includes choices made while inspecting data: exclude a troublesome seed, change the endpoint, report a subgroup, extend training, or choose the nicer metric. You need not consciously run many significance tests to make selection matter. Keep an exploration ledger. A result found this way can be valuable; test the selected claim on evidence that did not create it.

**[from docs]** The [Center for Open Science preregistration guidance](https://www.cos.io/initiatives/prereg) separates plans made before observing outcomes from analyses developed afterward. Our local dated protocol is a modest version of that commitment, not an independently certified public registration. For consequential work, preserve the question, endpoint, analysis, practical effect threshold, sample plan, exclusions, and stopping rule in an appropriate timestamped record. Amend visibly when reality requires changes.

The claim ladder helps choose verbs:

| Verb | What the reader should be able to inspect |
|---|---|
| **Observed** | A record of this outcome under these conditions. |
| **Suggests** | A pattern compatible with an interpretation, with live alternatives named. |
| **Shows** | A bounded conclusion supported by a design that addresses its main alternatives. |
| **Explains** | Evidence for a mechanism with discriminating interventions or predictions. |

[Chapter 63.1 and 63.4](63_evaluating_research_claims.md) turn this distinction into an explicit estimand and statistical audit. An **estimand** is the quantity the experiment aims to estimate; our paired mean is different from the probability that a seed favors the candidate.

This is a writing discipline, not an automatic scorecard. An exact counterexample can show a universal statement false without many repetitions. A broad empirical generalization can remain uncertain despite many runs. Every rung needs **scope conditions**: data, model family, resource regime, system access, and decision context. Honest hedging names the missing evidence instead of placing “may” before an otherwise unlimited claim.

## 64.4 Theory and empirics in AI

> **Mental model**
>
> ```text
> observed curve → fitted regularity → new prediction → held-out test
> mechanism model ────────────────────────────────↑
> ```
>
> **One sentence:** A useful fit predicts within a stated regime; a mechanistic theory additionally tells us why interventions should change the result.
> **Misconception replaced:** Calling a fitted relationship a law establishes a universal mechanism.
> **Do now:** Separate a paper's fitted relationship from its explanation and its untested extrapolation.

A theory is an organized account that connects assumptions to consequences. Some theories prove mathematical statements under exact assumptions. Others model an empirical process approximately. An **empirical regularity** is a recurring relationship in observations. It can be useful before we understand its mechanism. The important distinction is what the evidence supports, not whether equations appear on the page.

**[from docs]** [Kaplan and colleagues](https://arxiv.org/abs/2001.08361) report predictable relationships between language-model loss and resources in their experimental regime. [Hoffmann and colleagues](https://arxiv.org/abs/2203.15556) revisit compute allocation and find a different balance between model size and training data. Read the local [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md) and [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) explainers before treating the recommendations as interchangeable. The studies concern particular training and loss definitions, not a direct law of intelligence.

A generic fitted form is $L(C)=L_\infty+aC^{-b}$, where $C$ is compute, $L$ is measured loss, and the remaining symbols are fitted parameters. It predicts diminishing improvements within a modeled regime. It does not identify a neural circuit, prove the regime persists, or tell us how a task threshold transforms loss into accuracy. A fit with a floor can also have poorly determined parameters if the observed range never approaches that floor.

Ask what was fitted, what was selected, and what was predicted afterward. Fitting the best observed configuration at each budget describes a selected frontier. The selection process and its search budget are part of the object being modeled. A changed schedule, tokenizer, data mixture, or repeated-data regime can move that frontier. A high goodness-of-fit statistic measures agreement with the selected observations; it does not validate all extrapolations.

[Chapter 49](49_reproducing_papers.md) makes this distinction concrete. Its miniature study investigates a trend at accessible scale. It does not reproduce the original papers' coefficients or establish their compute-optimal allocations for an unrelated tiny corpus. That is a successful educational experiment when the limitation is explicit. It becomes misleading only if the title or conclusion claims more than the design attempted.

A **mechanism** is an account of how a system produces an outcome. Interpretability seeks such accounts inside trained models. A correlation between an activation and a concept is a starting observation. Removing or changing that activation tests a different proposition: whether manipulating it changes behavior under that intervention. Removal can push the model into unfamiliar internal states, and another component can compensate. Necessity, sufficiency, and ordinary causal use are distinct claims; see [Chapter 20](20_inside_a_trained_transformer.md).

An **ablation** removes or alters a component. It helps identify contribution within a recipe if other relevant conditions are controlled. If removing a component also changes parameter count, optimization difficulty, or tuning effort, the interpretation must include that change. A failed ablation can motivate a mechanism hypothesis; it rarely establishes the complete mechanism by itself. Rescue interventions and matched replacements can discriminate alternatives more sharply.

Toy models earn their place by making a question tractable. They let us enumerate cases, know a planted mechanism, or measure quantities hidden at large scale. Their weakness is transfer. State which structural feature is shared with the target system and which is deliberately omitted. A toy result can refute a purported mathematical necessity or demonstrate a possible mechanism without estimating its prevalence in deployed models.

The [DPO explainer](../paper/explainers/rafailov_dpo_2305.18290.md) illustrates the separation between derivation and experiment: an objective can follow from a specified preference model and regularized optimization problem, while practical performance still depends on labels, finite data, and optimization. The [Transformer explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) similarly connects exact architectural definitions to empirical translation comparisons. Knowing the computation does not derive all learned behavior from it.

The [double-descent explainer](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) and [NN Foundations 3](00_nn_foundations_3_generalization_and_generative_models.md) provide useful checks on universal stories. Double descent and grokking concern particular trajectories and regimes; observing a rising validation curve does not entitle us to promise eventual improvement. No dedicated grokking paper explainer was present here. Use the existing course's experiment records, including failures, rather than inventing one.

The tutorial's prediction habit joins theory to empirics. Before measuring, state the direction, rough scale, or boundary expected from your account. Afterward, distinguish an accurate prediction from a story constructed to fit the observation. Failed predictions are useful when they identify which assumption needs revision. Successful predictions are stronger when rival accounts expected something else. Prediction is a test of understanding, not a competition to avoid being wrong.

## 64.5 Reproducibility and the replication problem in ML

> **Mental model**
>
> ```text
> saved output ← exact rerun ← independent reconstruction ← new conditions
>     receipt       execution         implementation          transfer
> ```
>
> **One sentence:** Specify what is being reproduced before deciding what agreement means.
> **Misconception replaced:** A fixed seed or released repository guarantees the research claim.
> **Do now:** Give your next reproduction an agreement criterion and a list of deliberately changed conditions.

Communities use “reproduction” and “replication” differently. Follow [Chapter 49.1](49_reproducing_papers.md) by describing the operation. Are you recovering a table from saved records, rerunning the same code, independently implementing the method, or testing a conclusion on new data? These are progressively different checks, not interchangeable badges. Exact output recovery can expose a transcription error while leaving a confounded comparison intact.

A seed specifies a pseudorandom sequence within an implementation. It does not fix every source of nondeterminism, define a universal stream across libraries, or force hardware kernels to accumulate floating-point values in the same order. Floating-point arithmetic rounds; reassociation can change the result. Different kernels, precision policies, or parallel reductions can therefore alter intermediate values and sometimes later training trajectories. [Chapter 40](40_numerics_and_mixed_precision.md) provides the numerical background.

**[historical repository evidence]** The Review 2 report (local/historical artifact omitted) explicitly flags an x86-versus-Spark float difference in NN Foundations 1 and says MNIST was not rerun locally. That is evidence of a reported discrepancy, not a controlled hardware comparison with a measured tolerance in that report. We do not invent its magnitude or attribute the entire difference to architecture. The NN1 authoring report (local/historical artifact omitted) records the original Spark environment. A new cross-platform equivalence study remains **(unverified)** here; Chapter 64 ran only on x86 CPU.

Tolerances belong to claims. A gradient check may need a tight error bound against a mathematical reference. A training reproduction may ask whether loss lies in a practically acceptable range or a paired comparison supports the same decision. Decide that criterion before seeing the discrepancy. Loosening it until a rerun passes is another form of selecting the answer.

**[from docs]** [Henderson et al., “Deep Reinforcement Learning that Matters”](https://arxiv.org/abs/1709.06560) investigate how evaluation choices and experimental variation complicate comparisons in deep RL. That evidence motivates checking sensitivity; it is not a numerical estimate of variance in our language-model run. [Bouthillier et al., “Accounting for Variance in Machine Learning Benchmarks”](https://arxiv.org/abs/2103.03098) examine multiple sources of variation, including data, initialization, and hyperparameter choices. Their lesson for our design is to identify the random process behind each comparison, not merely add a seed column.

A hyperparameter budget can change what “same method” means. A method with more search opportunities may win through selection. Reproducing the selected checkpoint without reproducing the search understates its cost. Record the candidate space, tuning dataset, selection rule, failed trials, and resources. If the original budget is unavailable, report that limitation instead of silently comparing differently optimized procedures.

Contamination is another boundary. If evaluation answers appeared in training, a repeatable score may partly measure exposure. Checking exact overlap helps but does not establish absence of paraphrases, derived examples, or benchmark-specific tuning. With inaccessible training data, some checks cannot be performed. Make that unknown visible. Reproducible contaminated results remain contaminated.

**[from docs]** The [NeurIPS reproducibility-program report](https://www.jmlr.org/papers/v22/20-303.html) describes a coordinated effort around code, checklists, and reproduction. The [paper checklist](https://neurips.cc/public/guides/PaperChecklist) asks authors to address matters including limitations, experimental details, and statistical uncertainty. The [ML Reproducibility Challenge](https://reproml.org/) makes reproduction itself a community contribution. These are mechanisms for improving practice, not evidence that accepted papers are automatically independently reproduced.

This repository's run contract is a small implementation of those values. [Chapter 36.1](36_experiments_one_gpu_to_many.md) requires resolved configuration, metrics, environment, checkpoints, and an honest completion marker. Chapter 47 additionally records source and data hashes, raw predictions, and per-window losses. Our extension reuses that writer. A completion marker means the planned program finished; it does not certify that the scientific question was answered.

A **golden** is a saved reference output used to detect changes. It is useful when its provenance and comparison tolerance are known. It can also preserve a bug. Pair golden comparisons with independent mathematical checks and examples whose answers are known. Canonical numbers in `AUTHORING.md` serve a different purpose: consistent historical summaries tied to workloads. They are not constants of the hardware. A measured throughput must retain its shape, precision, timing boundary, and archived provenance.

**[historical repository evidence]** Review 2 (local/historical artifact omitted) reports an invented `print_env` output line. Review 3 (local/historical artifact omitted) records a made-up summary, a separator presented as output, and harness lines confused with command output. Review 4 (local/historical artifact omitted) reports stale graphing output and explicitly says it found no fabrication in that review. These are distinct cases. They show why receipts and review matter; they do not estimate a repository-wide fabrication rate or justify allegations about author intent.

The standard is straightforward: preserve actual output, label excerpts and calculations, separate history from reruns, and correct claims where readers encounter them. A plausible transcript is not evidence. A script that can produce a result is not proof it was executed. Review is valuable precisely because well-intentioned authors can blur those distinctions.

**The field's record.** Surveys of ML reproducibility and the institutions built in response are tabulated in [PhD research 3 §P3.8](00_phd_research_3_phd_research_in_ai.md#p38-reproducibility-and-the-fields-replication-record).

## 64.6 When it stops being science

> **Mental model**
>
> ```text
> useful proxy → reward attached → search exploits proxy → meaning drifts
>      ↑                                                  ↓
>      └──────── independent checks and renewed validity audit
> ```
>
> **One sentence:** Research loses its scientific force when success is protected from the observations that should challenge it.
> **Misconception replaced:** More decimal places, seeds, or formal tests automatically create rigor.
> **Do now:** Identify one result you would be tempted to omit and explain why.

For data-dependent analysis choices, see [Gelman and Loken (2013), “The garden of forking paths”](https://sites.stat.columbia.edu/gelman/research/unpublished/forking.pdf).

Leaderboard progress can be real and useful. The problem arises when optimizing the public score substitutes for investigating the property it was intended to represent. A system can become better at a recurring test format while leaving the underlying task unchanged. A benchmark can saturate, leaving residual differences dominated by a few ambiguous items or evaluation conventions. Its historical usefulness does not guarantee its current resolution for the decision at hand.

**[from docs]** A [Cambridge page on Goodhart's law](https://www.damtp.cam.ac.uk/user/mem2/papers/LHCE/goodhart.html) (retrieved 2026-12-08) separates two wordings. Goodhart's own, about monetary policy: “Any observed statistical regularity will tend to collapse once pressure is placed upon it for control purposes.” The familiar one is Marilyn Strathern's 1997 restatement: “When a measure becomes a target, it ceases to be a good measure.” We use **Goodhart's law** as a named warning about optimizing proxies; quote the second wording as Strathern's, not Goodhart's. **[from docs]** Campbell's [“Assessing the Impact of Planned Social Change”](https://www.humanlearning.systems/uploads/08%20Assessing%20the%20Impact%20of%20Planned%20Social%20Change.pdf), in its discussion of corruption of indicators, addresses how consequential indicators can distort the processes they monitor. Neither is a theorem that every metric becomes useless.

In our setting, a researcher may optimize prompt formatting against a benchmark, then describe the gain as improved reasoning. A team may reward accepted papers and receive thinner incremental claims. A tutorial can reward completed checkboxes and produce readers who run commands without questioning measurements. The response is to maintain independent checks and reconsider what the proxy supports after optimization pressure changes behavior.

**[from docs]** Feynman's [“Cargo Cult Science”](https://calteches.library.caltech.edu/51/2/CargoCult.htm) argues for exposing information that could undermine one's interpretation, rather than presenting only supportive details. Applied here, error bars without a defensible design imitate a scientific surface. A repeated leaked benchmark, a misnormalized loss, or a biased judge can yield precise, repeatable nonsense. The scientific work is finding and addressing the defect.

**P-hacking by seed** means selecting seeds or stopping repetitions according to whether the preferred conclusion appears. Even without a p-value, best-seed reporting creates a related selection problem. Replacing a failed run requires a declared rule that applies regardless of direction, and the failed record must remain. A nonfinite run can be a property of the method, not merely an inconvenience excluded from its evaluation.

The **winner's curse**, in its statistical sense here, is optimism introduced by selecting the best noisy estimate. A selected winner often benefited from both its underlying quality and favorable noise. Fresh evaluation tends to remove the noise advantage. This does not imply that all winners are bad or that selection is avoidable. It means selection and performance estimation need separate evidence or a method that accounts for their dependence.

**[from docs, limited retrieval]** The retrieved abstract of [Sculley et al., “Winner's Curse? On Pace, Progress, and Empirical Rigor”](https://openreview.net/references/pdf?id=ByyQG51Df) questions whether empirical rigor has kept pace with rapid innovation and discusses incentives. Direct PDF retrieval was blocked; this chapter does not claim to have checked its detailed examples. The selection explanation above is our statistical application, not a quotation or empirical result from that paper.

**[from docs]** [Lipton and Steinhardt](https://arxiv.org/abs/1807.03341) discuss troubling scholarship practices, including confusion between explanation and speculation and failures to identify the source of empirical gains. Their critique is useful when reading “we tried X on Y.” That sentence describes an action. It becomes a research contribution when the comparison tests a meaningful uncertainty and yields a bounded lesson someone else can use.

Hype cycles encourage us to rename old ideas, reinterpret every result as evidence for the current fashion, or promise a capability from a narrow demonstration. Notice the behavior in your own work before diagnosing the entire field. Are your claims broader after a favorable result but narrowly scoped after an unfavorable one? Do you investigate rival baselines as carefully as your method? Would the paper still exist if the ranking reversed?

A useful self-audit asks what evidence is missing from the clean story. Show the search ledger to a critic. Put the unfavorable pair in the main table. State which follow-up was designed after seeing the first result. These are cheap ways to preserve scientific meaning without pretending incentives have disappeared.

## 64.7 Negative results, failure, and honesty

> **Mental model**
>
> ```text
> prediction fails → instrument works? → enough sensitivity? → narrower belief
>                       no: repair         no: inconclusive
> ```
>
> **One sentence:** A negative result is useful when it tells us which expectation failed under a test capable of detecting the relevant effect.
> **Misconception replaced:** An unsuccessful idea means unsuccessful research, or an insignificant result proves no effect.
> **Do now:** Write a project-closing sentence that preserves what was learned.

There are several meanings of “negative.” The method might perform worse. It might fail a practical threshold. Its uncertainty might be too large to decide. The implementation might fail to run. Those outcomes require different reports. “Did not work” erases precisely the information another researcher needs.

Chapter 47's original prediction required an improvement of at least `0.05` nats in each primary seed. **[historical repository evidence]** Its paired improvements were `0.057597` and `−0.207475`; see the result note (local/historical artifact omitted). That conjunction failed. It does not establish that the larger rate always hurts, and a later favorable mean cannot retroactively make the original prediction true. The historical criterion and new evidence answer different questions.

Framed as a research result: the question in Chapter 47 was whether the larger rate reliably helps. The measurement that answered it was two paired differences of opposite sign and very different size. What that rules out is "one favorable seed identifies the recipe"; what it leaves open is how large the seed spread really is, because two pairs give one degree of freedom. That open part is exactly what this chapter's 🔬 block measures with three fresh pairs and a threshold registered in advance. It is a new test of spread, not a second attempt at the failed prediction.

The asymmetry of evidence matters. A valid counterexample can defeat “this always happens.” Observing the same result repeatedly cannot establish an unrestricted universal claim. For noisy empirical hypotheses, however, an apparent counterexample must still be interpreted through measurement error and the sampling model. The slogan “one counterexample is enough” does not remove responsibility for verifying the counterexample.

Failure to detect an effect is not evidence of a negligible effect unless the design had relevant sensitivity. To claim practical equivalence, specify a margin representing a meaningful difference and use an analysis capable of bounding the effect within it. A wide interval containing zero can also contain large benefits and harms. In that situation “inconclusive at this budget” is informative and honest.

**[from docs]** [Ioannidis (2005)](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124) analyzes how factors such as low power, many tested relationships, and bias affect the credibility of reported findings. This is a model-based argument about research processes, not a measured fraction of false AI papers. Use it to examine your selection process, rather than importing its title as a statistic about this field.

A useful negative-result report names the original question, the tested implementation, the controls that worked, the observed effect and uncertainty, the limitations, and the decision. Include the strongest remaining alternative explanation. If the budget was too short for the proposed mechanism, say so. If the idea loses to an adequate baseline, preserve the baseline result. If the scorer was defective, report the defect and retract interpretations made from it.

**(my view)** Killing a project is a research skill. Write a stopping rule before sunk cost becomes your main argument. A project can close because its practical effect is too small, its next discriminating test is unaffordable, or another question has higher value. The closing artifact should make reopening possible: what would new evidence need to show, and which files are trustworthy?

Integrity extends beyond numerical honesty. Agree authorship on actual intellectual contributions and responsibility, not prestige alone. Credit code, datasets, prior ideas, and useful criticism. Preserve data provenance and permissions. Disclose assistance when it materially shaped the work, including automated generation where relevant. Do not invent an experiment, citation, reviewer, or human judgment to fill a narrative gap.

When a material mistake is found, correct the place where the claim was made and link the repair to the original record. State which conclusions change and which remain supported. Quietly editing a plot without explaining the changed analysis leaves readers with conflicting evidence. A correction is part of the scientific contribution when it improves the community's account of what happened.

## 64.8 Open science and the research community

> **Mental model**
>
> ```text
> private run → inspectable artifact → criticism → revision → reusable knowledge
> ```
>
> **One sentence:** Openness makes research easier to challenge and reuse, but access alone does not establish validity.
> **Misconception replaced:** A preprint, open weights, or a public repository means the full claim has been independently checked.
> **Do now:** List what another person would need to reproduce your main figure.

A **preprint** makes a manuscript available before or outside formal peer review. It can accelerate checking and establish a versioned public account. It is not a certificate of correctness. Peer review adds scrutiny, but reviewers may inspect only part of the evidence and usually cannot reproduce every experiment. Cite the version you used and distinguish an author's claim from an independent verification.

Code release, data release, model weights, evaluation access, and a complete training recipe are different forms of openness. An API can support behavioral checks while preventing independent training reconstruction. Open weights permit local inference without revealing data provenance. Released scripts can still rely on unavailable dependencies. An **artifact evaluation** checks specified properties of the research package; its scope must be named just like an experiment's scope.

**[from docs]** [Donoho's invitation to reproducible computational research](https://academic.oup.com/biostatistics/article/11/3/385/257703) describes how Claerbout's approach influenced his practice and emphasizes the computational work behind a published result. The retrieved [Claerbout reproducibility page](https://sepwww.stanford.edu/sep/jon/reproducible.html), archived under `runs/64/sources/`, similarly connects electronic research documents with executable work. The practical lesson is to design the path from raw inputs to figures at the beginning, while you still know what each step means.

Norms at frontier labs are mixed, and broad claims about every lab would exceed our evidence. **[from docs]** A concrete historical example is the [GPT-4 Technical Report](https://cdn.openai.com/papers/gpt-4.pdf): it reports evaluations and limitations but explicitly withholds substantial architecture, training, and dataset details in its Section 2, “Scope and Limitations of this Technical Report.” That combination supports some public behavioral scrutiny and prevents full independent training reproduction from the report. It does not tell us every internal practice or establish today's policy at all labs.

Likewise, the NeurIPS checklist states a community expectation, not universal compliance by institutions submitting papers. Assess disclosure at the artifact level. Ask which claims can be checked from released material, which require privileged access, and which remain uncertain. A lab's reputation can inform where you look, but it cannot substitute for the missing measurement.

An independent researcher has advantages: a narrow question, a short chain of decisions, freedom to publish an inconvenient result, and the ability to keep a complete local record. Constraints include compute, access to models or training data, specialist feedback, and time. Choose questions that turn those constraints into explicit scope. Instrument validation, targeted reproductions, boundary tests, and careful small-scale mechanisms can contribute without pretending to match frontier training budgets.

Reviewing is part of doing research. Reconstruct the claim, inspect its strongest evidence, and identify the cheapest check that would change your assessment. Separate a correctness objection from a preference for a different project. Give authors a way to answer: a missing control, an ambiguous denominator, an unavailable command, or an unsupported scope extension. “Not convincing” is less useful than naming the hinge.

The [MENTOR protocol](../MENTOR.md) supplies regular critique, but an AI mentor is not an independent laboratory. It can challenge reasoning and help inspect artifacts; it can also repeat a mistake or invent a plausible explanation. Preserve its critique as advice, verify factual objections, and seek human and independent computational checking when the claim warrants it. No outside review or publication is claimed for this chapter's local artifacts.

## 64.9 The researcher's standards

> **Mental model**
>
> ```text
> Think: predict → Do: control and measure → Build: preserve
>             ↑                              ↓
>             Act: revise ← Speak: bounded claim
> ```
>
> **One sentence:** Standards are decisions you commit to before knowing which result will benefit you.
> **Misconception replaced:** Integrity is a personal trait that removes the need for procedures.
> **Do now:** Adopt the one-page standards and attach a receipt to one commitment.

The editable [standards document](../code/research/standards.md) is a one-page commitment, not a certificate. Fill in your name, adoption date, and review date. Keep the operational meaning of each promise: a record someone can inspect and a response when the record is missing. A standard that never changes your next action is only a slogan.

“I attach each claim to its measurement and error” includes saying that some error is unmeasured. “I predict before results” includes disclosing earlier results already seen. “I use controls” means controls that address the comparison, not whichever baseline is easiest to beat. “I report seeds” includes failures and exclusions. “I preregister consequential work” includes analysis and stopping rules, not just a title written early.

The remaining commitments concern reproducibility packages, honest scope, sought criticism, published corrections, credit, and project closure. They map directly to Think, Do, Build, Speak, and Act. Use [MENTOR.md](../MENTOR.md) to make the loop habitual. A completed checklist does not settle the science; it makes weaknesses visible enough to repair.

**Definitions.** The ORI research-misconduct definitions and the Common Rule's human-subjects definitions, mapped to ML practice, are in [PhD research 2 §P2.9](00_phd_research_2_the_craft_of_doctoral_research.md#p29-research-ethics-definitions-people-and-data).

### 🔬 Do: an experiment, end to end

**Research move: a pre-registered seed-spread measurement.** You fix a threshold for the spread of a paired effect before any new run exists, run a planned number of paired training histories, and let the threshold decide. Nothing is tuned; the only thing that varies is the random history.

**Question and hypothesis.** Does a learning-rate conclusion remain stable across fresh training histories? The hypothesis concerns variability: the paired improvement of `0.003` over `0.001` has a seed spread large enough to matter for the decision. **Prediction.** Before you train anything, write `work/chapters/ch64/preregistration.md` with your 🧠 numbers: the SD threshold (nats/character), whether every seed will favor the larger rate, the endpoint, and the stop rule (six trials, no extra seeds). Copy the same lines into `work/chapters/ch64/log.md` as a `Prediction:` line. The historical Chapter 47 outcomes were already known; say so in the preregistration.

**Design:** reuse its unchanged GPT and fixed validation windows; compare peak LR `0.001` against `0.003`, with paired seeds `4`, `5`, `6`, `120` updates, float32 CPU, and four threads. The intervention scales the schedule, including its minimum rate. The baseline, training tokens, tokenizer, and endpoint are held fixed. Stop after all planned pairs; preserve failures.

**[run here]** From the repository root, after the preregistration exists, train into a fresh destination (about a minute on the x86 laptop: each trial's loop took 4–5 s). The author's trials live in `runs/research/reference/ch64/lr*-s*`, and the trainer refuses to overwrite an existing directory. Your raw trials go to `work/chapters/ch64/reader/` (ignored by Git, because checkpoints are large); your summary, log, abstract and audit go to `work/chapters/ch64/`.

```bash
mkdir -p work/chapters/ch64/reader
for seed in 4 5 6; do
  for lr in 0.001 0.003; do
    OMP_NUM_THREADS=4 timeout 180 .venv/bin/python \
      code/research/ch47_experiment.py train \
      --out "work/chapters/ch64/reader/lr${lr}-s${seed}" \
      --seed "$seed" --lr "$lr" --steps 120 || break 2
  done
done
```

Each training call is bounded independently. Inspect every `done.json`; a missing one is incomplete evidence, not a zero loss. Summarize with the [analysis script](../code/research/analyze_ch64.py). `--threshold` is required and must be the number you registered before running; the script writes `work/chapters/ch64/summary.json` and refuses to write into the reference directory:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/analyze_ch64.py work/chapters/ch64/reader --threshold <your threshold>
```

To replay the author's numbers, point it at `runs/research/reference/ch64` with `--threshold 0.02 --out work/chapters/ch64/reference_replay.json`.

**[run here]** Author reference, retained in summary.json (local/historical artifact omitted):

| Seed | Control NLL | Candidate NLL | Paired improvement |
|---|---:|---:|---:|
| 4 | 2.671092 | 2.673700 | −0.002608 |
| 5 | 2.731309 | 2.646706 | 0.084603 |
| 6 | 2.767024 | 2.691955 | 0.075069 |

Control mean/SD: `2.723142 / 0.048484`. Candidate mean/SD: `2.670787 / 0.022764`. Paired mean/SD: `0.052355 / 0.047837`. All SDs use the sample denominator. The paired SD exceeded the author's registered threshold of `0.02`. Three pairs are too few to characterize the distribution reliably; we report a descriptive spread, not a population guarantee.

**Metric:** final validation NLL difference, control minus candidate, per seed (positive favors `0.003`). **Error bar / variance source:** the sample SD of the three paired differences, which measures training-history randomness (initialization and batch order changing together under one seed); it is not a confidence interval and contains no corpus uncertainty. **What would change your mind:** a paired SD at or below your registered threshold fails the spread prediction; three seeds all favoring the same rate fails a "sign reverses" prediction. Either way the threshold stays as written; a failed prediction goes in the log, not into a new threshold. If you run on a different CPU, ulp-level differences (the canonical lab-GPT CPU replay difference is ≤1.67e-6 for a single forward pass, Chapter 62) can compound over 120 updates, so your losses may not match the reference; report whether the *sign pattern* replicates, and treat a changed sign as a finding about fragility, not an error. **What this does not show:** whether either rate is better on other text, at another budget or model size; how much of the spread comes from initialization versus batch order (one seed changes both); or a population SD (three pairs give two degrees of freedom).

**[run here]** On a fresh clone on the x86 laptop, the six reader-path trials and `analyze_ch64.py` reproduced every digit of the table above.

Fill this table in `work/chapters/ch64/results.md` from your own `summary.json` (include unsuccessful trials as rows with status `failed`):

| Seed | Status | Control NLL | Candidate NLL | Difference | Reference difference | Raw path |
|---|---|---:|---:|---:|---:|---|

Ask: does the mean hide a sign reversal? Which random factors changed together? What uncertainty did fixed windows remove from the comparison, and what generalization did they leave untested? Do not keep adding seeds until the story improves.

### 🛠 Build: the artefact

Adopt `code/research/standards.md` and copy the [validity-audit template](../code/research/validity_audit_template.md) into `work/chapters/ch64/validity_audit.md`. Audit one earlier 🔬 result of your own: preserve its original claim, define its instrument, identify measured and missing uncertainty, and write a revised claim. Keep your `preregistration.md`, `summary.json`, `results.md`, `validity_audit.md`, `log.md`, `abstract.md` and an index line for each in `work/chapters/ch64/README.md`, with raw trials in `reader/`. Compare with the author's bundle in `runs/research/reference/ch64/` (its filled Chapter 47 audit (local/historical artifact omitted) is a retrospective example); compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # Chapter 64 done-when check
import json, pathlib, re, statistics
from datetime import datetime
d = pathlib.Path('work/chapters/ch64')
s = json.loads((d / 'summary.json').read_text())  # absent until you run analyze_ch64.py on your trials
diffs = []
for seed in (4, 5, 6):
    a, b = (json.loads((d / f'reader/lr{lr}-s{seed}/done.json').read_text())['final_val'] for lr in ('0.001', '0.003'))
    diffs.append(a - b)
assert abs(statistics.stdev(diffs) - s['paired_sd']) < 1e-12, 'summary.json does not match your reader/ trials; rerun analyze_ch64.py on them'
prereg = d / 'preregistration.md'
numbers = [float(x) for x in re.findall(r'\d*\.\d+|\d+', prereg.read_text())]
assert any(abs(x - s['threshold']) < 1e-12 for x in numbers), 'the --threshold you used is not in preregistration.md'
first = min(datetime.fromisoformat(json.loads((d / f'reader/lr{lr}-s{seed}/config.json').read_text())['started']).timestamp()
            for seed in (4, 5, 6) for lr in ('0.001', '0.003'))
assert prereg.stat().st_mtime < first, 'preregistration.md changed after your first trial started; record amendments in log.md instead'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction[^:\n]*:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert 'We examined training-seed variation in a short-budget' not in abstract, 'write your own abstract; do not copy the model'
audit = (d / 'validity_audit.md').read_text()
for other in ('code/research/validity_audit_template.md', 'runs/research/reference/ch64/validity_audit.md'):
    assert audit != pathlib.Path(other).read_text(), f'validity_audit.md is a copy of {other}'
print('Chapter 64 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 64 done-when: PASS`, and another reader, given only `work/chapters/ch64/`, can reconstruct your contrast and find the strongest validity limitation without your terminal history. On a fresh clone the check fails at its first line, because `summary.json` does not exist until you train and analyze; it keeps failing if your own six trials are missing or the summary does not match them, if the threshold you analyzed with is not the one you registered, if the preregistration was edited after training began, if the log has no scored prediction, or if the abstract or audit is copied. Passing the template tests checks rendering, not scientific validity.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* seed table, framed as **why an eval is an instrument**: **claim** (under this recipe, the paired learning-rate effect has a spread of your measured SD across training histories, and its sign is or is not stable); **why** (one seed fixes initialization and batch order together, and the instrument, final validation NLL on fixed windows, repeats exactly, so the only variation left is the training history); **evidence** (your three paired differences, mean and SD, and your registered threshold); **caveat** (three pairs, one text tail, one budget; nothing about new documents). Whiteboard the model/data/prompt/generation/scorer chain and draw separate uncertainty branches for training seeds and new documents.

Write a 150-word abstract of your own result in `work/chapters/ch64/abstract.md`, in paper voice, with your threshold and whether it was met. The author's abstract, as a model of structure rather than text to copy:

> We examined training-seed variation in a short-budget learning-rate comparison for a character-level GPT. We reused the Chapter 47 implementation, corpus split, fixed validation windows, and final-loss endpoint. Three fresh seeds paired initialization and training batches between peak learning rates of 0.001 and 0.003. Each run used 120 updates on the x86 CPU. Paired improvements were negative for one seed and positive for the other two. The mean improvement was 0.052355 nats per character, with sample standard deviation 0.047837. This exceeded our prospectively recorded prediction threshold of 0.02 for paired spread. The table illustrates how a favorable mean can coexist with a reversed comparison in an individual run. These observations concern training randomness within one recipe and validation split. They do not estimate uncertainty over corpora or establish general superiority of either learning rate. We preserve configurations, raw predictions, and analysis records so the descriptive comparison can be reconstructed and assessed.

“Why not report only the candidate's SD?” *The decision concerns a difference; paired effects retain shared training-history structure.* “What breaks your capability claim?” *We measured next-character loss on one tail, not broad capability.* “Would more seeds fix it?” *They address training variation, while new data and a revised instrument address different limitations.*

**The senior-researcher follow-up** — the question a senior colleague asks after your two minutes: “Your seed controls initialization and batch order together. If I gave you twelve more runs, how would you spend them?” *A good answer refuses to spend them all on more seeds of the same kind. It proposes a crossed design (separate initialization and batch generators, for example 2 × 2 × 3) so the two random sources can be separated, or spends some runs on a second text so the corpus branch of the whiteboard gets any data at all, and it says in advance which outcome would change the recipe decision.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch64/log.md` with the fields of the [research log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before training), setup (command, seeds, data and code hashes from any `config.json`), result (link `summary.json`, `results.md` and every trial directory, including failures), interpretation, surprise, decision, next, and protocol amendments. **Score the prediction** on a `Prediction score:` line against the threshold in your preregistration: **hit** if both your spread call (SD above or below your threshold) and your sign call (whether every seed favors `0.003`) are correct, **near** if exactly one is correct, **miss** if neither is. Do not move the threshold after seeing the table; the result is not a personal grade. Then compare with the author: the author registered a threshold of `0.02` after seeing the historical Chapter 47 seeds, and the measured `0.047837` met it (prospective protocol (local/historical artifact omitted), author's log (local/historical artifact omitted)). Whether your threshold was bolder or safer than the author's is worth a sentence in your log.

Open questions: does independent text change the ranking ([Chapter 42](42_evaluation.md))? Can separate initialization and batch generators explain the variation ([Chapter 52](52_your_research_project.md))? Which regularities survive a larger resource regime ([Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md))? How much of the field's reported seed sensitivity comes from evaluation choices rather than training ([Henderson et al. explainer](../paper/explainers/henderson_deep_rl_matters_1709.06560.md))?

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch64/log.md ABSTRACT=work/chapters/ch64/abstract.md \
  RESULTS=work/chapters/ch64/results.md RAW=work/chapters/ch64/summary.json \
  > work/chapters/ch64/critique_prompt.txt
```

Preserve the critique verbatim and your agree / disagree with evidence / next-step response in the log ([critique_prompt.md](../code/research/critique_prompt.md) explains why to wait before answering). The author's self-critique in the reference log is labelled as such; it is not independent review.

## 64.10 How Parts VI and VII fit together

> **Mental model**
>
> ```text
> design → measure → test → infer → communicate → publish
>    ↑                                             ↓
>    └────────────── critique and correction ────────┘
> ```
>
> **One sentence:** Research craft and measurement are alternating responsibilities in one loop.
> **Misconception replaced:** Finish becoming a researcher first, then add testing at the end.
> **Do now:** Choose this week's weakest arrow and one artifact that would strengthen it.

Part VI develops questions, taste, reproduction, public work, collaboration, projects, communication, and responsibility. Part VII develops evals, system evaluation, code tests, infrastructure, a project suite, and evaluation of claims. Chapter 42 supplies the metric and statistical bridge. The sequence is not a hierarchy in which measurement is a service performed after the interesting work. A measurement limitation often determines which question is worth asking.

The following is the research-track schedule. Read Chapter 64 first, then interleave the two parts under **Becoming a researcher: doing science in AI**. The Part VII chapters are [58](58_building_evals_from_scratch.md) (building evals), [59](59_evaluating_systems.md) (evaluating systems), [60](60_testing_ml_code.md) (testing ML code), [61](61_eval_and_test_infrastructure.md) (infrastructure), [62](62_project_test_and_eval_suite_for_this_repo.md) (this repository's suite) and [63](63_evaluating_research_claims.md) (evaluating claims).

| Week | Craft and measurement together | Evidence required to proceed |
|---|---|---|
| 1 | 64 standards; 36 run contract; 47 question design | Prediction, scope, baseline, and one complete run receipt. |
| 2 | 47 end-to-end experiment; 42 metrics and uncertainty | Paired effects with the uncertainty source named. |
| 3 | 48 taste; 58 building evals | A question worth deciding and a scorer checked on known cases. |
| 4 | 49 reproduction; 60 testing ML code | An agreement criterion, independent checks, and an honest mismatch log. |
| 5 | 52 project framing; 59 evaluating systems | Frozen system boundary and a pilot that could kill the idea. |
| 6 | 52 design; 61 infrastructure | Registered endpoint, stop rule, data identities, and automated receipts. |
| 7 | 49 extension; 62 project suite | A meaningful regression test and an eval sensitive to the proposed change. |
| 8 | 52 inference; 63 evaluating claims | A claim audit including selection and alternative explanations. |
| 9 | 54 communication; revisit 58–59 validity | Caption, abstract, and spoken explanation with the same bounded claim. |
| 10 | 50 public work; 51 contribution; revisit 60–62 checks | Fresh reconstruction and a reviewable artifact or contribution. |
| 11 | 55 responsible research; 53 community; 63 critique | Credit, disclosure, limitations, and a response to substantive criticism. |
| 12 | 50 release; 52 closure; 54 revision; 64 standards audit | A publication-ready package, correction plan, and next question. |

This is a proposed twelve-week practice cycle, not a measured completion-time promise. A missed gate means repair the evidence, not pretend the week succeeded. Use the [skills matrix](../code/research/skills_matrix.md) monthly to ask whether your strongest skill is hiding a weak one. Strong coding can conceal poor inference; strong prose can conceal missing receipts. Revisit the corresponding chapter rather than accumulating more unchecked results.

The deliverable is a chain that another person can follow: why this question, why this instrument, why this comparison, why this interpretation, and what would revise it. Publishing makes that chain available for correction. The next cycle should begin with the uncertainty the previous cycle exposed.

**After the twelve weeks.** [PhD research 4 §P4.5](00_phd_research_4_a_self_directed_phd.md#p45-milestones-with-observable-gates) turns these gates into the observable gates G0–G7 of a 24–36-month self-directed program.

## FAQ

1. **Can exploratory tinkering be science?** Yes. Exploration discovers patterns and candidates. Preserve the search history and distinguish the hypothesis it generated from a later test. Exploration loses value when its selected result is presented as if predicted in advance.

2. **Must every run be preregistered?** No. Keep lightweight logs for exploration. Register decisions that support consequential claims, expensive commitments, or deployment choices. State prior exposure to results. Registration constrains interpretation; it does not forbid discovery or justified amendments.

3. **How many seeds are enough?** There is no universal count. It depends on the effect worth detecting, variation, design, and decision cost. A pilot helps plan repetitions. This chapter's three pairs teach a descriptive comparison; they are not a recommended minimum for every paper.

4. **Does a deterministic run have no uncertainty?** Its fixed execution may repeat exactly. The interpretation can still depend on chosen data, configuration, hardware, or scorer. Determinism controls one process; it does not sample the settings to which you want to generalize.

5. **Are benchmarks bad because they are proxies?** No. Proxies make difficult questions measurable. Validate the interpretation, monitor changes induced by optimization, and use complementary checks where one score omits important behavior. A useful imperfect measure is better than an undefined claim.

6. **Do I need a theory before experimenting?** You need a question and an interpretable design. Descriptive work can establish a regularity worth explaining. Avoid attaching an invented mechanism afterward; state what the result organizes and what explanatory work remains.

7. **Is a negative result publishable?** A bounded, informative failure can be valuable, especially with adequate controls and reusable artifacts. Its value comes from reducing uncertainty for others, not simply from having consumed compute. Venue acceptance is a separate, uncertain outcome.

8. **Can I trust AI-generated research code?** Inspect and test it as code whose correctness is unknown. Check mathematical references, data boundaries, and saved outputs. Fluency does not validate a scorer. Responsibility for the resulting claim remains with the researcher.

9. **What if I cannot reproduce a paper?** Record the target, deviations, missing details, and attempted checks. Distinguish an unavailable artifact from a contradictory result. Ask specific questions where appropriate; do not infer misconduct from failure to match an underspecified setup.

10. **What is the first habit to adopt?** Before execution, write a prediction and a mind-changing result. After execution, attach the raw evidence and state one limitation. Then request critique. This small loop makes the larger standards actionable immediately.

## ✅ Check yourself

1. What makes a comparative AI claim scientifically vulnerable? *Specified conditions, an observable comparison, and an outcome that would weaken or reject it.*
2. How can an eval be reliable but invalid for its intended use? *It can repeat the same score while measuring a shortcut or a biased proxy instead of the intended construct.*
3. What does the SD in this chapter's paired table measure? *Observed variation in loss differences across the three paired training histories, conditional on the fixed recipe and validation text.*
4. What makes a strong-inference experiment informative? *Plausible rival hypotheses predict different outcomes under the chosen intervention.*
5. Why does an accurate scaling-law fit not establish a mechanism? *It describes a relationship in a regime; a mechanism requires evidence about how interventions produce that relationship.*
6. Why distinguish rerunning code from replicating a conclusion? *The same execution can reproduce a biased measurement; a conclusion requires a valid comparison and a specified scope.*
7. When does failure to detect improvement support practical equivalence? *When a suitable design and uncertainty analysis bound the effect within a prespecified meaningful margin, rather than merely failing to reject zero.*
8. What completes a research correction? *A preserved record, a visible corrected artifact where the claim appeared, and an explanation of which conclusions change.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. [“Karl Popper”](https://plato.stanford.edu/entries/popper/), *Stanford Encyclopedia of Philosophy*, accessed 2026-12-08. Falsifiability as the demarcation criterion; basic statements are not justified by experience; auxiliary hypotheses. Used in §64.1.
2. [“Thomas Kuhn”](https://plato.stanford.edu/entries/thomas-kuhn/), *Stanford Encyclopedia of Philosophy*, accessed 2026-12-08. Normal science as puzzle-solving; exemplars; revolutions. Used in §64.1.
3. Cronbach and Meehl, [“Construct Validity in Psychological Tests”](https://psychclassics.yorku.ca/Cronbach/construct.htm), *Psychological Bulletin* 52 (1955), 281–302, accessed 2026-12-08. Used in §64.2.
4. Platt, [“Strong Inference”](https://pages.cs.wisc.edu/~markhill/science64_strong_inference.pdf), *Science* 146 (1964), accessed 2026-12-08. “Devising alternative hypotheses; devising a crucial experiment …”. Used in §64.3.
5. Center for Open Science, [Preregistration](https://www.cos.io/initiatives/prereg), accessed 2026-12-08. Separates confirmatory (planned) from exploratory work. Used in §64.3.
6. Gelman and Loken, [“The garden of forking paths”](https://sites.stat.columbia.edu/gelman/research/unpublished/forking.pdf), 14 Nov 2013, accessed 2026-12-08. Used in §64.3 and §64.6.
7. Henderson et al., [“Deep Reinforcement Learning that Matters”](https://arxiv.org/abs/1709.06560), and Bouthillier et al., [“Accounting for Variance in Machine Learning Benchmarks”](https://arxiv.org/abs/2103.03098), accessed 2026-12-08. The second names data sampling, augmentation, initialization and hyperparameter choice as sources of variation. Used in the 🧠 block and §64.5.
8. Pineau et al., [“Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)”](https://www.jmlr.org/papers/v22/20-303.html), JMLR 22(164), 2021; NeurIPS, [Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist); [ML Reproducibility Challenge](https://reproml.org/); all accessed 2026-12-08. Used in §64.5.
9. [“Goodhart's law”](https://www.damtp.cam.ac.uk/user/mem2/papers/LHCE/goodhart.html), University of Cambridge, accessed 2026-12-08. Goodhart's wording and Strathern's 1997 restatement. Used in §64.6.
10. Feynman, [“Cargo Cult Science”](https://calteches.library.caltech.edu/51/2/CargoCult.htm), Caltech commencement address, 1974, accessed 2026-12-08. “You should report everything that you think might make it invalid.” Used in §64.6.
11. Lipton and Steinhardt, [“Troubling Trends in Machine Learning Scholarship”](https://arxiv.org/abs/1807.03341), accessed 2026-12-08. Four trends, including failure to distinguish explanation from speculation. Used in §64.6.
12. Ioannidis, [“Why Most Published Research Findings Are False”](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124), *PLoS Medicine* 2(8), 2005, accessed 2026-12-08. Used in §64.7.
13. Donoho, [“An invitation to reproducible computational research”](https://academic.oup.com/biostatistics/article/11/3/385/257703), *Biostatistics* 11(3), 2010, accessed 2026-12-08. Used in §64.8.
14. OpenAI, [“GPT-4 Technical Report”](https://cdn.openai.com/papers/gpt-4.pdf), accessed 2026-12-08. Section 2, “Scope and Limitations of this Technical Report”: “contains no further details about the architecture (including model size), hardware, training compute, dataset construction, training method, or similar.” Used in §64.8.

**Secondary sources to expand with**

- Popper, *The Logic of Scientific Discovery* (1959), and Kuhn, *The Structure of Scientific Revolutions* (1962): the books behind the two encyclopedia entries.
- Chalmers, *What Is This Thing Called Science?*, for a first course in philosophy of science; Lakatos, “Falsification and the Methodology of Scientific Research Programmes” (1970).
- Open Science Collaboration, “Estimating the reproducibility of psychological science” (*Science* 2015), and Munafò et al., “A manifesto for reproducible science” (*Nature Human Behaviour* 2017), for the replication record outside ML.
- Shadish, Cook, Campbell, *Experimental and Quasi-Experimental Designs for Generalized Causal Inference*, for validity threats; Messick, “Validity” (1989), for the modern construct-validity account.
- Raji et al., “AI and the Everything in the Whole Wide World Benchmark” (NeurIPS Datasets and Benchmarks 2021), and Jacobs and Wallach, “Measurement and Fairness” (FAccT 2021), for construct validity applied to ML benchmarks.

**Unverified claims**

- Sculley et al., “Winner's Curse?” (§64.6): OpenReview served a browser check on 2026-12-08, so the paper was again not read; the paragraph keeps its limited-retrieval label.
- Campbell's “Assessing the Impact of Planned Social Change” PDF (§64.6), the Kaplan et al. and Hoffmann et al. arXiv pages (§64.4) and the Claerbout page (§64.8; a copy is archived in `runs/64/sources/`) were not re-opened in this pass: (unverified) today.

Previous: [Chapter 38: Study guide: how to learn all of this ←](38_study_guide.md)

Next: [Chapter 47: How research actually works: an experiment, end to end →](47_how_research_works.md)
