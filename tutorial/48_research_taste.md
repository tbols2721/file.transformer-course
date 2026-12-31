# Chapter 48: Research taste: finding questions worth answering

> **Level:** 301–401. Assumes Chapters 19–20, 36 and 37: you have built a GPT, inspected its internals, and compared recorded training runs.
> **Goal:** Turn observations into falsifiable questions, choose a small portfolio under your actual resource constraints, and improve your choices using predictions and feedback.
> **Code:** [taste_experiment.py](../code/research/taste_experiment.py), [taste_inventory.py](../code/research/taste_inventory.py), [pitch_template.md](../code/research/pitch_template.md), [taste_log.md](../code/research/taste_log.md), and [test_research_48.py](../code/research/test_research_48.py). · notebook: [notebooks/nb48_research_taste.ipynb](../notebooks/nb48_research_taste.ipynb)

---

You can implement a Transformer and still spend months answering a question nobody needs answered. You can also dismiss a useful measurement because it does not introduce an architecture. This chapter practices the decision that comes before implementation: what uncertainty deserves your next experiment?

**Research taste** is the ability to predict which questions will be both answerable and consequential. Answerable means an affordable observation could distinguish plausible explanations. Consequential means the answer changes a belief, a design, or somebody's next action. Neither requires training a frontier model. Both require a reader who can explain what would change after seeing your result.

The chapter's measurements are **[run here]**, on the author's x86 CPU workstation. No Spark or cloud jobs were run. Proposed extensions are **[expected]**, not completed experiments. Scores and practice schedules are recommendations or **(my estimate)**, not measured laws of researcher development. Paper facts are **[from docs]** with fetched sources; interpretations of the question-generating move are ours. The report (local/historical artifact omitted) records evidence and limitations.

### 🧠 Think: the question behind this chapter

How do you choose an experiment whose outcome changes your mind, and how do you know your judgment about that is any good? Labs face a concrete version daily: they screen recipes with short, cheap runs and then commit long runs to the winner, betting that the short-run ranking survives. [Dodge et al. (2019)](../paper/explainers/dodge_show_your_work_1909.03004.md) showed that a reported winner often reflects how much search was done rather than the method; the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) shows a copied recipe whose ranking changed once the budget was held fixed differently. We borrow its habit of making the constraint explicit ([paper](https://arxiv.org/abs/2203.15556)), not its large-scale conclusion. Taste, in this chapter, is the measurable skill of forecasting such outcomes before you run them.

Write a prediction before reading §48.5: will increasing the maximum learning rate from `0.001` to `0.003` lower final validation loss after 60 updates of our tiny lab GPT? Prediction: ____ (write it in your log before continuing). Give a direction, a plausible loss difference in nats (the natural-log cross-entropy unit of [Chapter 16](16_probability_and_information_theory.md)) with a range, and a probability for the directional claim. Do not revise the entry after seeing the table; the 🔬 block will ask you for a second, harder forecast once you have seen it.

## 48.1 Taste is a portfolio of bets

> **Mental model**
> ```text
> observations -> candidate questions -> small tests -> evidence
>                        |                                |
>                   limited budget <--- revised bets <---+
> ```
> **Model:** Allocate effort across bets whose outcomes can change a decision.
> **Replaces:** A good researcher waits for one brilliant idea and then commits completely.
> **Do now:** Name a question you would stop pursuing after a particular negative result.

**What actually happens, step by step.** You notice friction: a curve bends, a copied setting fails, a faster kernel does not make an application faster. You invent explanations. You find the cheapest observation that separates them. You decide whether the distinction matters enough to justify the observation. You run the test, update your understanding, and either deepen the question or stop. Taste is visible in those allocations, including the work you decline.

A **portfolio** is a set of bets with different risks and dependencies. Here it might contain a training question you can test immediately, a hardware question requiring a supported kernel, and a correctness question whose answer does not depend on better model quality. If every proposal needs the same unavailable accelerator, you have several titles for one blocked bet. If every proposal merely varies learning rate, a shared mistaken assumption may invalidate the whole collection.

An answerable question has an intervention or discriminating observation. “How can we improve intelligence?” supplies neither. “At fixed training tokens, does the learning-rate ranking reverse when the run is extended?” supplies a variable, an endpoint and an alternative outcome. The second question can still be unimportant. Add a consequence: the answer determines whether a cheap screening run can choose settings for your capstone. Now somebody has a decision to make.

A consequential question need not produce a positive result. Suppose your quantized model is smaller but decoding is no faster. That can be useful if you establish which operation dominates latency and identify the workload where compression helps. It is less useful if you only record a disappointing stopwatch number without the model version, batch, context, backend or synchronization procedure. The value lives in the distinction the evidence supports, not in whether the intervention wins.

A simple decision expression is useful even without numerical probabilities:

$$
\text{value of a test} = \text{expected improvement in the next decision} - \text{cost of obtaining the evidence}.
$$

“Expected” means averaged over plausible outcomes, including failure. This is a planning model, not a computable oracle. You usually cannot assign defensible monetary values to scientific understanding. Use the expression to ask whether either outcome would alter the next step. A beautifully controlled experiment whose result cannot change anything is probably a low-priority experiment.

You can practice taste because its components leave observable errors. You predicted the experiment would be feasible; dependency installation consumed the budget. You predicted a negative result would be informative; your measurement could not distinguish the alternatives. You predicted the result would matter; a potential user already had a simpler solution. Exposure supplies candidate patterns. Feedback shows where your application of those patterns failed. Repeated reading without recorded predictions supplies much less feedback: after seeing a result, nearly any story can feel obvious.

Do not confuse taste with agreement with fashionable work. A question can be unfashionable and well chosen, or fashionable and well chosen. Ask what evidence would make a knowledgeable skeptic update. Then ask whether you can obtain that evidence. Your constraint is not an embarrassment to hide in the appendix; it determines which questions you are qualified to answer with this experiment.

## 48.2 Ten case studies: reconstruct the question, not the legend

> **Mental model**
> ```text
> existing recipe -> hidden assumption -> changed formulation
>                                            |
>                                  discriminating comparison
> ```
> **Model:** A useful reading extracts the assumption and the test that challenged it.
> **Replaces:** Breakthrough papers are stories about unusually inspired people.
> **Do now:** Cover a paper's conclusion and write its strongest competing explanation.

**What actually happens, step by step.** Read the problem statement. Identify what the proposed method changes. Inspect the baseline and evidence. Reconstruct a question that would have made that comparison worthwhile before the answer was known. Finally, transfer the move to your system without importing the paper's conclusion. These are evidence-based reconstructions of research logic, not claims about private conversations or the exact moment an author had an idea.

### Attention Is All You Need: remove the assumed component

**[from docs]** [The paper](https://arxiv.org/abs/1706.03762), §§1–2 and §4, presents attention-based sequence transduction without recurrent or convolutional sequence mixing. Its [explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) connects that change to parallelism and paths between token positions. “Remove the thing everyone assumed” is a useful prompt, but “everyone believed recurrence was necessary” is too strong: the paper itself discusses convolutional and other alternatives. The supported question is whether attention could carry the sequence-modeling job effectively without recurrence.

First separate a component's function from its implementation. Recurrence gives a mechanism for passing information across positions; that function remains necessary after the implementation changes. Then compare quality and computational behavior, not just parameter count. In your GPT, the transferable move is to name what a component does before removing it. If you remove positional information, a failed experiment must distinguish inability to represent order from an optimization or evaluation bug. An ablation becomes research when it discriminates a claim about necessity.

### Scaling laws: measure a trend rather than a winner

**[from docs]** [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) studies relationships among loss, model size, data and training compute. The [explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md) emphasizes the regimes and conventions behind the fitted relationships. “Measure the trend nobody plotted” is the move, not a historical claim that earlier researchers never drew scaling curves. The key change in question is from “which configuration won?” to “what predictable relationship governs a family of configurations?”

First choose comparable axes and a stable measurement. Then vary resources systematically, inspect the residuals from the proposed relationship, and test predictions away from fitted points. For your lab GPT, a line fitted through a few near-identical runs is descriptive evidence, not a scaling law. A more useful initial question is whether the ordering by capacity remains consistent when tokens and evaluation text are controlled. The move teaches you to seek structure across runs while remembering that a fit inherits the experiment's domain.

### Chinchilla: re-examine a copied recipe

**[from docs]** [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) revisits parameter-versus-token allocation at fixed training compute. The [explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) describes multiple estimation approaches and the importance of training schedules. The question was not merely whether more data helps. It was whether an allocation that looked sensible under one empirical recipe remained optimal under a better-targeted comparison.

The move begins with a constraint. Increasing model size spends compute that could instead buy more training. You cannot attribute a result to capacity without specifying the resource held fixed. For your capstone, inspect a copied default and ask which objective originally justified it. A training-compute optimum can differ from an inference-cost optimum. A short training run can rank learning rates differently from a longer one. Your small experiment can test that local dependency; it cannot establish the large-model optimum by analogy.

### FlashAttention: look at the hardware, not only FLOPs

**[from docs]** [FlashAttention](https://arxiv.org/abs/2205.14135) makes exact attention more efficient through awareness of memory traffic, using tiling and recomputation. Its [explainer](../paper/explainers/dao_flashattention_2205.14135.md) separates arithmetic work from transfers between memory levels. The question appears when an operation-count model fails to explain elapsed time. Reducing mathematical work is not the only route to a faster computation.

First locate the expensive movement of intermediates. Then reorganize the computation so data already near the arithmetic units does more useful work before being evicted. Verify numerical agreement as well as latency. On the Spark, the transferable question is which resource limits your actual batch and sequence shape. Do not label a workload memory-bound merely because the paper studied memory traffic. A profile and a workload-dependent prediction make that explanation testable; a generic architecture diagram does not.

### LoRA: hypothesize structure in the update

**[from docs]** [LoRA](https://arxiv.org/abs/2106.09685) freezes pretrained weights and learns low-rank update factors. The [explainer](../paper/explainers/hu_lora_2106.09685.md) distinguishes the rank of the adaptation update from the rank of the original weight matrix. The question challenges the assumption that adapting a large model requires an unconstrained trainable change to every weight. It proposes a structural restriction whose adequacy can be tested.

First identify the object that might be simple: the change, rather than the full pretrained function. Then constrain that object and compare against an appropriate adaptation baseline. For your work, ask which layers or tasks break the restriction, and match tuning effort before concluding that one method is better. A failed low-rank adaptation can reveal a useful boundary only if data, optimizer, target layers and training budget are recorded. “It did not work” without those controls is an implementation diary.

### RoPE: reformulate an existing need

**[from docs]** [RoFormer](https://arxiv.org/abs/2104.09864) uses rotations to encode position so query–key interactions express relative position. The [explainer](../paper/explainers/su_roformer_rope_2104.09864.md) explains the rotation identity and its limits. The problem of position already existed; the question was whether a different mathematical formulation could satisfy useful properties together. A cleaner formulation can create practical opportunities without inventing a new task.

Start with requirements: sensitivity to order, interaction with attention, and behavior under changes of position. Derive what the proposed transformation guarantees, then test what it does not guarantee. In your GPT, the rotary identity does not prove reliable extrapolation to arbitrarily long contexts. Separate the algebraic property from the learning claim. This distinction often generates the next question: which observed failure comes from the representation and which comes from the training distribution?

### DPO: eliminate a component by solving for it

**[from docs]** [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) derives a preference objective using the relationship between rewards and the optimal reference-regularized policy. Its [explainer](../paper/explainers/rafailov_dpo_2305.18290.md) follows the substitution that removes the need for a separately trained reward model in the described procedure. This is an inversion move: solve the idealized problem, then use the solution's structure to redesign the training objective.

First write the optimization problem and assumptions. Rearrange the optimal-policy relation. Substitute it into the preference model and examine what cancels. Then test whether the resulting training procedure behaves well under finite data and imperfect models. The transferable habit is to ask whether an expensive intermediate is genuinely necessary or merely inherited from one formulation. Do not infer that all preference learning is solved, or that distribution shift vanishes, because a component disappears from the training loop.

### Speculative decoding: exploit an asymmetry

**[from docs]** [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) uses a draft model and target-model verification with a correction procedure that preserves the target distribution under its assumptions. The [explainer](../paper/explainers/leviathan_speculative_decoding_2211.17192.md) separates proposing a sequence from evaluating a proposed sequence. The question emerges from an asymmetry: the target can score positions in a draft together even though ordinary autoregressive sampling creates them sequentially.

First identify what can be guessed cheaply. Then identify what can be verified efficiently, including rejected guesses. Finally prove or test the property that the correction must preserve. For your inference experiments, draft accuracy alone is insufficient: draft cost, verification cost and accepted work determine whether latency improves. A useful negative result locates the workload where the extra mechanism loses. It does not refute speculative decoding everywhere, and preserving a distribution does not promise identical generated strings.

### Mixture of Experts: decouple two scalings

**[from docs]** [The sparsely gated MoE paper](https://arxiv.org/abs/1701.06538) separates stored expert capacity from the experts activated for an input. Its [explainer](../paper/explainers/shazeer_sparsely_gated_moe_1701.06538.md) also identifies routing, load balance and communication as practical problems. The original experiments used recurrent architectures; do not rewrite the history as the introduction of a Transformer MoE. The research move is to ask whether quantities that usually grow together must remain coupled.

First identify the coupling: more dense capacity ordinarily means more computation for each example. Introduce conditional computation. Then account for the costs that moved elsewhere, including expert storage and routing. On your available machine, active parameters do not determine whether the full model fits. A small routing experiment can investigate imbalance; it cannot establish a distributed throughput advantage without the relevant execution environment. The taste lesson is to inspect the bill after a proposed decoupling.

### Induction heads: look inside the computation

**[from docs]** [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) investigates heads that support continuation of repeated patterns. The [explainer](../paper/explainers/olsson_induction_heads_2209.11895.md) distinguishes causal evidence in small attention-only models from weaker evidence in larger models with feed-forward layers. The question moves from whether performance improves with context to what internal computation could produce that improvement.

First specify a behavior on a controlled input. Identify candidate components. Intervene on them and measure the predicted behavioral change. Check alternative effects of the intervention, including general damage and backup mechanisms. In your lab GPT, a striking attention heatmap is a hypothesis generator, not a causal explanation. Repeated-token tests, matched ablations and explicit failure cases turn inspection into a research question. The boundary between observation and intervention is part of the result, not a disclaimer appended afterward.

### A vocabulary for generating your own questions

The table is a set of prompts, not a ranking of kinds of science. Several moves can describe one paper. A “new architecture” may be a removal, a transfer and a decoupling simultaneously. Use the move to expose an assumption; do not force a paper into a category for its own sake.

| Move | Ask this of your system | Evidence that would make it useful |
|---|---|---|
| Remove | Which component is assumed necessary? | Matched ablation with a function-preserving control |
| Scale | Where does a relationship change regime? | Comparable runs across a resource axis |
| Measure | Which important quantity is missing from the plot? | Validated instrument and an actionable pattern |
| Invert | Can I solve for the intermediate instead? | Derivation plus tests of its assumptions |
| Decouple | Which costs need not grow together? | Full accounting of where the cost moves |
| Exploit asymmetry | What is easier to verify than generate? | Correctness plus total latency including failures |
| Look inside | What computation produces this behavior? | Intervention that discriminates mechanisms |
| Unify | Can one formulation explain several recipes? | Distinct predictions from a shared model |
| Transfer from another field | Does a known method fit this structure? | Explicit mapping and checks where it breaks |
| Fix the metric | Does the score measure the intended outcome? | Ranking changes linked to actual decisions |
| Make it cheap | Can a proxy preserve the decision? | Proxy ranking checked against the expensive test |
| Make it reproducible | Which hidden choice changes the claim? | Independent rerun with controlled variation |

A practical transfer example is treating an inference pipeline as a queueing problem: arrival rate and service time matter in addition to single-request latency. That does not entitle you to import a queueing formula without checking its assumptions. State the mapping, identify where real requests violate it, and predict a workload where the approximation should fail. A failed transfer can still teach you which part of the system the original theory omits.

## 48.3 Anti-patterns: questions that cannot pay back their cost

> **Mental model**
> ```text
> proposed win -> strongest alternative explanation -> decisive control
>      |                                                |
> no changed decision                              keep or reject
>      v
>   redesign
> ```
> **Model:** A proposal earns effort by surviving a plausible explanation that would make it uninteresting.
> **Replaces:** Any score improvement is automatically a research contribution.
> **Do now:** Write the sentence a skeptical reader would use to dismiss your current proposal.

**What actually happens, step by step.** State the intended claim. Construct the simplest explanation under which it would be misleading. Design a comparison that separates them. If you cannot afford that comparison, narrow the claim or choose another question. The goal is to avoid spending the whole budget discovering that your experiment could never have settled the issue.

**Incremental tuning** is not inherently bad. Your model needs a reasonable learning rate. The anti-pattern is presenting a selected setting as a general insight without a question about why the setting matters. A sweep can become research when it maps a failure boundary, identifies an interaction, or validates a cheaper selection procedure. Before running it, write the conclusion you could defend if every setting tied. If the only possible output is “we found a winner,” you are probably optimizing a system rather than studying a mechanism. Both can be useful; label them accurately.

**Benchmark chasing** replaces a decision with a public ordering. Repeatedly choosing interventions based on the same evaluation makes that evaluation part of your development process. A small improvement may reflect selection, contamination, or a changed prompt rather than the mechanism you claim. Keep an untouched evaluation for the final procedure and record all screened variants. If you cannot support a generalization claim, publish the narrower engineering observation: this configuration improves this recorded workload under these conditions.

**“We tried X on Y”** names an action but not an uncertainty. Why should X behave differently on Y? Which property of Y creates that expectation? For example, testing low precision on a workload with unusual activation outliers suggests a mechanism and a failure prediction. Merely testing a fashionable quantizer on another model may still provide useful compatibility work, but novelty needs a literature check. A reproducible compatibility report is preferable to pretending the combination is a new algorithm.

**Unfalsifiable framings** can explain any result. “The model learns richer representations” needs an operational definition: what observable property would increase, and what outcome would contradict the statement? “More efficient” must identify the resource and quality constraint. “More robust” must name a perturbation distribution and baseline. If you move those definitions after seeing results, retain the old definitions in the log and label the new analysis exploratory. Otherwise the experiment quietly changes questions while keeping the appearance of a successful prediction.

**Compute you do not have** makes some questions unavailable, not merely difficult. Seek a smaller mechanism test whose assumptions you can defend, or a measurement on an existing model. A CPU DDP correctness experiment is valid for correctness under its backend and tolerances, not for multi-GPU speed; a proxy earns promotion by predicting something checked at the target scale.

Use the **honesty test** before investing: if the method loses, can you publish essentially the same question, setup and comparison, changing only the results and interpretation? If not, decide whether the problem is a weak question, a weak instrument, or a private optimization task. Negative results are informative only when they discriminate. A broken implementation, an insensitive metric and an absent effect can all produce a flat curve; reporting that curve alone cannot tell them apart.

| Symptom | Likely problem | Repair before another run |
|---|---|---|
| Every candidate sounds important | No named decision-maker | Identify whose action differs between outcomes |
| A negative result means “try harder” | No stopping rule | Define a falsifier and what you will stop doing |
| The best seed is the headline | Selection is hidden | Show paired repetitions and the selection process |
| Speed improves but quality shifts | Comparison axis changed | Fix quality or publish the tradeoff explicitly |
| The model is too small to be relevant | Transfer assumption is missing | Test a mechanism and state the scale boundary |
| Every explanation fits the plot | Measurement lacks discrimination | Add a control with opposing predictions |
| Setup consumes the project | Dependency risk was ignored | Pilot installation and one batch before promotion |

The repairs often shrink the title, usefully: “a phase-specific latency audit of a supported quantized backend” tells a reader what evidence to expect; “solving efficient inference” tells them almost nothing.

## 48.4 The question funnel: generate broadly, commit narrowly

For problem choice and discriminating experiments, read [Hamming](../paper/explainers/hamming_you_and_your_research_1986.md), [Alon](../paper/explainers/alon_choose_scientific_problem_2009.md), [Platt](../paper/explainers/platt_strong_inference_1964.md).

> **Mental model**
> ```text
> 30 questions -> vetoes -> I x F x N x T -> 3 pitches -> first tests
>                   |                              |
>             keep rejection reason         independent risks
> ```
> **Model:** Generate without defending; select using constraints and the value of either outcome.
> **Replaces:** Start implementing the first question that sounds exciting.
> **Do now:** Open the candidate file and challenge one feasibility score with an actual dependency.

**What actually happens, step by step.** Set an hour as the generation ceiling. Apply the moves table to the lab GPT, Spark quantization and DDP scaling. Write questions before solving them. Remove candidates with fatal resource or measurement gaps. Score the survivors, then select a portfolio rather than mechanically taking the largest products. Write pitches that make the first test and negative outcome concrete.

We did the generation for real: questions.md (local/historical artifact omitted) contains thirty distinct candidates, ten per area, with moves, scores and dispositions. Its JSON source (local/historical artifact omitted) and score output (local/historical artifact omitted) make the arithmetic inspectable. This was an author-generated session within an hour ceiling, not a claim that a human brainstorm was timed for a full hour. The file records that distinction. For your repetition, record actual start and finish times; the hour is a practice constraint, not a measurement of how fast ideas ought to arrive.

Use four ordinal ratings: **I**, interesting; **F**, feasible; **N**, informative if negative; **T**, scoped to a two-week investigation. An ordinal rating describes an order, not a calibrated probability. Our [filter checklist](../code/research/question_filter.md) defines the anchors from zero through three. Zero means veto. Higher values mean a stronger reason to proceed. The product encourages noticing a single weak factor; it does not estimate scientific impact.

$$
S(q)=I(q)\,F(q)\,N(q)\,T(q).
$$

Here $q$ is one candidate question and $S$ is a screening score. **[run here]** Recomputing the selected rows gives:

```text
G01 I/F/N/T=2/3/3/3 product=54
Q03 I/F/N/T=3/2/3/3 product=54
D01 I/F/N/T=2/3/3/3 product=54
```

These inputs are **(my estimate)**; only multiplication is measured by the script. G01 has a ready training path. Q03 has a stronger immediate deployment consequence but a backend dependency **(unverified)** until the pilot. D01 has a cheap correctness path and needs a meaningful negative control to extend existing work. Equal products do not make the questions equivalent. Several unselected candidates tie them; we selected different dependencies and kinds of evidence.

The resource filter is concrete. “Fits on a Spark” means weights, active tensors, cache and temporary buffers fit for the specified workload, using software that actually supports the device. “Within $50 on Brev” is a budget ceiling supplied by this exercise, not a quoted rental price. Before any paid experiment, obtain the live all-in price, bound runtime including setup and storage, and obtain explicit authorization. No instance was created here. Questions that require GPU DDP timing remain conditional; the Spark alone cannot provide a multi-GPU comparison.

The two-week constraint includes literature checking, environment setup, measurement validation, analysis and writing. It does not mean train for two weeks and begin thinking on the last day. The first result should arrive early enough to reveal that the design was wrong. A good first test is often a positive control: can the detector find a behavior deliberately inserted into synthetic data? Can the benchmark detect a deliberately slower path? A negative result from an unvalidated instrument is weak evidence.

### The selected pitches

**G01 — Does a short run choose the right training recipe?** The lab-GPT owner needs to know whether a cheap learning-rate screen can select the capstone schedule. Using [Chapter 36.5](36_experiments_one_gpu_to_many.md#365-sweeps-systematic-repetitions-not-bigger-guesses) as the baseline, I will compare the ordering of fixed learning-rate schedules at a short and a longer matched-token endpoint, with paired initialization and training-window seeds. I predict the higher schedule wins early but treat ranking persistence as unresolved. If the ordering changes, short-run selection needs a budget qualification; if it persists, the result supports this limited screening regime. The first test is §48.5's CPU comparison. The extension is **[expected]**: fixed endpoints, no post-result retuning, a two-week calendar cap, and a written limit on total training time after the pilot. The deliverable is a paired loss table and a scoped recommendation, not a universal learning rate.

**Q03 — Where does compression actually save inference time?** A Spark user choosing a deployment format needs phase-specific latency at acceptable quality. Starting from the same checkpoint and tokenizer, I will compare a supported weight-only quantized backend with its higher-precision baseline, holding prompts, batch and generated length fixed while reporting prefill, decode, memory and held-out loss separately. I predict the benefit depends on phase and workload; a smaller file alone will not establish speed. The first **[expected]** test is backend support, numerical sanity and a bounded warmed timing pilot. If latency does not improve, the result will identify whether conversion, kernels or another operation dominates, or explicitly leave the cause unresolved. The two-week deliverable is a reproducible workload boundary. GPU work requires the Chapter 27 lock and timeout; no speedup is promised before the pilot.

**D01 — Can the correctness check detect the mismatch it claims to prevent?** Before interpreting DDP speed or quality, I need assurance that DDP and accumulation represent the same update. [Chapter 36.7](36_experiments_one_gpu_to_many.md#367-many-gpus-processes-data-and-synchronized-updates) already tests canonical batch partitioning, so repeating its positive case is replication, not novelty. I will extend that comparison with an intentional data-order mismatch, recording per-layer gradient differences at a fixed initial state before an optimizer step. The **[expected]** prediction is agreement for the matched case and detectable disagreement for the corrupted case. If the diagnostic misses the corruption, it is inadequate regardless of a reassuring baseline. The first tests use CPU processes, with no GPU speed claim and no rental dependency. The two-week deliverable is a checked diagnostic and a failure example; an extension to GPU timing is a separate decision.

The reusable [pitch template](../code/research/pitch_template.md) asks for the unresolved risk, the falsifier and the action following failure. Fill every field before a full run. It is acceptable to say that feasibility is unresolved; then the pitch's first experiment must resolve feasibility. Do not quietly upgrade “a plausible pilot” to “a completed study” when talking to a potential collaborator.

Notice how the funnel changes behavior. The frontier-pretraining candidate receives a zero resource score and is rejected. A checkpoint-continuation question is rejected as new work because Chapter 36 already tests it. Several metric questions are folded into the selected studies instead of becoming additional projects. Rejecting and combining questions is work: it protects enough time to obtain interpretable evidence for the questions that remain.

**Framed as a research result:** the question was which of thirty candidates deserves two weeks. The answer is the I×F×N×T table plus vetoes in questions.md (local/historical artifact omitted): three products of `54` survive, every rejection keeps its reason, and the frontier-pretraining and already-answered checkpoint candidates are ruled out. It does not show that the survivors are the *best* questions: the ratings are ordinal estimates, testable only by scoring them later against what the projects delivered.

## 48.5 Calibrate taste against outcomes

> **Mental model**
> ```text
> dated prediction -> fixed protocol -> observations -> prediction score
>        ^                                                   |
>        +------------- changed assumptions <----------------+
> ```
> **Model:** Compare your expectations with outcomes before rewriting the explanation.
> **Replaces:** Understanding a result afterward proves you could have anticipated it.
> **Do now:** Save your directional prediction and plausible range before reading the output.

**What actually happens, step by step.** Define the event and endpoint. Record a probability and a numerical forecast. Run the fixed protocol. Score the event separately from the size. Explain the largest surprise using assumptions you can test. Keep the original record. A forecast log makes errors legible; it does not make one correct guess evidence of exceptional judgment.

### 🔬 Do: an experiment, end to end

**The reference forecast.** Hypothesis: a higher learning-rate schedule should reduce undertraining at our short endpoint. Before training, the author saved probability `0.80` that mean final validation loss at maximum LR `0.003` would be below that at `0.001`; predicted difference: `−0.15` nats, plausible range `[-0.30, -0.05]`. This is an informed forecast: Chapter 36's published sweep was already read. It is not a blind discovery or a test of independent human forecasting.

**Design.** Reuse Chapter 36's trainer through a directory adapter. Vary only the scale of its warmup/cosine learning-rate schedule. Use seeds `0, 1, 2`, `60` updates, batch `4`, block `32`, width `32`, one layer, four query heads, two KV heads and FFN width `80`. Warm up for `6` updates; evaluate every `20` with `4` fixed validation batches. These are declared design choices. Match data, initialization within seed, batch draws, optimizer and final endpoint. CPU float32 is explicit. Stop after the six planned runs.

The reference was made from the repository root with these commands (default output `runs/48/calibration`):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/taste_experiment.py register
OMP_NUM_THREADS=4 timeout 180 .venv/bin/python code/research/taste_experiment.py run
OMP_NUM_THREADS=4 .venv/bin/python code/research/taste_experiment.py summarize
```

All three steps refuse to overwrite existing files, so the reference is safe (`summarize` prints its result and keeps an existing `summary.txt`); your own run below uses `--out`. The results-table template is [calibration_results_template.md](../code/research/calibration_results_template.md).

**[run here]** Reference summary, computed from final metrics:

```text
seed baseline_0.001 higher_0.003 delta_nats
0 3.706527 3.323990 -0.382537
1 3.750464 3.321140 -0.429324
2 3.686222 3.340684 -0.345538
mean_losses=3.714404,3.328605
mean_delta=-0.385800 paired_sample_sd=0.041988
predicted_delta=-0.150000 absolute_error=0.235800
event=1 probability=0.80 brier=0.040000 interval_hit=False
scope=CPU, tiny GPT, fixed validation windows; no test-set or GPU claim
```

The direction was right; the magnitude forecast missed. A reversed ordering at a longer preregistered endpoint would change the screening recommendation; an implementation mismatch would invalidate the comparison rather than count as evidence against the learning-rate hypothesis.

**Your experiment. Research move: a calibrated forecast of an untested extension, scored with a proper scoring rule.** Pitch G01 asks whether the ranking survives a longer run; nobody has printed that result in this book, so your forecast can fail. **Hypothesis:** the higher schedule still wins at 240 updates, but by less, because the baseline is less undertrained. **Prediction:** copy your 🧠 line into `work/chapters/ch48/log.md`, then add a second `Prediction:` line for 240 updates (probability that `0.003` still wins, mean paired difference, interval) and enter the same numbers into `prediction.json` below, before training. **Design:** the reference with `steps=240`; seeds `0, 1, 2`, paired; no retuning.

**[run here]** (CPU, about 5 s). Replace `P`, `D`, `LO`, `HI` with your numbers; left unfilled, the edit fails.

```bash
mkdir -p work/chapters/ch48
OMP_NUM_THREADS=4 .venv/bin/python code/research/taste_experiment.py register --out work/chapters/ch48/mine
.venv/bin/python - <<'EOF'   # your forecast replaces the author's, before training
import json, pathlib
p = pathlib.Path('work/chapters/ch48/mine/prediction.json'); r = json.loads(p.read_text())
r.update(steps=240, probability=P, predicted_delta=D, interval=[LO, HI],
         prior_exposure='Saw the 60-update reference before forecasting 240 updates.')
p.write_text(json.dumps(r, indent=2) + '\n')
EOF
OMP_NUM_THREADS=4 timeout 300 .venv/bin/python code/research/taste_experiment.py run --out work/chapters/ch48/mine
OMP_NUM_THREADS=4 .venv/bin/python code/research/taste_experiment.py summarize --out work/chapters/ch48/mine
```

`register` without `--out` writes into the reference directory; always pass `--out`. **Metric:** mean paired difference in final validation loss, `0.003` minus `0.001`, in nats (negative favours the higher schedule). **Error bar / variance source:** three paired seeds, summarized by the paired sample SD; validation-window and corpus uncertainty are excluded. **Scoring:** Brier $(p-y)^2$ for direction, interval hit for size. **What would change your mind:** a positive mean difference means the 60-update screen picked the wrong schedule for longer runs, so G01's recommendation needs a budget qualification; a difference within one paired SD of zero means the screen's magnitude does not transfer even if its sign does. **What this does not show:** the full capstone budget, other corpora, or your calibration, which one Brier score cannot establish.

Fill this table in `work/chapters/ch48/results.md` (the 60-update row from the reference above, the 240-update row from your `summary.txt`):

| Endpoint | Seeds | Mean Δ (nats) | Paired SD | Your P(direction) | Event | Brier | Interval hit |
|---|---|---:|---:|---:|---:|---:|---|
| 60 updates (reference) | 0,1,2 | | | 0.80 (author) | | | |
| 240 updates (yours) | 0,1,2 | | | | | | |

### What the score does and does not tell you

For a binary event with forecast probability $p$ and observed outcome $y$, the **Brier score** is $(p-y)^2$. Lower is better. Here $y=1$ because the mean difference was negative. The script computes `0.040000`; it also computes the absolute error of the magnitude prediction. A correct direction can coexist with a poor size forecast. Calling this a complete “hit” would erase the information we most need. In the log's hit/near/miss vocabulary it is **near**: right direction, wrong size.

The paired difference for a seed subtracts losses from runs sharing initialization and training-window draws. Pairing removes some irrelevant variation from the comparison. The displayed sample standard deviation describes variation among those differences; it is not a confidence interval, and it does not include uncertainty over corpora, architectures or hardware. All runs use the same validation-window generator. That improves comparability but narrows the interpretation to those windows. No final test set was consulted, and no population-wide statistical claim follows.

A single Brier score does not establish calibration. Calibration asks whether events assigned similar probabilities occur at similar frequencies over many resolved forecasts. Keep all forecasts, including inconvenient misses and unresolved events. Predefine what counts as resolved. Otherwise it is easy to delete difficult cases and manufacture a flattering record. Group forecasts by kind—optimization, systems latency, data effects—because good intuition in one regime need not transfer to another.

The code keeps the original trainer's configuration, environment, metrics and checkpoints. Its adapter redirects the runner's directory factory into `runs/48/`; it does not copy and subtly alter the optimizer loop. The manifest (local/historical artifact omitted) hashes the prediction, adapter and trainer. This provides an audit trail, not cryptographic proof of an externally registered forecast. The terminal sequence and saved prediction are the evidence that the forecast preceded these runs.

**Framed as a research result:** §48.5 asked whether a forecast written before training would match the outcome. The summary answers: direction hit (Brier `0.040000`), magnitude missed. That rules out calling the forecast a plain "hit" or the forecaster calibrated on effect size here; one resolved event says nothing about calibration in general, which is why you keep scoring forecasts.

### Read results before the discussion

After reading a paper's problem and method, pause before its results and predict the key comparison. Then read the results and write the narrowest supported claim before reading the discussion. Discussions propose interpretations; separating your first interpretation makes it easier to notice when persuasive language extends beyond the evidence. You are allowed to agree after checking. The exercise trains independent comparison, not reflexive skepticism.

For each figure, identify the axis, unit, baseline, selected subset and uncertainty source. Ask what missing panel would challenge the conclusion. For a systems paper, compare end-to-end performance with the isolated kernel. For a model paper, separate data, optimization and architecture changes. For interpretability, separate correlational detectors from interventions. These questions convert exposure into reusable predictions rather than a collection of remembered paper titles.

### Inspect recent work without inventing a current library

The checked-in library has topical directories, not a “newest” folder. We therefore construct a reproducible newest-first view from first-submission arXiv identifiers. **[run here]** newest_library.txt (local/historical artifact omitted) records the ten entries produced by `taste_inventory.py`. This is not a list of ten papers published this calendar year. Revision dates differ: **[from docs]** [DeepSeek-R1's record](https://arxiv.org/abs/2501.12948) has an initial submission in 2025 and a revision in 2026, which the local explainer explicitly follows.

The table's dates and descriptions are **[from docs]**, using the linked fetched paper records and local explainers. The move assignments and proposed follow-up questions are our interpretations. A technical report can use several moves and bundle many interventions; a strong final system does not identify which intervention caused the result.

| Local recent reading, first-submission year | Question-generating move | What to inspect rather than merely admire |
|---|---|---|
| [Qwen3](../paper/explainers/yang_qwen3_technical_report_2505.09388.md), [2025 source](https://arxiv.org/abs/2505.09388) | Unify | Thinking and non-thinking behavior; where does spending more inference budget help? |
| [DeepSeek-R1](../paper/explainers/guo_deepseek_r1_2501.12948.md), [2025 source](https://arxiv.org/abs/2501.12948) | Remove | Distinguish Zero's removal of preliminary supervised post-training from R1's full pipeline |
| [DeepSeek-V3](../paper/explainers/deepseek_v3_2412.19437.md), [2024 source](https://arxiv.org/abs/2412.19437) | Decouple | Routing balance versus prediction objective; which ablation isolates the claimed benefit? |
| [Llama 3 report](../paper/explainers/dubey_llama3_herd_2407.21783.md), [2024 source](https://arxiv.org/abs/2407.21783) | Scale | Which data and recipe choices accompany capacity, preventing a simple architecture attribution? |
| [FlashAttention-3](../paper/explainers/shah_flashattention3_2407.08608.md), [2024 source](https://arxiv.org/abs/2407.08608) | Exploit asymmetry | Hardware-specific overlap and low precision; which assumptions fail on another device? |
| [Platonic Representation Hypothesis](../paper/explainers/huh_platonic_representation_hypothesis_2405.07987.md), [2024 source](https://arxiv.org/abs/2405.07987) | Unify | Similarity of learned representations versus the stronger conjecture used to interpret it |
| [Jamba](../paper/explainers/lieber_jamba_2403.19887.md), [2024 source](https://arxiv.org/abs/2403.19887) | Decouple | A hybrid's context-memory tradeoff; which component handles which failure? |
| [DeepSeekMath](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md), [2024 source](https://arxiv.org/abs/2402.03300) | Remove | Group-relative comparisons replace a value model; what variance cost remains? |
| [Mixtral](../paper/explainers/jiang_mixtral_of_experts_2401.04088.md), [2024 source](https://arxiv.org/abs/2401.04088) | Decouple | Total stored capacity versus active computation and actual serving memory |
| [Mamba](../paper/explainers/gu_dao_mamba_2312.00752.md), [2023 source](https://arxiv.org/abs/2312.00752) | Transfer | Content-dependent state-space modeling; test selective memory and retrieval separately |

To study what a lab published **this year**, use a current official index in addition to this frozen corpus. **[from docs]** The fetched [Google DeepMind publications page](https://deepmind.google/research/publications/) lists 2026 work. [Towards Structural Understanding of LLM Overthinking](https://deepmind.google/research/publications/203490/) analyzes reasoning structure and proposes a utility-based framing beyond length alone. Our move label is **fix the metric**. [ProEval](https://deepmind.google/research/publications/238239/) proposes surrogate-based performance estimation and failure discovery; our label is **make it cheap**. These are current-source examples, not additions silently attributed to the local library.

Why were these questions worth considering? The source descriptions expose practical pressures: reasoning can consume work without improving answers, and evaluation itself can be expensive. That is a reconstruction of the public problem statements, not knowledge of internal prioritization. Read the complete paper before adopting its conclusion. In your log, record the source date, version and the comparison that could overturn your interpretation. Repeat the exercise across labs over time; a selected publication page is neither an unbiased sample nor a ranking of institutions.

## 48.6 Engineering taste and scientific taste at a lab

> **Mental model**
> ```text
> scientific uncertainty <-> executable experiment <-> trustworthy evidence
>           RS                    RE                    both
> ```
> **Model:** Different emphases share responsibility for whether evidence answers the question.
> **Replaces:** Scientists invent ideas while engineers merely implement instructions.
> **Do now:** Identify one code change that would prevent a misleading scientific conclusion.

**What actually happens, step by step.** Somebody proposes a claim. Somebody translates it into operations and measurements. Execution exposes assumptions absent from the initial proposal. The team changes the design, validates the instrument and interprets the result. A title can describe an emphasis, but this loop requires mathematical judgment and engineering judgment throughout.

**[from docs]** The fetched [Google DeepMind careers page](https://deepmind.google/careers/) describes research engineers as experimentalists combining engineering, mathematical and research skills, including building systems to test ideas. It describes research scientists as formulating hypotheses and identifying research questions, with deep theoretical expertise. These are that employer's public descriptions, not universal definitions or a promise of hiring criteria. Read the actual role listing when applying.

A useful working distinction is therefore about the bottleneck you choose to remove. Engineering taste often asks which instrument, abstraction or system change will make experiments faster and more trustworthy. Scientific taste often asks which uncertainty or competing explanation the next experiment should resolve. Either person can contribute to either question. A fast unreliable trainer weakens science; a fascinating hypothesis with no discriminating experiment remains an unfinished proposal.

| Emphasis in a project | A useful question | Evidence you can show |
|---|---|---|
| Research engineering | Which hidden state makes reruns disagree? | A minimal failure, corrected contract and independent rerun |
| Research science | Which mechanism explains the observed change? | Competing predictions and a discriminating intervention |
| Shared | Is the comparison actually fair? | Matched data, budget, endpoints and disclosed exceptions |
| Shared | What should we do next? | A decision conditional on the next observation |

Taste shows in code through choices about what becomes observable. Recording final loss instead of selecting the lowest noisy checkpoint supports a different claim. Saving canonical batch indices makes an update comparison inspectable. Reporting prefill separately from decoding can reveal why a deployment optimization appears inconsistent. Refusing to overwrite a run preserves inconvenient history. Each design choice protects a statement you may later make in public.

The opposite is also visible. A benchmark function that silently changes batch size on out-of-memory can produce an apparently complete but incomparable table. A script that silently falls back from GPU to CPU answers a different question. A logging system that saves only the best run conceals selection. Fix these behaviors because of the claims they threaten, not because more infrastructure is inherently better.

For a portfolio, include the reasoning that made the code necessary. Show the misleading conclusion possible before the fix, the smallest test that exposes it, and the evidence afterward. A reviewer can then inspect both your technical ability and your judgment. This is a recommendation for making work assessable, not a claim that any artifact guarantees a research-lab job. The point is to expose what you can already do and where your evidence stops.

## 48.7 A twelve-month practice regimen

> **Mental model**
> ```text
> weekly reading + forecasts -> monthly replication + write-up
>                                         |
>                           critique -> changed next month's plan
> ```
> **Model:** Practice compounds when each cycle corrects a specific recurring error.
> **Replaces:** Reading enough papers automatically turns into research judgment.
> **Do now:** Schedule the next forecast review, including one failed prediction.

**What actually happens, step by step.** Choose a narrow theme connected to code you can run. Read enough to identify a baseline and an unresolved assumption. Make predictions. Reproduce a bounded result. Write a note with raw evidence. Request critique. Adjust the next month's scope based on the bottleneck revealed. Keep the cycle small enough to finish alongside other responsibilities.

The following is a proposed twelve-month curriculum, not a factual timeline for becoming employable. Start with **two careful papers per week**, **one bounded replication per month**, and **one checked write-up per month**. These are practice targets. If available time makes them unrealistic, reduce the count while preserving prediction, experiment and feedback. Speed-reading additional abstracts does not compensate for an unexamined experiment.

| Months | Practice focus | Artifact and gate before increasing scope |
|---|---|---|
| 1–3 | Reconstruct questions and reproduce existing measurements | Paper notes separate assumption, method and evidence; one rerun survives a fresh process |
| 4–6 | Test boundaries and negative controls | A failed prediction leads to a narrower claim or a changed design |
| 7–9 | Choose a coherent local question family | Related experiments share a measurement contract and resolve different alternatives |
| 10–12 | Consolidate and communicate | Another person can reproduce a central result and identify its scope from the write-up |

Use [taste_log.md](../code/research/taste_log.md) to track forecasts, outcomes, changes of belief and stopped projects. Review misses monthly. If most misses concern systems timing, practice profiling and instrument validation. If most concern whether findings matter, discuss the proposed decision with someone who would use the result. If experiments continually exceed scope, spend the next cycle improving feasibility estimates rather than generating more ambitious titles.

Keep a small “rejected questions” record, each linked to its reason or to the answer that made it redundant. Infeasible questions can become feasible, and stopping a project is not evidence that its question was foolish; sometimes the pilot did its job.

Public writing should show one claim with its chain of evidence and a link to the raw run contract, stating what a negative result ruled out and what remained unresolved. Over the year, the useful output is a connected record of increasingly discriminating decisions, not a pile of unrelated benchmark wins.

### 🛠 Build: the artefact

Keep in `work/chapters/ch48/`: `mine/` (your `prediction.json`, runs, `manifest.json`, `summary.txt`), `results.md`, `pitches.md` (three pitches from your own funnel, filled from the [pitch template](../code/research/pitch_template.md) including its "would make me" negative decision), `log.md`, `abstract.md` and a `README.md` from the [portfolio template](../code/research/taste_portfolio_readme.md). Compare with the author's bundle in runs/48 (local/historical artifact omitted); compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch48')
pred = json.loads((d / 'mine/prediction.json').read_text())  # absent until you run 🔬
summary = (d / 'mine/summary.txt').read_text()
assert pred['steps'] == 240, 'the extension runs 240 updates'
assert (pred['probability'], pred['predicted_delta']) != (0.8, -0.15), 'enter your own forecast, not the author\'s'
first = d / 'mine/lr0.001-s0/metrics.jsonl'
assert (d / 'mine/prediction.json').stat().st_mtime < first.stat().st_mtime, 'the forecast must predate the runs'
mean = re.search(r'^mean_delta=\S+', summary, re.M).group(0)
assert mean in (d / 'results.md').read_text(), 'results.md must carry your mean_delta line'
pitches = (d / 'pitches.md').read_text()
assert pitches.count('would make me') >= 3 and '{{' not in pitches, 'three filled pitches'
log = (d / 'log.md').read_text()
assert len(re.findall(r'^Prediction:[ \t]*[^_\s]', log, re.M)) >= 2, 'log.md: both forecasts, written before the results'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score them'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert 'We tested whether a higher learning-rate schedule improves final validation loss' not in abstract, 'write your own'
print('Chapter 48 done-when: PASS;', mean)
PY
```

**Done when:** that command prints `Chapter 48 done-when: PASS`. On a fresh clone it fails at once (no `mine/prediction.json`), and it keeps failing if the author's forecast stays in place, the forecast was edited after training, a prediction or its score is missing, or the abstract is the reference's.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* extension using the [speaking skeleton](../code/research/taste_speaking_template.md): **claim**—whether the 60-update ranking held at 240 updates, and by how much; **why**—a screen is useful only if its ranking survives the longer run; **evidence**—your mean difference, paired SD, Brier score and interval hit; **caveat**—three seeds, one corpus, a still-short endpoint. Whiteboard task: draw the paired-seed comparison from memory, mark which randomness is shared, and show where validation-sample uncertainty is absent from the displayed seed spread.

Write a 150-word abstract of your own result in `work/chapters/ch48/abstract.md`, stating your forecast and how it scored. The author's abstract for the 60-update run models the structure; do not copy it.

**Reference abstract, 150 words, about the measured result:**

We tested whether a higher learning-rate schedule improves final validation loss in a short CPU training experiment using the tutorial's GPT and Chapter 36 runner. Across three paired seeds, maximum learning rate 0.003 produced mean final loss 3.328605 nats, compared with 3.714404 for 0.001 after sixty updates. The mean paired difference was −0.385800 nats, with sample standard deviation 0.041988. Initialization and training windows were matched within each seed; architecture, optimizer, token budget, and validation windows were fixed. A recorded directional forecast assigned probability 0.80 to improvement and received Brier score 0.040000. However, the observed difference fell outside the predicted magnitude range. These results support the higher schedule for this short training protocol, while exposing an underestimated effect size. They do not establish longer-run superiority, independent-corpus generalization, or GPU performance. The next discriminating experiment compares schedules at a longer predetermined token budget without selecting checkpoints or retuning after inspecting the results.

“Why not call the lower loss the best recipe?” *Only the short endpoint was tested; the forecast concerned this comparison.* “What would invalidate your interpretation?” *Different data draws or an endpoint-selection mismatch would compromise attribution; a longer-run reversal would limit the screening recommendation.* “Why is the Brier score insufficient?” *It scores one event, while calibration requires repeated forecasts and the magnitude forecast missed.*

**The senior-researcher follow-up** — the question a senior colleague asks after your two minutes: “Your screen picked the winner at 60 updates. At what budget would you stop trusting it, and how would you find out without running the full budget every time?” *A good answer treats the gap between arms as a function of training length, measures it at two or three geometrically spaced endpoints (60, 240, 960), and extrapolates only with a stated stopping rule; it names the known failure (short-horizon bias favours aggressive learning rates) and says what crossing point would change the recipe.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch48/log.md` with the fields of [research_log_template.md](../code/research/research_log_template.md): date, question, both `Prediction:` lines, setup (hashes in `mine/manifest.json`), result, surprise, decision, next. **Score each prediction** on a `Prediction score:` line: **hit** if the direction was right and the mean fell inside your interval; **near** if only the direction was right; **miss** if the direction was wrong. Record each Brier score and whether prior reading shaped the forecast, in a running forecast table; calibration appears only across many resolved forecasts.

The reference 60-update forecast scores **near** (its entry: research_log.md (local/historical artifact omitted)). **After scoring yours**, compare with the author's 240-update run **[run here]**: `mean_delta=-0.178871 paired_sample_sd=0.056140`. The higher schedule still won, by less than half the 60-update gap.

Open questions:

- Does the gap keep shrinking toward a crossover with more training, the short-run versus long-run allocation issue in the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md)? A 960-update run is a cheap next rung.
- Would the ranking survive a fair search budget for each arm? [Dodge et al.](../paper/explainers/dodge_show_your_work_1909.03004.md) show how search effort masquerades as method quality.
- Does the same resource reasoning explain inference latency, as in [FlashAttention](../paper/explainers/dao_flashattention_2205.14135.md)?
- Which small reproduction would most challenge your favoured assumption? Take it to [Chapter 49](49_reproducing_papers.md).

**Submit for critique.** Render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch48/log.md ABSTRACT=work/chapters/ch48/abstract.md \
  RESULTS=work/chapters/ch48/results.md RAW=work/chapters/ch48/mine/summary.txt \
  > work/chapters/ch48/critique_prompt.txt
```

Keep the critique verbatim in the log; respond with evidence or a redesigned test, not a defence of the wording.

The chapter helpers and reference artifacts were checked on CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/research/test_research_48.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run here]**

```text
.............                                                            [100%]
13 passed in 0.06s
```

## ✅ Check yourself

1. What makes a question consequential? *(Different credible outcomes change a belief, design or action for an identifiable person.)*
2. Why keep a portfolio of questions? *(Different dependencies and failure modes reduce the chance that one blocked assumption stalls all work.)*
3. Does a large funnel product establish high expected scientific value? *(No. It multiplies subjective ordinal ratings; vetoes, uncertainty and judgment remain necessary.)*
4. When is a negative result informative? *(When a validated comparison distinguishes plausible explanations and changes a decision, rather than merely failing to find a win.)*
5. What is wrong with attributing a technical report's final score to one component? *(Bundled interventions require ablations or another discriminating design to isolate causes.)*
6. Why can a correct directional forecast still deserve “near”? *(The effect size or predicted range may be wrong; separate those errors from the event score.)*
7. What does a CPU DDP agreement test establish? *(Agreement under the tested data partition, backend and numerical tolerance; it does not measure GPU scaling.)*
8. How does reproducible code demonstrate taste? *(It exposes the state and controls needed to support a meaningful claim and prevents specific misleading comparisons.)*

## Sources

Checked on 2026-12-08. Open the page before you cite it; a page can change after this date.

**Primary sources**

Each arXiv identifier below was checked against its title and first-submission date.

1. Vaswani et al., "Attention Is All You Need" (2017). <https://arxiv.org/abs/1706.03762>. §48.2.
2. Kaplan et al., "Scaling Laws for Neural Language Models" (2020). <https://arxiv.org/abs/2001.08361>. §48.2.
3. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022). <https://arxiv.org/abs/2203.15556>. 🧠 Think, §48.2.
4. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (2022). <https://arxiv.org/abs/2205.14135>. §48.2.
5. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021). <https://arxiv.org/abs/2106.09685>. §48.2.
6. Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021). <https://arxiv.org/abs/2104.09864>. §48.2.
7. Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023). <https://arxiv.org/abs/2305.18290>. §48.2.
8. Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding" (2022). <https://arxiv.org/abs/2211.17192>. §48.2.
9. Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017). <https://arxiv.org/abs/1701.06538>. §48.2.
10. Olsson et al., "In-context Learning and Induction Heads" (2022). <https://arxiv.org/abs/2209.11895>. §48.2.
11. Dodge et al., "Show Your Work: Improved Reporting of Experimental Results" (2019). <https://arxiv.org/abs/1909.03004>. 🧠 Think, 📓 Act.
12. The ten recent papers in the §48.5 table: arXiv 2505.09388 (Qwen3), 2501.12948 (DeepSeek-R1; v1 on 22 January 2025, v2 on 4 January 2026), 2412.19437 (DeepSeek-V3), 2407.21783 (Llama 3), 2407.08608 (FlashAttention-3), 2405.07987 (Platonic Representation Hypothesis), 2403.19887 (Jamba), 2402.03300 (DeepSeekMath), 2401.04088 (Mixtral), 2312.00752 (Mamba). The links are in the table.
13. Google DeepMind, "Towards Structural Understanding of LLM Overthinking" (publication page, July 2026). <https://deepmind.google/research/publications/203490/>. §48.5: a definition of overthinking that "moves beyond simple length-based metrics".
14. Google DeepMind, "ProEval: Proactive Failure Discovery and Efficient Performance Estimation for Generative AI Evaluation" (publication page, April 2026). <https://deepmind.google/research/publications/238239/>. §48.5: Gaussian-process surrogates for performance estimation and failure discovery.
15. Google DeepMind, careers page. <https://deepmind.google/careers/>. §48.6: research engineers bring "a combination of engineering, mathematical, and research skills"; research scientists "formulate novel hypotheses".
16. Brier, "Verification of forecasts expressed in terms of probability" (Monthly Weather Review 78(1), 1950). The original paper for the score $(p-y)^2$ in §48.5. Listed from the standard citation; the paper itself was not opened for this check (unverified).

**Secondary sources to expand with**

- Gneiting and Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation" (JASA, 2007): why the Brier score is a proper scoring rule.
- Tetlock and Gardner, *Superforecasting* (2015): calibration records in practice.
- Hamming, "You and Your Research" (1986); Alon, "How to Choose a Good Scientific Problem" (2009); Platt, "Strong Inference" (1964): explainers in `paper/explainers/`.
- Schulman, "An Opinionated Guide to ML Research" (2017 essay): problem choice for ML researchers.

**Unverified claims**

- Backend support for pitch Q03 (stated in §48.4).
- The funnel ratings and the twelve-month schedule: the author's estimates (stated in the text).
- Source 16 above.

Previous: [Chapter 47: How research actually works: an experiment, end to end ←](47_how_research_works.md)

Next: [Chapter 49: Reproducing papers: the fastest way to learn, and your first public work →](49_reproducing_papers.md)
