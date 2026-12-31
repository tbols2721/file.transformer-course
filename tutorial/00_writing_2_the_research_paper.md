# Writing 2: The research paper — structure and every section

> **Level:** Day 0 to research practice. Assumes you can read a results table; [Writing 1](00_writing_1_grammar_and_style.md) supplies sentence-level editing.
> **Goal:** Turn an inspectable experiment into a paper whose claim, evidence, and limits agree; write each section and audit your own draft.
> **Code:** [`paper_check.py`](../code/writing/paper_check.py), [`section templates`](../code/writing/templates/paper_sections/), and [`tests`](../code/writing/test_writing_2.py).
> **Time:** Work across several writing sessions. Progress by the gates below, not by finishing the reading in one sitting.

A research paper changes what a reader can responsibly believe or do. Its sections divide that work. The introduction makes the question matter; the method makes the proposed answer inspectable; the results expose observations; the discussion connects those observations to a bounded conclusion. An elegant sentence cannot repair a missing comparison. Conversely, a modest finding can become useful when its conditions and evidence are easy to inspect.

This course writes a real small paper from the program’s learning-rate screens. It also reads *Attention Is All You Need* as a writing model. We borrow the paper’s organization of a technical argument, not its reputation as evidence that every phrase should be copied. Its experiments concern translation and parsing; our worked paper concerns character prediction in a short training screen. Keeping those scopes separate is part of learning to write.

The complete example is [worked_capstone_paper.md](../code/writing/templates/paper_sections/worked_capstone_paper.md). Read it after attempting your own outline. It contains actual paper prose, a results table, a described archived figure, and references. It is an educational reconstruction, not a claim that the small screen merits acceptance at a particular venue. The checker rejects copying it for the reader’s completion gate.

**Evidence-location note.** This checkout does not contain `runs/research/reference/ch47/`, and `runs/research/reference/ch36/` holds the chapter’s separate gradient-check reference, not the sweep records. The original records are available under `runs/36/` and `runs/47/`. We cite those actual paths. Author checks for this course live under `runs/research/reference/writing/part2/`; all your writing, scores, critiques, and drafts belong under `work/writing/`. Missing alternate directories are not permission to fabricate reference artifacts.

## W2.1 A paper is an argument with an evidence address

> **Mental model:** A paper is a chain from question to claim to evidence to inference; replace “a report of everything I did” with “an answer someone can audit,” and write your central claim now.

A **claim** is a statement you ask the reader to accept. **Evidence** is the observation, derivation, or artifact supporting it. An **inference** is the reasoning that connects evidence to the claim. These are different objects. “The increased rate had lower loss in the first seed” is an observation. “The increased rate consistently improves this recipe” is a claim requiring repeated evidence. “We should adopt it” adds a decision rule: perhaps the improvement must exceed a practical threshold and not worsen other outcomes.

In the Chapter 47 screen, a favorable observation and an unfavorable observation coexist. The registered prediction required an improvement of at least 0.05 nats per character in each primary seed. The paired improvements were 0.057597 and −0.207475 nats per character. Those numbers appear in `runs/47/analysis.stdout.txt`; their opposite directions matter more than any adjective. The prediction failed because its stated rule failed. That does not prove a universal claim that larger learning rates are harmful.

A paper must preserve this logical shape through every section. If the abstract says “consistent improvement,” the results must show the comparison that warrants consistency. If the limitations say there was no untouched test set, the conclusion cannot quietly become a claim about general performance. If the method changes schedule scale, the introduction must not describe an isolated change to a constant learning rate. Revision at the section level means bringing these promises into agreement.

Start with an **argument ledger**, a small planning table stored in `work/writing/argument.md`. Give each proposed claim its supporting artifact, the comparison that makes it meaningful, and its strongest live alternative explanation. A ledger entry for the capstone would name the complete paired table, the inherited schedule, and the possibility that a short budget produces behavior that differs from longer training. The evidence address should identify a file and field, not merely say “our experiments.” A reviewer cannot audit a folder name that contains several incompatible versions.

A useful ledger also distinguishes what you inherited from what you contributed. Using a Transformer is not a new architecture. Running an optimizer is not inventing it. Your contribution might instead be a controlled measurement, a failed prediction, a reproduction discrepancy, or a benchmark with documented limits. Write the contribution as a change in knowledge. “We trained models” names an activity; “the favorable first seed did not survive the registered paired comparison” names something the study taught you.

**Reviewer expectations [from docs].** The [NeurIPS 2025 reviewer guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines) assess technical quality, clarity, significance, and originality. The [ICLR 2026 reviewer guide](https://iclr.cc/Conferences/2026/ReviewerGuide) asks whether the question is specific, the approach motivated, and the claims supported. The [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) asks authors to address claims, limitations, reproducibility, experimental details, uncertainty, compute, and responsible practice. These pages were fetched for this course and re-opened on 2026-12-08. Our section-level questions below are teaching applications of those broad criteria, not extra official rules or a prediction of acceptance. In particular, our abstract word band and limitations minimum are course conventions.

Avoid treating reviewer criteria as a request for promotional language. Significance is not supplied by calling a result significant. Originality is not supplied by calling a method novel. A good answer states what becomes possible, what uncertainty is reduced, or what previous belief needs revision. Whether that change is sufficient for a venue is a further judgment. See [PhD research 3, especially P3.5](00_phd_research_3_phd_research_in_ai.md) for reviewer practice; this course focuses on writing the evidence so that judgment can be made fairly.

The **paper spine** is the shortest complete version of the argument. Write a question, a design, a result, an interpretation, and a boundary, each in a sentence. Read only those sentences to a colleague. If the interpretation seems to require an experiment absent from the design, repair the study or narrow the claim. Do this before adding a polished opening. A long introduction can hide a broken spine from its writer while leaving it obvious to an unfamiliar reader.

A paper is also a navigation system. Readers arrive with different questions. An implementer needs method and setup; a practitioner needs the setting and tradeoff; a researcher testing priority needs related work; a skeptical reader needs raw comparisons and exclusions. Headings, captions, and explicit cross-references let these readers find the same underlying argument. Repetition is useful when it restates a central result at a different level of detail. It becomes wasteful when several sections make the same promise without adding evidence or interpretation.

**Drill.** Write “Our method works” at the top of `work/writing/argument.md`. Replace it with a claim about the capstone that names the endpoint, comparison, and scope. Then write what would falsify that claim. **Answer:** a defensible version concerns failure of the registered consistency threshold in the recorded primary seeds; a corrected record showing both gains above that threshold would overturn it. A new corpus with a favorable outcome would change transfer expectations, but would not erase what happened in the original records.

### The ladder: advance when the artifact exists

| Rung | Artifact under `work/writing/` | Done when |
|---|---|---|
| Orient | `argument.md` | Every central claim has an evidence path and a boundary. |
| Predict | `abstract_before.md` | You wrote the capstone abstract before reading W2.3. |
| Structure | `outline.md` | Every heading answers a different reader question. |
| Measure writing | `abstract_after.md`, `scores.md` | Both raters scored both abstracts against the same skeleton. |
| Draft | `paper_draft.md` | Your own full argument exists with results and limitations. |
| Audit | `paper_check.md` | The fixed course check returns success with at most three flags. |
| Defend | `log.md` | You explained remaining flags and answered a substantive critique. |

The gate is intentionally impossible on a fresh checkout: there is no reader draft. Do not create a blank file merely to remove the missing-file error. The next action is to write the argument. A checker is useful when it makes neglected work visible; it is harmful when its score replaces the task.

## W2.2 Read the Transformer paper as a writer; write a title

> **Mental model:** Reverse-engineer what each section makes possible for its reader; replace “copy the famous paper’s style” with “identify its argumentative job,” and annotate one transition now.

Use the local [plain-text paper](../paper/README.md) with line numbers. The locators below refer to that file, not to a different online version. Run `nl -ba paper/attention_is_all_you_need.txt` when checking a citation. The [explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) supplies technical orientation. We paraphrase throughout this dissection, so no section contributes a quoted sentence. The point is to understand the architecture of the writing, not collect memorable quotations.

The title at line 7 is memorable because it compresses the architectural intervention into a strong proposition. It is not a literal inventory of every component: the model still uses feed-forward layers, embeddings, position information, normalization, and a training recipe. This is the first writing lesson. A title can be successful historically while being a risky pattern for a beginner. Your title should not force the abstract to undo a misleading claim.

The abstract, lines 26–41, moves from the dominant sequence-transduction approach to the proposed architectural change, then reports translation evidence and a parsing extension. Notice how it names both quality and training considerations. Its several result claims create obligations for later sections. A contemporary writer should also notice that a broad comparative phrase requires a precise comparator and measurement convention. Do not transfer its historical benchmark claims to current systems.

The introduction, lines 58–83, introduces a concrete bottleneck: computation along sequence positions. It acknowledges progress within recurrent approaches before explaining the remaining constraint. Attention then becomes a route to a specific architectural proposal. The section’s causal story is easy to follow because the limitation comes before the remedy. It does not open by cataloguing every component of the network. That order is reusable: problem structure first, design consequence second, evidence promise last.

Background, §2, lines 86–107, places parallel convolutional approaches, self-attention, and memory networks around the proposed design. It is related work as a comparison of mechanisms, not a chronological roll call. Its priority statement is scoped to a kind of transduction model. When you write a novelty sentence, define the category in which the claim applies and check the nearest alternatives. “First” without a category asks the reader to accept a search of the entire literature.

Model Architecture, §3, lines 110–125, establishes the encoder–decoder interface before detailing components. It defines what the encoder produces and how the decoder conditions on earlier outputs. Figure 1 provides a map. §3.1, lines 127–143, then specifies repeated stacks, residual connections, normalization, and masking. The sequence matters: a reader can place a component in the full computation before learning its local details. In your method, state inputs and outputs before presenting implementation machinery.

Attention, §3.2, lines 145–162, first describes a weighted retrieval operation in words. Scaled Dot-Product Attention, §3.2.1, lines 164–189, gives the matrix equation and a scaling motivation. The prose establishes what the symbols mean before using the equation to compress the computation. The motivation is not automatically a proof of every training behavior. Distinguish an analytical argument under assumptions from an empirical comparison of complete models.

Multi-Head Attention, §3.2.2, lines 192–220, explains projections, parallel attention operations, concatenation, and output projection. Its writing task is to turn an architectural name into an executable sequence. Applications of Attention, §3.2.3, lines 222–238, then states where queries, keys, and values originate in each use. That is an especially useful pattern: after defining a reusable operation, enumerate its distinct roles. Otherwise identical notation can conceal different information access.

Position-wise Feed-Forward Networks, §3.3, lines 240–251, gives an equation and identifies parameter sharing across positions. Embeddings and Softmax, §3.4, lines 253–259, records representation and weight-sharing choices. Positional Encoding, §3.5, lines 276–298, explains why order information is needed, gives the construction, and distinguishes the observed comparison with learned positions from a hypothesis about extrapolation. The writer’s lesson is to label observed equivalence and hoped-for transfer differently.

Why Self-Attention, §4, lines 300–338, names comparison criteria before comparing layer types. Table 1, lines 263–272, makes complexity, sequential operations, and path length inspectable. These are analytical comparisons, not universal wall-clock benchmarks. The prose also identifies long-sequence costs and restricted attention as future work. A method paper can explain why a design is plausible without pretending that every rationale is already empirically established.

Training, §5, lines 341–411, makes the experiment interpretable. Data and batching appear at lines 345–353; hardware and schedule at 355–361; optimizer and learning-rate formula at 363–376; regularization at 378–411, interrupted in the text extraction by Table 2. This is a useful warning about source reading: extraction order is not always semantic order. Read the section heading and the surrounding content, and check the original layout if an apparent omission matters.

Results, §6.1, lines 413–435, ties translation scores to decoding and checkpoint averaging. Table 2, lines 384–401, compares quality and estimated training costs. The abstract and table report 41.8 for the English–French result, whereas line 423 reports 41.0. Preserve that discrepancy when discussing the source; do not silently average or “correct” it. A polished paper can contain inconsistencies, and a responsible writer should expose rather than inherit them.

Model Variations, §6.2, lines 437–490, changes components and reports development-set results. Table 3, lines 445–476, explicitly identifies the development set and wordpiece perplexity. The text specifies no checkpoint averaging for this comparison. These details prevent the reader from confusing an ablation table with the main test table. The lesson is that “same model” does not imply “same evaluation protocol.” A section transition should identify when the evidence regime changes.

English Constituency Parsing, §6.3, lines 492–532, tests transfer to another task and describes its data and decoding choices. It broadens the evidence beyond translation without establishing success on every possible sequence problem. A transfer section should explain why the new task tests a meaningful boundary. Adding another benchmark without explaining the boundary makes the paper longer but leaves the central inference unchanged.

The conclusion, §7, lines 534–547, returns to the architectural contribution, summarizes translation findings, and names future directions. The code pointer at its end supplies an artifact route. Acknowledgements, lines 549–550, credits assistance separately from the technical argument. References, lines 552–667, locate prior work. The attention visualizations at lines 671–898 support qualitative inspection; their captions at 788–791, 844–845, and 897–898 do not turn attention patterns into a complete causal explanation.

There is no separately headed modern limitations, impact, or reproducibility statement in this paper. Do not invent one in your dissection. Instead identify where relevant information occurs and what your own draft would need to state explicitly. A historical paper is evidence about a historical reporting practice, not an exemption from a current venue’s expectations.

### Title: the smallest honest contract

**Purpose and reviewer lens.** A title helps the reader decide whether the paper addresses their problem. Applying the clarity and claim-support criteria above, ask whether the title’s strongest implication survives the actual result. Reviewers should not need to mentally insert “in one short screen on one corpus” after a universal claim. You need not pack the full methods section into the title, but a scope-bearing noun often prevents a false generalization.

**Structure and template.** Combine the object of study, the intellectual action, and the necessary boundary: `[intervention or phenomenon]: [finding or contribution] in [setting]`. Alternatively use `[A study/report/analysis] of [question] under [constraint]`. A question title works when the paper answers that question clearly; it is weak when it avoids stating what was learned. An acronym-based method title earns its space only if the named method is a real reusable object and the descriptive subtitle remains informative.

**Real-source before/after.** Before, from `runs/research/reference/ch09/reference_abstract.md`: “We test whether fitting a single batch demonstrates general reversal in the lab Transformer.” After, adapted into a title: “Perfect batch fitting does not establish held-out reversal in a small Transformer.” This is a genre transformation of sound source prose, not an allegation of an error. The source’s contrast between training and held-out behavior determines the title; the full paper would still state the measured setting.

**Constructed before/after.** Before: “Bigger Steps Are All You Need.” After: “A paired learning-rate screen rejects a consistent short-budget gain in a character language model.” The second title is less playful but tells the reader what was varied, how the evidence is organized, and what kind of conclusion follows. It does not claim that every increased rate loses or that every character model behaves the same way.

**Traps.** Avoid “towards” when it merely hides an unfinished claim, “a novel framework” when no framework is defined, and benchmark names that make a small subsample sound like the complete benchmark. Do not call a report a reproduction when the central target result was never tested. A colon can separate a memorable phrase from a precise subtitle, but the memorable phrase must still be defensible. Searchability matters: name the technical object a relevant reader would use to find the work.

**Drill and answer.** Write titles for the same capstone as a local empirical note and as a reproducibility report. The empirical note can use the worked title. A reproducibility title must name the specific reproduced claim and discrepancy; because this screen does not reproduce the original Transformer translation result, “Reproducing Attention Is All You Need” would be misleading. Save alternatives and the reason for choosing one in `work/writing/outline.md`.

## W2.3 The abstract: a complete small argument

> **Mental model:** The abstract is the whole argument at low resolution; replace “a teaser for the interesting results” with “a usable answer without the paper,” and label each sentence’s job now.

Before reading further, write your first capstone abstract in `work/writing/abstract_before.md`. Use the archived Chapter 47 table and registration, but do not copy the worked paper. Preserve this version. The experiment near the end compares it with a revision after this section; overwriting it destroys the writing evidence just as overwriting an experimental baseline destroys a comparison.

**Purpose and reviewer lens.** The abstract lets readers decide whether to invest in the full paper and lets a reviewer check whether the advertised contribution matches the evidence. Applying the claim-support criteria from W2.1, every result-bearing sentence should be traceable to a table, proof, or artifact. The abstract can omit details, but it cannot change the study’s design through omission. “Across seeds” is misleading if only one favorable seed appears in the supporting table.

Use a **five-sentence skeleton** as a training constraint. Sentence one names the problem and why the unresolved distinction matters. Sentence two states the approach and the comparison. Sentence three specifies the decisive measurement or decision rule. Sentence four reports the central outcome, including its direction and magnitude. Sentence five states the bounded implication and the most important limitation. These are five jobs, not a universal requirement that every published abstract contain exactly five grammatical sentences.

The course target is about 150 words. The checker’s default band is 130–170 words, deliberately allowing revision without incentivizing meaningless padding. The official venue limit takes precedence in a real submission; look it up for the exact venue and year through the process taught in Part 3. Here the word budget trains selection. If a long architecture description crowds out the result, the abstract is probably serving the writer’s pride rather than the reader’s decision.

**Template.** “`[Problem] leaves [specific uncertainty]. We [approach] by comparing [conditions] while holding [key controls] fixed. We evaluate [endpoint] under [budget/sample/decision rule]. [Central outcome with comparator, unit, and relevant spread or individual observations]. This supports [bounded implication], while [specific limitation] prevents [broader conclusion].`” Replace every slot with information. Delete clauses that are not needed for this paper. A template is a reasoning aid, not a sentence generator that guarantees a valid argument.

The capstone’s abstract has an unusual opportunity: its prediction failed cleanly under its stated rule. That is a result, not an absence of results. Say what was predicted and what occurred. Do not substitute “mixed findings” for an explicit failed threshold. Mixed findings can be scientifically useful when the mixture itself is described. The reader should understand whether the intervention changed direction across seeds, helped slightly everywhere, or improved one metric while harming another; those are different patterns.

**Real-source before/after.** Before, from `runs/research/reference/ch02/reference_abstract.md`: “We test whether transformations that preserve score ordering also preserve softmax probabilities.” After, opening revised for a reader choosing among papers: “Preserving score order need not preserve a probability distribution; we test that distinction with controlled shifts and rescaling of one score vector.” The revised opening exposes the conceptual contrast earlier. It does not improve scientific validity by itself. The remaining abstract still needs the controlled input, numerical comparison, algebraic interpretation, and single-vector boundary from the source.

A fuller five-job revision of that source can be planned without copying every detail. Problem: ordering and probabilities are different invariants. Approach: compare the unchanged vector with a common shift and a rescaling. Measurement: inspect the largest probability and numerical agreement. Outcome: the shift preserves the distribution within floating-point error, while rescaling changes it. Boundary: this tests an implementation on a vector; algebra, rather than finite sampling, supplies the general shift identity. That last distinction prevents a toy demonstration from being presented as the proof.

**Constructed before/after.** Before: “We investigate learning rates for language models. Our approach is simple and effective. Experiments show strong results. We discuss implications for future work.” After: “A short learning-rate screen can favor a change that does not consistently improve repeated runs. We compare schedule peaks in paired seeds at a fixed training budget. The registered decision requires a specified reduction in final validation loss in each primary seed. One seed improves and the other worsens, so the decision rule fails. The evidence supports retaining the inherited recipe locally, while transfer to other corpora remains untested.” This constructed revision demonstrates structure without inventing new measurements; the actual paper replaces the qualitative outcome with archived values.

Do not turn the skeleton into five overstuffed sentences. If each sentence contains several independent experiments, first decide which experiment supports the central claim. A secondary result may deserve a phrase, a later paragraph in the introduction, or no abstract space. The abstract is not a compact table of contents. “We introduce the problem, describe our method, and present experiments” describes a document’s itinerary rather than its contribution.

Acronyms create another selection problem. Expanding a technical abbreviation uses words, but failing to expand it can make the abstract inaccessible outside a narrow specialty. Prefer the ordinary term when it occurs only once. If you use “negative log-likelihood (NLL),” define it at the first occurrence and use it consistently. Treat the abstract as independently readable: even if the introduction expands the abbreviation later, that later definition cannot help someone who reads only the abstract.

**Traps.** Avoid an abstract with no actual result; an abstract reporting the best cell rather than the planned comparison; a universal implication followed by a vague “limitations apply”; and a claim of statistical significance without an appropriate test. Avoid presenting a practical threshold as a measured property of the world. The capstone’s threshold was a decision chosen before the screen. That provenance is part of the result’s meaning.

**Drill and answer.** Take your first abstract and mark each clause P, A, M, R, or B for problem, approach, measurement, result, and boundary. A missing letter reveals a missing job, not automatically a bad sentence. Rewrite in `abstract_after.md`, then ask a second rater to label it independently. If the two raters disagree about which sentence reports the outcome, inspect whether a phrase such as “promising performance” is concealing the actual comparison. A good answer names the failed consistency rule and does not claim a universal optimum.

## W2.4 Introduction: make the question inevitable

> **Mental model:** The introduction narrows from a consequential uncertainty to your exact test; replace “prove that the field is important” with “show why this comparison is needed,” and draft the gap sentence now.

**Purpose and reviewer lens.** The introduction helps a reader understand the problem, the closest existing answer, the remaining uncertainty, the proposed way to resolve it, and the contribution. Applying the motivation and significance criteria in the fetched reviewer guides, the key question is whether the contribution follows from the identified gap. A paper can have correct experiments and still have an introduction that motivates a different project. Repair that mismatch before polishing the prose.

A **funnel** starts with the smallest context a reader needs, then narrows to a specific unresolved question. It is not a requirement to begin with the history of computing. For the capstone, the context is a local recipe choice under a short training budget. The gap is whether a favorable run warrants adoption. The intervention is changing schedule scale in paired seeds. The outcome is failure of a registered consistency criterion. Those steps are enough to motivate the study without claiming to solve efficient language modeling in general.

The first-paragraph problem is often a problem of audience. A writer imagines a reader who has never heard of machine learning and writes broad background that the intended reviewer already knows. Instead imagine an informed reader who does not yet know why your particular distinction matters. Explain the decision that could be wrong. “A single favorable seed can reverse the practical impression of a screen” is more useful here than “language models have achieved impressive progress.” It introduces the risk the study actually examines.

**Structure.** Use a problem paragraph, a known-answer paragraph, a gap paragraph, an approach-and-result paragraph, and a contributions list when appropriate. These are rhetorical roles, not mandatory paragraph counts. A short paper may combine roles. A theoretical paper may need definitions earlier. What matters is the dependency: the reader should understand the uncertainty before being asked to value the solution. An approach without a gap sounds like a tool searching for an application.

**Template.** “`[People studying X] need to decide [Y]. Existing [methods/evidence] establish [known result], but leave [specific uncertainty] under [conditions]. We test [question] by [comparison]. We find [bounded result]. Our contributions are: [knowledge change], [supporting method/artifact], [scope or diagnostic insight].`” A contributions list should not count the abstract, experiments, and conclusion as three contributions. Those are parts of writing a paper, not independent additions to knowledge.

**Real-source before/after.** Before, from `runs/research/reference/ch09/reference_abstract.md`: “Thus successful batch fitting did not establish a transferable reversal procedure under this small-data protocol.” After, adapted as an introduction’s gap-and-plan sentence: “Successful batch fitting leaves a transfer question unresolved: we therefore compare the fitted sequences with disjoint held-out reversal inputs under the same model.” The source sentence reports the conclusion; the adaptation motivates the experiment before revealing it. Both are legitimate, but their position changes their job.

**Constructed before/after.** Before: “Language modeling is important. Many methods have been proposed. In this paper we use a higher learning rate.” After: “A short screen can make a schedule change look useful when the apparent benefit depends on initialization. We test whether raising the schedule peak clears a predeclared practical threshold in each paired primary seed.” The revised version makes the need for pairing and a threshold intelligible. It does not imply that nobody has studied seed variation before.

The **known–new chain** is a useful introduction test. Each paragraph begins with something the reader can now recognize and ends with the next unresolved point. If the last paragraph discussed compute budgets and the next begins with a new acronym for a model component, add the missing relation or move the component. The chain should follow the argument’s dependencies. Sentence-level transitions belong to [Writing 1](00_writing_1_grammar_and_style.md); here you are deciding which ideas belong next to each other.

Contributions should be inspectable and nonredundant. A claim about a method needs a specification. A claim about a measurement needs an evaluation protocol. A claim about a negative result needs a plausible prior expectation and a capable test. A contribution to understanding can be valuable without a new architecture, but it must say what understanding changed. For the capstone, documenting how a favorable seed differs from the complete paired result is defensible; announcing a new law of optimization is not.

State the main outcome in the introduction rather than withholding it as a surprise. Research readers benefit from knowing the answer while judging the route to it. This differs from a mystery story. The results section will add detail, uncertainty, and evidence addresses; it need not contain the first disclosure of the study’s direction. A result-first introduction also forces you to stop promising an experiment you did not complete.

**Traps.** Beware the “nobody has studied” claim based only on the papers you happened to read; a limitations paragraph disguised as the gap; a contributions list of activities; and an opening that could introduce any paper in the field. Another trap is changing the motivation after a negative result so that the observed outcome looks like the original prediction. Preserve the original question and say it failed. Honest surprise is more informative than a retrospectively inevitable story.

**Drill and answer.** Draft only the first paragraph and contributions list in `work/writing/outline.md`. Give them to a reader who has not seen your table. Ask which experiment they expect. If they expect broad model-scale comparisons, your framing is too large for the capstone. The intended answer is a repeated, paired schedule comparison at a fixed budget, with a rule for deciding whether the gain is useful.

## W2.5 Related work: place the contribution fairly

> **Mental model:** Related work is a map of the nearest claims and their differences; replace “a list of impressive citations” with “a comparison that locates the new knowledge,” and name the closest competing claim now.

**Purpose and reviewer lens.** Related work establishes what is already known, identifies the closest alternatives, and explains how the present claim differs. Applying originality and motivation criteria, a reviewer should be able to distinguish your contribution from prior findings without conducting the literature search on your behalf. Fairness is functional: misstating a predecessor makes your novelty argument unreliable even if your experiments are correct.

Use a **taxonomy**, a grouping by a property relevant to the question. For a learning-rate screen, useful groups include optimizer definitions, architecture-dependent optimization behavior, batch-and-budget effects, and compute allocation. A chronology may matter within a group, but date order alone does not explain which paper bears on the present comparison. The taxonomy should emerge from the question, not from the folders in your reference manager.

The complete capstone uses real library citations: Vaswani for architectural ancestry, Loshchilov and Hutter for decoupled decay, Xiong for normalization-dependent optimization, Goyal and McCandlish for batch-related considerations, and Kaplan and Hoffmann for resource-allocation scope. It explains why each matters and what the present screen does not reproduce. These references are not evidence that the capstone’s particular schedule peak is optimal. Citation and entailment are different: a real paper can still fail to support the sentence citing it.

**Structure.** Begin each group with its shared question or mechanism. State what representative work establishes. Compare the present setting on the dimension that matters: data, task, budget, assumptions, objective, intervention, or evaluation. End with the remaining uncertainty. This produces a known–new chain inside the literature section. It also makes disagreement legible. Results that appear to conflict may concern different endpoints or regimes rather than contradictory scientific claims.

**Template.** “`[Group] studies [question]. [Source] establishes [specific result under conditions]. [Closest alternative] differs by [relevant dimension]. Our study holds/changes [dimension], so it tests [remaining claim] rather than [unsupported broader claim].`” Use citations at the statements they support. A cluster at the end of a long paragraph can leave the reader unable to tell which source establishes which fact. For citation search, source verification, and bibliography machinery, use [PhD research 5: Citations and sources](00_phd_research_5_citations_and_sources.md).

**Real-source before/after.** Before, from `code/research/paper_skeleton/README.md`: “This is not a submission-ready paper; replacing the missing evidence requires the real Chapter 49 run records, not estimated numbers.” After, adapted into a related-work boundary: “The Chapter 49 scaffold concerns compute-allocation reproduction; the present screen fixes model size and varies schedule scale, so it does not import that scaffold’s proposed scaling claim.” This is an adaptation from a program README, not a quotation from a research publication. It demonstrates how a source’s scope can prevent an inappropriate citation.

**Constructed before/after.** Before: “Prior methods ignore learning rate, whereas our work solves this problem.” After: “Prior optimization studies examine learning-rate choices under their own architectures, batches, and budgets. Our comparison tests a local schedule change in a fixed character-model recipe; it does not claim to introduce learning-rate tuning.” The revision removes an unsupported dismissal and identifies the actual difference. A fair comparison may make the contribution sound smaller. That is a reason to improve the study’s question, not to misdescribe the literature.

When several papers share a technique, distinguish origin, analysis, and application. The original proposal may deserve credit for the operation; a later analysis may support the mechanism you discuss; a benchmark paper may supply the setting. One citation cannot always carry all these roles. The local explainers help you orient yourself, but the publication manuscript should point readers to the underlying papers and verify the exact claims in them. Do not use an explainer as a substitute for reading a decisive source.

Negative and contrary evidence belong in the map. If a prior study found that a change helps only under a longer budget, that qualification may be central to your short-budget question. Omitting it can make a predictable boundary look like a contradiction. Similarly, do not announce a failed reproduction until you have checked the target protocol and the differences. A discrepancy table may reveal that you evaluated a different task rather than failed to reproduce the same result.

**Traps.** Avoid alphabetical summaries, citation padding, references you cannot explain, claims of absence without a search boundary, and “unlike all prior work” when only a few examples were compared. Do not make the related-work section a defense brief that gives predecessors only weaknesses. State what they achieved before identifying what remains open. Fairness lets a skeptical reader trust that you would also state your own boundaries accurately.

**Drill and answer.** In `work/writing/outline.md`, group the worked paper’s citations by the question they answer. For each, add “This source does not establish ___.” A good answer says that the broad scaling studies do not determine the preferred schedule peak in this small repeated-text screen. Then write a paragraph that places the local question without asserting novelty for learning-rate tuning itself.

## W2.6 Background and preliminaries: define the shared language

> **Mental model:** Background supplies only the concepts needed to understand the next claim; replace “teach the whole field again” with “remove the reader’s next ambiguity,” and make a notation table now.

**Purpose and reviewer lens.** Background establishes terms, assumptions, and notation used by the method or analysis. Applying clarity and technical-soundness criteria, the reader should know which quantities are observed, chosen, estimated, and inferred. A paper can be mathematically correct while confusing these roles. For example, a practical threshold is chosen; a seed’s loss is observed; a population effect is estimated. Calling all of them “parameters” may obscure the argument.

A **preliminary** is a definition or result needed before the new contribution can be described. It is not new merely because you restate it. A notation table is useful when symbols recur across sections or could be confused with familiar alternatives. In the capstone, the seed index, schedule peak, final loss, paired difference, and practical threshold need distinct names. You do not need to define every symbol from the entire language-modeling literature.

A small example makes the distinction clear. The capstone defines the paired difference as baseline loss minus increased-rate loss. Therefore a positive difference favors the increased rate. Reverse the subtraction and the sign changes while the underlying experiment remains identical. A results sentence that says “negative improvement” becomes interpretable only if this convention is stated before the table. The mathematical expression compresses a verbal comparison; it does not relieve you of explaining which direction is desirable.

**Structure and template.** Start with the task and prediction unit, define the loss and its direction, identify the comparison unit, and state any notation needed by the method. A reusable skeleton is: “`We study [input→output task]. We measure [metric], where [unit and direction]. Let [symbols and meanings]. Under [assumptions], [inherited relation]. The proposed method changes [object defined here].`” Put the proof of an inherited relation in background only if understanding it is necessary; otherwise cite the source and state the assumptions you use.

For the capstone, a useful notation table would have columns for symbol, meaning, and status. The seed index is a design label. The schedule peak is a chosen treatment. Final validation loss is a measured quantity. The paired difference is a derived quantity. The threshold is an author-chosen decision criterion. This table prevents a reader from mistaking the threshold for an empirical estimate or a seed identifier for a measurement. In an actual draft, give the table a numbered caption and refer to it in prose.

**Real-source before/after.** Before, from `runs/research/reference/ch06/reference_abstract.md`: “Queries and keys remain fixed while the first coordinate of the final value increases by ten.” After, adapted for preliminaries: “We call the vectors that determine matching queries and keys, and the vectors routed by those matches values; the intervention changes a value coordinate while holding the matching vectors fixed.” The adaptation defines the conceptual distinction before the intervention. Its purpose is accessibility, not a claim that the original abstract needed a textbook aside.

**Constructed before/after.** Before: “We compute delta and accept if it is positive.” After: “We define improvement as inherited-schedule loss minus increased-schedule loss; positive values favor the increase, and adoption requires meeting the predeclared practical threshold in each primary seed.” The revised definition distinguishes direction from decision. A positive but too-small result can fail the decision rule without being called a worsening.

Definitions should appear near their first use. A glossary at the end is helpful for retrieval but cannot rescue a method section that requires the reader to guess what its symbols mean. Conversely, repeatedly redefining a term can imply that its meaning changes. Give it one stable definition, then remind the reader only where an important distinction could be lost. If the abstract is read independently, it may need its own brief expansion as well.

Define the unit of analysis with particular care. A token, a sequence, a document, a training run, and a seed are not interchangeable samples. A table that reports a standard deviation over seeds answers a different uncertainty question from a table that reports variation across validation windows. Background can state these distinctions before the experimental setup specifies which one is used. Detailed statistical choices belong in [Chapter 63](63_evaluating_research_claims.md), especially §63.4.

**Traps.** Avoid unused symbols, a generic deep-learning primer, definitions that smuggle in conclusions, and a notation table whose terms never recur. Do not call a development set a test set because it sounds more final. Do not write “error” when you mean a particular loss unless you have defined the relationship. A dimensionless rate still needs a semantic label; absence of a physical unit does not make a number self-explanatory.

**Drill and answer.** Make the capstone notation table in `work/writing/outline.md`, then hide the symbol column and explain the experiment in words. If you cannot say what a quantity means without the symbol, the notation is concealing rather than clarifying thought. A good answer explains why positive paired differences favor the increased peak and why a positive value can still miss the chosen threshold.

## W2.7 Method: make the computation reconstructable

> **Mental model:** The method is a specification with a reason for each essential choice; replace “describe our code at a high level” with “let a competent reader rebuild the intervention,” and trace one input to one output now.

**Purpose and reviewer lens.** A method section states what the proposed procedure does, what it assumes, how it differs from the baseline, and which choices are necessary to reproduce its behavior. Applying technical-soundness and reproducibility criteria, a reviewer should be able to identify the algorithm without relying on an undocumented helper function. Code is supporting evidence, but the paper must explain the scientifically important operations and choices.

Start with the interface: inputs, outputs, and the setting in which the method operates. Then give an overview of the computation. Only after the overview should you detail components. This is the same useful progression seen in Transformer §3: the encoder–decoder map precedes the attention subroutine. For the capstone, the “method” is an experimental comparison rather than a novel neural component. Its inputs are a fixed recipe and schedule choices; its output is a paired decision about final validation loss.

A **reimplementation** is an independent construction of the procedure from its description. It may differ in code organization while preserving the intended computation. Ask a colleague to list every choice they would need to make. If one of those choices could change the scientific conclusion, specify it. If it is an ordinary implementation detail irrelevant to the claim, a linked artifact may be enough. The goal is not to paste the repository into the paper; it is to prevent important hidden degrees of freedom.

**Structure.** Give the task interface, the baseline, the changed operation, the full computation, and the rationale or assumptions. Separate “what we do” from “why we think it helps.” The latter can be a hypothesis even when the former is fully specified. In the capstone, increasing schedule scale is the intervention. A conjecture about faster early progress is a motivation, not a mechanism established by the final-loss table.

**Template.** “`Given [inputs], the procedure produces [outputs]. The baseline computes [operation]. We replace/change [specific element], retaining [controls]. At each [iteration/stage], [ordered operations]. We use [objective/decision rule], defined by [equation and symbols]. This choice is intended to test [hypothesis]; [assumption or boundary] limits the interpretation.`” Avoid a method name that carries more detail than the specification. A catchy acronym cannot tell the reader whether evaluation changes the model state.

### Equations are sentences with compressed content

Introduce an equation by explaining its purpose. Define every symbol and state the direction of comparison. Follow it with the consequence relevant to the paper. For the capstone, $d_s=L_{s,a_0}-L_{s,a_1}$ means subtracting the increased-schedule loss from the inherited-schedule loss within the same seed. Here $a_0$ and $a_1$ denote the two schedule peaks, and $s$ identifies the paired seed. The sign convention lets the reader interpret the results table without guessing.

Do not place an equation between paragraphs as decoration. A reader should know whether it defines a quantity, derives a result, approximates a cost, or states an optimization objective. An approximation sign is a claim about what has been omitted. If an estimated compute expression ignores some operations, say so where the expression is used. Formal notation can make an unsupported argument look more authoritative; its role should instead be to expose assumptions.

An **algorithm box** gives the sequence of operations when order or state matters. For this screen, a useful box would initialize paired runs, select the scheduled rate at each update, draw the training batch, compute loss, clear gradients, backpropagate, clip, update, and evaluate the final state on fixed windows. The box should identify which random generator supplies batches and which state is shared or reset. “Train as usual” is exactly where unintended differences hide.

**Real-source before/after.** Before, from `runs/research/reference/ch04/reference_abstract.md`: “After constructing a fresh seed-zero TinyNet in float64, we evaluate cross-entropy and call backward once, repeat the forward and backward computation without clearing, then clear gradients and repeat again.” After, adapted into method structure: “Initialize one fixed network and input batch. Measure its gradient after a backward call, after an additional uncleared backward call, and after clearing followed by recomputation; perform no optimizer update between these conditions.” The last clause is supported by the same source and makes the control explicit.

**Constructed before/after.** Before: “We increase the learning rate and compare performance.” After: “We multiply the scale of the warmup-and-decay schedule while preserving its shape and update budget, pair initialization and training-window draws within each seed, and compare final validation loss on unchanged windows.” The revised method identifies both treatment and controls. It also corrects the misleading implication that only a single constant rate changes.

**Traps.** Common omissions include update order, masking, reduction conventions, data-dependent selection, stopping rules, and whether reported outputs come from the final or best checkpoint. Another trap is presenting an inherited component as new because it appears inside your named method. Label inherited machinery and cite it. If the method depends on a heuristic, define that heuristic operationally rather than describing the intuition alone.

**Drill and answer.** Ask a second reader to write pseudocode for the capstone from your method alone, storing their questions in `work/writing/log.md`. Compare it with the recorded protocol. A good answer distinguishes fixed validation windows from randomly sampled training windows and preserves the final-update endpoint. If their code selects the best checkpoint, your specification did not make the endpoint clear enough.

## W2.8 Experimental setup: define the conditions of the claim

> **Mental model:** Setup is the boundary around the evidence; replace “a list of hyperparameters” with “the conditions under which the comparison means what we say,” and identify the sampling unit now.

**Purpose and reviewer lens.** Experimental setup tells readers how observations were produced and which comparisons are fair. Applying the reproducibility and rigor criteria in W2.1, it should expose data provenance, partitioning, preprocessing, model settings, optimization, selection rules, seeds, compute, evaluation, and uncertainty. These are scientific conditions, not administrative details to be hidden because the main result looks simple.

Begin with the task and data. State where the data came from, which transformations were applied, how training and evaluation were separated, and what information crossed that boundary. The capstone uses a contiguous suffix for validation and an alphabet built from the whole text. The latter is a declared transductive choice: symbol inventory comes from validation as well as training. It does not mean training gradients use validation targets, but it does mean a reader should not assume an entirely training-only preprocessing pipeline.

Next specify the model and optimizer sufficiently to identify the run. A familiar architecture name is not enough when widths, layer counts, normalization, weight tying, precision, or parameter groups differ. The capstone’s archived `config.json` supplies those details. Report actual resolved settings, not only command-line overrides. Defaults can change between code versions; the saved configuration is the record of what the run intended to execute.

**Structure and template.** Organize setup by data, implementation, training budget, comparison design, evaluation, and uncertainty. Use: “`We use [data/version/preprocessing] with [split]. The model is [configuration]; optimization uses [settings and schedule]. We compare [arms], controlling [factors], across [independent units]. We report [endpoint], measured by [evaluator and reduction], with [spread/interval method]. Compute and termination are [hardware, precision, resource accounting, stopping rule].`” Exact commands and environment manifests can move to the reproducibility statement or appendix, but their important consequences belong here.

The **budget** must match the question. Equal updates do not imply equal processed tokens if batch sizes differ. Equal tokens do not imply equal compute if model sizes differ. Equal wall time may give different amounts of optimization on different hardware. The capstone fixes model, batch, context, and update count while changing schedule scale. That design supports a fixed-budget local comparison, not a claim about time-to-target quality or optimal allocation across architectures.

Seeds need a role, not just a list. Explain whether they control initialization, data order, dropout, evaluation sampling, or several sources at once. Pairing the same seed across arms is useful only if the implementation actually preserves comparable draws. If one arm consumes random numbers in an extra operation, matching the seed integer may fail to match later batches. State what was paired and how the artifact establishes it. The paper’s conclusion should not assume controls that the code did not implement.

**Real-source before/after.** Before, from `runs/research/reference/ch07/reference_abstract.md`: “A two-layer post-LN encoder with width 16, four heads, disabled dropout, and float64 computation processes five distinct token IDs.” After, adapted for setup organization: “We fix architecture, precision, and dropout state, then apply paired permutations to the same token identities; the recorded configuration specifies the encoder dimensions and the input set.” The source’s detailed settings remain essential in the full setup. The revision simply makes their control function visible before listing them.

**Constructed before/after.** Before: “We used standard hyperparameters and a train/test split.” After: “We use the resolved archived configuration, a contiguous training prefix and validation suffix, a whole-text character alphabet, and fixed validation windows; there is no untouched final test set.” The revision is more candid about evaluation status. Calling a validation suffix “test” would not make the design more convincing; it would hide how the data influenced decisions.

Variance is not a single number waiting to be attached. Training randomness, evaluation sampling, hardware scheduling, annotation disagreements, and dataset choice are different sources. Identify the one your summary measures. The capstone’s sample spread across primary seeds does not estimate corpus-to-corpus uncertainty. Its recorded execution times also vary, but those times were not designed as a controlled systems benchmark. Report them as resource records if useful, not as evidence that one learning rate makes hardware faster.

Failures and exclusions belong in the setup contract. State whether a pilot was excluded, whether a run timed out, and what criterion determines completion. An incomplete run is not a poor final score; it is a different observation requiring explicit handling. If the analysis silently drops failures, the reported table can answer a selection-biased question. Preserve the planned grid and show which cells completed before choosing a summary.

**Traps.** Avoid “standard settings,” “random split” without a reproducible rule, “several seeds” without identities and roles, and a compute figure without a counting convention. Do not borrow the spread from Chapter 36’s different experiment as the capstone’s uncertainty. Do not describe a replay of current code as exact historical reconstruction when the source-recovery note says otherwise. These are limitations of what the archive establishes, not reasons to discard useful recorded evidence.

**Drill and answer.** Give your setup to someone who can run the code but has not read the logs. Ask them to identify the exact evaluation targets and checkpoint selection rule. If they cannot, revise those parts first. A good answer for the capstone identifies fixed validation windows, excluded incomplete tail, final-update measurement, paired primary seeds, and a separate fresh-seed follow-up. Save unresolved choices in `work/writing/log.md`.

## W2.9 Results: report the comparison that answers the question

> **Mental model:** Results expose observations before asking for an interpretation; replace “show our best numbers” with “show the complete comparison,” and write the table’s single message now.

**Purpose and reviewer lens.** Results connect the central question to observed evidence. Applying claim-support and uncertainty criteria, reviewers should be able to verify the headline from the displayed comparisons and understand the endpoint, units, sample size, and spread. The prose should explain the comparison, not force the reader to search a large table for the cell that motivated the conclusion.

Start with the main question and its planned endpoint. Present the complete primary comparison. State the result with direction and magnitude, then identify uncertainty and exceptions. Secondary analyses follow after the primary result is clear. This order protects against a common failure: opening with the most visually impressive auxiliary result while the central comparison is weak or negative. The reader should not have to infer which result was primary from the order of enthusiastic adjectives.

A **table** is useful when exact comparisons matter. A **figure** is useful when a pattern, relationship, distribution, or trajectory is the point. Each should have a sentence stating what the reader learns from it. The capstone table preserves every primary grid cell; the paired figure reveals that the two seeds move in different directions between the inherited and increased rates. Those are complementary jobs. Detailed plotting, layout, and export instructions belong to [Writing 3](00_writing_3_from_draft_to_published.md), not this section.

**Structure and template.** “`On [primary endpoint], [condition] produced [result with unit] compared with [baseline]. Table/Figure [identifier] shows [one relationship]. Across [sampling units], [spread or individual outcomes]. This meets/fails [predeclared criterion]. [Secondary observation] is reported separately because [different status or question].`” Keep interpretation calibrated. “This fails the threshold” follows directly from the rule; “the optimizer is unstable” requires evidence about the proposed mechanism.

### An excerpt from the complete capstone paper

The [worked paper](../code/writing/templates/paper_sections/worked_capstone_paper.md) says:

> The paired improvements were 0.057597 nats per character and −0.207475 nats per character. Their mean was −0.074939 nats per character, with sample standard deviation 0.187434 nats per character. This negative mean describes the observed primary seeds; it does not estimate a universal disadvantage of the increased rate with useful precision.

These are archived observations, reread and recomputed for this writing course. The full table is reproduced below for teaching. It is not a new training run. The source is `runs/47/analysis.stdout.txt`, backed by the sweep records. Notice that each metric column carries its unit and that the rate column is explicitly dimensionless.

| Peak rate (dimensionless) | Primary seed zero loss (nats/character) | Primary seed one loss (nats/character) | Mean ± sample standard deviation (nats/character) |
|---|---|---|---|
| 0.0003 | 3.004109 | 3.006916 | 3.005512 ± 0.001984 |
| 0.001 | 2.719324 | 2.706120 | 2.712722 ± 0.009337 |
| 0.003 | 2.661727 | 2.913595 | 2.787661 ± 0.178097 |

**[run here]** Recompute the displayed summaries from saved records without training:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing/test_writing_2.py \
  -q -s -k archived_numbers -p no:cacheprovider
```

The numerical lines printed by that check are:

```text
lr=0.0003 mean=3.005512 sample_sd=0.001984
lr=0.001 mean=2.712722 sample_sd=0.009337
lr=0.003 mean=2.787661 sample_sd=0.178097
paired mean=-0.074939 sample_sd=0.187434
```

The comparison has a clear message: the increased rate does not produce a sufficiently large improvement in each primary seed. The mean is useful context, but it is not the registered decision rule. Reporting only the mean would lose the rule’s per-seed requirement. Reporting only the favorable seed would lose the experiment. A results section should preserve both the raw pattern and the chosen interpretation procedure.

**Real-source before/after.** Before, from `runs/research/reference/ch09/reference_abstract.md`: “Greedy generation exactly matched every training answer, including its end token.” After, adapted with the source’s adjacent control: “Greedy generation matched every training answer, but exact-match accuracy on the disjoint held-out sequences remained zero.” The revision attaches the comparison that determines the scientific meaning. The original sentence is not wrong; isolated as a headline, it would conceal the distinction the abstract itself carefully explains.

**Constructed before/after.** Before: “The higher learning rate performs better, as shown by the best run.” After: “The increased rate improves the first primary seed but worsens the second; the complete paired comparison therefore fails the registered consistency requirement.” In the actual manuscript, add the archived gains and their units. The revision changes which evidence is treated as decisive, not merely the tone of the sentence.

An **error bar** must name what it summarizes. Standard deviation describes spread among observations. A confidence interval concerns uncertainty about an estimated quantity under a specified procedure and assumptions. A range gives extremes. These cannot be substituted because one looks more persuasive. With a small number of seeds, show the individual observations so readers can see what the summary compresses. For statistical tests, resampling units, multiple comparisons, and practical thresholds, use [Chapter 63 §63.4](63_evaluating_research_claims.md#634-statistical-tests-for-research-comparisons).

Give numbers semantic companions. “The score is 2.7” is incomplete: which score, which unit, which checkpoint, which data, and compared with what? You need not repeat the full setup in every sentence, but the local context must resolve those questions. A table header can supply a unit for its cells. A caption can supply the endpoint and spread definition. The prose should still state the comparator where it makes a claim about improvement.

Tables and figures need in-text references because the reader needs to know why they are present. A caption is a declaration of an object, not the argument connecting it to the paper. Write “Table 1 shows the complete primary grid” in the narrative, then explain the pattern. For a figure, describe axes, comparison, and uncertainty in the caption, and use the surrounding paragraph to state the inference that the figure supports. A described figure in the worked paper is explicitly identified as an archived artifact, not a newly generated plot.

**Traps.** Avoid bolding the best cell as if ranking alone establishes a reliable difference; reporting a percentage improvement without a denominator; mixing best and final losses; hiding failed runs; and converting an observed spread into a probability statement. Do not report a practical threshold as a p-value. Do not turn a metric gain into a claim about a different outcome, such as deployment usefulness, unless that outcome was evaluated.

**Drill and answer.** Remove the table from your draft and ask a reader to reconstruct its key comparison from the results prose. Then remove the prose and ask what the table establishes. Both views should agree. A good capstone answer identifies opposite primary-seed directions and failure of the predeclared rule. Save the reader’s interpretation in `work/writing/log.md`; disagreement can reveal an unclear caption or an overbroad sentence.

## W2.10 Analysis and ablations: investigate why without inventing a cause

> **Mental model:** Analysis asks which explanation survives additional comparisons; replace “another table proves our mechanism” with “an intervention distinguishes alternatives,” and name the alternative your ablation could defeat now.

**Purpose and reviewer lens.** Analysis explains patterns, probes boundaries, or separates competing accounts of the main result. An **ablation** removes or changes a component to test its contribution under a specified protocol. Applying rigor and claim-support criteria, the important question is whether the comparison isolates the proposed explanation. A component removal can show that the full recipe depends on that component without proving a unique mechanism for why it helps.

The capstone’s intervention is already simple: raise schedule scale and compare with the inherited schedule. Reverting the increase is the ablated condition for that proposal. Adding unrelated architectural ablations would not automatically strengthen the paper. A useful analysis would address a live question raised by the result: whether the unfavorable seed reflects early optimization behavior, a train–validation tradeoff, or a particular data interaction. Each explanation needs a measurement that could distinguish it from alternatives.

A **sensitivity analysis** varies a design choice to examine whether a conclusion depends on it. It is different from repeating a measurement under the original protocol. A fresh-seed follow-up tests another draw of training randomness on the same data. A new corpus probes data transfer. A longer budget probes duration. Label these different analyses by the question they answer. Calling every additional experiment “robustness” can hide that the central source of uncertainty remains untested.

**Structure and template.** State the explanation or boundary question, specify the discriminating comparison, report the observation, and delimit the inference. Use: “`The main result is compatible with [A] and [B]. To distinguish them, we change [factor] while matching [controls]. If [A], we expect [pattern]; if [B], [different pattern]. We observe [result]. This supports/restricts [interpretation] under [scope], while [remaining alternative] is unresolved.`” Writing the contrasting predictions often reveals that the proposed ablation cannot distinguish the explanations after all.

The Transformer paper’s model-variation table is useful precisely because its evaluation setting is stated. Its development-set results are not interchangeable with the main translation test results. If you compare an ablation’s score with a main-table score under different checkpoint averaging, you introduce another changing factor. A careful analysis section repeats only the setup differences necessary to interpret the comparison, then points back to the shared protocol.

**Real-source before/after.** Before, from `runs/research/reference/ch08/reference_abstract.md`: “This negative control shows that the audit detects a specific implementation defect rather than merely producing small agreement numbers.” After, adapted into an analysis paragraph: “The deliberately omitted scale factor produces a large gradient discrepancy, while the correct expression agrees numerically; the control therefore shows sensitivity to that particular defect, without validating all attention implementations.” The source itself supplies the broader boundary about masks and precision. The revision makes the control-to-inference link explicit.

**Constructed before/after.** Before: “The larger learning rate hurts because optimization is unstable.” After: “The unfavorable primary seed is compatible with an optimization problem, but final validation loss alone does not distinguish that account from a generalization change; a separately specified trajectory analysis would be needed.” This is a stronger scientific statement because it identifies what evidence is missing. Certainty is not a substitute for a discriminating measurement.

Analysis is vulnerable to selection after observing results. There is nothing inherently wrong with exploratory analysis, provided you label it and avoid pretending it was the original test. Explain what observation motivated it and what would count as a confirmation in new data. The capstone preserves the fresh-seed follow-up separately for this reason. Pooling it into the primary table without explanation would erase the chronology of decision-making.

When you remove a component, decide what stays matched. Removing a module may reduce parameter count, compute, or effective depth. If performance changes, those differences can be alternative explanations. A control may need to preserve capacity or budget, depending on the claim. There is no universal “fair ablation” independent of the question. Fairness means the comparison identifies the effect you claim, not that every conceivable resource is equal.

**Traps.** Avoid naming a mechanism from a curve’s appearance, treating a failed ablation as proof that a component is unnecessary everywhere, changing several factors without acknowledging it, and presenting post hoc thresholds as preregistered. Do not use a qualitative attention map as a complete causal explanation of prediction. It can motivate an intervention, but the intervention and downstream measurement must carry the causal claim.

**Drill and answer.** Write two explanations for the capstone’s unfavorable seed and a proposed measurement whose outcomes would separate them. Save the proposal under `work/writing/analysis_plan.md`. A good answer distinguishes a training-loss failure from a train–validation divergence and says which recorded or new measurements would be needed. Merely adding more final-loss seeds does not by itself reveal the mechanism.

## W2.11 Discussion: tell the reader what changes

> **Mental model:** Discussion translates observations into bounded knowledge or action; replace “repeat the results with stronger adjectives” with “state what follows and what does not,” and write one decision sentence now.

**Purpose and reviewer lens.** Discussion explains the significance of the result, relates it to the original question and prior work, and evaluates alternative explanations. Applying the value and claim-support criteria, the reader should understand what the evidence changes. A discussion that only repeats the table adds no reasoning; one that leaps to broad claims abandons the table. The useful middle is a transparent inference with explicit conditions.

For the capstone, the decision is local: retain the inherited recipe because the registered condition for adoption failed. This is not equivalent to asserting that the inherited rate is globally optimal. It is also not equivalent to saying the increased rate never helps; the favorable primary seed and follow-up directions contradict that phrasing. A well-written discussion preserves the difference between declining a proposed change and proving the baseline best.

**Structure.** Return to the question, state the warranted interpretation, consider the strongest alternatives, connect the result to prior work, and identify the next discriminating experiment. The next experiment should follow from a specific uncertainty. “More data and larger models” is too generic unless you explain which conclusion depends on data or scale. If the immediate uncertainty is a source mismatch or evaluator bug, scaling up is not the next useful step.

**Template.** “`These results support [bounded interpretation] because [evidence-to-claim link]. They do not establish [nearby stronger claim]. One alternative is [account], which remains plausible because [missing control]. Relative to [prior work], the relevant difference is [regime/measurement]. A useful next test would [design] to distinguish [alternatives].`” This template makes the discussion answerable: a critic can challenge the inference at a specific step.

**Real-source before/after.** Before, from `runs/research/reference/ch03/reference_abstract.md`: “Thus a failed finite-difference check can reflect the measurement scale as well as faulty calculus.” After, adapted into discussion: “The disagreement at larger perturbations should not be treated as sufficient evidence of a backward-pass defect, because those probes cross activation boundaries; a smaller, locally confined probe tests a different numerical comparison.” The revision connects the diagnostic observation to a practical debugging decision. It does not assert that all gradient-check failures have this explanation.

**Constructed before/after.** Before: “Our results demonstrate the importance of rigorous research and will improve language modeling.” After: “For this exercise, the complete paired table reverses the impression created by selecting the favorable run; preserving that table prevents an unsupported local recipe change.” The latter significance claim is modest but concrete. It identifies who can use the result and what mistake it prevents. Broader impact requires broader evidence or a clearly marked argument.

A discussion can include an unexpected result without explaining it completely. State the observation, offer plausible accounts, and distinguish those accounts from tested conclusions. Readers often trust a paper more when uncertainty is located precisely. “The mechanism remains unresolved because we did not record the relevant intermediate quantity” is more useful than “future work will investigate this.” The former tells a reproducer what additional evidence would be valuable.

Negative results deserve the same structure as positive ones. Explain why the tested expectation was plausible, whether the experiment could have detected the predicted effect, and which version of the expectation failed. Failure to exceed a practical threshold is not evidence of exact equality. Failure under a short budget is not a contradiction of a long-budget claim. Discussion should make these logical boundaries visible rather than rely on the word “negative” to summarize them.

**Traps.** Avoid changing the question after seeing the answer, smuggling a new result into a speculative paragraph, treating a local choice as universal advice, and making future work a list of fashionable topics. Do not use “suggests” to launder a claim with no evidential connection. A hedge calibrates an inference; it does not create one. If the connection is missing, explain the hypothesis and its test instead.

**Drill and answer.** Write a discussion paragraph containing a decision, a live alternative, and a discriminating next test. Ask a reader to underline the sentence that follows directly from the primary table. A good capstone answer supports retaining the inherited recipe under the registered rule, leaves mechanism unresolved, and separates a new-corpus transfer test from a same-corpus seed repetition. Put the paragraph in `work/writing/paper_draft.md`.

## W2.12 Limitations: map where the claim stops

> **Mental model:** A limitation names a boundary and its consequence for inference; replace “a ritual apology” with “instructions for responsible reuse,” and write your strongest specific boundary now.

**Purpose and reviewer lens.** Limitations prevent readers from applying a result where its evidence does not reach. Applying the checklist’s limitations criterion, useful statements identify assumptions, sampling boundaries, measurement weaknesses, resource restrictions, and unresolved alternatives. They should say how each issue changes interpretation. A generic admission that “more experiments are needed” gives no guidance about which inference is unsafe.

The capstone has several concrete boundaries: a single text, a reference-heavy validation suffix, a whole-text alphabet, a small seed sample, no untouched final test set, a short budget, a schedule-scale intervention, and incomplete recovery of a historical helper file. Each restricts a different claim. The corpus boundary limits data transfer; the endpoint and budget limit claims about convergence; the source-recovery note limits exact historical reconstruction. Combining them into “small-scale experiments” loses useful information.

**Structure and template.** For each material limitation, write condition, consequence, and possible resolution: “`We evaluate only [scope]. Therefore [specific inference] is not established. Testing [extension/control] would address [part of the gap], while [remaining issue] would still remain.`” Not every limitation needs a promised future experiment. Some are inherent to the contribution. State those honestly without suggesting that a trivial appendix addition would remove them.

The course checker requires a separately headed limitations section with at least 80 words. This is a training guard against a token sentence, not a venue policy and not a measure of honesty. A long limitations section can still avoid the decisive issue. You should be able to point from every broad claim to the boundary that matters for it. If the abstract says “reliable across settings,” a paragraph about limited compute does not substitute for acknowledging that only one setting was tested.

**Real-source before/after.** Before, from `runs/research/reference/ch05/reference_abstract.md`: “These results concern a character-based toy tokenizer, not byte-level BPE or translation accuracy.” After, adapted with the source’s explanation: “The toy tokenizer tests recombination within a fixed alphabet; its unknown-character behavior does not establish the coverage or downstream translation behavior of a byte-level tokenizer.” The revision makes the reason for the boundary explicit. It does not weaken the observed compression result for the known alphabet.

**Constructed before/after.** Before: “Our study has limitations, including limited resources.” After: “We evaluate a single contiguous validation suffix and have no untouched final test set; consequently, the recipe choice is local to this development setting, and the observed seed spread does not quantify transfer to a new corpus.” This names the missing evidence and the conclusion it prevents. The reader can now decide whether the result is relevant to their use case.

A limitation is not always a flaw that invalidates the paper. A fixed corpus can be entirely appropriate for a narrowly framed software audit. It becomes a problem when the conclusion claims broad language behavior. Evaluate limitations relative to claims. Sometimes the best repair is a narrower title and abstract rather than another expensive experiment. Other times the missing control is essential to the paper’s central inference and cannot be relegated to a limitations paragraph.

Distinguish **internal validity**, whether the comparison supports the intended inference within the study, from **external validity**, whether it transfers beyond that setting. A mismatched evaluator threatens the internal comparison. A narrow corpus threatens transfer. Naming the category is less important than explaining the consequence, but the distinction helps you prioritize. You cannot compensate for an internally confounded comparison by saying that the sample is small.

The strongest limitation may be the one the writer least wants to state. In the capstone, incomplete source recovery matters because “fully reproducible” would otherwise overstate the archive. The report can still preserve the available configurations, hashes, source snapshots, and replay evidence. Honest documentation does not require throwing away a useful experiment; it requires describing exactly what can and cannot be reconstructed.

**Traps.** Avoid future-work-only paragraphs, generic resource complaints, a list with no consequences, and acknowledgments of minor issues that distract from a major missing control. Do not write “despite these limitations, our result generalizes” without new evidence. A limitation is not a disclaimer that immunizes an overclaim elsewhere. Fix the overclaim where it occurs, then explain the boundary here.

**Drill and answer.** Write a limitations paragraph in `work/writing/paper_draft.md` and annotate each sentence with the claim it restricts. A good capstone answer says that more same-corpus seeds cannot by themselves establish new-corpus transfer. Ask the second rater to name the strongest objection you omitted. If their objection would invalidate the central comparison, address it in the study or narrow the paper before proceeding.

## W2.13 Conclusion: close the claim without enlarging it

> **Mental model:** The conclusion leaves one justified update in the reader’s mind; replace “end with our broadest promise” with “state the answer at its earned scope,” and compare it with the abstract now.

**Purpose and reviewer lens.** A conclusion reminds the reader what was asked, what was learned, and why that bounded answer matters. Applying claim-support criteria, it should not introduce a new empirical result, an untested mechanism, or a broader population than the body supports. The final paragraph is memorable precisely because readers may carry it away without all the details. Scope matters there as much as in the abstract.

The conclusion is shorter than the discussion because it need not rehearse every alternative. It should preserve the decisive boundary. For the capstone, the answer is that the registered consistency requirement failed, supporting a local decision to retain the inherited recipe. The unresolved mechanism and transfer limits can be stated briefly. Ending with a universal claim about safe learning rates would undo the care in every preceding section.

**Structure and template.** Return to the question, state the central answer, identify the contribution, and optionally name one next question. Use: “`We tested [question] under [scope]. [Central answer] follows from [kind of evidence]. This contributes [usable knowledge/artifact]. [Specific unresolved question] remains for [appropriate next test].`” Do not repeat every number unless the central magnitude is essential to remembering the result. The conclusion’s job is integration, not another copy of the results table.

**Real-source before/after.** Before, from `runs/research/reference/ch04/reference_abstract.md`: “These measurements support an additive-buffer model of backward on this deterministic computation, rather than replacement of the previous gradient.” After, adapted into a closing sentence: “The deterministic comparison confirms additive gradient-buffer behavior in this computation; intentional accumulation remains valid when update boundaries and loss scaling are specified.” The source already makes that qualification later. Bringing it into the close protects readers from taking “uncleared gradients” as an unconditional error.

**Constructed before/after.** Before: “Our study proves that higher learning rates are unreliable and should be avoided.” After: “The increased schedule fails the registered per-seed improvement rule in this short-budget screen, so the evidence supports retaining the inherited recipe locally.” The revised conclusion says exactly what the experiment decided. It leaves room for the favorable follow-up directions without pretending they satisfy the original threshold.

A future direction is useful when it names the uncertainty left by the paper. “We will explore larger models” is a plan, not a conclusion. “A new-corpus comparison would test whether the local recipe decision transfers” explains why the next experiment matters. You may choose not to promise future work at all. The paper’s value should rest on the completed argument, not on experiments the reader is asked to imagine.

Conclusion writing is an effective consistency check. Put the title, abstract’s final sentence, introduction’s contribution list, and conclusion next to each other in `work/writing/argument.md`. Underline the strongest verb in each. If one says “tests,” another “demonstrates,” and another “proves,” decide whether the difference is justified. Usually they should describe the same epistemic status, even if the wording varies.

**Traps.** Avoid introducing a new benchmark result, claiming causal explanation after a descriptive study, replacing a failed prediction with a vague success story, and ending with a sweeping social promise unrelated to the measured outcome. Do not hide a negative answer behind “we present a framework.” The reader deserves to know whether the question was answered and what that answer was.

**Drill and answer.** Write a conclusion without using “promising,” “novel,” or “future work.” Then check whether it still states the contribution. A good capstone answer names the failed consistency rule and the bounded recipe decision. If the paragraph becomes empty without promotional words, return to the argument ledger and identify what was actually learned.

## W2.14 Broader impact and ethics: connect risks to the contribution

> **Mental model:** An impact statement traces consequences of the actual work; replace “generic promises and warnings” with “specific users, pathways, and limits,” and name one plausible misuse of your claim now.

**Purpose and reviewer lens.** An impact statement explains how the contribution could benefit people, create risks, or affect responsible practice. Applying the ethical-awareness dimension of the fetched guidance, it should concern the actual artifact and claims. A small optimization screen does not need to pretend it releases a frontier model, but it can still be misrepresented as evidence for expensive training decisions or broad claims about reliability.

Use [Chapter 55](55_safety_alignment_and_responsible_research.md), especially its sections on responsible data, documentation, and dual use, for the substantive safety framework. This writing lesson teaches how to express a scoped assessment. It does not replace a data-rights review or a safety evaluation. Likewise, whether a specific venue requires a separately named statement belongs to the exact current instructions, checked in Part 3.

**Structure and template.** Identify the contribution and intended use, describe plausible benefits, trace concrete risks or misuse, state mitigations, and acknowledge what was not evaluated. Use: “`This work provides [artifact/knowledge] for [users]. A plausible benefit is [specific use]. Misapplication could occur if [pathway], leading to [consequence]. We reduce this risk through [concrete documentation/control]. We have not evaluated [remaining issue].`” A mitigation should be something the artifact or authors actually do, not a wish that readers behave responsibly.

**Real-source before/after.** Before, from `code/research/paper_skeleton/README.md`: “Release gate: verified table, regenerated figure, complete methods, honest abstract, all authors' approval, rights review and venue-specific checks.” After, adapted into impact-oriented prose: “The release should make the evidence and its scope inspectable, and data rights and contributor approval remain separate requirements before public distribution.” This is a transformation of release guidance into a statement about responsible use. It does not certify that those checks have occurred for a future paper.

**Constructed before/after.** Before: “This work has no negative societal impact.” After: “The report releases no deployment system, but its local recipe finding could be overstated as general training advice; explicit data, budget, and seed boundaries reduce that risk of misinterpretation.” The second version avoids an unsupported universal assurance. It also avoids inflating the study’s hazards beyond its actual contribution.

A useful statement distinguishes evidence from anticipation. “We measured a harmful failure” describes an observation and needs a protocol. “This could be misused” is a scenario and needs a plausible pathway. “We prevent misuse” is a strong effectiveness claim requiring evidence. Documentation can reduce ambiguity without proving that every downstream reader will interpret it correctly. Use verbs that match the level of support.

**Traps.** Avoid boilerplate about technology being both good and bad, a claim of no risk because the study is small, benefits unrelated to the contribution, and mitigations that are actually untested future ideas. Do not confuse an impact statement with acknowledgements or a reproducibility checklist. These sections answer different questions even when they refer to the same artifact.

**Drill and answer.** Write an impact paragraph for the capstone under `work/writing/paper_draft.md`. Name an intended use, a plausible misinterpretation, and a concrete scope statement that reduces it. A good answer concerns local recipe choice and the risk of treating a small screen as universal optimization advice. It does not claim to have measured downstream social outcomes.

## W2.15 Reproducibility statement: point to a usable evidence route

> **Mental model:** Reproducibility is an actionable route from claim to artifact; replace “code will be released” with “here is what can be checked and what cannot,” and trace one result to its source now.

**Purpose and reviewer lens.** The statement tells readers where to find the information needed to verify or reconstruct the work. Applying the reproducibility criterion, it should identify code, configurations, data or acquisition instructions, environment, evaluation procedure, and result-generation path. It must also identify unavailable pieces. A repository link alone can conceal missing data, changed defaults, or scripts that no longer reproduce the displayed table.

The capstone’s statement points to actual archived records and the source-recovery note. That note distinguishes original snapshots from a later helper module and a replay audit. This qualification matters: reproducing a numerical endpoint with current helpers is useful evidence, but it is not identical to recovering every original file. A responsible statement preserves the distinction instead of labeling the archive “fully reproducible” without qualification.

**Structure and template.** State artifact locations, the main reconstruction route, environment and resource requirements, expected outputs, and gaps. Use: “`The records for [claim] are in [paths]. [Command/procedure] reconstructs [table/analysis] from [inputs]. Training reproduction uses [configuration/environment], while [missing/restricted item] limits [specific reconstruction]. [Checks] verify [properties]; they do not establish [broader guarantee].`” Detailed release packaging, anonymous links, and submission mechanics belong in [Writing 3](00_writing_3_from_draft_to_published.md).

**Real-source before/after.** Before, from `code/research/paper_skeleton/README.md`: “The chapter, `runs/49/` and `49_scaling_frontier.png` now supply the source evidence; this template has not imported their results.” After, adapted into a reproducibility statement: “The evidence exists separately from this draft; importing it requires checking the recorded configuration, evaluator, and result-generation path before the manuscript can claim the corresponding measurements.” The adaptation keeps evidence availability separate from manuscript verification. A file’s existence is not a completed provenance audit.

**Constructed before/after.** Before: “Our code is available and all results are reproducible.” After: “The archive contains configurations, metrics, hashes, and selected source snapshots; one original helper file is unavailable, and the documented replay checks a later helper version.” This narrower claim is more useful to someone attempting reconstruction. It identifies the exact obstacle and the evidence already available to evaluate its importance.

Distinguish reanalysis from rerunning training. This course rereads and recomputes saved observations. It does not claim new training measurements. A table-regeneration script may verify arithmetic while leaving model execution untested. A training replay may verify one configuration while leaving the rest of a grid untested. Name the level at which each check operates. Readers can then decide whether further verification is needed for their purpose.

**Traps.** Avoid future-tense availability promises in a statement meant to describe present artifacts, links to an unspecified repository branch, commands without working-directory assumptions, and a success claim based only on a script exiting without error. Do not silently relocate missing evidence in prose. Cite the actual path or identify the missing item. For the present checkout, the original `runs/36/` and `runs/47/` paths are the evidence addresses.

**Drill and answer.** Starting from one result sentence, follow its path to the source record and back to the manuscript. Store the trace in `work/writing/log.md`. A good answer identifies the final-validation field, its configuration, the pairing convention, and the calculation producing the reported difference. If the path stops at a copied summary with no underlying record, say so and narrow the verification claim.

## W2.16 Acknowledgements, references, and appendices

> **Mental model:** End matter preserves credit and inspectability without hiding the core argument; replace “miscellaneous material at the back” with “three distinct reader services,” and sort one leftover paragraph by its actual job now.

### Acknowledgements: credit specific assistance

**Purpose and reviewer lens.** Acknowledgements identify assistance and support that should be credited separately from the paper’s technical claims and authorship. Applying transparency rather than a performance criterion, the section should be accurate about what people or institutions contributed. It must not imply endorsement by someone who offered feedback. Authorship decisions and submission-stage identity rules belong to Part 3 and the target venue’s instructions.

**Structure and template.** Group concrete assistance and support, then state any required disclosure in the proper venue format: “`We thank [person/group] for [specific assistance]. [Resource/funding support] supported [part of the work]. [Relevant disclosure, if applicable].`” Do not fill slots with imagined supporters. An educational draft can explicitly leave acknowledgements absent when no actual assistance is being claimed. The template file is a planning aid, not evidence that the named support occurred.

**Real-source before/after.** Before, from `code/research/paper_skeleton/README.md`: “all authors' approval, rights review and venue-specific checks.” After, adapted as a drafting note rather than invented acknowledgment: “Confirm contributor roles and permissions before naming assistance; approval and credit must reflect actual participation.” The source is release guidance, not an existing acknowledgements paragraph. This example shows the move from a checklist fragment to an actionable credit decision without manufacturing a person or funding source.

**Constructed before/after.** Before: “We thank the entire research community for making this work possible.” After: “We thank the reader who checked the result-table arithmetic for identifying a sign error.” The second is a constructed example of specific assistance, not a claim about an actual contributor to this capstone. Its specificity makes the contribution legible and avoids suggesting coauthorship or endorsement.

**Traps and drill.** Avoid invented support, ambiguous endorsement, and using acknowledgements to bury a methodological contribution that belongs in authorship discussion. Draft a credit ledger under `work/writing/credits.md` with contribution and consent status. **Answer criterion:** every eventual acknowledgment should be supported by an actual interaction and an accurate role; if there is no such interaction, leave the corresponding slot unfilled rather than fabricate it.

### References: make attribution and verification possible

**Purpose and reviewer lens.** References identify the sources supporting claims and giving intellectual credit. Applying correctness and originality criteria, each cited work must exist, be accurately identified, and support the associated statement. A bibliography is not a reading list added to make the paper look scholarly. It is part of the evidence chain.

**Structure and template.** In the body, attach a citation to the claim it supports. In the bibliography, supply the source’s actual authors, title, venue or status, date, and stable identifier according to the selected style. A planning form is: “`[Claim] ([source]). Source record: [authors], [title], [publication/status], [year], [identifier]. Verification note: [location supporting claim].`” Keep verification notes in your working file; the final bibliography uses the venue format. Use [PhD research 5](00_phd_research_5_citations_and_sources.md) for source search, citation verification, and reference tooling.

**Real-source before/after.** Before, from `code/research/paper_skeleton/README.md`: “NeurIPS style/preprint guidance: https://nips.cc/Conferences/2025/CallForPapers”. After, adapted into a source record: “NeurIPS 2025 Call for Papers — source for that year’s style and preprint guidance; verify the target year before reuse.” The adaptation identifies the source’s role and temporal scope. It is not evidence about the scientific contribution of a paper submitted there.

**Constructed before/after.** Before: “Several papers prove our learning rate is best [references].” After: “Prior studies motivate examining optimization under specified architectures and budgets; the preferred rate in this screen is determined by the present comparison.” This corrects a citation’s logical role. Real references cannot transfer an empirical conclusion to an untested setting merely by appearing after the sentence.

**Traps and drill.** Avoid citations copied without checking, a paper title mistaken for its conclusion, a survey substituted for the primary source of a central claim, and bibliography entries with unverified metadata. In `work/writing/sources.md`, select one sentence and record the exact source location that supports it. **Answer criterion:** the source must establish that sentence at its stated scope; a related topic alone is insufficient.

### Appendices: preserve depth without breaking the main path

**Purpose and reviewer lens.** Appendices hold detailed proofs, configurations, extra analyses, and extended artifacts that support the paper without interrupting its main argument. Applying completeness and reproducibility criteria, the main text must still contain what a reader needs to assess the central claim. An appendix should deepen an argument, not conceal the assumption that makes it valid.

**Structure and template.** Give each appendix a descriptive heading, an entry point from the main text, and its relationship to a claim: “`Appendix [identifier]: [supporting object]. This supplies [detail] for [main-section claim]. [Complete derivation/configuration/additional analysis]. [Boundary or interpretation].`” If the extra material changes the main conclusion, revise the main text rather than leaving contradictory evidence at the back.

**Real-source before/after.** Before, from `runs/research/reference/ch03/reference_abstract.md`: “Repeating the audit at initialization and on additional layers would test that broader claim before treating a decreasing training loss as sufficient evidence of correctness.” After, adapted as an appendix plan: “An extended audit appendix would report initialization and additional-layer checks separately from the completed trained-layer comparison; until those checks are run, it contains a protocol, not additional results.” This transformation preserves the difference between a proposed extension and measured evidence.

**Constructed before/after.** Before: “Implementation details are in the appendix.” After: “Appendix A lists the resolved optimizer and evaluation settings used for the primary comparison; the main setup states the changing factor, fixed budget, pairing, and endpoint.” The revised pointer says what the reader will find and keeps the central experimental logic in the body.

**Traps and drill.** Avoid an unreferenced appendix, extra results with no question, omitted proof assumptions, and a large raw log presented as self-explanatory evidence. In `work/writing/outline.md`, sort remaining material into essential main-text context, supporting appendix detail, or unnecessary material. **Answer criterion:** moving a paragraph to the appendix must not make the main inference impossible to judge. If it does, keep a concise version in the body.

## W2.17 Venue and genre: change emphasis, preserve the evidence

> **Mental model:** Genre changes the reader’s main question, not the duty to support claims; replace “one universal paper outline” with “an argument shaped for its contribution,” and choose the genre of your draft now.

The table below gives writing priorities, not current submission regulations. It is a teaching comparison, not a claim that every venue uses identical criteria. Verify page limits, anonymity, required statements, and deadlines for the exact target through [PhD research 3](00_phd_research_3_phd_research_in_ai.md) and [Writing 3](00_writing_3_from_draft_to_published.md). The fetched NeurIPS and ICLR guides in W2.1 ground the general emphasis on supported knowledge; the genre adaptations are our editorial applications.

| Venue or genre | Central reader question | Structural emphasis | Frequent mismatch |
|---|---|---|---|
| NeurIPS main-track paper | What supported contribution changes the field’s knowledge? | Clear contribution, appropriate evidence, limitations, reproducibility. | Treating a polished local exercise as sufficient broad significance. |
| ICML main-track paper | What learning question is resolved and how? | Precise problem, method or analysis, valid comparisons. | Hiding the learning question behind engineering detail. |
| ICLR main-track paper | What new, relevant knowledge is supported? | Motivation, technical correctness, experiments and interpretation. | Equating a score improvement with a complete contribution. |
| Workshop paper | What focused idea or evidence will advance this discussion? | Narrow question, explicit maturity, useful open issues. | Presenting a preliminary study as settled general knowledge. |
| arXiv note | What exactly is being placed on the record? | Self-contained scope, evidence, version/status clarity. | Treating posting as peer-review validation. |
| TMLR journal paper | Is the contribution sound and informative within its scope? | Complete reasoning, reproducibility, careful relation to prior work. | Assuming a different format removes the need for evidence. |
| JMLR journal paper | What durable and fully developed contribution is established? | Sustained exposition, complete methods or proofs, substantial context. | Expanding length without deepening the argument. |
| Systems paper | Which system tradeoff improves under realistic conditions? | Workload, hardware, baselines, bottlenecks, resource accounting. | Reporting throughput without workload or quality constraints. |
| Dataset or benchmark paper | What does the resource measure and enable? | Collection, rights, coverage, splits, validity, baselines, limits. | Treating dataset size as proof of representativeness. |
| Position paper | What thesis should the community reconsider? | Explicit thesis, reasons, counterarguments, actionable implications. | Dressing an opinion as an experimentally established fact. |
| Negative-results paper | Which plausible expectation failed under a capable test? | Prior expectation, design adequacy, complete outcomes, boundary. | Treating every failed run as informative negative evidence. |
| Reproducibility report | Which target claim was tested and where did it agree or differ? | Target specification, discrepancy table, faithful protocol, audit trail. | Calling a related but different experiment a reproduction. |

The same capstone evidence fits a local empirical or negative-result note more naturally than a broad new-method paper. That judgment concerns the scope of the evidence. You can write a complete and useful paper without pretending that its venue destination is already determined. If you later extend the study, rewrite the contribution around the new evidence rather than merely changing the title to sound larger.

A systems version of the capstone would require different evidence. Execution times recorded incidentally during optimization runs do not establish a systems contribution. A reproducibility version would need a precisely named target result and a comparison against its protocol. A position-paper version could argue for preserving failed predictions, but it would need reasons and counterarguments beyond one anecdote. Genre is not a cosmetic wrapper placed on an unchanged unsupported claim.

## W2.18 Use the templates and checker without outsourcing judgment

> **Mental model:** A checker catches inspectable omissions while a reader judges the argument; replace “zero flags means publishable” with “flags guide a human audit,” and run it on your own draft now.

The templates in `code/writing/templates/paper_sections/` cover title, abstract, introduction, related work, method, experimental setup, results, discussion, limitations, conclusion, impact statement, and reproducibility statement. Each contains slot comments and three questions. W2.6 and W2.16 supply inline templates for background and end matter. Copy only the structures you need into `work/writing/paper_draft.md`, then replace the slots with your own prose and verified evidence. Do not concatenate templates and count their comments as finished writing.

The default required order is title, abstract, introduction, related work, method, experimental setup, results, discussion, limitations, conclusion, and reproducibility statement. Background, analysis, impact, acknowledgements, references, and appendices can be added where appropriate. A required-order audit checks relative order, not adjacency. Real papers can use different structures; `--order` supports an explicit comma-separated order for ordinary audits. The course completion gate keeps its fixed rubric so that removing requirements cannot manufacture completion.

**[run here]** Run from the repository root after drafting:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/paper_check.py \
  work/writing/paper_draft.md
OMP_NUM_THREADS=4 .venv/bin/python code/writing/paper_check.py --check
```

The report defaults to `work/writing/paper_check.md`. The program refuses `--out` inside `runs/`, including resolved symlinks, and refuses to overwrite its input draft. Author evidence is preserved separately after running the same audit to a permitted temporary report. The author reference directory is not a destination for reader commands.

For an ordinary audit with a different paper structure, use an explicit order:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/paper_check.py \
  work/writing/paper_draft.md \
  --order 'title,abstract,introduction,method,results,limitations,conclusion' \
  --out work/writing/short_paper_check.md
```

The checker accepts Markdown headings and basic LaTeX `\title`, `abstract`, and `\section` structures. It does not compile LaTeX or expand macros and included files. Markdown subsections remain inside their parent section. The checker counts abstract words, checks for a contributions list in the introduction, requires substantive limitations, checks relative section order, identifies numbered objects without narrative references, and flags result numbers without local units or intervals. It recognizes unit-bearing Markdown table headers; a rate can be labeled dimensionless.

For Markdown, place an image immediately before its caption and declare objects as `Figure 1: ...` and `Table 1: ...`, then refer to them in a separate narrative sentence. For LaTeX, give figure and table environments labels and reference them with ordinary reference commands. The checker also flags unnumbered Markdown images and tables. It cannot establish that a reference points to the correct visual or that the caption accurately describes its data. Inspect every object yourself.

Acronym detection looks for capital-letter abbreviations and a first-use expansion. It does not know every proper name or verify the scientific correctness of an expansion. Code spans and link destinations are excluded from prose checks. Mathematical notation, custom LaTeX macros, unusual caption formats, or domain-specific units may need manual review. A flagged legitimate case should be documented in your log; do not invent an expansion or unit just to appease the script.

The completion check always inspects `work/writing/paper_draft.md` relative to the current repository. It requires the file to exist, at most three flags, and no detected copy of the worked paper. Copy detection normalizes prose and checks sequence similarity and shared word spans, catching exact copies, renamed titles, and many lightly edited copies. It is not a plagiarism tribunal or proof of independent authorship. Substantive review and the preserved writing log remain necessary.

**[run here]** The worked paper’s audit reports zero flags, an abstract count of 150 words, and a limitations count of 179 words under the checker’s tokenization. A reference abstract audited as a full paper is expected to fail because it lacks the rest of the paper. These are useful positive and negative examples: the latter is not a criticism of the abstract’s quality. The author artifacts retain the actual reports and test transcript.

Use the existing LaTeX skeleton (not included in public edition) as a structural comparison, not as a source of capstone results. It concerns a different Chapter 49 study and explicitly says its evidence has not been imported into that scaffold. [Chapter 50 §50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume) explains that distinction. Part 3 handles typesetting, figures, revision, submission, and release. This course’s endpoint is a coherent, inspectable paper draft.

### 🔬 Do: an experiment, end to end

Store every artifact for this experiment under `work/writing/`. The hypothesis is that using the five-job abstract skeleton improves how completely a reader can recover the capstone’s argument without increasing overclaiming. Before reading W2.3, write the first abstract from the archived design and result table. After reading it, write a new version without looking at the worked abstract. Keep the same underlying evidence in both versions.

**Prediction: ____ (write your own direction and success criterion before drafting or scoring).** State whether each rater will find better completeness and whether unsupported claims will increase, decrease, or stay unchanged. The independent variable is use of the skeleton; the baseline is your earlier abstract. The control is the same capstone evidence and the same scoring rubric. This is a small writing exercise, not a randomized estimate of the skeleton’s universal causal effect: practice, familiarity, and order can contribute to improvement.

Use five binary rubric items: problem is specific; comparison and controls are identifiable; endpoint or decision rule is explicit; actual outcome is stated; implication is bounded. The metric is the sum of satisfied items, with a separate unsupported-claim flag. Have yourself and a second reader score both versions independently, in shuffled order if practical, without seeing the other rater’s scores. The second reader may be a human or an explicitly identified model reviewer; record which. Do not invent a second rating when nobody has supplied one.

| Version | Your five-item score | Second rater’s score | Unsupported claim? | Main disagreement |
|---|---|---|---|---|
| Before | fill after blind scoring | fill independently | explain | quote the disputed clause |
| After | fill after blind scoring | fill independently | explain | quote the disputed clause |

The variance sources are rater interpretation, familiarity with the capstone, and sensitivity to wording. With only this pair of drafts, report individual scores and disagreements; do not manufacture a population confidence interval. A stricter follow-up would use additional writing tasks and counterbalanced order. Keep the measurement proportional to the evidence you actually collect.

**What would change your mind (falsifier):** if the second rater does not find improved completeness, or if either rater identifies a new unsupported claim, the prediction has failed under this rubric. A longer abstract that merely adds vague context is not success. Inspect the disputed sentence and revise the rubric only for a separately labeled follow-up, preserving the original scores. The checker’s word count is an additional mechanical observation, not a substitute for the second rater’s judgment.

Run `.venv/bin/python code/writing/paper_check.py work/writing/paper_draft.md` after incorporating the revised abstract into your own full draft (§W2.18). The author demonstration verified the mechanical checker and an independent simulated draft; it did not collect human rater data. Second-rater improvement is therefore **(unverified)** until you run this exercise. That distinction preserves the same honesty expected in the capstone paper.

### 📓 Act: the researcher’s log

Keep `work/writing/log.md` with date, question, prediction, design, result, surprise, and next action. Link both abstract versions, the unchanged rubric, both raters’ scores, and the checker report. State whether the prediction survived and quote the disagreement that most changed your understanding. Do not score yourself only on whether the final prose sounds more formal.

Record the unresolved questions: Does the skeleton help on a different paper genre? Does an independent reader infer the same claim from the title and conclusion? Which checker flags reflect real omissions rather than formatting limitations? Link the genre question to W2.17, the claim-alignment question to [Chapter 54](54_communicating_like_a_researcher.md), and uncertainty questions to [Chapter 63](63_evaluating_research_claims.md).

**Submit for critique:** paste the log, revised abstract, results table, and relevant raw evidence using [`critique_prompt.md`](../code/research/critique_prompt.md) and [`rubric.md`](../code/research/rubric.md). Ask for a precise critique of the argument and its scope. Record the critique and a response stating what you accept, what you dispute with evidence, and the next revision. The critique should improve your judgment, not simply supply replacement prose to copy.

## W2.19 FAQ and completion review

> **Mental model:** Completion means the draft can be questioned without losing its evidence trail; replace “I filled every heading” with “a reader can locate and challenge each claim,” and inspect your remaining flags now.

| Question | Answer |
|---|---|
| Must every paper use this exact order? | No. Use the contribution’s logic and venue format; the fixed order is this course’s practice gate. |
| Is a failed prediction a result? | Yes, when the expectation, capable test, complete outcome, and boundary are explicit. |
| Can the abstract omit limitations? | It should preserve the boundary needed to prevent its headline from misleading a standalone reader. |
| Must an abstract have exactly five sentences? | No. The five jobs are a training scaffold; the course experiment uses that scaffold consistently. |
| Is 150 words a venue requirement? | No. It is the course target; verify the exact target venue’s limit separately. |
| Can I use the worked paper as my draft? | Use it to study structure; the completion gate rejects detected copies and expects your own argument. |
| Why does a real reference abstract fail the checker? | A full-paper audit expects sections that a standalone abstract intentionally lacks. |
| Does zero flags establish scientific validity? | No. The checker cannot judge design adequacy, novelty, causal reasoning, or factual accuracy. |
| What if a legitimate acronym is flagged? | Define it where useful, or document the false positive; never invent an expansion. |
| Does a caption count as an in-text reference? | No. The narrative must connect the object to the argument. |
| Can table headers supply units? | Yes. Make each numeric column’s meaning and unit explicit. |
| Is sample standard deviation a confidence interval? | No. State the statistic and the source of variation accurately. |
| Can I pool the fresh-seed follow-up with the primary runs? | You may analyze a combined set transparently, but preserve the original primary decision and follow-up status. |
| Why not borrow Chapter 36’s error bar? | Its configuration and budget differ; its spread does not measure uncertainty in Chapter 47. |
| Is code availability enough for reproducibility? | No. Identify configurations, data, evaluator, environment, reconstruction route, and missing pieces. |
| What if an expected evidence directory is absent? | Cite the actual records and disclose the mismatch; do not invent files or imply verification. |
| Should related work precede method? | Often, but contribution and audience determine placement; preserve the dependencies of the argument. |
| Can an appendix contain the central assumption? | State it in the main argument too; readers need it to assess the claim. |
| Should limitations make the work sound weak? | They should make its usable scope accurate, regardless of whether that sounds narrower. |
| What comes after this draft? | Part 3 covers revision, presentation of figures and tables, typesetting, review, and publication. |

### ✅ Check yourself

1. What separates an observation from an inference? *An observation records what was measured; an inference explains what that evidence warrants believing.*
2. Why does the capstone’s favorable primary seed not establish its prediction? *The registered rule requires a sufficient gain in each primary seed, and the other seed worsens.*
3. What are the five abstract jobs? *Specific problem, approach/comparison, measurement or rule, actual result, and bounded implication.*
4. What makes a contributions list substantive? *Its items state distinct changes in knowledge or usable artifacts supported by the paper, rather than writing activities.*
5. What should related work compare? *The nearest relevant claims, methods, assumptions, and regimes, with fair credit and explicit differences.*
6. Why define the paired-difference sign? *The sign determines which condition an apparent positive or negative result favors.*
7. Why is the fresh-seed follow-up not a new-data confirmation? *It changes training randomness while retaining the same corpus and validation setting.*
8. What makes a limitation useful? *It identifies a specific boundary and the inference that boundary prevents.*
9. What does the checker’s copy test establish? *It detects some textual copying patterns; it does not prove originality or independent reasoning.*
10. What must exist for the done-when gate? *Your own reader draft in the specified path, at most three flags under the fixed rubric, and no detected copy of the worked paper.*

## Sources

Access date for every link below: 2026-12-08. The evidence file is `runs/review_20261208/aud-phd-writing/sources_checked_writing.md`.

**Primary sources**

1. NeurIPS 2025, [Reviewer Guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines). Review-form criteria: quality, clarity, significance, originality. Used in W2.1 and every “reviewer lens” paragraph.
2. ICLR 2026, [Reviewer Guide](https://iclr.cc/Conferences/2026/ReviewerGuide). The four key questions, including “Does the paper support the claims?” Used in W2.1, W2.4 and W2.17.
3. NeurIPS, [Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist). Sixteen items from Claims to Declaration of LLM usage. Used in W2.1, W2.12, W2.14 and W2.15.
4. Vaswani et al., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762); local text `paper/attention_is_all_you_need.txt` (898 lines). All W2.2 line locators and the 41.8 versus 41.0 discrepancy were rechecked against the local file.
5. Program records: `runs/47/analysis.stdout.txt` (paired improvements, means and sample standard deviations in W2.1 and W2.9) and the reference abstracts under `runs/research/reference/ch02`–`ch09`. Every “Before” quotation in this part was checked verbatim against its file.

**Secondary sources to expand with**

- Booth, Colomb, Williams, Bizup and FitzGerald, *The Craft of Research* — claims, reasons, evidence and warrants.
- Swales and Feak, *Academic Writing for Graduate Students* — introductions as a sequence of moves.
- Simon Peyton Jones, “How to write a great research paper” (talk) — contribution-first drafting.
- Zachary Lipton and Jacob Steinhardt, “Troubling Trends in Machine Learning Scholarship” (2018) — explanation versus speculation, and the misuse of mathematics.
- Jennifer Widom, “Tips for Writing Technical Papers” — a short section-by-section guide.

**Unverified claims**

- Second-rater improvement from the five-job abstract skeleton is `(unverified)` until you run the experiment in W2.18.
- The genre table in W2.17 is this course's editorial comparison. It was not checked against each venue's current call for papers.

Next: [Writing 3: From draft to published →](00_writing_3_from_draft_to_published.md)
