# Outside courses and open textbooks

> **Level:** Day 0–401. Start with the diagnostic; individual selections assume the chapter they accompany.
> **Goal:** Choose one outside explanation that resolves a specific obstacle, apply it, and return to the program with evidence of what changed.
> **Code:** [PDF downloader](../paper/README.md) · [offline checks](../code/reading/test_courses.py).
> **Time:** About an hour to choose a route; the entries give editorial estimates in hours for selected reading and exercises. These are planning allowances, not measured completion times or promises of course completion.

## C.1 Use the shelf without losing the program

> **Mental model:** The program is the route; an outside source is a short side trip with a return point. Name the obstacle, select one source, and return when you can do something you could not do before.

Choose a path at the [hub](00_START_HERE.md) and [study guide](38_study_guide.md); its prerequisites and gates still apply. Follow the **one chapter, one source rule**: name the obstacle, select one explanation, then retry the blocked task before switching sources. For a projection question, choose Strang or Axler; do not open several books without a return condition.

Use the **20 % rule** as a planning default: reserve at most one fifth of study time for outside material. This is a budget policy, not a measured learning optimum. Spread longer selections across weeks or explicitly replace an optional activity.

When a gap blocks several chapters or a gate, schedule focused prerequisite study, using the [math track](38_study_guide.md#track-m-math-prerequisites-10-weeks-in-parallel) where appropriate.

Entries marked “Self-contained copy” also have a local folder, `courses/<slug>/`, with its own licence notes.

For every visit, keep a return artifact: a corrected derivation, small test, annotated profile or revised research argument. Preserve the original answer and correction. A viewing history records exposure; a reconstruction shows what you can now do.

All course-content descriptions below are **[from docs]**: they come from the linked official pages or their downloaded PDFs. The selection, comparison with this program, effort estimates and skip advice are editorial judgments. The [manifest](../paper/README.md) records editions, source URLs, selected assets and mappings. A free-to-read page does not imply an open redistribution licence. “(unverified)” identifies a licence or access claim we could not establish, not a recommendation to find a mirror.

A PDF course entry may contain several files. The first uses the item’s slug; additional files have a lecture suffix. “Local selection” means exactly those files, not a claim that the whole course is archived. HTML and video resources remain linked rather than being converted into unofficial books. Choose the smallest selection that resolves your obstacle.

## C.2 Tools and systems

> **Mental model:** A systems lecture is useful when it changes the experiment you would run. Separate durable execution models from a lecturer’s machine and software versions.

<a id="missing-semester"></a>

### MIT The Missing Semester of Your CS Education

[Official source: 2026](https://missing.csail.mit.edu/2026/) · [2020](https://missing.csail.mit.edu/2020/) · course. **Effort:** 6 h.

[Self-contained copy: 2020 and 2026 editions](https://missing.csail.mit.edu/) · folder `courses/missing_semester/`

The concentrated demonstrations show how experienced programmers combine small tools. That is a useful second view beside our longer drill ladders.

**Take, in order:** the 2026 shell → command-line environment → development tools → debugging → Git → packaging route in the [MAP](https://missing.csail.mit.edu/); use 2020 for deeper scripting, data wrangling and security.

**Skip:** editor practice you already pass; defer agentic coding and miscellaneous sessions until a project needs them.

**Slot:** [Primer: linux bash](00_primer_linux_bash.md) (§§1–3); [bash fluency](00_bash_fluency.md) (B.7–B.11).

**Additional provenance:** [source 1](https://missing.csail.mit.edu/license/).

<a id="gpu-mode"></a>

### GPU MODE / CUDA MODE lectures

[Official source](https://github.com/gpu-mode/lectures) · video series. **Effort:** 5 h.

[Self-contained copy](https://github.com/gpu-mode) · folder `courses/gpu_mode/`

The series exposes the actual process of inspecting kernels and making performance arguments. Our CUDA chapter provides a bounded ladder; these talks provide another practitioner’s reasoning.

**Take, in order:** Lecture 1: Profiling and Integrating CUDA kernels in PyTorch → Lecture 3: Getting Started With CUDA → Lecture 4: Intro to Compute and Memory Architecture. Use the lecture folders for code; lectures 1 and 4 have local PDF slides.

**Skip:** Skip later vendor-specific kernels, competitions and low-bit specializations on the first pass. A speaker’s GPU timings are not a performance target for the GB10.

**Slot:** [Primer: cuda](00_primer_cuda.md) (kernel ladder); [Primer: gpu quickstart](00_primer_gpu_quickstart.md) (first throughput measurement).

**Local selection:** [lecture1](https://raw.githubusercontent.com/gpu-mode/lectures/77a8df418834e5789c12da23e7d2719e0efabef1/lecture_001/CUDA%20MODE_%20Lecture%201.pdf), [lecture4](https://raw.githubusercontent.com/gpu-mode/lectures/77a8df418834e5789c12da23e7d2719e0efabef1/lecture_004/cuda-mode-2024-02-03.pdf).

<a id="cs267"></a>

### Berkeley CS267: Applications of Parallel Computers

[Official source](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/) · course. **Effort:** 6 h.

[Self-contained copy](https://sites.google.com/lbl.gov/cs267-spr2026/) · folder `courses/berkeley_cs267/`. The folder mirrors the Spring 2025 offering; the official source above and the lecture numbers below are the Spring 2016 archive.

The course gives memory movement and communication a treatment broader than neural networks. That helps explain why adding processors can expose a new bottleneck.

**Take, in order:** Lecture 2: Memory Hierarchies → Lecture 6: Shared Memory → Lecture 7: Distributed Memory. Read the posted four-slides-per-page PDFs in that order; consult Lecture 1 only for context.

**Skip:** Skip historical machine rankings, vendor specifications and specialized numerical applications. Do not transplant old installation commands or MPI launch recipes into the Spark environment.

**Slot:** [Primer: clusters and cloud](00_primer_clusters_and_cloud.md) (cluster model); [CS foundations 2](00_cs_foundations_2_algorithms.md) (Chapter D and G).

**Local selection:** [memory](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture02_memhier_jwd16_4pp.pdf), [shared](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture06_sharedmem_jwd16_4pp.pdf), [distributed](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture07_distmem_jwd16_4pp.pdf).

<a id="cmu-databases"></a>

### CMU 15-445/645: Database Systems

[Official source](https://15445.courses.cs.cmu.edu/fall2024/schedule.html) · course. **Effort:** 4 h.

These notes make data layout and processing costs explicit. Our data chapter concentrates on preparing language-model corpora; the database view helps you ask why a representation or external sort changes throughput.

**Take, in order:** Notes 3: Database Storage I → Notes 5: Storage Models & Compression → Notes 11: Sorting & Aggregations. The storage and sorting selections are the local subset.

**Skip:** Skip transaction protocols, recovery, index-concurrency implementation and the complete database-engine projects unless your research pipeline actually requires those topics.

**Slot:** [Primer: data tools](00_primer_data_tools.md) (data workflow); [39](39_data_engineering.md) (storage and pipeline stages).

**Local selection:** [3](https://15445.courses.cs.cmu.edu/fall2024/notes/03-storage1.pdf), [5](https://15445.courses.cs.cmu.edu/fall2024/notes/05-storage3.pdf), [11](https://15445.courses.cs.cmu.edu/fall2024/notes/11-sorting.pdf).

### UCI Python: Pattis and Thornton

[Mirrored notes and worked quizzes: Pattis](https://www.ics.uci.edu/~pattis/) (folder `courses/pattis_uci/`) · [Thornton](https://www.ics.uci.edu/~thornton/) (folder `courses/thornton_uci/`); private study copies; Thornton supplies ICS 32 for both shelves; lecture/quiz and GUI limits remain; no redistribution licence established. Take Pattis ICS31 → Thornton ICS32 → either ICS33 beside the [Python primer](00_primer_python.md) and [Chapter 4](04_coding_from_zero.md); H32 is the accelerated alternative. Skip C++ ICS46 and historical COSMOS unless needed. Follow each MAP's weekly gates before CS foundations or classical ML.

### Berkeley CS 61A

[Local course and MAP](https://cs61a.org/) (folder `courses/berkeley_cs61a/`): Fall 2026 published-to-date, with the unfinished third-edition and complete historical second-edition textbooks clearly separated; course materials are for private study. After Python/uv, take weeks 1–7 beside Chapter 4 §4.3 and CS foundations 1; pair Cats with CS foundations 2's memoization/edit distance. Skip unpublished future assignments; older interpreter/SQL chapters are optional supplements. Retain Chapter 4's NumPy, PyTorch and training route.

## C.3 Machine learning and Transformers

> **Mental model:** Use an outside course to connect concepts across chapters or repair one implementation gap. A full course project is a separate commitment.

<a id="cme295"></a>

### Stanford CME 295: Transformers & Large Language Models

[Official source](https://cme295.stanford.edu/syllabus/2025/) · course. **Effort:** 10 h.

[Self-contained copy](https://cme295.stanford.edu/) · folder `courses/stanford_cme295/`

The compact syllabus connects architecture, training, reasoning, agents and evaluation in one course. Our program gives these topics separate implementations.

**Take, in order:** Lectures 1–2 for the architecture bridge; 4 for training; 5–6 after our post-training chapter; 7 before agents and retrieval; 8 before evaluator design. Use the English cheatsheet only after deriving the relevant idea yourself.

**Skip:** Skip Lecture 9’s trends on a first pass and do not use the midterm as a prerequisite gate for this program. Lecture 3 is optional vocabulary review once you can build the model.

**Slot:** [06](06_attention_intuition.md) (attention); [07](07_transformer_architecture.md) (architecture).

**Local selection:** [lecture1](https://cme295.stanford.edu/slides/fall25-cme295-lecture1.pdf), [lecture2](https://cme295.stanford.edu/slides/fall25-cme295-lecture2.pdf), [lecture4](https://cme295.stanford.edu/slides/fall25-cme295-lecture4.pdf), [lecture5](https://cme295.stanford.edu/slides/fall25-cme295-lecture5.pdf), [lecture6](https://cme295.stanford.edu/slides/fall25-cme295-lecture6.pdf), [lecture7](https://cme295.stanford.edu/slides/fall25-cme295-lecture7.pdf), [lecture8](https://cme295.stanford.edu/slides/fall25-cme295-lecture8.pdf), [cheatsheet](https://raw.githubusercontent.com/afshinea/stanford-cme-295-transformers-large-language-models/c086dee78457511da4a084f25339502bfc4ae899/en/cheatsheet-transformers-large-language-models.pdf).

**Additional provenance:** [source 1](https://cme295.stanford.edu/syllabus/), [source 2](https://cme295.stanford.edu/cheatsheet/).

<a id="cs224n"></a>

### Stanford CS224n: Natural Language Processing with Deep Learning

[Official source](https://web.stanford.edu/class/cs224n/) · course. **Effort:** 5 h.

[Self-contained copy](https://web.stanford.edu/class/cs224n/) · folder `courses/stanford_cs224n/`

The NLP perspective supplies motivation for embeddings and sequence modeling beyond the reversal task. Use it to explain what your representation is supposed to preserve.

**Take, in order:** Read Word Vectors (lecture 1 notes), Neural Networks (2019 notes 3), then the “Language Models and RNNs” and “Transformers” rows of the current (Winter 2026) schedule; it has no separate sequence-to-sequence or attention row. The first two named notes are downloaded; the schedule remains the authority for the later lectures.

**Skip:** Skip language-specific applications and the final project until your own Transformer passes its checkpoints. The notes linked by the current course come from different years; match by title, not lecture number alone.

**Slot:** [05](05_sequences_before_transformers.md) (embeddings and sequences); [06](06_attention_intuition.md) (attention).

**Local selection:** [word-vectors](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf), [neural-networks](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes03-neuralnets.pdf).

<a id="cs231n"></a>

### Stanford CS231n course notes

[Official source](https://cs231n.github.io/) · lecture notes. **Effort:** 5 h.

[Self-contained copy](https://cs231n.stanford.edu/) · folder `courses/stanford_cs231n/`

The notes are particularly useful for gradient checks and the practical signs of unhealthy training. Our labs make those checks concrete for this repository; the outside notes help you recognize the same pattern in unfamiliar code.

**Take, in order:** Module 0 Python/NumPy tutorial if needed; then Backpropagation, Intuitions → Neural Networks Part 2 → Neural Networks Part 3 → Convolutional Neural Networks.

**Skip:** Skip the full assignment sequence if you already have a checked backward pass. Postpone network visualization and the student-contributed posts until you can name a question they address.

**Slot:** [Primer: python](00_primer_python.md) (arrays); [04](04_coding_from_zero.md) (NumPy shapes).

<a id="cs25"></a>

### Stanford CS25: Transformers United

[Official source](https://web.stanford.edu/class/cs25/) · course. **Effort:** 2 h.

[Self-contained copy](https://web.stanford.edu/class/cs25/) · folder `courses/stanford_cs25/`

The value is hearing researchers frame their own problems and limitations. Our tutorial supplies a coherent path; a seminar supplies a different research perspective.

**Take, in order:** After Chapter 12, select Overview of Transformers (April 2, 2026), then On the Tradeoffs of State Space Models and Transformers (Albert Gu, April 16) if Chapter 25 raises a concrete comparison question. Use the official Recordings link; individual recording availability is (unverified).

**Skip:** Skip the remaining seminar queue. This is an optional survey slot, not a prerequisite sequence; the selected talk must be recorded in your log because offerings change.

**Slot:** [12](12_after_the_paper.md) (directions after the paper); [48](48_research_taste.md) (question selection).

<a id="zero-to-hero"></a>

### Neural Networks: Zero to Hero

[Official source](https://karpathy.ai/zero-to-hero.html) · video series. **Effort:** 12 h.

[Per-lecture guides and checked code](https://karpathy.ai/) (folder `courses/karpathy/`) · [raw repository mirror](https://github.com/karpathy/nn-zero-to-hero) (folder `courses/karpathy_zero_to_hero/`); [25 locally generated, unreviewed ASR transcripts](https://karpathy.ai/) are private study copies.

The live construction exposes intermediate reasoning and mistakes that polished chapters tend to compress. Use it when you understand a formula but cannot begin the implementation.

**Take, in order:** Building micrograd → Building makemore → makemore Part 4: Becoming a Backprop Ninja → Let’s build GPT. Insert makemore Parts 2–3 if the MLP and activation statistics are unfamiliar; use Let’s build the GPT Tokenizer alongside Chapter 14.

**Skip:** Skip typing an entire second GPT while Chapter 19 is unfinished. Stop each video at a meaningful boundary and reproduce that component without the recording.

**Slot:** [03](03_neural_networks_from_zero.md) (backpropagation); [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) (§2 Learning).

### Karpathy’s repositories and research-craft essays

[Repository courses](https://github.com/karpathy) (folder `courses/karpathy_repos/`) · [Theme E essays](../paper/explainers/_index_09.md#theme-e--karpathys-essays): take minGPT with Chapter 19, llm.c with C/15/31, nanochat with 22/24/36/37/43/56, and the PhD essay with PhD Part 2. Skip LLM101n as lessons: it is unreleased/index-only. CPU labs are documented; GPU plans remain unverified.

<a id="cs229"></a>

### Stanford CS229 main notes

[Official source](https://cs229.stanford.edu/main_notes.pdf) · lecture notes. **Effort:** 5 h.

[Self-contained copy](https://cs229.stanford.edu/) · folder `courses/stanford_cs229/`

The notes give likelihood-based modeling a broader foundation than a single neural-network loss. They help you state what was assumed when an objective was chosen.

**Take, in order:** Read Linear Regression → Classification and Logistic Regression → Generalized Linear Models. Use the learning-theory portion only after you can distinguish training error from a held-out estimate.

**Skip:** Skip support-vector-machine and kernel derivations on the Transformer build path. Return when your classical baseline or theory question needs them.

**Slot:** [classical ml foundations](00_classical_ml_foundations.md) (supervised models); [16](16_probability_and_information_theory.md) (maximum likelihood).

**Local selection:** [main](https://cs229.stanford.edu/main_notes.pdf).

<a id="cs285"></a>

### Berkeley CS285: Deep Reinforcement Learning

[Official source](https://rail.eecs.berkeley.edu/deeprlcourse/) · course. **Effort:** 6 h.

[Self-contained copy](https://rail.eecs.berkeley.edu/deeprlcourse/) · folder `courses/berkeley_cs285/`

The course treats reinforcement learning as a field in its own right. That supplies the missing context when tokens-as-actions feels too specialized.

**Take, in order:** Lecture 4: RL Basics → Lecture 5: Policy Gradients → Lecture 6: Actor Critic. Read those slides before Chapter 43’s REINFORCE and advantage-estimation exercises; replay only the derivation that remains unclear.

**Skip:** Skip the robotics and full environment-based homework sequence for a language-model post-training project. Value-based RL and model-based control are later branches, not prerequisites for implementing the selected policy-gradient exercises.

**Slot:** [24](24_post_training.md) (RLHF objective); [43](43_rl_for_post_training.md) (43.1–43.4).

**Local selection:** [lecture4](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-4.pdf), [lecture5](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-5.pdf), [lecture6](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-6.pdf).

<a id="fastai"></a>

### Practical Deep Learning for Coders

[Official source](https://course.fast.ai/) · course. **Effort:** 3 h.

[Self-contained copy](https://course.fast.ai/) · folder `courses/fastai_practical_dl/`

The top-down approach makes a useful counterweight to derivation-first study: a working application provides context for later details. Use it if the foundations feel detached from a useful result.

**Take, in order:** Lesson 1: Getting started → Lesson 2: Deployment. Use Lesson 4: Natural Language (NLP) only if it addresses the current application question; keep the course book as a reference.

**Skip:** Skip Part 2 and the full application sequence while building the Transformer. Avoid translating every example into this repository’s training loop.

**Slot:** [foundations ai ml deep learning](00_foundations_ai_ml_deep_learning.md) (data/model/loss loop); [11](11_using_transformers_in_practice.md) (using pretrained models).

<a id="mit6s191"></a>

### MIT 6.S191: Introduction to Deep Learning

[Official source](https://introtodeeplearning.com/) · course. **Effort:** 3 h.

[Self-contained copy](https://introtodeeplearning.com/) · folder `courses/mit_6s191/`

The lectures offer a compact view of how deep-learning applications fit together. This helps a reader who has learned individual layers but lost the larger purpose.

**Take, in order:** Lecture 1, Intro to Deep Learning → Lecture 2, Deep Sequence Modeling. Use the introductory slide deck as the local overview and the posted sequence lecture as the transition into our Chapters 5–7.

**Skip:** Skip guest talks and project competition material on the first pass. The rapid course pace is an overview, so use our math and NN foundations to repair missing prerequisites.

**Slot:** [01](01_the_big_picture.md) (roadmap); [03](03_neural_networks_from_zero.md) (network components).

**Local selection:** [intro](https://introtodeeplearning.com/slides/6S191_MIT_DeepLearning_L1.pdf).

<a id="cs324"></a>

### Stanford CS324: Large Language Models

[Official source](https://stanford-cs324.github.io/winter2022/) · course. **Effort:** 5 h.

The course widens the frame from architecture to data, evaluation and consequences. That complements the implementation emphasis here.

**Take, in order:** Read Introduction → Capabilities → Harms I → Data in the Winter 2022 lecture notes. Revisit the Capabilities discussion beside evaluator design; there is no separately listed Evaluation lecture in this archive.

**Skip:** Skip the complete reading-paper queue. Historical model examples illustrate arguments; they should not be treated as a current leaderboard or current deployment advice.

**Slot:** [12](12_after_the_paper.md) (large-model context); [39](39_data_engineering.md) (data choices).

**Additional provenance:** [source 1](https://stanford-cs324.github.io/winter2022/lectures/).

<a id="cs336"></a>

### Stanford CS336: Language Modeling from Scratch

[Official source](http://cs336.stanford.edu/spring2025/) · course. **Effort:** 8 h.

[Self-contained copy](https://stanford-cs336.github.io/) · folder `courses/stanford_cs336/`

The course connects model implementation to the economics of training and data choices. It is a strong next step once you can already build the small model.

**Take, in order:** After Chapter 19, inspect Assignment 1: Basics as a comparison checklist. Read Lecture 5: GPUs → Lecture 7: Parallelism Basics → Lecture 9: Scaling Laws Basics. Later use the Data and Alignment blocks of the schedule to choose the next project question.

**Skip:** Skip a second full training run and assignment submission machinery. The full assignments are substantial projects; the recommended hours cover selected reading and comparison only, not course completion.

**Slot:** [14](14_tokenization_from_scratch.md) (tokenizer implementation); [19](19_build_a_modern_gpt.md) (model construction).

**Local selection:** [gpus](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/main/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf), [parallelism](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/4eff81bee0a853217209e163936b264f03572b66/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf), [scaling](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/fb79eb018fa047bf99c4c785dcbbd62fff361e54/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf).

## C.4 Mathematics for computer science

> **Mental model:** Choose the kind of help you need: a picture, a calculation, a proof or a modeling assumption. Those are different reading tasks.

<a id="aspnes"></a>

### Notes on Discrete Mathematics: Yale CPSC 202

[Official source](https://www.cs.yale.edu/homes/aspnes/classes/202/notes.pdf) · lecture notes. **Effort:** 6 h. On 2026-12-08 two command-line clients rejected this server’s HTTPS certificate chain; the same path over plain `http://` returned the PDF.

Self-contained copy (external course copy omitted) · folder `courses/yale_cpsc202/`

The notes supply proof practice that our engineering examples cannot provide at the same breadth. The benefit is learning to state a claim and justify every step.

**Take, in order:** Read the sections on logic and proofs → induction → asymptotic notation → recurrences. Use counting and discrete probability after the proof vocabulary feels comfortable.

**Skip:** Skip number theory and specialized combinatorial topics on the first Transformer pass. Work selected exercises instead of reading the entire notes as a prerequisite.

**Slot:** [Math foundations 1](00_math_foundations_1_numbers_algebra_functions.md) (Chapter B and E); [CS foundations 1](00_cs_foundations_1_complexity_and_data_structures.md) (Chapter I).

**Local selection:** [notes](https://www.cs.yale.edu/homes/aspnes/classes/202/notes.pdf).

<a id="mcs"></a>

### Mathematics for Computer Science

[Official source](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf) · textbook. **Effort:** 8 h.

[Self-contained copy](https://ocw.mit.edu/) · folder `courses/mit_math_for_cs/`

This is the alternative discrete-math spine, with sustained exercises and a wider set of mathematical settings. Choose it instead of Aspnes when you want a textbook progression.

**Take, in order:** Read the proof and induction chapters first, then asymptotic notation, recurrences and counting. Finish with conditional probability and expectation only if the probability track needs a discrete alternative.

**Skip:** Skip overlapping proof exercises once Aspnes has repaired the same gap. Graph theory and number theory are useful branches but not required before attention.

**Slot:** [CS foundations 1](00_cs_foundations_1_complexity_and_data_structures.md) (Chapter I and III); [CS foundations 2](00_cs_foundations_2_algorithms.md) (Chapter A and E).

**Local selection:** [book](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf).

<a id="axler"></a>

### Linear Algebra Done Right

[Official source](https://linear.axler.net/) · textbook. **Effort:** 10 h.

[Self-contained copy](https://linear.axler.net/) · folder `courses/axler_linear_algebra/`

The abstract treatment makes the distinction between a linear map and its matrix representation harder to ignore. That is useful when reasoning about basis changes and low-rank structure.

**Take, in order:** Chapters 1–3: vector spaces, finite-dimensional spaces and linear maps → Chapter 6: inner-product spaces → Chapter 7: operators on inner-product spaces. Choose the spectral and singular-value material after Chapter 17.

**Skip:** Skip determinant-focused comparisons and advanced multilinear material until your research needs them. This is not the shortest route to calculating your first matrix product.

**Slot:** [Math foundations 2](00_math_foundations_2_linear_algebra.md) (Chapter B–C); [17](17_linear_algebra_deeper.md) (rank, projections and SVD).

**Local selection:** [book](https://linear.axler.net/LADR4e.pdf).

<a id="boyd"></a>

### Convex Optimization

[Official source](https://web.stanford.edu/~boyd/cvxbook/) · textbook. **Effort:** 8 h.

[Self-contained copy](https://web.stanford.edu/~boyd/cvxbook/) · folder `courses/boyd_convex_optimization/`

The text cleanly separates assumptions, guarantees and algorithms. It gives you a reference case against which the limits of deep-learning optimization become clearer.

**Take, in order:** Chapters 2–3: convex sets and functions → Chapter 4: convex optimization problems → Chapter 9: unconstrained minimization. Consult Chapter 5 on duality only when a constrained problem demands it.

**Skip:** Skip treating the whole neural-network loss as convex. Postpone interior-point implementations and application catalogs unless they answer a specific optimization question.

**Slot:** [Math foundations 3](00_math_foundations_3_calculus_optimization.md) (Chapter D and F); [18](18_optimization_deep_dive.md) (optimizer comparison).

**Local selection:** [book](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).

<a id="blitzstein"></a>

### Introduction to Probability

[Official source](https://stat110.hsites.harvard.edu/) · textbook. **Effort:** 8 h. The Stat 110 site refused automated requests on 2026-12-08, so its wording was not re-read (unverified); [probabilitybook.net](https://probabilitybook.net/) still redirects to a Google Drive reader.

[Self-contained copy](https://probabilitybook.net/) · folder `courses/blitzstein_probability/`

The course-and-book pairing gives probability ideas more time and more exercises than the language-model examples here. Use it when you can manipulate a formula but cannot describe its sample space.

**Take, in order:** Use the official book reader for probability and counting → conditional probability → random variables and expectation. Pair each topic with the matching Stat 110 lecture; use the book’s contents rather than a third-party chapter list.

**Skip:** Skip stochastic processes on the first pass. The official linked Google Drive reader explicitly disables downloading; read online and do not substitute an unauthorized mirror.

**Slot:** [Math foundations 4](00_math_foundations_4_probability_statistics_information.md) (Chapter A–D); [16](16_probability_and_information_theory.md) (probability chain rule).

**Additional provenance:** [source 1](https://probabilitybook.net/).

<a id="mackay"></a>

### Information Theory, Inference, and Learning Algorithms

[Official source](https://www.inference.org.uk/mackay/itila/book.html) · textbook. **Effort:** 6 h.

[Self-contained copy](https://www.inference.org.uk/mackay/itila/) · folder `courses/mackay_information_theory/`

The compression perspective makes entropy and prediction part of one engineering story. Our chapter makes a small coding experiment executable; MacKay gives that experiment a broader conceptual home.

**Take, in order:** Chapters 2–4 for probability, inference and the source-coding setting → Chapter 5 on symbol codes → Chapter 6 on stream codes. Return to later inference chapters only when your project needs them.

**Skip:** Skip error-correcting-code construction and the full graphical-model route while working on language-model perplexity.

**Slot:** [Math foundations 4](00_math_foundations_4_probability_statistics_information.md) (Chapter E); [16](16_probability_and_information_theory.md) (entropy and compression).

**Local selection:** [book](https://www.inference.org.uk/itprnn/book.pdf).

<a id="strang"></a>

### MIT 18.06 Linear Algebra

[Official source](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/video_galleries/video-lectures/) · course. **Effort:** 7 h.

The board-based development gives time to move between algebra and geometry. It is a strong alternative to a purely abstract first encounter.

**Take, in order:** Lecture 1 → Lecture 3 → Lectures 5–6 for multiplication and spaces; then Lecture 15: Projections onto Subspaces, Lecture 16: Projection Matrices and Least Squares, and Lecture 29: Singular Value Decomposition.

**Skip:** Skip watching every elimination example when you can already solve small systems. Use problem sets for the exact topic that blocked your derivation.

**Slot:** [Primer: math](00_primer_math.md) (vectors and matrices); [Math foundations 2](00_math_foundations_2_linear_algebra.md) (Chapter A–C).

<a id="3b1b"></a>

### Essence of Linear Algebra

[Official source](https://www.3blue1brown.com/?topic=linear-algebra) · video series. **Effort:** 2 h.

The spatial animation supplies a view that static tensor notation cannot. Use it to form a prediction about the image of a vector or a basis, then test the prediction by hand.

**Take, in order:** Watch Vectors → Linear combinations, span, and basis vectors. Then use the official linear-algebra topic filter to select linear transformations and matrix composition when our matrix-map chapter reaches them.

**Skip:** Skip binge-watching the series before doing exercises. The two linked lesson pages are the verified starting route; animation is not proof practice.

**Slot:** [Primer: math](00_primer_math.md) (vector intuition); [Math foundations 2](00_math_foundations_2_linear_algebra.md) (Chapter A–B).

**Additional provenance:** [source 1](https://www.3blue1brown.com/lessons/vectors), [source 2](https://www.3blue1brown.com/lessons/span).

## C.5 Open machine-learning and deep-learning textbooks

> **Mental model:** A textbook is a reference with a route through it. Name the chapter and the question before opening the book.

<a id="deep-learning"></a>

### Deep Learning

[Official source](https://www.deeplearningbook.org/) · textbook. **Effort:** 7 h.

[Self-contained copy](https://www.deeplearningbook.org/) · folder `courses/goodfellow_deep_learning/`

The book separates modeling, optimization and generalization in a way that supports durable terminology. Our experiments show particular outcomes; the book helps organize possible explanations without assuming one run proves a theory.

**Take, in order:** Chapters 6: Deep Feedforward Networks → 7: Regularization → 8: Optimization. Read Chapter 11: Practical Methodology beside debugging; use Chapters 2–4 only to repair specific prerequisites.

**Skip:** Skip the advanced generative-model chapters until the NN foundations generative course. The official site explains why it does not provide a PDF; use its HTML chapters.

**Slot:** [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) (§§1–3); [NN foundations 3](00_nn_foundations_3_generalization_and_generative_models.md) (generalization).

<a id="d2l"></a>

### Dive into Deep Learning

[Official source](https://d2l.ai/) · textbook. **Effort:** 6 h.

[Self-contained copy](https://d2l.ai/) · folder `courses/d2l/`

The executable-book format keeps explanation and code close together. It is useful when you want a second implementation of one operation and can compare shapes and outputs.

**Take, in order:** §§2.3–2.5 for linear algebra, calculus and autodiff → §5.3 for computational graphs → Chapter 11: Attention Mechanisms and Transformers. Add the relevant convolution or recurrent chapter alongside NN foundations 2. These numbers follow the first-edition PDF (version 1.0.3) in the local selection. On 2026-12-08 the official site serves a second edition (version 2026.12.02) with different numbering, so match by title there: Linear Algebra, Calculus, Automatic Differentiation, then the Attention and Transformers chapters.

**Skip:** Skip installing the book’s environment inside this repository and skip its second full model implementation while your lab is incomplete. API details must be checked against the environment you actually use.

**Slot:** [Primer: python uv](00_primer_python_uv.md) (environment boundaries); [04](04_coding_from_zero.md) (autograd and modules).

**Local selection:** [book](https://d2l.ai/d2l-en.pdf).

<a id="prince"></a>

### Understanding Deep Learning

[Official source](https://udlbook.github.io/udlbook/) · textbook. **Effort:** 7 h.

Self-contained copy (external course copy omitted) · folder `courses/prince_udl/`

The visual explanations bridge loss functions, network structure and learning. They provide a useful alternative when symbolic derivations have become detached from the model.

**Take, in order:** Chapters 3–4 on shallow and deep networks → Chapters 5–7 on losses, fitting and gradients → Chapter 12: Transformers. Use the generalization chapters alongside NN foundations 3.

**Skip:** Skip the later generative-model families until one is needed for a comparison. Work selected questions rather than collecting every diagram.

**Slot:** [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) (representation and learning); [NN foundations 3](00_nn_foundations_3_generalization_and_generative_models.md) (generalization).

**Local selection:** [book](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf).

**Additional provenance:** [source 1](https://udlbook.github.io/udlbook/assets/index-CMi_VvpI.js).

<a id="murphy"></a>

### Probabilistic Machine Learning: An Introduction

[Official source](https://probml.github.io/pml-book/book1.html) · textbook. **Effort:** 8 h.

[Self-contained copy](https://probml.github.io/pml-book/) · folder `courses/murphy_pml/`

The probabilistic organization helps separate a model, its inference procedure and the decision made from its predictions. That distinction matters when an improved loss fails to improve a downstream metric.

**Take, in order:** Chapters 2–3: probability → Chapter 4: statistics → Chapter 5: decision theory. Then consult linear/logistic regression or optimization when a baseline or objective needs a probabilistic account.

**Skip:** Skip advanced model families and the full accompanying notebook environment. This volume is a reference for assumptions and alternatives, not another prerequisite curriculum.

**Slot:** [classical ml foundations](00_classical_ml_foundations.md) (probabilistic baselines); [Math foundations 4](00_math_foundations_4_probability_statistics_information.md) (Chapter D–F).

**Local selection:** [book](https://github.com/probml/pml-book/releases/latest/download/book1.pdf).

<a id="esl"></a>

### The Elements of Statistical Learning

[Official source](https://hastie.su.domains/ElemStatLearn/main.html) · textbook. **Effort:** 6 h.

[Self-contained copy](https://hastie.su.domains/ElemStatLearn/) · folder `courses/hastie_esl/`

The model-assessment treatment supplies depth beyond reporting a train/test split. Use it to audit where selection entered your experiment.

**Take, in order:** Chapter 2: Overview of Supervised Learning → Chapter 7: Model Assessment and Selection. Consult Chapter 3 for linear baselines and Chapter 10 for boosting only when your comparison needs them.

**Skip:** Skip a cover-to-cover read before training your first neural network. ISLP is the gentler first choice if statistical notation is still the obstacle.

**Slot:** [classical ml foundations](00_classical_ml_foundations.md) (model assessment); [42](42_evaluation.md) (model selection).

**Local selection:** [book](https://drive.google.com/uc?export=download&id=1--Wo5Hcl2y_v3DL-tGgcJHRPdtjiVYjS).

**Additional provenance:** [source 1](https://hastie.su.domains/ElemStatLearn/download.html), [source 2](https://hastie.su.domains/ElemStatLearn/printings/ESLII_print12_toc.pdf.download.html).

<a id="islp"></a>

### An Introduction to Statistical Learning with Applications in Python

[Official source](https://www.statlearning.com/) · textbook. **Effort:** 6 h.

[Self-contained copy](https://www.statlearning.com/) · folder `courses/islp/`

The accessible statistical framing is a good first treatment of validation and resampling. It prepares you to distinguish uncertainty about a fitted model from variability caused by choosing it.

**Take, in order:** Chapter 2: Statistical Learning → Chapter 5: Resampling Methods → Chapter 6: Linear Model Selection and Regularization. Use the Python labs as reading examples before adopting any extra dependency.

**Skip:** Skip the complete lab environment and unrelated model families on the build track. Do not run many resampling choices and report only the most favorable result.

**Slot:** [classical ml foundations](00_classical_ml_foundations.md) (validation and regularization); [42](42_evaluation.md) (resampling).

**Local selection:** [book](https://drive.google.com/uc?export=download&id=1ajFkHO6zjrdGNqhqW1jKBZdiNGh_8YQ1).

<a id="sutton"></a>

### Reinforcement Learning: An Introduction

[Official source](http://incompleteideas.net/book/the-book-2nd.html) · textbook. **Effort:** 10 h.

[Self-contained copy](http://incompleteideas.net/book/the-book-2nd.html) · folder `courses/sutton_barto_rl/`

The book gives rewards, returns, values and policies careful definitions across settings. That prevents post-training vocabulary from becoming detached from its foundations.

**Take, in order:** Chapter 3: Finite Markov Decision Processes → Chapter 5: Monte Carlo Methods → Chapter 6: Temporal-Difference Learning → Chapter 13: Policy Gradient Methods. Read the definitions before transferring them to token trajectories.

**Skip:** Skip solving every tabular control problem before the language-model exercises. Chapter 13 becomes useful after the trajectory and return are explicit; jumping straight to its equations can hide the assumptions.

**Slot:** [24](24_post_training.md) (RLHF framing); [43](43_rl_for_post_training.md) (43.1–43.5).

**Local selection:** [book](https://incompleteideas.net/book/RLbook2020.pdf).

<a id="bishop"></a>

### Deep Learning: Foundations and Concepts

[Official source](https://www.bishopbook.com/) · textbook. **Effort:** 0 h.

Self-contained copy (external course copy omitted) · folder `courses/bishop_deep_learning/`

The companion page describes a sequential conceptual treatment and provides figures and selected solutions. Its potential role is an alternative exposition. On 2026-12-08 the page also says “A free-to-use online version is available below” and embeds an online reader; it offers no PDF of the book.

**Take, in order:** Use the official overview and openly linked chapter 2–10 exercise solutions only as a companion if you read the book in the official embedded reader or already have lawful access to a copy. We did not check that the reader shows the complete text (unverified), so this is a documented exception rather than required reading.

**Skip:** Skip searching unofficial mirrors. No paid chapter is assigned here; the recommendation stays conditional until the official reader’s coverage is confirmed.

**Slot:** [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) (optional alternative reference).

<a id="slp"></a>

### Speech and Language Processing

[Official source](https://web.stanford.edu/~jurafsky/slp3/) · textbook. **Effort:** 7 h.

[Self-contained copy](https://web.stanford.edu/~jurafsky/slp3/) · folder `courses/jurafsky_martin_slp/`

The linguistic and task context is wider than the Transformer implementation here. It helps distinguish a tokenization decision from a modeling decision and an evaluation convention.

**Take, in order:** Chapter 2: Words and Tokens → Chapter 3: N-gram Language Models → Chapter 7: Transformers and Pretraining. Use the draft’s retrieval chapter (Chapter 11: Information Retrieval and RAG) beside Chapter 35; keep the draft date in your notes because numbering changes.

**Skip:** Skip speech-specific and linguistic-analysis chapters until the project needs them. Treat the draft as a moving text and identify chapters by both title and number.

**Slot:** [05](05_sequences_before_transformers.md) (language-model framing); [14](14_tokenization_from_scratch.md) (tokenization).

**Local selection:** [chapter2](https://web.stanford.edu/~jurafsky/slp3/2.pdf), [chapter3](https://web.stanford.edu/~jurafsky/slp3/3.pdf), [chapter7](https://web.stanford.edu/~jurafsky/slp3/7.pdf), [chapter11](https://web.stanford.edu/~jurafsky/slp3/11.pdf).

<a id="mml"></a>

### Mathematics for Machine Learning

[Official source](https://mml-book.github.io/) · textbook. **Effort:** 10 h.

[Self-contained copy](https://mml-book.github.io/) · folder `courses/deisenroth_mml/`

The compact mathematical sequence links prerequisites across subjects. It is useful when you need to see why linear algebra, differentiation and optimization belong together.

**Take, in order:** Chapters 2–4: linear algebra, analytic geometry and matrix decompositions → Chapter 5: vector calculus → Chapter 6: probability → Chapter 7: continuous optimization. Read only the chapter matching your current foundation gap.

**Skip:** Skip Chapters 9–12’s application sequence until the mathematical sections are usable. This book does not replace the elementary algebra on-ramp if notation itself is still unfamiliar.

**Slot:** [Math foundations 1](00_math_foundations_1_numbers_algebra_functions.md) (Chapter C–D); [Math foundations 2](00_math_foundations_2_linear_algebra.md) (Chapter A–D).

**Local selection:** [book](https://mml-book.github.io/book/mml-book.pdf).

## C.6 Courses in research craft

> **Mental model:** Read research-course prompts with a live project beside them. The output is a better question, plan or critique, not another set of lecture notes.

The CMU 15-300 index was fetched, but its selected handouts redirected to institutional authentication. It is excluded from the open route; MIT MAS.940 is the verified open course-page alternative. This section lists courses only and does not duplicate the research-craft paper shelf.

<a id="cs197"></a>

### Stanford CS197: Computer Science Research

[Official source](https://web.stanford.edu/class/cs197/) · course. **Effort:** 6 h.

The project-centered sequence gives research craft a concrete order of decisions and deliverables. It complements our experiment and portfolio gates without duplicating the research-paper shelf.

**Take, in order:** Research Contributions: Bit Flips → Arguing a Research Project → Vectoring in Research → Evaluation → Writing a Paper & Picking Projects. Use the Reading a Paper and Evaluation Plan assignments as prompts for your existing project.

**Skip:** Skip enrollment logistics and do not imagine that reading the materials supplies the course’s team and mentorship. The public schedule lists later sessions; dates alone do not establish that a recording exists.

**Slot:** [Primer: phd research](00_primer_phd_research.md) (research vocabulary); [PhD research 2](00_phd_research_2_the_craft_of_doctoral_research.md) (project framing).

**Local selection:** [contribution](https://web.stanford.edu/class/cs197/lectures/cs197-02-research-contribution.pdf), [argument](https://web.stanford.edu/class/cs197/lectures/cs197-03-argue.pdf), [evaluation](https://web.stanford.edu/class/cs197/lectures/cs197-06-eval.pdf).

<a id="mit-research"></a>

### MIT MAS.940: Preparation for the Master’s Thesis

[Official source](https://courses.media.mit.edu/2002fall/mas940/) · course. **Effort:** 4 h.

The course organizes research preparation around a proposal and peer critique. That supplies a useful sequence for turning a broad interest into a reviewable plan.

**Take, in order:** Class 2: Types of Theses and “What is the problem?” → Class 3: Proposal Content, Structure and Format → Class 4: How To: Do Research and How To: Peer Review → Classes 5–6: peer critique and reviews. Adapt the annotated-reference and draft-proposal prompts to one current project.

**Skip:** Skip historical departmental deadlines, room details and thesis-administration rules. This recommendation covers the public course page and its prompts; it does not assign the commercial books in the reading list.

**Slot:** [PhD research 1](00_phd_research_1_what_a_phd_is.md) (research lifecycle); [PhD research 4](00_phd_research_4_a_self_directed_phd.md) (self-directed milestones).

## C.7 The map by chapter

> **Mental model:** Read this table from the chapter you are studying toward a source, then return to the same chapter. Several alternatives in a row are choices, not cumulative prerequisites.

The map covers Day 0 and every Part. Each mapped chapter gets its own row; a section label narrows the destination. The manifest carries the one-line purpose and effort for every individual mapping. Hours in separate mappings overlap when they use the same reading, so do not add them into a course-completion estimate. Chapters without a strong pointer are listed after the table rather than assigned a weak recommendation merely for coverage.

| Program part | Chapter or Day 0 course | Outside selection and destination section |
|---|---|---|
| Day 0 | [bash fluency](00_bash_fluency.md) | [missing-semester](#missing-semester): B.7–B.11 |
| Day 0 | [classical ml foundations](00_classical_ml_foundations.md) | [cs229](#cs229): supervised models; [murphy](#murphy): probabilistic baselines; [esl](#esl): model assessment; [islp](#islp): validation and regularization |
| Day 0 | [CS foundations 1](00_cs_foundations_1_complexity_and_data_structures.md) | [cmu-databases](#cmu-databases): Chapter IV; [aspnes](#aspnes): Chapter I; [mcs](#mcs): Chapter I and III |
| Day 0 | [CS foundations 2](00_cs_foundations_2_algorithms.md) | [cs267](#cs267): Chapter D and G; [aspnes](#aspnes): Chapter A; [mcs](#mcs): Chapter A and E |
| I | [foundations ai ml deep learning](00_foundations_ai_ml_deep_learning.md) | [fastai](#fastai): data/model/loss loop |
| Day 0 | [linux mastery](00_linux_mastery.md) | [missing-semester](#missing-semester): L.5–L.8, L.14 |
| Day 0 | [Math foundations 1](00_math_foundations_1_numbers_algebra_functions.md) | [aspnes](#aspnes): Chapter B and E; [mml](#mml): Chapter C–D |
| Day 0 | [Math foundations 2](00_math_foundations_2_linear_algebra.md) | [axler](#axler): Chapter B–C; [strang](#strang): Chapter A–C; [3b1b](#3b1b): Chapter A–B; [mml](#mml): Chapter A–D |
| Day 0 | [Math foundations 3](00_math_foundations_3_calculus_optimization.md) | [boyd](#boyd): Chapter D and F; [mml](#mml): Chapter B–F |
| Day 0 | [Math foundations 4](00_math_foundations_4_probability_statistics_information.md) | [mcs](#mcs): Chapter A–B; [blitzstein](#blitzstein): Chapter A–D; [mackay](#mackay): Chapter E; [murphy](#murphy): Chapter D–F; [mml](#mml): Chapter A–D |
| Day 0 | [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) | [cs231n](#cs231n): §§2–4; [zero-to-hero](#zero-to-hero): §2 Learning; [deep-learning](#deep-learning): §§1–3; [prince](#prince): representation and learning; [bishop](#bishop): optional alternative reference |
| Day 0 | [NN foundations 2](00_nn_foundations_2_architectures.md) | [cs231n](#cs231n): §§1–7; [d2l](#d2l): architectures |
| Day 0 | [NN foundations 3](00_nn_foundations_3_generalization_and_generative_models.md) | [deep-learning](#deep-learning): generalization; [prince](#prince): generalization |
| Day 0 | [PhD research 1](00_phd_research_1_what_a_phd_is.md) | [mit-research](#mit-research): research lifecycle |
| Day 0 | [PhD research 2](00_phd_research_2_the_craft_of_doctoral_research.md) | [cs197](#cs197): project framing |
| Day 0 | [PhD research 3](00_phd_research_3_phd_research_in_ai.md) | [cs197](#cs197): research communication |
| Day 0 | [PhD research 4](00_phd_research_4_a_self_directed_phd.md) | [mit-research](#mit-research): self-directed milestones |
| Day 0 | [Primer: clusters and cloud](00_primer_clusters_and_cloud.md) | [cs267](#cs267): cluster model |
| Day 0 | [Primer: cuda](00_primer_cuda.md) | [gpu-mode](#gpu-mode): kernel ladder |
| Day 0 | [Primer: data tools](00_primer_data_tools.md) | [cmu-databases](#cmu-databases): data workflow |
| Day 0 | [Primer: git](00_primer_git.md) | [missing-semester](#missing-semester): whole primer |
| Day 0 | [Primer: gpu quickstart](00_primer_gpu_quickstart.md) | [gpu-mode](#gpu-mode): first throughput measurement |
| Day 0 | [Primer: linux bash](00_primer_linux_bash.md) | [missing-semester](#missing-semester): §§1–3 |
| Day 0 | [Primer: math](00_primer_math.md) | [strang](#strang): vectors and matrices; [3b1b](#3b1b): vector intuition |
| Day 0 | [Primer: nvidia](00_primer_nvidia.md) | [gpu-mode](#gpu-mode): platform inventory |
| Day 0 | [Primer: phd research](00_primer_phd_research.md) | [cs197](#cs197): research vocabulary |
| Day 0 | [Primer: python](00_primer_python.md) | [cs231n](#cs231n): arrays |
| Day 0 | [Primer: python uv](00_primer_python_uv.md) | [d2l](#d2l): environment boundaries |
| Day 0 | [writing 2 the research paper](00_writing_2_the_research_paper.md) | [cs197](#cs197): paper argument |
| Day 0 | [writing 3 from draft to published](00_writing_3_from_draft_to_published.md) | [cs197](#cs197): peer review |
| I | [01](01_the_big_picture.md) | [mit6s191](#mit6s191): roadmap |
| I | [02](02_math_from_zero.md) | [strang](#strang): matrix notation; [3b1b](#3b1b): dot products and matrices |
| I | [03](03_neural_networks_from_zero.md) | [zero-to-hero](#zero-to-hero): backpropagation; [mit6s191](#mit6s191): network components |
| I | [04](04_coding_from_zero.md) | [missing-semester](#missing-semester): coding workflow; [cs231n](#cs231n): NumPy shapes; [d2l](#d2l): autograd and modules |
| I | [05](05_sequences_before_transformers.md) | [cs224n](#cs224n): embeddings and sequences; [mit6s191](#mit6s191): sequence modeling; [slp](#slp): language-model framing |
| I | [06](06_attention_intuition.md) | [cme295](#cme295): attention; [cs224n](#cs224n): attention; [d2l](#d2l): attention |
| I | [07](07_transformer_architecture.md) | [cme295](#cme295): architecture; [cs224n](#cs224n): encoder and decoder; [d2l](#d2l): Transformer blocks; [prince](#prince): architecture |
| I | [08](08_math_deep_dive.md) | [mml](#mml): matrix derivatives |
| I | [09](09_build_it_yourself.md) | [zero-to-hero](#zero-to-hero): construction checkpoints |
| I | [10](10_training_and_inference.md) | [cme295](#cme295): training and decoding |
| I | [11](11_using_transformers_in_practice.md) | [fastai](#fastai): using pretrained models |
| I | [12](12_after_the_paper.md) | [cme295](#cme295): modern changes; [cs25](#cs25): directions after the paper; [cs324](#cs324): large-model context |
| II | [14](14_tokenization_from_scratch.md) | [zero-to-hero](#zero-to-hero): BPE implementation; [cs336](#cs336): tokenizer implementation; [slp](#slp): tokenization |
| II | [15](15_backprop_by_hand.md) | [cs231n](#cs231n): gradient checking; [zero-to-hero](#zero-to-hero): manual backward |
| II | [16](16_probability_and_information_theory.md) | [cs229](#cs229): maximum likelihood; [blitzstein](#blitzstein): probability chain rule; [mackay](#mackay): entropy and compression |
| II | [17](17_linear_algebra_deeper.md) | [axler](#axler): rank, projections and SVD; [strang](#strang): projections and SVD; [mml](#mml): decompositions |
| II | [18](18_optimization_deep_dive.md) | [cs231n](#cs231n): loss-curve diagnosis; [boyd](#boyd): optimizer comparison; [deep-learning](#deep-learning): optimization |
| II | [19](19_build_a_modern_gpt.md) | [zero-to-hero](#zero-to-hero): GPT lab; [cs336](#cs336): model construction |
| II | [22](22_scaling_and_systems.md) | [cs267](#cs267): 22.9–22.10; [cs336](#cs336): 22.5, 22.9–22.10 |
| II | [23](23_reproducing_the_paper.md) | [cs224n](#cs224n): translation evaluation; [slp](#slp): translation |
| II | [24](24_post_training.md) | [cme295](#cme295): post-training objectives; [cs285](#cs285): RLHF objective; [sutton](#sutton): RLHF framing |
| II | [25](25_efficient_attention_and_ssms.md) | [cs25](#cs25): SSM comparison |
| II | [26](26_beyond_text.md) | [cs231n](#cs231n): vision architectures |
| III | [27](27_linux_and_ssh.md) | [missing-semester](#missing-semester): remote workflow |
| III | [28b](28b_spark_workstation_setup.md) | [missing-semester](#missing-semester): shell and environment configuration |
| III | [28c](28c_spark_command_patterns.md) | [missing-semester](#missing-semester): command patterns |
| III | [31](31_cuda_for_pytorch_users.md) | [gpu-mode](#gpu-mode): 31.1–31.4; [cs267](#cs267): 31.2–31.3; [cs336](#cs336): 31.1–31.3 |
| III | [32](32_profiling_and_optimization.md) | [gpu-mode](#gpu-mode): profiling workflow |
| II | [35](35_reasoning_agents_rag_moe.md) | [cme295](#cme295): retrieval and agents; [slp](#slp): retrieval |
| IV | [36](36_experiments_one_gpu_to_many.md) | [missing-semester](#missing-semester): 36.2–36.4; [cs267](#cs267): 36.7–36.9; [cs336](#cs336): 36.6–36.7 |
| IV | [37](37_capstone_training_runs.md) | [cs336](#cs336): capstone design |
| V | [39](39_data_engineering.md) | [cmu-databases](#cmu-databases): storage and pipeline stages; [cs324](#cs324): data choices; [cs336](#cs336): data pipeline |
| V | [40](40_numerics_and_mixed_precision.md) | [gpu-mode](#gpu-mode): numerical performance |
| V | [41](41_quantization_and_deployment.md) | [cme295](#cme295): quantization overview |
| V | [42](42_evaluation.md) | [cme295](#cme295): evaluation; [cs324](#cs324): evaluation validity; [murphy](#murphy): metric choice; [esl](#esl): model selection; [islp](#islp): resampling |
| V | [43](43_rl_for_post_training.md) | [cme295](#cme295): 43.5–43.8; [cs285](#cs285): 43.1–43.4; [sutton](#sutton): 43.1–43.5 |
| V | [44](44_debugging_training_runs.md) | [cs231n](#cs231n): bug diagnosis; [deep-learning](#deep-learning): debugging strategy |
| V | [45](45_reading_real_code.md) | [zero-to-hero](#zero-to-hero): reading model code |
| VI | [47](47_how_research_works.md) | [cs197](#cs197): research process |
| VI | [48](48_research_taste.md) | [cs25](#cs25): question selection; [cs197](#cs197): research taste |
| VI | [49](49_reproducing_papers.md) | [cs336](#cs336): reproduction scope; [mit-research](#mit-research): reproduction design |
| VI | [50](50_producing_public_work.md) | [cs197](#cs197): public artifact |
| VI | [51](51_contributing_to_open_source.md) | [missing-semester](#missing-semester): contribution workflow |
| VI | [52](52_your_research_project.md) | [cs197](#cs197): proposal and pilot; [mit-research](#mit-research): empirical design |
| VI | [53](53_path_to_a_research_lab.md) | [mit-research](#mit-research): research preparation |
| VI | [54](54_communicating_like_a_researcher.md) | [cs197](#cs197): communication |
| VI | [55](55_safety_alignment_and_responsible_research.md) | [cs324](#cs324): responsible research |
| VII | [58](58_building_evals_from_scratch.md) | [cme295](#cme295): scoring; [islp](#islp): uncertainty estimates |
| VII | [59](59_evaluating_systems.md) | [cs324](#cs324): system evaluation |
| VII | [60](60_testing_ml_code.md) | [missing-semester](#missing-semester): testing workflow |
| VII | [61](61_eval_and_test_infrastructure.md) | [missing-semester](#missing-semester): automation |
| VII | [63](63_evaluating_research_claims.md) | [murphy](#murphy): statistical claims; [esl](#esl): selection effects; [mit-research](#mit-research): claim audit |
| Research umbrella | [64](64_ai_research_as_science.md) | [cs197](#cs197): standards of evidence; [mit-research](#mit-research): evidence |

**No direct outside pointer:** [START HERE](00_START_HERE.md), [cheat sheet](00_cheat_sheet.md), [PhD research 5](00_phd_research_5_citations_and_sources.md), [Primer: c](00_primer_c.md), [Primer: docker compose](00_primer_docker_compose.md), [Primer: graphing](00_primer_graphing.md), [Primer: internet](00_primer_internet.md), [Primer: linux systems](00_primer_linux_systems.md), [writing 1 grammar and style](00_writing_1_grammar_and_style.md), [00b](00b_diagnostic.md), [13](13_exercises_glossary_references.md), [20](20_inside_a_trained_transformer.md), [21](21_the_annotated_paper.md), [27b](27b_networking_for_ml.md), [28](28_dgx_spark_and_nvidia_platform.md), [29](29_nvidia_dev_environment.md), [30](30_containers_and_ngc.md), [33](33_nvidia_ai_frameworks.md), [34](34_brev_cloud_gpus.md), [38](38_study_guide.md), [46](46_huggingface_ecosystem.md), [56](56_running_local_llms.md), [57](57_nemotron.md), [62](62_project_test_and_eval_suite_for_this_repo.md). These include navigation, platform-specific procedures and repository-specific checks. Use their local references; the shelf does not substitute for them.

## C.8 Three worked study plans

> **Mental model:** Attach an outside selection to an existing week and an existing gate. If the gate is not met, extend the week; do not lower the standard or hide the extra workload.

### Math-weak reader: Path D with Track M

Use [Path D and Track M](38_study_guide.md#382-choose-a-path) as the calendar. The following is an interleaving plan, not a promise that a beginner can absorb all the listed material at the published pace. Select the outside task matching the current obstacle. The longer Axler, Boyd and MacKay routes are branches for persistent gaps, not cumulative requirements.

| Study-guide slot | Outside selection | Return artifact and stopping point |
|---|---|---|
| D week 1; M’s opening foundations | 3Blue1Brown’s Vectors, then Span | Draw a basis and express a new vector in it; return to the math primer’s questions. |
| D week 2; M’s linear-algebra work | Strang lectures 1 and 3; add 5–6 only if spaces remain unclear | Explain a matrix product’s dimensions and geometric action without the video. |
| D week 3, before the architecture lab | MML Chapter 5, only the derivative material that blocks Chapter 8 | Translate one chain-rule calculation into the tutorial’s shapes; resume the lab checkpoints. |
| D week 5, with Chapters 15–16 | MacKay Chapters 2–4, selected examples | State the distribution underlying a cross-entropy calculation and identify what the model estimates. |
| D week 6, with Chapters 17–18 | Strang 15–16 and 29; choose Boyd Chapter 9 only for an optimization gap | Explain the projection or optimizer assumption that previously blocked the chapter. |
| M’s final synthesis and D week 7 | Revisit the single source that repaired the largest gap | Reattempt the relevant prerequisite gate and rebuild the corresponding model component without notes. |

A reader whose difficulty is elementary algebra should stay with [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) before opening MML. A reader who calculates correctly but cannot justify statements should substitute Aspnes’s logic and induction selection for an optional video session. These are different diagnoses. The same word “math” should not send everyone through the same extra textbook.

Keep the outside allowance inside the weekly budget. If the probability reader needs several additional sessions, move the dependent derivation week rather than racing through both. The gate is successful reconstruction, not finishing a page range. A slow, documented repair that transfers to the next chapter is more useful than a completed lecture playlist whose notation remains opaque.

### Systems-weak reader: Path B, then Path C

The [build path](38_study_guide.md#path-b-build-and-train-your-own-models-6-weeks) gets a model working; the [NVIDIA path](38_study_guide.md#path-c-work-on-nvidia-hardware-professionally-3-weeks) deepens its operation. Put the shell selection early, because terminal uncertainty can masquerade as a Python or GPU problem. Keep GPU experiments within the existing chapter procedures; reading this shelf does not authorize a new cloud run.

| Study-guide slot | Outside selection | Return artifact and stopping point |
|---|---|---|
| B week 1 | Missing Semester: shell, scripting, Git | Explain and rerun one short pipeline on your own files; pass the Day 0 gate. |
| B week 2 | CS231n Python/NumPy and the relevant training sanity checks | Locate a shape error and show the smallest input that exposes it. |
| B week 5 | CS336 Lecture 5: GPUs, alongside Chapter 22 | Write a memory and compute prediction for the existing lab model. |
| B week 6; C week 1 | Missing Semester: command-line environment, debugging | Explain the launch environment and recover an interrupted workflow using the local Linux drills. |
| C week 2 | GPU MODE lectures 1, 3 and 4 | Name a profiler observation, its suspected cause and a controlled measurement; return to Chapter 31’s kernels. |
| C week 3 | CS267 lectures 6–7, then CS336 Lecture 7 | Draw which process owns which data and where updates synchronize; perform the existing equivalence check. |

The outside systems lectures deepen execution models; they do not supply the current Spark setup. Use [Chapter 28](28_dgx_spark_and_nvidia_platform.md), [Chapter 29](29_nvidia_dev_environment.md) and [Chapter 31](31_cuda_for_pytorch_users.md) for the program’s platform-specific work. In a historical lecture, retain the argument about bytes and synchronization while treating machine specifications and software commands as historical context.

When a profile contradicts the prediction, pause the optimization. Check whether the measured region, warmup and synchronization match the question. A successful return artifact can be an explanation of why the initial experiment was invalid. It does not have to be a speedup. That habit matters more than collecting kernels that happened to be fast on someone else’s hardware.

### Research-track reader: Track R after Path D

Begin with [Chapter 64](64_ai_research_as_science.md), as [Track R](38_study_guide.md#track-r-the-research-track-12-weeks-after-path-d) requires. Choose one live project as the object of every outside exercise. The research courses here are course sequences, while the separate [paper library](../paper/README.md) handles papers and research-craft readings. Do not restart a literature survey every time a course mentions an interesting field.

| Track R slot | Outside selection | Return artifact and stopping point |
|---|---|---|
| Weeks 1–2: scientific framing and Chapter 47 | CS197: Research Contributions, then Arguing a Research Project | A bounded claim, the evidence needed, and a plausible alternative explanation. |
| Weeks 3–4: taste and reproduction | MIT MAS.940 classes 2–3: problem framing and proposal structure | A reproduction plan that separates the original claim from your feasible test. |
| Weeks 5–6: project framing and pilot | CS197 Evaluation; ISLP Chapter 5 only if resampling is the obstacle | A frozen evaluation plan and a pilot that tests the measurement process. |
| Weeks 7–8: main runs and claim audit | CS285 lectures 4–6 only for an RL project; otherwise one CS336 selection matched to the project | A checked estimator or a justified systems choice; no unrelated course work during the main comparison. |
| Weeks 9–10: communication and public work | CS197 Writing a Paper & Picking Projects; revisit its argument lecture | A claim, figure and abstract that agree about scope and limitations. |
| Weeks 11–12: critique, release and standards | MIT MAS.940 peer-review prompts or CS197 Publication & Peer Review | A substantive critique response and a correction plan for the project package. |

The full Chapter 52 project may extend beyond these weeks. Preserve its scope and evidence standards rather than pretending that the course calendar can shorten experiments. CS197’s mentored team structure cannot be reproduced by reading its slides alone. Arrange feedback through your existing study process, and make the request concrete: ask a reader to challenge a claim, inspect a test or locate an unsupported inference.


## C.9 Verify a free PDF and preserve its edition

> **Mental model:** Provenance answers “why trust this source and access route?” A checksum answers “are these the same bytes?” A page count answers a narrower structural question. Keep all three.

Start at the author, university or publisher page. Follow the link that page actually offers. A familiar title on a file-sharing site is insufficient. Some official sites delegate downloads to GitHub releases or Google Drive; preserve that link chain rather than treating the storage host alone as evidence of authorization. The manifest records the official landing page and the final PDF URL separately.

Read the edition statement and the licence line. “Free online” can mean an HTML book or a restricted viewer, as the Blitzstein–Hwang reader demonstrates. The reader explicitly disables downloads, so this shelf keeps the official online route. The Bishop–Bishop companion site embeds an online reader and offers no PDF of the book. These limits are not download errors to work around. The openly supplied alternatives already cover the relevant learning goals.

Check that the title and contents match the intended edition, then run `pdfinfo`. Front matter and covers count as PDF pages even when printed page numbers begin later. Course slides can have several slides per page; their page counts are not comparable with a textbook’s reading load. This shelf records file page counts, and sums them at item level only when all of that item’s selected files are verified.

The downloader imports the existing paper downloader for polite requests, backoff and PDF verification. It preserves valid files, checks recorded SHA-256 values, and reports changed bytes instead of silently accepting another edition. Two title exceptions use the shared verifier’s exact-checksum registration after visual inspection: MIT 6.S191’s graphic title slide and Sutton–Barto’s title on PDF page 3. Their images and inspection notes are in the download evidence. The files are not rewritten to manufacture metadata.

Run from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python paper/download_courses.py --list
OMP_NUM_THREADS=4 .venv/bin/python paper/download_courses.py --only-missing
OMP_NUM_THREADS=4 .venv/bin/python paper/download_courses.py --verify
```

`--list` and `--verify` do not download anything. The default and `--only-missing` fetch missing or invalid files while preserving valid ones. A checksum mismatch asks for an edition review: follow the official link again, inspect the new edition, then deliberately update its manifest record. Do not erase a hash just to make verification pass. PDFs remain local ignored assets; the tracked manifest is the portable inventory.

The following SHA-256 values and PDF page counts are **[run here]**, measured from the downloaded bytes. They establish this snapshot, not the correctness of the books’ claims. Licence notes in the shelf README and manifest remain the authority for the access observations recorded here.

| PDF file | Pages | SHA-256 |
|---|---:|---|
| [gpu-mode.pdf](https://raw.githubusercontent.com/gpu-mode/lectures/77a8df418834e5789c12da23e7d2719e0efabef1/lecture_001/CUDA%20MODE_%20Lecture%201.pdf) | 23 | `76f6f86e5564c782cf1a568e10c3c593b410ba67bda401fa5aca5c683f366a69` |
| [gpu-mode-lecture4.pdf](https://raw.githubusercontent.com/gpu-mode/lectures/77a8df418834e5789c12da23e7d2719e0efabef1/lecture_004/cuda-mode-2024-02-03.pdf) | 27 | `b569bac2f7339c42e719cf789ba3caa8223923e0c9aadf5d8abe97a3d732779d` |
| [cs267.pdf](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture02_memhier_jwd16_4pp.pdf) | 20 | `bcbdcc55a9ae058e57c0ae33aabc44b2929f975bca8b8e82087b9b98ab1ac79a` |
| [cs267-shared.pdf](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture06_sharedmem_jwd16_4pp.pdf) | 8 | `338a50728b56abe224b7ee7866d4196836264c57e124ad39bc3cb05088ea1885` |
| [cs267-distributed.pdf](https://people.eecs.berkeley.edu/~demmel/cs267_Spr16/Lectures/lecture07_distmem_jwd16_4pp.pdf) | 18 | `6869e51ca6fdda9385516ecaacb017cf9a102f5fd0cdb14d2553279a9d9d39fd` |
| [cmu-databases.pdf](https://15445.courses.cs.cmu.edu/fall2024/notes/03-storage1.pdf) | 4 | `89552f15361199cf3523ddbce75eb17579f534bdeedb27fff9fe16582bfa6a30` |
| [cmu-databases-5.pdf](https://15445.courses.cs.cmu.edu/fall2024/notes/05-storage3.pdf) | 5 | `82e13d3e45d862674139e1462d6eea5e25ec25b3e3c3cd0a352c8e3f9d7f99cc` |
| [cmu-databases-11.pdf](https://15445.courses.cs.cmu.edu/fall2024/notes/11-sorting.pdf) | 3 | `66d41ec86c2475e972b0b233b989afd833d06bfefb30ade7e9284a2e57ac321d` |
| [cme295.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture1.pdf) | 135 | `5dc36dcac9399ed71025f2056d65a846a36eb5235b14ca2ede3625a3ecb9e234` |
| [cme295-lecture2.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture2.pdf) | 109 | `63cd3d5855567d9358bb34819eed711afe27e14a5de4ae424c9b1d73cfef7433` |
| [cme295-lecture4.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture4.pdf) | 128 | `7f3a8d20e703ba62f79baca79a75e65d006aee99c79f7549b447a49671610825` |
| [cme295-lecture5.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture5.pdf) | 111 | `8e347d02a83706c92af4e9c122c28faa68534e099f5a467491cb03e37826411d` |
| [cme295-lecture6.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture6.pdf) | 148 | `e60fd83047d73f9d05b9bc1f23f57498849b276ca95b2e02d866260f3ca5b461` |
| [cme295-lecture7.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture7.pdf) | 151 | `2772ba9a870a3b7e3666f47696e9af6794489ce169de4a0f3ea1b91ce13e7234` |
| [cme295-lecture8.pdf](https://cme295.stanford.edu/slides/fall25-cme295-lecture8.pdf) | 170 | `b63b2ea3734e2da370d4b89e840b53aea95c41acc273cdc167b665d2e40c5f6e` |
| [cme295-cheatsheet.pdf](https://raw.githubusercontent.com/afshinea/stanford-cme-295-transformers-large-language-models/c086dee78457511da4a084f25339502bfc4ae899/en/cheatsheet-transformers-large-language-models.pdf) | 6 | `d40144d042a1021c537bca93947e3f599c15964cc5c5e2a0a96ec6935b1a68ce` |
| [cs224n.pdf](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf) | 13 | `0c0b6f9db9755739150387b198f6ead1898fc04e39863aeee9bb2b53fb8626d8` |
| [cs224n-neural-networks.pdf](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes03-neuralnets.pdf) | 18 | `1c29d0561e0051cbb265d064e0dffc16042d88a34bb5717bba8dd003967026ad` |
| [cs229.pdf](https://cs229.stanford.edu/main_notes.pdf) | 278 | `87176d102dbeb431dc61f99f8e13a39b02209a01298eeafccf7ed69f7d69e1f8` |
| [cs285.pdf](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-4.pdf) | 41 | `fa08a12e9f1026b6099fa04afb56738400987f024ff0cc8aa1cf1ae46e38b72f` |
| [cs285-lecture5.pdf](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-5.pdf) | 23 | `193365e0ede9646b9f1fd28387091ac477f6a9f7ca3feb4c5c9d5fed9072f261` |
| [cs285-lecture6.pdf](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-6.pdf) | 33 | `c347d53bb3b99cbe2411a7110525a06f774ceae3eb1771276a4187cc6a5f3bab` |
| [mit6s191.pdf](https://introtodeeplearning.com/slides/6S191_MIT_DeepLearning_L1.pdf) | 108 | `faa99c092d35101faa0a99ba8fd136f5ec92c5e19a46b67b3c0b3baa58890f55` |
| [cs336.pdf](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/main/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf) | 51 | `ff25621de3d3d462a534070a209a8efac1b8410e3da58de08f764e33482bb6ba` |
| [cs336-parallelism.pdf](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/4eff81bee0a853217209e163936b264f03572b66/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf) | 60 | `c1868d601380a62d87cbacb91589114e46e3e88e47577d9308dde1788c9cc09a` |
| [cs336-scaling.pdf](https://raw.githubusercontent.com/stanford-cs336/spring2025-lectures/fb79eb018fa047bf99c4c785dcbbd62fff361e54/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf) | 53 | `89f1e78e7c040a463a2f3a22025bcca9836ca1ecdbee88b398b780835e5bf7ce` |
| [aspnes.pdf](https://www.cs.yale.edu/homes/aspnes/classes/202/notes.pdf) | 451 | `099ff5bec5c925d6083fc568b3974c0cc3be492ed95c9480ae0cfa16382bf49f` |
| [mcs.pdf](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf) | 1048 | `ea4ced500d4a4bae7beb7a72ae9784abb96ed656ad905976f54c828cf6337dc1` |
| [axler.pdf](https://linear.axler.net/LADR4e.pdf) | 404 | `1207d90a1310e79dea2ec3068f853e20b8306928eda122ae13fdfab50f41ea08` |
| [boyd.pdf](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) | 714 | `40d976c83c18cce1900eff8c41bd5ad408c102b813af39d05ff85678ccf8d76e` |
| [mackay.pdf](https://www.inference.org.uk/itprnn/book.pdf) | 640 | `868adc5f0ef6630366b122d88d691acfbe8339978b4ec3f38fca5e231f135791` |
| [d2l.pdf](https://d2l.ai/d2l-en.pdf) | 1151 | `b3129f44c4a26b534176bb0f83d85e1ed26a6cdf93ebebacb20104eab2d6bc00` |
| [prince.pdf](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf) | 541 | `f8237d393163900fa8e43210e680a3f987b45ccac7750b372e156fae3df0bf32` |
| [murphy.pdf](https://github.com/probml/pml-book/releases/latest/download/book1.pdf) | 860 | `89749245bc8065d7575f990815c621a091de3facca1585168fc0369542742dcf` |
| [esl.pdf](https://drive.google.com/uc?export=download&id=1--Wo5Hcl2y_v3DL-tGgcJHRPdtjiVYjS) | 764 | `8d098d65cf53925ba0fc13a52a2790d48a32433223cbd876d0a527cd1afe2e0f` |
| [islp.pdf](https://drive.google.com/uc?export=download&id=1ajFkHO6zjrdGNqhqW1jKBZdiNGh_8YQ1) | 613 | `278d3bdd49a8a480c2ff8e03245822caad8a3a48e81afd6d039c52c8fc13ad60` |
| [sutton.pdf](https://incompleteideas.net/book/RLbook2020.pdf) | 548 | `2dd0d71d9ee883fbeb99f9b888c65ac3255fae2512203d11b18e838befffe9a6` |
| [slp.pdf](https://web.stanford.edu/~jurafsky/slp3/2.pdf) | 36 | `f50f7fb905c01813c6b3bf688418dc60a2be8d904de604f298e43b9e27cbe931` |
| [slp-chapter3.pdf](https://web.stanford.edu/~jurafsky/slp3/3.pdf) | 26 | `4c49ef5fd5ee99cd4e01d8c755662756daf701bbe3db4da5abf693a64485e60f` |
| [slp-chapter7.pdf](https://web.stanford.edu/~jurafsky/slp3/7.pdf) | 34 | `da163c809e49c3dc1ac5acd6447cb76ef9ff1a75b52617656ce509812a8e6b6b` |
| [slp-chapter11.pdf](https://web.stanford.edu/~jurafsky/slp3/11.pdf) | 25 | `c7d23a1ebda397cfe1135195b686d6c81a2cdae9c9c9e623487c715befbd7054` |
| [mml.pdf](https://mml-book.github.io/book/mml-book.pdf) | 417 | `3f87b70c64a35d30ec4e565b4d5cfd18fe913002d3b3bed44691c7d0838911bc` |
| [cs197.pdf](https://web.stanford.edu/class/cs197/lectures/cs197-02-research-contribution.pdf) | 52 | `2ad7fa862450322b51bca9d8868f31ca7a229e2acd1901189cc07e5be3b52769` |
| [cs197-argument.pdf](https://web.stanford.edu/class/cs197/lectures/cs197-03-argue.pdf) | 35 | `c1e2b21e5add9ac0d4c7eb1c604ad87cee66d5af5381cbe7bd22c245cfa1fc46` |
| [cs197-evaluation.pdf](https://web.stanford.edu/class/cs197/lectures/cs197-06-eval.pdf) | 31 | `a0c684f44c215167d7bfd3f25c3d0c0b7b85a3bd02b7c00a78f9433915617af5` |

Downloader verification receipt **[run here]**:

```text
SUMMARY fetched=0 verified=45 html-only=12 failed=0
Counts: fetched/verified/failed are PDF files; html-only is resource entries.
```

### 🔬 Do: predict the value of an outside lecture

Create your receipt directory with `.venv/bin/python -c "from pathlib import Path; Path('work/courses').mkdir(parents=True, exist_ok=True)"`; keep the answers and rubric below there. Pick one lecture mapped to a chapter you have already completed. Before opening it, write a prediction: what specific distinction, derivation or diagnostic will it add? Write an answer to the corresponding chapter question now, and choose a nearby transfer question whose answer you have not rehearsed. Define the scoring rubric before reading: correct conclusion, valid assumptions, and a justification that connects them.

Your **metric** is the change in those rubric items between the initial answer and a closed-book answer after the lecture. Also record elapsed study time and whether the return artifact passes the chapter’s existing check. Do not invent a universal numerical learning score; show the actual rubric decisions and retain both answers so another reader can inspect them.

Your **variance source** is question difficulty, prior exposure, attention and grading judgment. A single before/after comparison cannot separate the lecture’s effect from practice on the question. On a later visit, try a second matched question and delay the recall test. Report the individual results rather than manufacturing a confidence interval from one reading session. If someone else scores the answers, preserve disagreements instead of averaging them away without discussion.

Your **falsifier** is written before reading: the lecture fails to supply the predicted distinction, the new explanation does not transfer, or the original chapter was sufficient once you attempted the problem carefully. Any of these should change your next source choice. “The lecturer was clear” can be true while the prediction about usefulness is false. Score the prediction against the original wording, not a revised story about what you meant.

### 📓 Act: keep a return receipt

Save a short receipt in `work/courses/log.md`: chapter, source URL and edition, named selection, prediction, initial answer, later answer, rubric decisions, elapsed time, uncertainty and next action. Add one sentence about what you skipped and why, plus an open question linked to the chapter you will revisit. Ask for a critique of the transferred explanation through your normal feedback process. Record whether the critique changed the explanation, the experiment or your confidence.

Keep this receipt separate from the shelf’s download and test evidence. A checksum establishes which bytes you read; it does not establish what you learned. A course badge establishes a different fact again. Your record should let a future reader distinguish source provenance, exposure, reconstruction and application without treating one as a substitute for another.

### FAQ

| Question | Answer |
|---|---|
| Must I finish these courses? | No. Finish the selected task and return to the program’s gate. |
| Which linear algebra source comes first? | Use the primer and foundations course first; choose 3Blue1Brown for a picture, Strang for worked development, Axler for proof depth. |
| Aspnes or Mathematics for Computer Science? | Choose one proof spine. Switch only after identifying a specific mismatch. |
| Can I use only videos? | Use them to support reconstruction; the program still requires code, derivations and checks. |
| What if my budget is already full? | Replace an optional activity or lengthen the calendar. Outside work is real work. |
| Are the hour estimates video runtimes? | No. They are planning allowances for the selected reading, pauses and transfer exercises. |
| Does every listed book have a local PDF? | No. HTML-only resources and explicitly documented access exceptions stay online. |
| Why retain Bishop–Bishop? | To answer the access question honestly and direct you to a verified free alternative. |
| Why no Blitzstein–Hwang PDF? | The official linked reader disallows downloading; use that reader and the Stat 110 lectures. |
| May I redistribute the shelf’s PDFs? | Check each licence and its exceptions. Free access alone is not redistribution permission. |
| Why are some course editions old? | A stable, accessible archive can teach durable ideas; current hardware and APIs need current local documentation. |
| Does a checksum prove a PDF is legitimate? | No. Establish the official source first; the checksum then identifies those bytes. |
| Should I follow an outside installation command? | Treat it as a separate environment decision. It is not part of this shelf’s reading task. |
| Which source prepares me for research? | Use CS197 or MIT MAS.940 on an actual project and seek critique; slides cannot supply mentorship. |
| What happens when a URL changes? | Revisit the official source, verify the offered edition and review any checksum change before updating the manifest. |

### ✅ Check yourself

1. What should you write before selecting a source? *The chapter, the specific obstacle and the task that will demonstrate progress.*
2. Why choose one source per chapter visit? *It bounds the work and makes it easier to assess which explanation helped.*
3. Is the 20 % rule an experimentally established optimum? *No; it is a planning policy that protects the main path.*
4. When is a longer detour justified? *A repeated prerequisite failure or a project need that requires deeper assumptions and methods.*
5. What does `pdfinfo` establish? *That the file is parsable as a PDF and has pages and usable metadata or title evidence; it does not establish permission.*
6. What does a changed SHA-256 mean? *The bytes differ. Investigate the edition and source before accepting the change.*
7. Why can an excellent lecture fail your prediction? *It may not resolve the particular obstacle or transfer to the task you specified.*
8. What completes an outside visit? *A checked return artifact, a scored prediction and a decision about the next program step.*

## Sources

Access date for every link below: 2026-12-08. The evidence file is `runs/review_20261208/aud-git-misc/courses_sources_checked.md`; it lists each URL, the claim and the supporting phrase.

**Primary sources**

The entries in C.2–C.6 are the primary sources: each “Official source” link is the course’s or book’s own page. Each landing page was opened on the access date except where noted below; direct PDF links and “Additional provenance” links were checked only for a live response. The numbered items are the pages behind statements this lesson makes beyond a title and a link.

1. D2L authors, [Dive into Deep Learning](https://d2l.ai/): “Version 2026.12.02”; second edition by Alexander J. Smola; first edition by Zhang, Lipton, Li and Smola (Cambridge University Press, 2023). Used in the [D2L entry](#d2l).
2. Bishop and Bishop, [Deep Learning: Foundations and Concepts](https://www.bishopbook.com/): “A free-to-use online version is available below”; solutions for chapters 2 to 10. Used in the [Bishop entry](#bishop) and C.9.
3. Jurafsky and Martin, [Speech and Language Processing, 3rd-edition draft](https://web.stanford.edu/~jurafsky/slp3/): “August 19, 2026 release”; chapter 7 “Transformers and Pretraining”, chapter 11 “Information Retrieval and RAG”. Used in the [SLP entry](#slp).
4. Stanford, [CS224N schedule](https://web.stanford.edu/class/cs224n/), Winter 2026: rows “Word Vectors”, “Language Models and RNNs”, “Transformers”. Used in the [CS224n entry](#cs224n).
5. MIT, [6.S191](https://introtodeeplearning.com/): Lecture 1 “Intro to Deep Learning”, Lecture 2 “Deep Sequence Modeling”; the page now announces the January 2027 edition. Used in the [6.S191 entry](#mit6s191).
6. Goodfellow, Bengio and Courville, [Deep Learning](https://www.deeplearningbook.org/), MIT Press, 2016: “our contract with MIT Press forbids distribution of too easily copied electronic formats”. Used in the [Deep Learning entry](#deep-learning).
7. Boyd and Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press: the publisher “kindly agreed to allow us to keep the book available on the web”. Used in the [Boyd entry](#boyd).
8. MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/book.html), Cambridge University Press, 2003: “You are welcome to view the book on-screen.” Used in the [MacKay entry](#mackay).
9. Axler, [Linear Algebra Done Right](https://linear.axler.net/), fourth edition, Open Access, Creative Commons BY-NC. The page dates its current PDF 26 November 2026, later than the local snapshot, so expect a checksum review (C.9). Used in the [Axler entry](#axler).
10. Stanford, [CS25: Transformers United V6](https://web.stanford.edu/class/cs25/): April 2 “Overview of Transformers”; April 16 “On the Tradeoffs of State Space Models and Transformers”, Albert Gu. Used in the [CS25 entry](#cs25).
11. Stanford, [CS324 lecture notes (Winter 2022)](https://stanford-cs324.github.io/winter2022/lectures/): fourteen notes from Introduction to Environmental impact; none is titled Evaluation. Used in the [CS324 entry](#cs324).

**Secondary sources to expand with**

- The [manifest](../paper/README.md) records authors, edition and source URL for every entry; start an expansion there.
- Each mirrored folder’s `MAP.md` (for example [Missing Semester](https://missing.csail.mit.edu/)) maps source sections to chapters of this program.

**Unverified claims**

- The [Stat 110 site](https://stat110.hsites.harvard.edu/) answered automated requests with HTTP 403 on the access date. A search-engine result still describes a free online second edition at probabilitybook.net; the page itself was not opened.
- The Bishop–Bishop embedded reader was not opened, so its coverage of the full text is not confirmed.
- The download restriction on the Blitzstein–Hwang Google Drive reader, CS25 recording availability, and the CMU 15-300 authentication redirect described in C.6 were not rechecked on the access date.
- Chapter and section titles for Aspnes, *Mathematics for Computer Science*, Axler, Boyd, MacKay, Murphy, ESL, ISLP, Prince and Sutton–Barto come from the PDFs, which this checkout does not hold; only the landing pages were opened.

Next: [Start here →](00_START_HERE.md)
