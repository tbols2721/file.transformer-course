# Start here: the Transformer, from zero

This is a complete program on "Attention Is All You Need" (Vaswani et al., 2017): from "what is a vector?" to building and training Transformers yourself on an NVIDIA DGX Spark, and on to doing and communicating research. Every number in the text was computed by code you can rerun, and every chapter ends with questions that tell you whether you understood it. You will type the code yourself; the goal is to be able to rebuild everything from a blank terminal.

**Start in three steps.**

1. **Set up.** Install the environment with the [README's quick start](../README.md#quick-start).
2. **Take the [entry diagnostic](00b_diagnostic.md)** (60–90 minutes, one sitting, closed book): four parts of ten items, one point per item. The parts are math by hand, code from a blank terminal, Linux and the GPU, and reading research. `OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py day0/diagnostic` opens it in the terminal. Write your four part scores in `work/diagnostic/YYYY-MM-DD/scores.md`, with the date of the sitting. Its scoring table turns them into the path to start on.
3. **Pick one of [the four paths](#the-four-paths) and open its first chapter.** Paths B and D first need four primers, about 6 hours: [Linux/bash](00_primer_linux_bash.md) → [Python/uv](00_primer_python_uv.md) → [Git](00_primer_git.md) → [GPU](00_primer_gpu_quickstart.md). Then work one section at a time: read, run, change one thing, explain it back, check yourself. Keep a research log from day one ([Chapter 1](01_the_big_picture.md) starts it; [MENTOR.md](../MENTOR.md) is the feedback loop). The [study guide, Chapter 38](38_study_guide.md), has each path week by week with gates.

That is the whole entry. The rest of this page is a map and a set of shelves. Nobody reads it front to back. Return here when a path, a chapter or the diagnostic sends you to something, or when you need to find something.

**Work in the terminal:** `OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py day0/primer_linux_bash` opens a lesson with reading, runs, notes and checks; use `lesson.py list` to see the lesson IDs.

**🧭 Mental model**

```
 Day 0 (primers, courses, textbooks)
   └─► Part I paper ─► II deeper ─► III machine ─► IV experiments + capstone ─┬─► V engineering depth
                                                                              └─► Becoming a researcher: 64 ─► VI craft ⇄ VII evals and testing
 inside every chapter: 🧠 predict ─► 🔬 experiment ─► 🛠 artefact ─► 🗣 explain ─► 📓 log + critique
```

- **The model:** a prerequisite graph of chapters, walked along one of four paths, with the same five-step research loop inside every chapter.
- **Misconception it replaces:** "start at Chapter 1 and read to the end." Start where the diagnostic puts you and follow a path.
- **Prove it** (the program's size) **[run here]**: `ls tutorial/*.md | wc -l` printed `151` on 2026-12-08; the number grows as lessons are added.

**Before you start.** Install the environment with the [README's quick start](../README.md#quick-start) (do not duplicate it here). How to run the tests, on a laptop or on the Spark under the GPU lock, is the contract in [`code/README.md`](../code/README.md); the root [`pytest.ini`](../pytest.ini) (strict markers) and [`Makefile`](../Makefile) run the repository's own suite with `OMP_NUM_THREADS=4 make test eval-smoke` ([Chapter 62](62_project_test_and_eval_suite_for_this_repo.md)). Keep the [cheat sheet](00_cheat_sheet.md) open beside your terminal.

**Where your work goes.** Your work → `work/chapters/chNN/` (one directory per chapter, indexed in `work/chapters/README.md` (local/historical artifact omitted)); author evidence → `runs/research/reference/chNN/` (index (local/historical artifact omitted)) and the chapter's `runs/NN/` receipts. Historical `mine/`, `my-` and `repeat0N` exceptions are documented in the portfolio index. Compare with the reference; never overwrite it. A chapter's "done when" check tests your directory, not the author's.

## Day 0

Day 0 is the shelf of primers, courses and textbooks that the paths and chapters draw on. Each shelf below is folded. Open one when your path, a chapter or the diagnostic sends you there. Only the four primers in the next line are required, and only for paths B and D.

**Required before Chapter 0 for paths B and D:** [Linux/bash](00_primer_linux_bash.md) → [Python/uv](00_primer_python_uv.md) → [Git](00_primer_git.md) → [GPU](00_primer_gpu_quickstart.md) (≈6 h); the rest are reference — open them when a chapter needs them. Each of the four ends with a Next link to the following one.

**Self-test:** [the entry diagnostic](00b_diagnostic.md), now and every three months.

<details>
<summary><b>Primers</b></summary>

**Primers** (90 minutes each; skip any whose ✅ Check yourself you can already answer):
[Linux and bash](00_primer_linux_bash.md) · [Python, uv and virtual environments](00_primer_python_uv.md) · [Git](00_primer_git.md) · [Docker and Compose](00_primer_docker_compose.md) · [your GPU in 90 minutes](00_primer_gpu_quickstart.md) · [math](00_primer_math.md) · [graphing](00_primer_graphing.md) · [Python](00_primer_python.md) · [C](00_primer_c.md) · [CUDA](00_primer_cuda.md) · [the NVIDIA ecosystem](00_primer_nvidia.md) · [the internet for an ML engineer](00_primer_internet.md) · [Linux systems programming](00_primer_linux_systems.md) · [data tools](00_primer_data_tools.md) · [clusters and cloud](00_primer_clusters_and_cloud.md) · [the whole-program reference (cheat sheet)](00_cheat_sheet.md)

</details>

<details>
<summary><b>Skill courses</b></summary>

**Courses** (weeks, with drill ladders): [Bash fluency](00_bash_fluency.md) · [Linux mastery](00_linux_mastery.md) · [Git and GitHub for research](00_git_and_github_for_research.md) (3 weeks: audit and repair history, recover experiments, the `gh` CLI, CI, publish reproducible evidence) · [CS foundations 1: complexity and data structures](00_cs_foundations_1_complexity_and_data_structures.md) · [CS foundations 2: algorithms](00_cs_foundations_2_algorithms.md) · [Classical machine learning](00_classical_ml_foundations.md)

</details>

<details>
<summary><b>Mathematics</b></summary>

**Math textbook** (Math Foundations, four parts): [1 Numbers, algebra and functions](00_math_foundations_1_numbers_algebra_functions.md) · [2 Linear algebra](00_math_foundations_2_linear_algebra.md) · [3 Calculus and optimization](00_math_foundations_3_calculus_optimization.md) · [4 Probability, statistics and information](00_math_foundations_4_probability_statistics_information.md)

**Slow entry to smooth learning:** [Math 3A: From a change to a gradient](00_math_foundations_3a_change_to_gradient.md) builds rates, limits, partials and one loss step without assuming calculus.

**One idea at a time, in Python:** [Math 1B: Prime numbers](00_math_foundations_1b_prime_numbers.md) · [Math 1C: Graphing](00_math_foundations_1c_graphing.md) · [Math 1D: Exponents, roots and logarithms](00_math_foundations_1d_exponents_and_logarithms.md) · [Math 1E: Reading math notation](00_math_foundations_1e_reading_math_notation.md) · [Math 1F: Sigma and Pi](00_math_foundations_1f_sigma_pi.md) · [Math 2A: From a list of numbers to matrix multiplication](00_math_foundations_2a_lists_to_matrix_multiplication.md) · [Math 4A: From a chance to cross-entropy](00_math_foundations_4a_chance_to_cross_entropy.md) · [Math 4B: Statistics for experiments](00_math_foundations_4b_statistics_for_experiments.md) · [Read, trace and debug a Python program](00_primer_python_tracing.md). Each lesson teaches every step, the questions to ask yourself and how to say the idea aloud, then rebuilds it in Python. Each has a [companion notebook](../notebooks/README.md).

**Teaching depth:** [Arithmetic one idea at a time](00_math_foundations_1a_arithmetic.md) expands Math 1's opening into small learning steps. [Whole-course contract](../TEACHING_DEPTH.md) maps future CS, NN and Transformer editing; follow your current learning gaps.

**Optional offline companions:** [Change Lab](../interactive/change-lab/change-lab.html) explores change and slope alongside Math 3A; [Circle Lab](../interactive/circle-lab/circle-lab.html) connects radius, circumference, area and rotation; [Recursion Lab](../interactive/recursion-lab/recursion-lab.html) traces base cases, call frames, loops and memoization. Open the chosen HTML from your checkout in a browser, or use GitHub's **Download raw file** and open the saved file. Each needs JavaScript but no server or installation. Page state and predictions are temporary, are not saved to learner files and do not award completion credit. Follow your lesson's existing completion checks. [Opening instructions and lab guides](../README.md#explore-with-the-offline-labs).

</details>

<details>
<summary><b>Neural networks and the Transformer, one idea at a time</b></summary>

**First weighted vote:** [NN1A: One prediction and one update](00_nn_foundations_1a_prediction_and_update.md) — small steps before the NN1 opening or Chapter 3 activation tour.

**Neural networks course** (three parts; read after Chapter 4, before Chapter 15): [1 From the neuron to deep MLPs](00_nn_foundations_1_from_neuron_to_deep_mlp.md) · [2 Architectures](00_nn_foundations_2_architectures.md) · [3 Generalization and generative models](00_nn_foundations_3_generalization_and_generative_models.md)

**Training a language model, one idea at a time:** [NN 4A: Pre-training a language model](00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) — tokens, shifted targets, a bigram table, ln V, cross-entropy, the five-line training step, train and validation curves, perplexity and sampling, from a ten-character text; the slow bridge into Chapter 19. [NN 4B: Post-training and RLHF](00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md) — the chat template, the masked fine-tuning loss, Bradley–Terry and a reward model, the policy gradient with a baseline, the KL penalty, PPO's clip, DPO and reward hacking, on three- and four-answer toys computed by hand; the slow bridge into Chapters 24 and 43.

**The Transformer, line by line** (eleven parts, 50 to 65 hours by the parts' own estimates; read beside Chapters 6–10 and 15, or straight through after [Chapter 4](04_coding_from_zero.md)): every line of [`code/transformer.py`](../code/transformer.py), of the reverse-task training script and of the NumPy backward pass, one or two lines at a time, each read aloud, given its shapes, computed by hand on a 464-parameter model and checked against the code. A test proves the parts quote all 427 lines of the model and all 118 of the training script. [0 The map and how to read](00_transformer_line_by_line_0_map_and_how_to_read.md) · [1 Configuration, embeddings and positions](00_transformer_line_by_line_1_config_embeddings_positions.md) · [2 Attention and masks](00_transformer_line_by_line_2_attention_and_masks.md) · [3 Multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md) · [4 Feed-forward, residual, normalisation and the encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) · [5 The decoder and the full model](00_transformer_line_by_line_5_decoder_and_full_model.md) · [6 The loss, the learning-rate schedule and one training step](00_transformer_line_by_line_6_loss_schedule_training_step.md) · [7 Greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) · [8 The backward pass, part 1](00_transformer_line_by_line_8_backward_pass_part_1.md) · [9 The backward pass, part 2](00_transformer_line_by_line_9_backward_pass_part_2.md) · [10 The whole model by hand](00_transformer_line_by_line_10_whole_model_by_hand.md)

</details>

<details>
<summary><b>Research and writing</b></summary>

**PhD research** (primer + five-part course; read the primer after [Chapter 47](47_how_research_works.md)): [Day 0 primer: What a PhD is, in 90 minutes](00_primer_phd_research.md) (vocabulary, lifecycle, a real AI thesis read in 60 minutes) → [1 What a PhD is](00_phd_research_1_what_a_phd_is.md) (people, milestones, funding, applications, cost) → [2 The craft of doctoral research](00_phd_research_2_the_craft_of_doctoral_research.md) (problem finding, a topic/link map of the dated 157-explainer snapshot, proposals, notebooks, advisor meetings, authorship (CRediT), misconduct and IRB definitions, the dissertation) → [3 PhD research in AI](00_phd_research_3_phd_research_in_ai.md) (conference cycle, OpenReview, a worked NeurIPS-form review, reproducibility, compute, industry vs academia, do you need a PhD) → [4 A self-directed PhD](00_phd_research_4_a_self_directed_phd.md) (a gated 24–36-month program) → [5 Citations and sources at the doctoral level](00_phd_research_5_citations_and_sources.md) (trace a claim to its primary source, pin identifiers and versions, catch retractions, read with the citation graph, keep a regenerable bibliography; after Part 4, before [Chapter 64](64_ai_research_as_science.md))

**Writing course** (three parts; Part 1 early, before [Chapter 50](50_producing_public_work.md); Parts 2–3 before Chapters 50 and 54, alongside PhD research 3): [1 Grammar and style](00_writing_1_grammar_and_style.md) (sentences, grammar, quantitative prose, editing, sixty drills; 12–16 h) → [2 The research paper](00_writing_2_the_research_paper.md) (structure and every section, written as a real small paper from the capstone screens) → [3 From draft to published](00_writing_3_from_draft_to_published.md) (revision, figures and tables, LaTeX, submission, review response, thesis)

</details>

<details>
<summary><b>Outside courses and books</b></summary>

**Outside courses and books:** [the curated shelf and guide](00_outside_courses_and_books.md) — one chapter, one source: take/skip guidance, chapter mappings, three worked study plans, and 45 selected official PDFs on the [courses-and-books shelf](../paper/README.md).

**Courses (self-contained mirrors and study companions; 34 integrated folders)** — offline copies of outside courses and open textbooks under `courses/<slug>/`, each with a README (sources and licence), a MAP to this program and done-when gates; open one when the guide above sends you there:

- [The Missing Semester of Your CS Education (MIT; 2020 and 2026 editions)](https://missing.csail.mit.edu/) — shell, tools, data wrangling, Git, debugging; lecture notes, exercises with worked local solutions, drills; interleave with Bash fluency and Linux mastery
- [UCI Python: Pattis](https://www.ics.uci.edu/~pattis/) — notes mirrored (private study); available quizzes solved, ICS 32 via Thornton, with the ICS 31 lecture gap and GUI verification limits recorded; beside the Python primer and Chapter 4; [MAP](https://www.ics.uci.edu/~pattis/)
- [UCI Python: Thornton](https://www.ics.uci.edu/~thornton/) — notes mirrored (private study); available quizzes solved with source gaps and GUI verification limits recorded; ICS32/33 and accelerated H32; [MAP](https://www.ics.uci.edu/~thornton/)
- [UC Berkeley CS 61A (Fall 2026, published-to-date)](https://cs61a.org/) — Python execution, recursion, data abstraction and projects; both textbook editions; [MAP](https://cs61a.org/)
- [GPU MODE](https://github.com/gpu-mode) — CUDA and GPU-programming lectures, slides and kernels; beside Chapters 31–33 and Path C
- [Berkeley CS267 (Spring 2025)](https://sites.google.com/lbl.gov/cs267-spr2026/) — parallel computing; beside §22.9, §31.3, Chapter 36 and Path C
- [Stanford CME 295](https://cme295.stanford.edu/) — Transformers and large language models; Path B weeks 3 and 5, Path D week 7
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/) — NLP with deep learning; Path B weeks 2–4, Path D week 7
- [Stanford CS231n](https://cs231n.stanford.edu/) — deep learning for computer vision; Path B weeks 2 and 4, Path D week 8
- [Stanford CS25](https://web.stanford.edu/class/cs25/) — Transformers United seminar talks; Path D week 7, Track R weeks 1–2 and 9
- [Neural Networks: Zero to Hero (Karpathy)](https://github.com/karpathy/nn-zero-to-hero) — build networks from scratch; beside Chapters 3, 14, 15, 19 and 45
- [Karpathy Zero to Hero: per-lecture guides and checked code](https://karpathy.ai/) — original companions beside Chapters 3, 9, 14 and 19; LLM talks have independent labs, CS231n candidate outlines retain attribution limits; 25 locally generated, unreviewed ASR transcripts are private study copies
- [Karpathy repositories as courses](https://github.com/karpathy) — minGPT and llm.c CPU labs, nanochat code companion and unverified GPU plans; LLM101n, arxiv-sanity-lite and ConvNetJS are index-only
- [Stanford CS229](https://cs229.stanford.edu/) — machine learning; Track M weeks 1–4, Path B weeks 2 and 4
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) — deep reinforcement learning; Track R weeks 1–2, 4–6 and 8
- [Practical Deep Learning for Coders (fast.ai)](https://course.fast.ai/) — top-down practical deep learning; Path B weeks 2–6
- [MIT 6.S191](https://introtodeeplearning.com/) — introduction to deep learning and its labs; Path B weeks 2–6 (defer its RL lecture until Chapter 43)
- [Stanford CS336](https://stanford-cs336.github.io/) — language modeling from scratch; Path B week 5, Path D weeks 9–11, Track R
- Notes on Discrete Mathematics (Aspnes, Yale CPSC 202) (external course copy omitted) — discrete mathematics and proofs; Track M weeks 1–2, Track R weeks 9–12
- [Mathematics for Computer Science (Lehman, Leighton, Meyer)](https://ocw.mit.edu/) — proofs, discrete math, probability; Track M weeks 1–2 and 7–8, Track R weeks 9–12
- [Linear Algebra Done Right (Axler, 4th ed.)](https://linear.axler.net/) — proof-based linear algebra; Track M weeks 3–4, before Chapter 17
- [Convex Optimization (Boyd and Vandenberghe)](https://web.stanford.edu/~boyd/cvxbook/) — convex sets, duality, algorithms; Track M weeks 5–6, Path B week 4
- [Introduction to Probability / Stat 110 (Blitzstein and Hwang)](https://probabilitybook.net/) — probability; Track M weeks 7–8, before Chapter 16
- [Information Theory, Inference, and Learning Algorithms (MacKay)](https://www.inference.org.uk/mackay/itila/) — information theory and inference; Track M week 8, beside Chapter 16
- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — the classic deep-learning textbook; Track M, Path B weeks 2–4
- [Dive into Deep Learning (PyTorch edition)](https://d2l.ai/) — runnable deep-learning textbook; Track M, Path B weeks 2–4, Path D week 8
- Understanding Deep Learning (Prince) (external course copy omitted) — modern deep-learning textbook; Path B weeks 2–4, Track R weeks 1–2
- [Probabilistic Machine Learning: An Introduction (Murphy)](https://probml.github.io/pml-book/) — probabilistic ML; Track M weeks 7–8, Path B weeks 2–4, Track R week 2
- [The Elements of Statistical Learning (Hastie, Tibshirani, Friedman)](https://hastie.su.domains/ElemStatLearn/) — statistical learning; Path B weeks 2–4, Track R week 2
- [An Introduction to Statistical Learning with Python (ISLP)](https://www.statlearning.com/) — applied statistical learning in Python; Path B weeks 2–4, Track R week 2
- [Reinforcement Learning: An Introduction (Sutton and Barto, 2nd ed.)](http://incompleteideas.net/book/the-book-2nd.html) — RL foundations; before Track R week 8 and Chapter 43
- Deep Learning: Foundations and Concepts (Bishop and Bishop) (external course copy omitted) — deep-learning foundations; Path B weeks 2–4, Track R weeks 1–2
- [Speech and Language Processing (Jurafsky and Martin, 3rd-ed. draft)](https://web.stanford.edu/~jurafsky/slp3/) — NLP foundations; Path B weeks 1–3, Path D week 5
- [Mathematics for Machine Learning (Deisenroth, Faisal, Ong)](https://mml-book.github.io/) — the math of ML; Track M weeks 3–8, Path B before week 4

</details>

<details>
<summary><b>Off the research path</b></summary>

These teach building and shipping applications and tools. They are on none of the four paths.

**Git, AWS and Terraform for teams** (six Day 0 courses, in this order; everything runs offline — Git in scratch repositories, AWS against the moto mock, Amazon Bedrock against a stub client, Terraform with local providers — so nothing costs money or touches an account): [Git from the inside out, then Git for teams and enterprises](00_git_for_teams_and_enterprises.md) · [AWS from zero](00_aws_from_zero.md) · [Terraform from zero](00_terraform_from_zero.md) · [AWS + Terraform + Git together, with Amazon Bedrock applications](00_aws_terraform_git_enterprise.md) · [Amazon Bedrock from zero](00_bedrock_from_zero.md) · [Build and ship an AI application on AWS, one piece at a time](00_aws_applications_from_zero.md). Each cites official documentation opened on 2026-12-08 and lists what stayed unverified.

**Speech-to-text on the Spark** (Day 0 course, 6–8 h; after the NVIDIA chapters or any time you want a lecture transcribed): [From a YouTube URL to a timestamped transcript with Whisper](00_speech_to_text_on_spark.md) — audio from first principles, ffmpeg and yt-dlp properly, ASR theory, the Spark setup, a resumable batch script, search and summarisation over the result. It produced the 25 Karpathy lecture transcripts in `courses/karpathy/`.

</details>

## The four paths

Week-by-week tables, hours and gates: [Chapter 38 §38.2](38_study_guide.md#382-choose-a-path). All paths begin with the Day 0 primers you need.

**A. Understand the paper** (2 weeks full time) — [0](00_foundations_ai_ml_deep_learning.md) · [1](01_the_big_picture.md) · [2](02_math_from_zero.md) · [3](03_neural_networks_from_zero.md) · [4](04_coding_from_zero.md) · [5](05_sequences_before_transformers.md) · [6](06_attention_intuition.md) · [7](07_transformer_architecture.md) · [8](08_math_deep_dive.md) · [9](09_build_it_yourself.md) · [10](10_training_and_inference.md) · [12](12_after_the_paper.md) · [21](21_the_annotated_paper.md)

**B. Build and train your own models** (6 weeks) — [0](00_foundations_ai_ml_deep_learning.md) · [1](01_the_big_picture.md) · [2](02_math_from_zero.md) · [3](03_neural_networks_from_zero.md) · [4](04_coding_from_zero.md) · [NN 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) · [5](05_sequences_before_transformers.md)–[9](09_build_it_yourself.md) · [10](10_training_and_inference.md) · [12](12_after_the_paper.md) · [15](15_backprop_by_hand.md) · [18](18_optimization_deep_dive.md) · [14](14_tokenization_from_scratch.md) · [19](19_build_a_modern_gpt.md) · [22](22_scaling_and_systems.md) · [27](27_linux_and_ssh.md) · [28](28_dgx_spark_and_nvidia_platform.md) · [29](29_nvidia_dev_environment.md) · [36](36_experiments_one_gpu_to_many.md) (first half)

Before Part V, complete Neural Networks foundations [part 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md), [part 2](00_nn_foundations_2_architectures.md), and [part 3](00_nn_foundations_3_generalization_and_generative_models.md); after [42](42_evaluation.md) and [47](47_how_research_works.md), continue the build track through [Part VII, 58–63](58_building_evals_from_scratch.md).

**C. Work on NVIDIA hardware professionally** (3 weeks, after B) — [27b](27b_networking_for_ml.md) · [28b](28b_spark_workstation_setup.md) · [28c](28c_spark_command_patterns.md) · [30](30_containers_and_ngc.md) · [25](25_efficient_attention_and_ssms.md) · [31](31_cuda_for_pytorch_users.md) · [11](11_using_transformers_in_practice.md) · [32](32_profiling_and_optimization.md) · [33](33_nvidia_ai_frameworks.md) · [34](34_brev_cloud_gpus.md) · [36](36_experiments_one_gpu_to_many.md) (second half), then, after [33](33_nvidia_ai_frameworks.md) and [41](41_quantization_and_deployment.md): [56](56_running_local_llms.md) · [57](57_nemotron.md)

**D. The complete path** (about 12 weeks plus a capstone week) — Parts I–IV in prerequisite order: [0](00_foundations_ai_ml_deep_learning.md) → … → [37](37_capstone_training_runs.md), with NN 1 after Chapter 4; then the **research track** ([1](01_the_big_picture.md) → [9](09_build_it_yourself.md) → [19](19_build_a_modern_gpt.md) → [36](36_experiments_one_gpu_to_many.md) → [37](37_capstone_training_runs.md) → [Becoming a researcher](#becoming-a-researcher-doing-science-in-ai): [64](64_ai_research_as_science.md) first, then [47](47_how_research_works.md)–[55](55_safety_alignment_and_responsible_research.md) interleaved with [58](58_building_evals_from_scratch.md)–[63](63_evaluating_research_claims.md) week by week, with Part V as each project needs it, and the [PhD research primer and course](00_primer_phd_research.md) after 47; [Chapter 38's Track R](38_study_guide.md#track-r-the-research-track-12-weeks-after-path-d) places each part).

**Math prerequisites track** (10 weeks alongside any path): Math Foundations 1–4 → [2](02_math_from_zero.md) → [8](08_math_deep_dive.md) → [15](15_backprop_by_hand.md)–[18](18_optimization_deep_dive.md), with the [prerequisite gates A–G](00b_diagnostic.md#prerequisite-gates-a-to-g).

<!-- BEGIN OAI MATH TRACK -->

**Math prerequisites and deeper derivations:** [Start the companion track](../prereq/README.md), use the [assessment gates](00b_diagnostic.md#prerequisite-gates-a-to-g), and return through its chapter-by-chapter map. Begin the conceptual chapters immediately; use the assessments to find specific gaps. The complete mathematical route is 001–030 → Python031–036 → calculus037–046 → probability051–058 → scientific Python059–064, with deeper algebra and information/learning branches as needed. Chapter 18 also uses 047–048. NN01–06 is the dense-network/autodiff alternative before Chapter 15; NN07–12 connects to Chapters 18–19. The copied [Transformer reconstruction notebooks](../notebooks/prereq_transformer/README.md) supplement Chapters 7–9/15.

- [Notation: read formulas aloud](../prereq/references/NOTATION.md) — a first-stage symbol reference; later lessons define their advanced symbols locally.
- [Language and mental models](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md) — translate between words, mathematics and Python; distinguish names, values, units and evidence.
- [Study method](../prereq/references/STUDY_METHOD.md) — predict, reconstruct, test a boundary case and retain an error log; pair it with [our mentor loop](../MENTOR.md).

Companion provenance: OpenAI Astra and Sol-6.1, `~/file.oai` on DGX Spark, 2026-10-03..06. The lessons are preserved; the local CPU verification and limits are in the integration survey (local/historical artifact omitted).

<!-- END OAI MATH TRACK -->

**One topic at several depths: which to open.** Several topics are taught more than once, at different speeds. The chapter on your path is the default. Drop to a slower version only for the idea that lost you, then return to the chapter. You do not need to read a topic at every depth.

| Topic | Default, on your path | Slower, one idea at a time | Slowest: every step by hand, spoken and in Python |
|---|---|---|---|
| Mathematics | Chapters [2](02_math_from_zero.md) and [8](08_math_deep_dive.md) | [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) to 4 and the bridges 1A to 4B (the Mathematics shelf under [Day 0](#day-0)) | the [companion course `prereq/`](../prereq/README.md), lessons 001–079 |
| Python and coding | Chapter [4](04_coding_from_zero.md) | the [Python primer](00_primer_python.md) | `prereq/` lessons 031–036, then 059–064, and its page [Python for the step-by-step layer](../prereq/references/000_python_for_the_step_by_step_layer.md) |
| Neural networks | Chapter [3](03_neural_networks_from_zero.md) | [NN1A](00_nn_foundations_1a_prediction_and_update.md), then [Neural networks 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) to 3 | the lessons in `prereq/research/neural_networks/` |
| Tokenization | Chapter [14](14_tokenization_from_scratch.md) | the [text contract primer](00_primer_tokenizer_text_contract.md) | [Tokenizer builder 1](00_tokenizer_build_1_text_and_bytes.md) to 8 |
| The Transformer | Chapters [6](06_attention_intuition.md) to [9](09_build_it_yourself.md) | [The Transformer, line by line](00_transformer_line_by_line_0_map_and_how_to_read.md) (eleven parts) | the [reconstruction notebooks](../notebooks/prereq_transformer/README.md) |
| Training a language model | Chapters [10](10_training_and_inference.md) and [19](19_build_a_modern_gpt.md) | [NN 4A](00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) and [NN 4B](00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md) | |

## Every chapter

Each row: what you can do afterwards, then the companion notebook and the key code file.

**Part I: the paper, from zero**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 0 | [Foundations: what AI, machine learning and deep learning actually are](00_foundations_ai_ml_deep_learning.md) | say what AI, ML and deep learning are; train four tiny learners on a CPU | [`00_foundations.py`](../code/00_foundations.py) |
| 1 | [The big picture](01_the_big_picture.md) | say what a Transformer is; run one three ways; start your research log | [`01_first_taste.py`](../code/01_first_taste.py) |
| 2 | [Math from zero](02_math_from_zero.md) | read and compute every symbol of softmax(QKᵀ/√d_k)V | [nb02](../notebooks/nb02_math_from_zero.ipynb) · [`01_attention_numpy.py`](../code/01_attention_numpy.py) |
| 3 | [Neural networks from zero](03_neural_networks_from_zero.md) | do backprop by hand; know residuals, LayerNorm, dropout, embeddings | [`00_neural_net_numpy.py`](../code/00_neural_net_numpy.py) |
| 4 | [Coding from zero: terminal, Python, NumPy, PyTorch](04_coding_from_zero.md) | set up Python + PyTorch; use shapes, autograd and nn.Module | [`00_neural_net_torch.py`](../code/00_neural_net_torch.py) |
| 4 bridge | [Python execution to PyTorch model calls](00_cs_foundations_python_model_calls.md) | trace arguments, instance state, construction and repeated CPU model calls | [`04_model_calls.py`](../code/04_model_calls.py) |
| 5 | [Sequences before Transformers](05_sequences_before_transformers.md) | explain tokens, RNNs, seq2seq and the first attention, and their limits | — |
| 6 | [Attention, intuitively and by hand](06_attention_intuition.md) | compute self-attention with a pencil; masks; multi-head | [nb06](../notebooks/nb06_attention_by_hand.ipynb) · [`01_attention_numpy.py`](../code/01_attention_numpy.py) |
| 7 | [The Transformer architecture, walked through the paper](07_transformer_architecture.md) | trace every box of Figure 1 with exact shapes | [`transformer.py`](../code/transformer.py) |
| 8 | [The math, advanced](08_math_deep_dive.md) | derive √d_k, attention gradients, the PE proofs, parameter and FLOP counts | [nb08](../notebooks/nb08_math_deep_dive.ipynb) · [`test_transformer.py`](../code/test_transformer.py) |
| 9 | [LAB: build a Transformer yourself, from a blank terminal](09_build_it_yourself.md) | type the whole Transformer from an empty folder and train it to 100% | [nb09x](../notebooks/nb09x_lab_experiments.ipynb) · [`lab_solution/`](../code/lab_solution/) |
| 10 | [Training and inference in depth](10_training_and_inference.md) | explain label smoothing, Adam, warmup, beam search, sampling, KV cache, BLEU | [`transformer.py`](../code/transformer.py) |
| 11 | [Using Transformers in practice](11_using_transformers_in_practice.md) | use and fine-tune real models with Hugging Face | [`04_use_pretrained.py`](../code/04_use_pretrained.py) |
| 12 | [After the paper: how the Transformer evolved](12_after_the_paper.md) | connect 2017 to today: RoPE, SwiGLU, GQA, FlashAttention, MoE, scaling | [`07_modern_blocks.py`](../code/07_modern_blocks.py) |
| 13 | [Exercises, glossary, references](13_exercises_glossary_references.md) | practise 20 graded exercises; look any term up | — |

**Part II: going deeper**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 14 | [Tokenization from scratch](14_tokenization_from_scratch.md) | implement BPE; read any tokenizer's output | [`08_bpe_from_scratch.py`](../code/08_bpe_from_scratch.py) |
| D0 | [Raw text, control identity and exact round trips](00_primer_tokenizer_text_contract.md) | distinguish data from controls; explain exact BPE reconstruction | [`tokenizer_text_contract.py`](../code/tokenizer_text_contract.py) |
| D0 | [Tokenizer builder 1: Text and UTF-8](00_tokenizer_build_1_text_and_bytes.md) | separate code points from UTF-8 bytes | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 2: IDs and payloads](00_tokenizer_build_2_ids_and_payloads.md) | build reversible integer IDs and payloads | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 3: Pairs and replacement](00_tokenizer_build_3_pairs_and_replacement.md) | count overlap and replace without overlap | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 4: Training a vocabulary](00_tokenizer_build_4_training_a_vocabulary.md) | train deterministic merges on weighted records | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 5: Frozen-rank encoding](00_tokenizer_build_5_frozen_rank_encoding.md) | encode unseen text with frozen rule ranks | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 6: Decoding and controls](00_tokenizer_build_6_decoding_and_controls.md) | reconstruct bytes and handle explicit controls | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 7: Saving and validation](00_tokenizer_build_7_saving_and_validation.md) | save and validate a bounded tokenizer model | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 8: Measure and transfer](00_tokenizer_build_8_measure_and_transfer.md) | measure held-out text and rebuild independently | [`tokenizer_build/`](../code/tokenizer_build/) |
| 15 | [Backpropagation through a whole Transformer, by hand](15_backprop_by_hand.md) | write forward and backward of a whole Transformer in NumPy, gradient-checked | [nb15](../notebooks/nb15_backprop_by_hand.ipynb) · [`09_transformer_numpy_backprop.py`](../code/09_transformer_numpy_backprop.py) |
| 16 | [Probability and information theory for language models](16_probability_and_information_theory.md) | say why cross-entropy is MLE; convert nats, bits, perplexity; calibrate | [nb16](../notebooks/nb16_information_theory.ipynb) · [`10_information_theory.py`](../code/10_information_theory.py) |
| 17 | [Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA](17_linear_algebra_deeper.md) | use rank, SVD and rotations; derive and implement LoRA | [nb17](../notebooks/nb17_linear_algebra_lora.ipynb) · [`11_linear_algebra_lora.py`](../code/11_linear_algebra_lora.py) |
| 18 | [Optimization deep dive: how Transformers actually get trained](18_optimization_deep_dive.md) | derive SGD→AdamW; show why warmup, clipping, init and bf16 matter | [nb18](../notebooks/nb18_optimization.ipynb) · [`12_optimization_experiments.py`](../code/12_optimization_experiments.py) |
| 19 | [LAB: build a modern GPT from scratch (decoder-only, Llama-style)](19_build_a_modern_gpt.md) | type a Llama-style GPT and its training script; train and sample it | [nb19x](../notebooks/nb19x_gpt_experiments.ipynb) · [`lab_gpt/`](../code/lab_gpt/) |
| 20 | [Inside a trained Transformer: what the heads and layers actually compute](20_inside_a_trained_transformer.md) | find and test induction heads, logit lens and probes on GPT-2 | [nb20](../notebooks/nb20_interpretability.ipynb) · [`13_interpretability.py`](../code/13_interpretability.py) |
| 21 | [The annotated paper: "Attention Is All You Need", read line by line](21_the_annotated_paper.md) | read the paper fluently and spot its quirks | [`14_paper_checks.py`](../code/14_paper_checks.py) |
| 22 | [Scaling and systems: memory, compute, parallelism, and training on your DGX Spark](22_scaling_and_systems.md) | predict and measure memory and time; explain DDP/FSDP/TP/PP | [`15_systems_memory_and_flops.py`](../code/15_systems_memory_and_flops.py) |
| 23 | [Reproducing the paper: English→German translation end to end](23_reproducing_the_paper.md) | run the paper's EN→DE pipeline end to end | [`wmt14/`](../code/wmt14/) |
| 24 | [Post-training: from language model to assistant (SFT, reward models, RLHF, DPO)](24_post_training.md) | explain and run SFT, a reward model, RLHF objective and DPO at small scale | [`16_post_training.py`](../code/16_post_training.py) |
| 25 | [Efficient attention, long context, and the alternatives (state-space models)](25_efficient_attention_and_ssms.md) | derive FlashAttention fwd+bwd; measure windows, linear attention, SSMs | [nb25](../notebooks/nb25_efficient_attention.ipynb) · [`17_efficient_attention.py`](../code/17_efficient_attention.py) |
| 26 | [Beyond text: Vision Transformers, audio, and multimodal models](26_beyond_text.md) | train a ViT, a CLIP-style model and a tiny vision-language model | [`18_vision_transformer.py`](../code/18_vision_transformer.py) |

**Part III: the machine**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 27 | [Linux and SSH for working on a remote GPU machine](27_linux_and_ssh.md) | live on a remote Linux GPU box: keys, tunnels, rsync, tmux, scripts | `remote_run.sh` (not included in public edition) |
| 27b | [Networking for ML engineers: Linux networking, file transfer, port forwarding, Docker and Compose](27b_networking_for_ml.md) | diagnose connections layer by layer; forwards, Compose, all-reduce costs | [`net_check.sh`](../code/nvidia/net_check.sh) |
| 28 | [The DGX Spark and the NVIDIA platform: what you have and how it fits together](28_dgx_spark_and_nvidia_platform.md) | say what the Spark is, measured: SMs, memory, bandwidth, TFLOPS | [`bench_matmul.py`](../code/nvidia/bench_matmul.py) |
| 28b | [The working development environment: configuring the DGX Spark from first boot](28b_spark_workstation_setup.md) | rebuild the dev environment and say where every setting takes effect | [`spark_first_hour.sh`](../code/nvidia/spark_first_hour.sh) |
| 28c | [Spark command patterns and the three Brev runs](28c_spark_command_patterns.md) | replay the orchestrator's command patterns and the three Brev runs; run the configuration checklist | `gpuq` (not included in public edition) |
| 29 | [The NVIDIA development environment on the DGX Spark](29_nvidia_dev_environment.md) | build a reproducible PyTorch-CUDA venv with tests passing on the GPU | [`verify_env.py`](../code/nvidia/verify_env.py) |
| 30 | [Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog](30_containers_and_ngc.md) | run and extend NGC's PyTorch container with your code mounted | [`run_container.sh`](../code/nvidia/run_container.sh) |
| 31 | [CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton](31_cuda_for_pytorch_users.md) | reason with the roofline; write and benchmark three Triton kernels | [`triton_kernels.py`](../code/nvidia/triton_kernels.py) |
| 32 | [Profiling and optimizing training and inference on the GPU](32_profiling_and_optimization.md) | profile a training step and apply fixes in the right order | [`profile_train.py`](../code/nvidia/profile_train.py) |
| 33 | [NVIDIA's AI frameworks and the inference stack: NeMo, TensorRT-LLM, Triton Inference Server, NIM, vLLM, NCCL](33_nvidia_ai_frameworks.md) | pick the right NVIDIA framework; serve a local LLM and measure it | [`serve_hf_model.py`](../code/nvidia/serve_hf_model.py) |
| 34 | [Cloud GPUs with NVIDIA Brev: renting an H200 for the big runs](34_brev_cloud_gpus.md) | rent, bring up, use and shut down a cloud GPU on purpose | [`brev_bootstrap.sh`](../code/nvidia/brev_bootstrap.sh) |
| 35 | [After the paper II: reasoning, agents, retrieval, and mixture-of-experts](35_reasoning_agents_rag_moe.md) | implement MoE, RAG, a ReAct agent and verifiable-reward RL at small scale | [`19_moe_rag_agents.py`](../code/19_moe_rag_agents.py) |
| 56 | [Running local LLMs on the DGX Spark](56_running_local_llms.md) | launch, measure and stop a local LLM service; choose memory, format and runtime from evidence | [`local_llms/`](../code/local_llms/) |
| 57 | [Nemotron — NVIDIA's open model family, and Nemotron 3.5 Lightning on the DGX Spark](57_nemotron.md) | reconstruct a hybrid MoE/Mamba model's memory from its checkpoint; qualify a bounded local deployment | [`nemotron/`](../code/nemotron/) |

**Part IV: experiments and the capstone**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 36 | [Running your own experiments: one GPU to many](36_experiments_one_gpu_to_many.md) | design, track and compare experiments; go from one GPU to DDP/FSDP | [`experiment.py`](../code/nvidia/experiment.py) |
| 37 | [Capstone: your training runs](37_capstone_training_runs.md) | run, diagnose and evaluate three real training runs yourself | [`capstone/`](../code/capstone/) |

Chapter 38, the study guide, closes Part IV and every later Part; it is listed [last, below](#return-here-the-study-guide).

**Part V: going deeper into engineering**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 39 | [Data engineering for pre-training: from raw text to a training-ready corpus](39_data_engineering.md) | turn raw text into an inspected, deduplicated, tokenized corpus | [`data/`](../code/data/) |
| 40 | [Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4](40_numerics_and_mixed_precision.md) | say where a step rounds and choose precision from measurements | [`numerics/`](../code/numerics/) |
| 41 | [Quantization and deployment: int8, int4 and NVFP4 on the Spark](41_quantization_and_deployment.md) | quantize by hand and choose a deployment format from measurements | [`quant/`](../code/quant/) |
| 42 | [Evaluation: how do you know a model is good?](42_evaluation.md) | evaluate with uncertainty and provenance attached to every number | [`eval/`](../code/eval/) |
| 43 | [Reinforcement learning for post-training: from policy gradient to PPO and GRPO](43_rl_for_post_training.md) | derive and implement REINFORCE, PPO and GRPO; tell reward from task | [`rl/`](../code/rl/) |
| 44 | [Debugging training runs: a bug gallery with reproductions](44_debugging_training_runs.md) | reproduce a training failure cheaply and verify the fix | [`debug/`](../code/debug/) |
| 45 | [Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built](45_reading_real_code.md) | trace nanoGPT, HF Llama and llama.cpp from token IDs to logits | [`reading/`](../code/reading/) |
| 46 | [The Hugging Face ecosystem end to end: hub, datasets, tokenizers, transformers, accelerate, peft, trl](46_huggingface_ecosystem.md) | rebuild the tutorial's pipeline with HF libraries and explain them | [`hf/`](../code/hf/) |

### Becoming a researcher: doing science in AI

Parts VI (research craft) and VII (evals and testing) are one program: design → measure → test → infer → communicate → publish. Read [Chapter 64](64_ai_research_as_science.md) first, then interleave the two Parts week by week. The table is [Chapter 64 §64.10](64_ai_research_as_science.md#6410-how-parts-vi-and-vii-fit-together)'s schedule, a proposed practice cycle rather than a measured completion time.

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 64 | [AI research as science — epistemics, measurement and the researcher's standards](64_ai_research_as_science.md) | treat an eval as an instrument, separate observation from inference, adopt checkable standards | [`standards.md`](../code/research/standards.md) |

| Week | Craft and measurement together | Evidence required to proceed |
|---|---|---|
| 1 | [64](64_ai_research_as_science.md) standards; [36](36_experiments_one_gpu_to_many.md) run contract; [47](47_how_research_works.md) question design | Prediction, scope, baseline, and one complete run receipt. |
| 2 | [47](47_how_research_works.md) end-to-end experiment; [42](42_evaluation.md) metrics and uncertainty | Paired effects with the uncertainty source named. |
| 3 | [48](48_research_taste.md) taste; [58](58_building_evals_from_scratch.md) building evals | A question worth deciding and a scorer checked on known cases. |
| 4 | [49](49_reproducing_papers.md) reproduction; [60](60_testing_ml_code.md) testing ML code | An agreement criterion, independent checks, and an honest mismatch log. |
| 5 | [52](52_your_research_project.md) project framing; [59](59_evaluating_systems.md) evaluating systems | Frozen system boundary and a pilot that could kill the idea. |
| 6 | [52](52_your_research_project.md) design; [61](61_eval_and_test_infrastructure.md) infrastructure | Registered endpoint, stop rule, data identities, and automated receipts. |
| 7 | [49](49_reproducing_papers.md) extension; [62](62_project_test_and_eval_suite_for_this_repo.md) project suite | A meaningful regression test and an eval sensitive to the proposed change. |
| 8 | [52](52_your_research_project.md) inference; [63](63_evaluating_research_claims.md) evaluating claims | A claim audit including selection and alternative explanations. |
| 9 | [54](54_communicating_like_a_researcher.md) communication; revisit 58–59 validity | Caption, abstract, and spoken explanation with the same bounded claim. |
| 10 | [50](50_producing_public_work.md) public work; [51](51_contributing_to_open_source.md) contribution; revisit 60–62 checks | Fresh reconstruction and a reviewable artifact or contribution. |
| 11 | [55](55_safety_alignment_and_responsible_research.md) responsible research; [53](53_path_to_a_research_lab.md) community; 63 critique | Credit, disclosure, limitations, and a response to substantive criticism. |
| 12 | 50 release; 52 closure; 54 revision; 64 standards audit | A publication-ready package, correction plan, and next question. |

**Part VI: research craft**

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 47 | [How research actually works: an experiment, end to end](47_how_research_works.md) | turn a curiosity into a falsifiable experiment and a bounded claim | [`ch47_experiment.py`](../code/research/ch47_experiment.py) |
| PhD | PhD research, after 47: [primer](00_primer_phd_research.md) → [1 What a PhD is](00_phd_research_1_what_a_phd_is.md) → [2 The craft](00_phd_research_2_the_craft_of_doctoral_research.md) → [3 PhD research in AI](00_phd_research_3_phd_research_in_ai.md) → [4 A self-directed PhD](00_phd_research_4_a_self_directed_phd.md) (Part 4 before 52/53's roadmap) → [5 Citations and sources](00_phd_research_5_citations_and_sources.md) (after Part 4, before 64) | say what a doctorate certifies and costs; do its craft; review like a programme committee; plan and check a 24–36-month research program with gates; trace, resolve and audit every citation | [`phd/`](../code/research/phd/) (`milestones.py`, `lit_map.py`, `review_form.py`, `self_phd_plan.py`, `cite_tool.py`) |
| 48 | [Research taste: finding questions worth answering](48_research_taste.md) | choose questions worth answering under your real constraints | [`taste_experiment.py`](../code/research/taste_experiment.py) |
| 49 | [Reproducing papers: the fastest way to learn, and your first public work](49_reproducing_papers.md) | reproduce one paper claim and explain the discrepancies publicly | [`scaling49.py`](../code/research/scaling49.py) |
| 50 | [Producing public work: repos, write-ups, posts, talks](50_producing_public_work.md) | package an experiment others can rerun, criticise and build on | [`build_public_50.py`](../code/research/build_public_50.py) |
| 51 | [Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton](51_contributing_to_open_source.md) | land a small, reviewable change in a real ML project | [`ch51_repro.py`](../code/research/ch51_repro.py) |
| 52 | [Your first original research project: a 12-week plan](52_your_research_project.md) | run a 12-week original project from pilot to public result | [`power_sim.py`](../code/research/power_sim.py) |
| 53 | [The path to a top research lab: roles, signals, preparation](53_path_to_a_research_lab.md) | choose a role and build evidence that matches it | [`ch53_evidence.py`](../code/research/ch53_evidence.py) |
| 54 | [Thinking and communicating like a researcher: claims, explanations, talks, discussions](54_communicating_like_a_researcher.md) | state, explain, defend and write up a result like a researcher | [`claim_tools.py`](../code/research/claim_tools.py) |
| 55 | [Safety, alignment and responsible research](55_safety_alignment_and_responsible_research.md) | state the alignment problem precisely; run a small refusal and judge-bias eval; write a model card | [`safety_eval.py`](../code/research/safety_eval.py) |

**Part VII: evals and testing.** One-time setup before Chapter 58: download the three small models (Qwen2.5-0.5B-Instruct, Qwen3-0.6B, MiniLM; ≈2 GB, on the Spark) as [Chapter 58 §"One-time setup"](58_building_evals_from_scratch.md#one-time-setup-download-the-models) shows.

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 58 | [Building evaluations from scratch](58_building_evals_from_scratch.md) | design an eval question, write its items, scorers and harness; defend the estimate with uncertainty | [`harness.py`](../code/evals/harness.py) |
| 59 | [Evaluating systems — judges, RAG, agents, long context, safety, code, humans](59_evaluating_systems.md) | evaluate judges, RAG, agents, long context and code component by component | [`ch59_run.py`](../code/evals/ch59_run.py) |
| 60 | [Testing ML code — unit, property, regression, training and inference tests](60_testing_ml_code.md) | build a CPU test suite; tell a software defect from sampling variation or a bad test | [`tests_examples/`](../code/evals/tests_examples/) |
| 61 | [Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost](61_eval_and_test_infrastructure.md) | turn an evaluation into an auditable gate: input checks, uncertainty, budgets, provenance | [`infra61/`](../code/evals/infra61/) |
| 62 | [Project — the test and eval suite for this repository, built](62_project_test_and_eval_suite_for_this_repo.md) | run, inspect and extend this repository's own test and eval suite | [`suite/`](../code/evals/suite/) |
| 63 | [Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics](63_evaluating_research_claims.md) | audit a results table, run a controlled ablation and write an auditable review | [`claims63.py`](../code/evals/claims63.py) |

### Return here: the study guide

| # | Chapter | You can now… | Notebook · code |
|---|---|---|---|
| 38 | [Study guide: how to learn all of this](38_study_guide.md) | choose a path, pass gates, keep spaced practice and critique going | [`anki_export.py`](../code/research/anki_export.py) |

## Known issues

- **Lab-GPT sampler fixed in v2 (2026-10-09).** The last legal shifted window is now included. Chapters 19/36 retain their historical transcripts; new measurements and compatibility policy (local/historical artifact omitted) cover changed training and validation windows. The Chapter 62 boundary test now passes without an expected-failure marker. Old checkpoints remain valid for inference; continuation requires a matching sampler recipe.
- **Module-name collision (fixed 2026-10-06).** `code/evals/diagnostics.py` shadowed `code/debug/diagnostics.py` when both directories were collected in one pytest run; the evals module is now `code/evals/eval_diagnostics.py` (Chapter 58 §58.7 commands use the new name).
- **Fresh clone.** A few tests need gitignored checkpoints (`*.pt`) or cached Hugging Face weights and fail or skip until you create them; [`code/README.md`](../code/README.md) lists them.

## Everything else

- [Chapter 38: Study guide](38_study_guide.md) — paths, gates, the self-assessment, the math and code you must own, where to go next.
- [Entry diagnostic](00b_diagnostic.md) — the 40-item self-test and its scoring table.
- [Skills matrix](../code/research/skills_matrix.md) — think · do · build · speak · act, re-scored monthly.
- [MENTOR.md](../MENTOR.md) — how to get critique from Claude or Codex; [critique prompt](../code/research/critique_prompt.md), [rubric](../code/research/rubric.md), [communication rubrics](../code/research/rubrics.md).
- Research portfolio (local/historical artifact omitted) — one artefact per chapter.
- [Paper library](../paper/README.md) and its 167 [explainers](../paper/explainers/) (reading paths [01](../paper/explainers/_index_01.md) · [02](../paper/explainers/_index_02.md) · [03](../paper/explainers/_index_03.md) · [04](../paper/explainers/_index_04.md) · [05](../paper/explainers/_index_05.md) · [06](../paper/explainers/_index_06.md) · [07](../paper/explainers/_index_07.md) · [08](../paper/explainers/_index_08.md) · [09 research craft](../paper/explainers/_index_09.md)), plus the research-craft shelf (`paper/09_research_craft/`: choosing problems, rigor, ML practice, communication), the [cited-in-chapters shelf](../paper/README.md) (every document the lessons cite, mapped back to the citing lines) and the [courses-and-books shelf](../paper/README.md).
- [Companion notebooks](../notebooks/README.md) and the [Transformer reconstruction notebooks](../notebooks/prereq_transformer/README.md).
- [Mathematics and Python companion course (`prereq/`)](../prereq/README.md).
- [`code/README.md`](../code/README.md) — how to run the tests (CPU anywhere; GPU on the Spark under the lock).
- [AUTHORING.md](../AUTHORING.md) — the conventions every chapter follows, and the canonical measured numbers.
- [Anki deck](../code/research/anki_export.py) — `.venv/bin/python code/research/anki_export.py` writes `work/skills/anki/tutorial_deck.txt` from every chapter's Check-yourself questions.

Next: [Take the entry diagnostic →](00b_diagnostic.md) · [Chapter 0: Foundations →](00_foundations_ai_ml_deep_learning.md)
