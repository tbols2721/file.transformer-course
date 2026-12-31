# Day 0 primer: the whole-program reference



For CPU and opt-in GPU test commands, follow the [test contract](../code/README.md).

> **Time:** keep beside the terminal; this is a reference, not a timed lesson.  
> **You need:** the repository, a terminal on the x86 laptop, and SSH access to `learner@192.0.2.11` when working on the Spark.  
> **Deep dive:** Chapters 0–54, including companions 27b and 28b; [authoring contract](../AUTHORING.md), [mentor protocol](../MENTOR.md), [paper library](../paper/README.md).

The authoritative laptop checkout is `/home/learner/Research/file.transformer`; the Spark mirror is `~/file.transformer`. Here `~` means the current user's home directory. Do not assume the laptop checkout is also at `~/file.transformer`. Begin commands from the appropriate repo root. **[run here]** labels actual CPU execution during this reference's verification. **[run on the Spark — archived]** identifies previously measured chapter evidence. **[expected] (unverified here)** labels command recipes not executed for this reference. An archived output is evidence about its recorded workload and environment, not a promise about your next run.

> **Mental model:** question → source/code → bounded run → evidence → critique → next question. This sheet is an index into that chain. A command that exits successfully establishes execution; the experiment design establishes what its output means. Keep the raw output and the conditions beside every claim. [MENTOR.md](../MENTOR.md) makes this the daily routine.

## 1. Map of the program

The following block is pasted from the index generator's actual output. Regenerate it after chapter headers change. The first command prints a reviewable table; `--write` updates only the marked block; `--check` detects drift. These generator commands were **[run here]**. Their saved output is program_map_20261208.md (local/historical artifact omitted); the first record is program_map.md (local/historical artifact omitted).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/make_cheat_sheet_index.py
OMP_NUM_THREADS=4 .venv/bin/python code/day0/make_cheat_sheet_index.py --write
OMP_NUM_THREADS=4 .venv/bin/python code/day0/make_cheat_sheet_index.py --check
```

**[run here; observed check output]**

```text
Program map is current.
```

<!-- BEGIN GENERATED PROGRAM MAP -->

> **Day 0 box.** Use the primers for the fast path. The full-course path uses both ladders: Bash level 3 in `00_bash_fluency.md` and Linux level 3 in `00_linux_mastery.md` for the study guide’s operate-the-machine gate. Planned rows are navigation commitments, not delivered lessons.

Parts: I foundations/original Transformer; II deeper mechanisms/extensions; III Linux/Spark/cloud; IV experiments/capstone; V going deeper; VI becoming a researcher. Available header fields are copied below; missing Day 0 purposes use the assigned scope. Long goals are clipped, not rewritten. Hours are header estimates, not measured completion times; missing estimates stay ‘—’. Part boundaries follow `AUTHORING.md`; Chapter 35 is the Part II addendum.

| Part | Number | Title / page | One-line purpose | Code entry from header | Hours / header time |
|---|---|---|---|---|---|
| Preparation | Hub | [Start here: the Transformer, from zero](00_START_HERE.md) | Choose your starting path and Day 0 preparation. | — | — |
| Preparation | Diagnostic | [Entry diagnostic: where to start, and how far you have come](00b_diagnostic.md) | Find prerequisite gaps before choosing a learning path. | `code/research/diagnostic_check.py` | 60–90 minutes, in one sitting. Take it before you start and again every three months. |
| Preparation | Day 0 | [Day 0 primer: Linux and bash](00_primer_linux_bash.md) | Navigate files and run commands on the laptop and Spark. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: Python, uv and virtual environments](00_primer_python_uv.md) | Choose the project interpreter and manage its packages. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: Git](00_primer_git.md) | Inspect changes and preserve recoverable source revisions. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: Docker and Compose](00_primer_docker_compose.md) | Understand images, containers, mounts and service configuration. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: your GPU in 90 minutes](00_primer_gpu_quickstart.md) | Identify the Spark stack and launch bounded work under its lock. | — | ~90 min, with your first measurement within the first hour |
| Preparation | Day 0 | [Day 0 primer: math](00_primer_math.md) | Prepare the notation and arithmetic used by the tutorial. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: graphing](00_primer_graphing.md) | Read axes and turn measurements into interpretable plots. | — | ~90 min |
| Preparation | Day 0 course | [Day 0 course: Bash fluency](00_bash_fluency.md) | move through a terminal confidently, construct correct argument vectors, write and debug … | `code/day0/bash/` | ~12 h |
| Preparation | Day 0 course | [Day 0 course: Linux mastery](00_linux_mastery.md) | Operate, configure, diagnose, automate and explain the Linux system underneath your research. … | `code/day0/linux/` | ~20 h |
| Preparation | Day 0 | [Day 0 primer: Python](00_primer_python.md) | Learn values, control flow, functions and small programs. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: C](00_primer_c.md) | Prepare compiled-program and memory vocabulary for CUDA. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: CUDA](00_primer_cuda.md) | Connect host code, GPU kernels and device memory. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: the NVIDIA ecosystem](00_primer_nvidia.md) | Distinguish hardware, drivers, runtimes and tools. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: the internet for an ML engineer](00_primer_internet.md) | Understand addresses, ports and remote connections. | — | ~90 min |
| Preparation | Day 0 | [Day 0 primer: Linux systems programming](00_primer_linux_systems.md) | Understand processes, permissions, resources and services. | — | ~90 min |
| Preparation | Reference | [Day 0 primer: the whole-program reference](00_cheat_sheet.md) | Find commands, formulas, evidence and workflows across the program. | — | keep beside the terminal; this is a reference, not a timed lesson. |
| Preparation | Guide | [Day 0 course: build and ship an AI application on AWS, one piece at a time](00_aws_applications_from_zero.md) | design, build, test, deploy, operate, price, review and remove a small service … | `code/cloud/app/` | about 16–20 h |
| Preparation | Guide | [Day 0 course: AWS from zero, one service at a time, in Python](00_aws_from_zero.md) | explain what AWS sells and who is responsible for what; read an … | `code/cloud/aws/` | about 18–19 h |
| Preparation | Guide | [Day 0 course: AWS + Terraform + Git together — from one account to an enterprise platform, with Amazon Bedrock applications](00_aws_terraform_git_enterprise.md) | design a multi-account AWS organisation, run its infrastructure from a Git repository … | `code/cloud/enterprise/` | about 25–30 h |
| Preparation | Guide | [Day 0 course: Amazon Bedrock from zero — requests, tokens, tools, retrieval, guardrails, cost and security, taught with Python you can run offline](00_bedrock_from_zero.md) | build a request for a foundation model by hand and in Python, … | `code/cloud/bedrock/` | about 18 to 22 h |
| Preparation | Guide | [Classical machine learning: models, geometry, and honest experiments](00_classical_ml_foundations.md) | derive classical estimators, implement their core operations, and design a comparison whose … | `code/ml/ml1.py` | several study sessions plus exercises; the code is bounded for the local x86 CPU. |
| Preparation | Guide | [Algorithms & Data Structures, Part 1: Complexity and data structures](00_cs_foundations_1_complexity_and_data_structures.md) | Choose, justify, implement, and measure data structures for reliable research code, then … | `code/cs/cs1.py` | A multi-session textbook part. Work through one chapter group at a time, then revisit its drills from a blank file; progress is determined by the checks, not reading speed. |
| Preparation | Guide | [Algorithms & Data Structures, Part 2: algorithmic techniques and ML-relevant algorithms](00_cs_foundations_2_algorithms.md) | derive algorithms from contracts and invariants, implement and test them on CPU, … | `code/cs/cs2.py` | plan several study sessions plus the six-week practice schedule; timing is a study allocation, not a measured learner outcome. |
| Preparation | Guide | [Python execution to PyTorch model calls](00_cs_foundations_python_model_calls.md) | Follow a value into a function and back. Explain why TinyNet() constructs … | `code/04_python_execution.py` | Work at the pace needed to reconstruct each trace from memory (my estimate: several short sittings). |
| Preparation | Guide | [Day 0 course: Git and GitHub for research](00_git_and_github_for_research.md) | inspect and repair research history, recover experiments, use GitHub through gh, and … | `code/day0/git/` | approximately 20–25 h |
| Preparation | Guide | [Day 0 course: Git from the inside out, then Git for teams and enterprises](00_git_for_teams_and_enterprises.md) | explain every everyday Git command as a change to a small set … | `code/day0/git_teams/git_steps.py` | about 14–18 h |
| Preparation | Guide | [Math Foundations, part 1: Numbers, algebra and functions](00_math_foundations_1_numbers_algebra_functions.md) | Read, calculate, question, and justify the scalar mathematics behind Transformer formulas, then … | `code/math/math1.py` | Several study sessions, with paper exercises between chapters. This is the full textbook treatment, not the ninety-minute on-ramp. |
| Preparation | Guide | [Math Foundations 1A: Arithmetic one idea at a time](00_math_foundations_1a_arithmetic.md) | Explain what each arithmetic operation means, carry out a calculation with units, … | `code/math/arithmetic_steps.py` | One small unit per sitting, with paper practice before looking at solutions. Repeat a unit if its checkpoint still needs the worked example. |
| Preparation | Guide | [Math Foundations 1B: Prime numbers, step by step](00_math_foundations_1b_prime_numbers.md) | Decide whether a number is prime, factor it, find greatest common divisors … | `code/math/primes.py` | One section per sitting. A section is finished when you can redo its worked example on paper and rebuild its Python from memory. |
| Preparation | Guide | [Math 1C: Graphing, one idea at a time](00_math_foundations_1c_graphing.md) | Read and draw graphs out loud and on paper, then in Python: … | `code/math/graphing.py` | One unit per sitting. Each unit takes about 30 to 60 minutes (unverified estimate) if you type every snippet yourself, which is the intended way. |
| Preparation | Guide | [Math 1D: Exponents, roots and logarithms, one idea at a time](00_math_foundations_1d_exponents_and_logarithms.md) | Compute powers, roots and logarithms by hand and in Python, say every … | `code/math/exp_log_steps.py` | One section per sitting, about 30–45 minutes each. A section is finished when you can redo its worked example on paper and rebuild its Python from a blank file. |
| Preparation | Guide | [Math Foundations 1E: Reading math notation, step by step](00_math_foundations_1e_reading_math_notation.md) | Read every piece of notation in the Transformer paper aloud, word for … | `code/math/notation_steps.py` | One unit per sitting, 23 units. A unit is finished when you can say its notation aloud without the page and rebuild its Python from a blank file. |
| Preparation | Guide | [Math 1F: Read Sigma and Pi one operation at a time](00_math_foundations_1f_sigma_pi.md) | Expand a finite indexed formula, trace its Python translation, and explain what … | `code/math/sigma_pi.py` | Work in short sittings. Continue when you can explain a step without copying its example. |
| Preparation | Guide | [Math Foundations, part 2: Linear algebra](00_math_foundations_2_linear_algebra.md) | Calculate, explain, and verify the geometry and array algebra behind attention, gradients, … | `code/math/math2.py` | Plan several study sessions: work each example on paper, attempt the exercises, then use the solutions and code as feedback. |
| Preparation | Guide | [Math 2A: From a list of numbers to matrix multiplication, one idea at a time](00_math_foundations_2a_lists_to_matrix_multiplication.md) | Compute a dot product, a matrix times a vector and a matrix … | `code/math/matmul_steps.py` | Six to ten short sittings. One section per sitting is a good pace. Do every hand calculation on paper before you run the code. |
| Preparation | Guide | [Math Foundations, Part 3: Calculus and optimization](00_math_foundations_3_calculus_optimization.md) | Derive, compute, audit, and use the derivatives that train a Transformer; distinguish … | `code/math/math3.py` | Several study sessions, including hand calculations and exercises. |
| Preparation | Guide | [Math 3A: From a change to a gradient](00_math_foundations_3a_change_to_gradient.md) | Explain and reconstruct a local rate and one smooth loss update. | `code/math/change_to_gradient.py` | Several short sittings; stop at each explanation check. |
| Preparation | Guide | [Math Foundations, Part 4: Probability, statistics and information](00_math_foundations_4_probability_statistics_information.md) | Build probability models, derive the training loss, and interpret experiments with explicit … | `code/math/math4.py` | Several study sessions: budget 12–18 h |
| Preparation | Guide | [Math 4A: From a chance to cross-entropy, one idea at a time](00_math_foundations_4a_chance_to_cross_entropy.md) | Count outcomes and compute exact probabilities in Python; simulate chance with a … | `code/math/chance_steps.py` | Ten to fifteen short sittings, two or three units each, with paper beside you (my estimate). |
| Preparation | Guide | [Math 4B: Statistics for experiments, one idea at a time](00_math_foundations_4b_statistics_for_experiments.md) | Take two lists of scores from two training methods and say honestly … | `code/math/stats_steps.py` | Eight to twelve short sittings, two units each, with paper beside you (my estimate). |
| Preparation | Guide | [Neural Networks Foundations, Part 1: From the neuron to trainable deep networks](00_nn_foundations_1_from_neuron_to_deep_mlp.md) | Derive, implement, audit, and diagnose a dense network; then train an MLP … | `code/nn/nn1.py` | Plan several study sessions: roughly 12–18 h |
| Preparation | Guide | [Neural Networks Foundations 1A: One prediction and one update](00_nn_foundations_1a_prediction_and_update.md) | Explain each quantity in one binary prediction, calculate one perceptron mistake update, … | `code/nn/nn1a.py` | Study one unit per sitting. Attempt the changed-input exercise before opening its solution. This is a study suggestion, not a measured completion time. |
| Preparation | Guide | [Neural Networks Foundations, Part 2: Architectures — convolution, recurrence, and the road to attention](00_nn_foundations_2_architectures.md) | Derive the computations and gradients of spatial and sequence architectures, audit their … | `code/nn/nn2.py` | Several study sessions: work the derivations and exercises before running the labs. The reference experiments are deliberately short; their measured durations appear below and in the report. |
| Preparation | Guide | [Neural Networks Foundations, Part 3: Generalization, phenomena, and generative models](00_nn_foundations_3_generalization_and_generative_models.md) | Distinguish fitting from generalization; diagnose confidence and robustness; derive and train small … | `code/nn/nn3.py` | Several study sessions. Work the derivations and exercises before rerunning the bounded Spark labs. Each GPU command has an external timeout and a shared lock; the recorded accounting is in the report. |
| Preparation | Guide | [Neural Networks Foundations 4A: Pre-training a language model, one idea at a time](00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) | Explain, in your own spoken words and in Python you can type … | `code/nn/pretrain_steps.py` | Six to eight short sittings, two units each, with paper beside you (my estimate). |
| Preparation | Guide | [NN 4B: Post-training and RLHF, one idea at a time](00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md) | Explain, compute by hand and reproduce in Python everything that happens to … | `code/nn/posttrain_steps.py` | Ten to fourteen short sittings, one or two units each, with paper beside you (my estimate). |
| Preparation | Guide | [Outside courses and open textbooks](00_outside_courses_and_books.md) | Choose one outside explanation that resolves a specific obstacle, apply it, and … | `code/reading/test_courses.py` | About an hour to choose a route; the entries give editorial estimates in h |
| Preparation | Guide | [PhD research 1: What a PhD is](00_phd_research_1_what_a_phd_is.md) | Explain what the research doctorate certifies and who the people in it … | `code/research/phd/milestones.py` | Two to three sessions of about two h |
| Preparation | Guide | [PhD research 2: The craft of doctoral research](00_phd_research_2_the_craft_of_doctoral_research.md) | Do the recurring work of a doctoral researcher: turn taste into a … | `code/research/phd/lit_map.py` | about 6 h |
| Preparation | Guide | [PhD research 3: PhD research in AI](00_phd_research_3_phd_research_in_ai.md) | Know how AI research actually runs (arXiv, the conference cycle, OpenReview, journals, … | `code/research/phd/review_form.py` | about 12 h |
| Preparation | Guide | [PhD research 4: A self-directed PhD](00_phd_research_4_a_self_directed_phd.md) | Design and run a 24–36-month research program equivalent in rigor to a … | `code/research/phd/self_phd_plan.py` | about 10 h |
| Preparation | Guide | [PhD research 5: Citations and sources at the doctoral level](00_phd_research_5_citations_and_sources.md) | Treat every citation as a claim you can be asked to defend: … | `code/research/phd/cite_tool.py` | about 10 h |
| Preparation | Guide | [Day 0 primer: clusters and cloud](00_primer_clusters_and_cloud.md) | Additional tutorial guide; inspect its header for scope. | — | ~90 min |
| Preparation | Guide | [Day 0 primer: data tools](00_primer_data_tools.md) | Additional tutorial guide; inspect its header for scope. | — | ~90 min |
| Preparation | Guide | [Day 0 primer: What a PhD is, in 90 minutes](00_primer_phd_research.md) | Define the seventeen words doctoral research runs on, draw the lifecycle of … | `code/research/phd/milestones.py` | ~90 min: 30 minutes for this page, 60 minutes for the thesis exercise in §0.7. |
| Preparation | Guide | [Day 0 primer: Read, trace and debug a Python program, one line at a time](00_primer_python_tracing.md) | Work out exactly what a short Python program prints, without running it. … | `code/day0/trace_steps.py` | Several short sittings (my estimate: 6 to 8 h |
| Preparation | Guide | [Raw text, control identity and exact round trips](00_primer_tokenizer_text_contract.md) | Distinguish a token’s printed label from its identity. State exactly when this … | `code/tokenizer_text_contract.py` | One sitting; repeat the changed-input practice before moving on. |
| Preparation | Guide | [Day 0: Speech to text on the DGX Spark](00_speech_to_text_on_spark.md) | Build, inspect, measure, and maintain a URL → audio → timestamped transcript … | `code/nvidia/whisper_transcribe.py` | Approximately 6–8 h |
| Preparation | Guide | [Day 0 course: Terraform from zero — infrastructure as code, one block at a time](00_terraform_from_zero.md) | read, write, plan, apply and repair Terraform configurations; explain what Terraform compares, … | `code/cloud/terraform/` | about 18–24 h |
| Preparation | Guide | [Build a tokenizer in Python, part 1: Text is not yet a list of tokens](00_tokenizer_build_1_text_and_bytes.md) | Distinguish displayed text, code points, UTF-8 bytes, and Python representations; write the … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 2: Give bytes reversible identities](00_tokenizer_build_2_ids_and_payloads.md) | Construct a complete byte vocabulary and explain a reversible ID-to-payload lookup. | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 3: Count pairs, then replace without overlap](00_tokenizer_build_3_pairs_and_replacement.md) | Count overlapping adjacent windows and implement a non-overlapping rewrite with a consumed-prefix … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 4: Learn a vocabulary from a corpus](00_tokenizer_build_4_training_a_vocabulary.md) | Train ordered merge rules over weighted records with explicit boundaries, ties, stopping, … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 5: Encode new text with frozen ranks](00_tokenizer_build_5_frozen_rank_encoding.md) | Apply a frozen rule order to unseen text without retraining; prove termination … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 6: Decode bytes and keep controls separate](00_tokenizer_build_6_decoding_and_controls.md) | Reconstruct bytes before text, reject malformed sequences, and insert or remove a … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 7: Save a model and validate what you load](00_tokenizer_build_7_saving_and_validation.md) | Save a deterministic versioned JSON model, validate corrupt inputs and resource bounds, … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [Build a tokenizer in Python, part 8: Measure, test, and rebuild on new data](00_tokenizer_build_8_measure_and_transfer.md) | Measure held-out token efficiency, separate evidence from claims, and rebuild and test … | `code/tokenizer_build/core.py` | Use several short sittings; pause until you can reconstruct each state without looking (my estimate). |
| Preparation | Guide | [The Transformer, line by line 0: The map and how to read](00_transformer_line_by_line_0_map_and_how_to_read.md) | Say what every part of a Transformer does in one sentence, read … | `code/transformer_lbl/part0.py` | about 4 h |
| Preparation | Guide | [The Transformer, line by line 10: the whole model by hand](00_transformer_line_by_line_10_whole_model_by_hand.md) | Compute every number of one complete forward pass of the Transformer with … | `code/transformer_lbl/part10.py` | Three sittings of about 90 minutes: the encoder (10.1 to 10.9), the decoder and the loss (10.10 to 10.14), then the backward direction, the scale-up and the speaking practice. |
| Preparation | Guide | [The Transformer, line by line 1: configuration, embeddings and positions](00_transformer_line_by_line_1_config_embeddings_positions.md) | Read lines 23–45, 211–245 and 412–427 of code/transformer.py aloud, say what every … | `code/transformer.py` | 5–7 h |
| Preparation | Guide | [The Transformer, line by line 2: attention and masks](00_transformer_line_by_line_2_attention_and_masks.md) | Read every line of scaled_dot_product_attention and of the three mask builders aloud, … | `code/transformer_lbl/part2.py` | Four to six sittings of about an hour. Do the hand computations on paper before you read the transcripts. |
| Preparation | Guide | [The Transformer, line by line 3: multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md) | Read lines 72 to 109 of code/transformer.py aloud, say what every name … | `code/transformer_lbl/part3.py` | Four to six h |
| Preparation | Guide | [The Transformer, line by line 4: feed-forward, residual, normalisation and the encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) | Read lines 110 to 175 of code/transformer.py aloud, say what every name … | `code/transformer.py` | four to six sittings. One class per sitting is a good pace. |
| Preparation | Guide | [The Transformer, line by line 5: The decoder and the full model](00_transformer_line_by_line_5_decoder_and_full_model.md) | Read every line of DecoderLayer, Decoder and Transformer in code/transformer.py aloud, state … | `code/transformer_lbl/part5.py` | Four to six sittings of about 45 minutes. One numbered section per sitting is a good pace. |
| Preparation | Guide | [The Transformer, line by line 6: the loss, the learning-rate schedule and one training step](00_transformer_line_by_line_6_loss_schedule_training_step.md) | Read aloud and explain every line of noam_lr, make_optimizer_and_scheduler, label_smoothed_loss and the … | `code/transformer.py` | 6 to 8 h |
| Preparation | Guide | [The Transformer, line by line 7: greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) | Read lines 352–411 of code/transformer.py aloud, line by line, and say for … | `code/transformer.py` | Four sittings of about an hour: T7.1–T7.4 (the words, no_grad, eval), T7.5–T7.9 (greedy), T7.10–T7.13 (probability of a sequence, why greedy can lose), T7.14–T7.23 (beam search, cost, sampling). |
| Preparation | Guide | [The Transformer, line by line 8: the backward pass, part 1](00_transformer_line_by_line_8_backward_pass_part_1.md) | explain, out loud and line by line, what loss.backward() does: derive the … | `code/09_transformer_numpy_backprop.py` | 5 to 7 h |
| Preparation | Guide | [The Transformer, line by line 9: the backward pass, part 2](00_transformer_line_by_line_9_backward_pass_part_2.md) | Derive, entry by entry, the backward pass of LayerNorm, softmax, masked scaled … | `code/transformer_lbl/part9.py` | Five or six sittings. One numbered section per sitting is a good pace. Work each derivation on paper before you read the code that implements it. |
| Preparation | Guide | [Writing 1: Grammar and style for technical, thesis and AI writing](00_writing_1_grammar_and_style.md) | Write sentences whose grammar, emphasis, quantities, and uncertainty preserve the claim you … | `code/writing/prose_lint.py` | Approximately 12 to 16 h |
| Preparation | Guide | [Writing 2: The research paper — structure and every section](00_writing_2_the_research_paper.md) | Turn an inspectable experiment into a paper whose claim, evidence, and limits … | `code/writing/paper_check.py` | Work across several writing sessions. Progress by the gates below, not by finishing the reading in one sitting. |
| Preparation | Guide | [Writing 3: From draft to published — process, figures, tables, LaTeX, submission, review response, thesis](00_writing_3_from_draft_to_published.md) | Turn a research draft into an inspectable submission, answer reviews with evidence, … | `code/writing/submission_check.py` | Plan several focused sessions, then repeat the process on your own paper. The calendar below is a planning example, not a measured time-to-publication prediction. |
| I | 0 | [Foundations: what AI, machine learning and deep learning actually are](00_foundations_ai_ml_deep_learning.md) | Explain in your own words what AI, machine learning and deep learning … | `code/00_foundations.py` | 3–5 h |
| I | 1 | [The big picture](01_the_big_picture.md) | Say what a Transformer is in one sentence and one paragraph; run … | `code/01_first_taste.py` | — |
| I | 2 | [Math from zero](02_math_from_zero.md) | Learn exactly the math the Transformer uses, no more and no less, … | `code/01_attention_numpy.py` | — |
| I | 3 | [Neural networks from zero](03_neural_networks_from_zero.md) | Understand exactly what a neural network is, how it learns (backpropagation), and … | `code/00_neural_net_numpy.py` | — |
| I | 4 | [Coding from zero: terminal, Python, NumPy, PyTorch](04_coding_from_zero.md) | Learn exactly the programming you need to build a Transformer yourself in … | `code/00_neural_net_torch.py` | — |
| I | 5 | [Sequences before Transformers](05_sequences_before_transformers.md) | Understand how text becomes numbers (tokens and embeddings), how models handled sequences … | — | — |
| I | 6 | [Attention, intuitively and by hand](06_attention_intuition.md) | Understand queries, keys and values deeply enough to compute self-attention with a … | `code/01_attention_numpy.py` | — |
| I | 7 | [The Transformer architecture, walked through the paper](07_transformer_architecture.md) | Understand every box in the paper's Figure 1, why it's there, and … | `code/transformer.py` | — |
| I | 8 | [The math, advanced](08_math_deep_dive.md) | Derive and prove the mathematical claims in the paper, and the ones … | `code/test_transformer.py` | — |
| I | 9 | [LAB: build a Transformer yourself, from a blank terminal](09_build_it_yourself.md) | Starting from an empty folder, type a complete, working Transformer (the exact … | `code/lab_solution/` | 5–7 h |
| I | 10 | [Training and inference in depth](10_training_and_inference.md) | Understand every training choice in the paper's §5 (loss, label smoothing, Adam, … | `code/transformer.py` | — |
| I | 11 | [Using Transformers in practice](11_using_transformers_in_practice.md) | Go from "I built one" to "I can use real ones": the … | `code/04_use_pretrained.py` | — |
| I | 12 | [After the paper: how the Transformer evolved](12_after_the_paper.md) | Connect the 2017 design to today's LLMs: the history, what changed in … | `code/07_modern_blocks.py` | — |
| I | 13 | [Exercises, glossary, references](13_exercises_glossary_references.md) | Check and consolidate Part I: solve 20 exercises by hand and in … | `code/transformer.py` | — |
| II | 14 | [Tokenization from scratch](14_tokenization_from_scratch.md) | Implement byte-pair encoding (BPE) yourself (training, encoding, decoding), check it against the … | `code/08_bpe_from_scratch.py` | — |
| II | 15 | [Backpropagation through a whole Transformer, by hand](15_backprop_by_hand.md) | Derive and implement the forward and backward pass of every Transformer component … | `code/09_transformer_numpy_backprop.py` | — |
| II | 16 | [Probability and information theory for language models](16_probability_and_information_theory.md) | Explain, with derivations and measured numbers, *why* "predict the next token with … | `code/10_information_theory.py` | — |
| II | 17 | [Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA](17_linear_algebra_deeper.md) | Understand the handful of linear-algebra facts that explain why attention heads are … | `code/11_linear_algebra_lora.py` | — |
| II | 18 | [Optimization deep dive: how Transformers actually get trained](18_optimization_deep_dive.md) | Derive SGD → momentum → RMSProp → Adam → AdamW from scratch, … | `code/12_optimization_experiments.py` | — |
| II | 19 | [LAB: build a modern GPT from scratch (decoder-only, Llama-style)](19_build_a_modern_gpt.md) | Starting from an empty folder, type a complete decoder-only Transformer with the … | `code/lab_gpt/` | 3–5 h |
| II | 20 | [Inside a trained Transformer: what the heads and layers actually compute](20_inside_a_trained_transformer.md) | Open a real trained model (GPT-2 small) and the tutorial's own small … | `code/13_interpretability.py` | — |
| II | 21 | [The annotated paper: "Attention Is All You Need", read line by line](21_the_annotated_paper.md) | Read the original paper fluently: for every paragraph, know what it says, … | `code/14_paper_checks.py` | — |
| II | 22 | [Scaling and systems: memory, compute, parallelism, and training on your DGX Spark](22_scaling_and_systems.md) | Predict a training run's memory and time with pencil and paper, verify … | `code/15_systems_memory_and_flops.py` | — |
| II | 23 | [Reproducing the paper: English→German translation end to end](23_reproducing_the_paper.md) | Run the paper's experiment as a complete pipeline, data download → shared … | `code/wmt14/prepare_data.py` | — |
| II | 24 | [Post-training: from language model to assistant (SFT, reward models, RLHF, DPO)](24_post_training.md) | Understand, with derivations and a working small-scale implementation, how a next-token predictor … | `code/16_post_training.py` | — |
| II | 25 | [Efficient attention, long context, and the alternatives (state-space models)](25_efficient_attention_and_ssms.md) | Measure the quadratic wall; derive and implement FlashAttention's forward *and* backward pass … | `code/17_efficient_attention.py` | — |
| II | 26 | [Beyond text: Vision Transformers, audio, and multimodal models](26_beyond_text.md) | See that a Transformer is a general set/sequence processor: turn images into … | `code/18_vision_transformer.py` | — |
| III | 27 | [Linux and SSH for working on a remote GPU machine](27_linux_and_ssh.md) | Live comfortably on a Linux machine you reach over SSH: understand the … | `code/nvidia/ssh_config.example` | — |
| III | 27b | [Networking for ML engineers: Linux networking, file transfer, port forwarding, Docker and Compose](27b_networking_for_ml.md) | Diagnose connections layer by layer; verify dataset transfers; manage SSH forwards and … | `code/nvidia/net_check.sh` | — |
| III | 28 | [The DGX Spark and the NVIDIA platform: what you have and how it fits together](28_dgx_spark_and_nvidia_platform.md) | Know exactly what your DGX Spark is, measured rather than quoted: how … | `code/nvidia/check_gpu.py` | — |
| III | 28b | [The working development environment: configuring the DGX Spark from first boot](28b_spark_workstation_setup.md) | Rebuild a comfortable local development environment and explain where every setting takes … | `code/nvidia/dotfiles/` | — |
| III | 28c | [Spark command patterns and the three Brev runs](28c_spark_command_patterns.md) | Complete the Chapter 28b configuration reference with the orchestrator patterns, historical cloud … | `code/nvidia/{wait_for.sh,gpuq,preview_old_logs.sh}` | — |
| III | 29 | [The NVIDIA development environment on the DGX Spark](29_nvidia_dev_environment.md) | Starting from a fresh DGX Spark, end with a reproducible PyTorch-CUDA environment … | `code/nvidia/setup_spark.sh` | — |
| III | 30 | [Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog](30_containers_and_ngc.md) | Understand why DGX systems are container-first; run NVIDIA's NGC PyTorch container on … | `code/nvidia/Dockerfile` | — |
| III | 31 | [CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton](31_cuda_for_pytorch_users.md) | Reason about why a GPU kernel is fast or slow from the … | `code/nvidia/cuda_basics.py` | — |
| III | 32 | [Profiling and optimizing training and inference on the GPU](32_profiling_and_optimization.md) | Find where a training or inference loop spends its time and memory … | `code/nvidia/profile_train.py` | — |
| III | 33 | [NVIDIA's AI frameworks and the inference stack: NeMo, TensorRT-LLM, Triton Inference Server, NIM, vLLM, NCCL](33_nvidia_ai_frameworks.md) | Know what each NVIDIA framework is for and when to use it … | `code/nvidia/serve_hf_model.py` | — |
| III | 34 | [Cloud GPUs with NVIDIA Brev: renting an H200 for the big runs](34_brev_cloud_gpus.md) | Know what NVIDIA Brev provisions and how it bills; read its live … | `code/nvidia/brev_bootstrap.sh` | — |
| II | 35 | [After the paper II: reasoning, agents, retrieval, and mixture-of-experts](35_reasoning_agents_rag_moe.md) | Understand the four lines of work that turned next-token predictors into the … | `code/19_moe_rag_agents.py` | — |
| IV | 36 | [Running your own experiments: one GPU to many](36_experiments_one_gpu_to_many.md) | Design, launch, track and compare your own experiments; drive the same training … | `code/nvidia/experiment.py` | — |
| IV | 37 | [Capstone: your training runs](37_capstone_training_runs.md) | Execute, diagnose, measure and evaluate three training runs yourself: a GPT scaling … | `code/capstone/` | — |
| IV | 38 | [Study guide: how to learn all of this](38_study_guide.md) | Choose a realistic path through the program, know exactly when you are … | `code/research/anki_export.py` | — |
| V | 39 | [Data engineering for pre-training: from raw text to a training-ready corpus](39_data_engineering.md) | Turn real text into an inspected, cleaned, tokenized corpus that the lab … | `code/data/{inspect_corpus.py,clean.py,dedup_minhash.py,train_tokenizer.py,tokenize_shards.py,loader.py,test_data.py}` | — |
| V | 40 | [Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4](40_numerics_and_mixed_precision.md) | Explain what a number format preserves, locate where a training step rounds, … | `code/numerics/{float_formats.py,error_experiments.py,mixed_precision_train.py,nan_hunter.py,test_numerics.py,worked_examples.py}` | — |
| V | 41 | [Quantization and deployment: int8, int4 and NVFP4 on the Spark](41_quantization_and_deployment.md) | Quantize a real layer by hand, understand what the errors mean, use … | `code/quant/quantize_basics.py` | — |
| V | 42 | [Evaluation: how do you know a model is good?](42_evaluation.md) | Build an evaluation toolkit that measures language modelling, benchmark performance, translation and … | `code/eval/` | — |
| V | 43 | [Reinforcement learning for post-training: from policy gradient to PPO and GRPO](43_rl_for_post_training.md) | Derive the gradient that turns a scored response into a language-model update; … | `code/rl/{policy_gradient.py,ppo_min.py,grpo_min.py,toy_env.py,test_rl.py}` | — |
| V | 44 | [Debugging training runs: a bug gallery with reproductions](44_debugging_training_runs.md) | Recognize training failures, reproduce them cheaply, locate the first broken assumption, and … | `code/debug/diagnostics.py` | — |
| V | 45 | [Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built](45_reading_real_code.md) | Open a real Transformer implementation, trace a request from token IDs to … | `code/reading/map_nanogpt.md` | — |
| V | 46 | [The Hugging Face ecosystem end to end: hub, datasets, tokenizers, transformers, accelerate, peft, trl](46_huggingface_ecosystem.md) | Rebuild the tutorial's data, tokenization, supervised fine-tuning, adapters, preference training and verifiable-reward … | `code/hf/{build_sft_dataset.py, train_tokenizer_hf.py, trainer_sft.py, peft_lora.py, trl_sft_dpo_grpo.py, safetensors_reader.py, inspect_hf.py, compare_ch24.py, test_hf.py}` | — |
| VI | 47 | [How research actually works: an experiment, end to end](47_how_research_works.md) | Turn a curiosity into a falsifiable experiment, an auditable result, a bounded … | `code/research/ch47_experiment.py` | — |
| VI | 48 | [Research taste: finding questions worth answering](48_research_taste.md) | Turn observations into falsifiable questions, choose a small portfolio under your actual … | `code/research/taste_experiment.py` | — |
| VI | 49 | [Reproducing papers: the fastest way to learn, and your first public work](49_reproducing_papers.md) | Turn one paper claim into a bounded experiment, explain discrepancies, and produce … | `code/research/scaling49.py` | — |
| VI | 50 | [Producing public work: repos, write-ups, posts, talks](50_producing_public_work.md) | Turn an experiment into a claim another person can inspect, rerun, criticize … | `code/research/` | — |
| VI | 51 | [Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton](51_contributing_to_open_source.md) | Find a suitable open issue, reproduce its contract, prepare a small reviewable … | `code/research/` | — |
| VI | 52 | [Your first original research project: a 12-week plan](52_your_research_project.md) | Choose a question your resources can resolve, run a pilot that can … | `code/research/power_sim.py` | — |
| VI | 53 | [The path to a top research lab: roles, signals, preparation](53_path_to_a_research_lab.md) | Choose a research role, build evidence that matches its work, prepare for … | `code/research/ch53_evidence.py` | — |
| VI | 54 | [Thinking and communicating like a researcher: claims, explanations, talks, discussions](54_communicating_like_a_researcher.md) | State a result as a precise, honestly hedged claim; explain it at … | `code/research/claim_tools.py` | — |
| VI | 55 | [Safety, alignment and responsible research](55_safety_alignment_and_responsible_research.md) | State the alignment problem precisely and connect it to a failure you … | `code/research/safety_eval.py` | — |
| VI | 56 | [Running local LLMs on the DGX Spark](56_running_local_llms.md) | Explain, launch, measure and stop a local language-model service; choose its memory, … | `code/local_llms/README.md` | — |
| VI | 57 | [Nemotron — NVIDIA's open model family, and Nemotron 3.5 Lightning on the DGX Spark](57_nemotron.md) | Explain the Nemotron family, reconstruct Lightning's architecture and memory arithmetic from its … | `code/nemotron/README.md` | — |
| VI | 58 | [Building evaluations from scratch](58_building_evals_from_scratch.md) | Design a measurement question, write and inspect its items, implement its scorers … | `code/evals/harness.py` | A multi-session laboratory. Read and implement the measurement contract before spending model compute. Actual reference-run durations are recorded below; they are not estimates of your learning time. |
| VI | 59 | [Evaluating systems — judges, RAG, agents, long context, safety, code, humans](59_evaluating_systems.md) | Build a system evaluation that separates retrieval, generation, judging, tool use, execution, … | `code/evals/ch59_{metrics,data,run,rag,plugin,sandbox,examples,report}.py` | Work through the mathematical examples first, then the measured experiments, then the research exercise. Model runs have an eight-minute hard limit each; CPU indexing is separate. Actual run durations are recorded below and in runs/59/REPORT.md. |
| VI | 60 | [Testing ML code — unit, property, regression, training and inference tests](60_testing_ml_code.md) | Build a runnable CPU test suite for this repository, explain what each … | `code/evals/tests_examples/` | Work through the sections in separate sessions. The reference tests are short CPU jobs; deriving the assertions and investigating deliberate failures is the substantial work. |
| VI | 61 | [Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost](61_eval_and_test_infrastructure.md) | Turn an evaluation into an auditable decision pipeline: validate its inputs, quantify … | `code/evals/data_checks.py` | Work through one section per session; the machine timings below are measurements, not estimates of reading time. |
| VI | 62 | [Project — the test and eval suite for this repository, built](62_project_test_and_eval_suite_for_this_repo.md) | Run, inspect, and extend a repository test suite whose assertions have independent … | `code/evals/suite/` | Work in separate reading, CPU-testing, and GPU-evaluation sessions. Measured execution times appear below; reading and exercise time is a learner-dependent planning allowance, not a benchmark. |
| VI | 63 | [Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics](63_evaluating_research_claims.md) | Reconstruct the argument behind an evaluation table, run a controlled ablation, distinguish … | `code/evals/claims63.py` | Work in separate reading, experiment and review sessions. Training durations below are measured CPU times, not estimates of how long thoughtful review takes. |
| VI | 64 | [AI research as science — epistemics, measurement and the researcher's standards](64_ai_research_as_science.md) | Treat an evaluation as a measuring instrument, distinguish observations from inferences, and … | `code/research/standards.md` | — |

<!-- END GENERATED PROGRAM MAP -->

## 2. Commands

All command rows in this section are **[expected] (unverified here)** unless explicitly identified as this reference's verification commands. They are source-checked reminders, not a shell script to paste from top to bottom. Text such as `FILE`, `DIR`, `PID`, `NAME`, `TYPE` or `SCRIPT` is a placeholder you replace; the shell does not replace it for you. Angle-bracket placeholders in chapter examples are also explanatory text, not literal shell syntax. Paths and filenames are case-sensitive.

### Shell: files, text, processes and status

Source: [Chapter 27 §§27.1–4, 27.8](27_linux_and_ssh.md), [Chapter 28b §28b.3](28b_spark_workstation_setup.md).

| Command / syntax | Meaning and the boundary to remember | Chapter |
|---|---|---|
| `pwd` | Print the current working directory. | 27.1 |
| `hostname` | Name this machine before interpreting an output or editing a path. | 27.1 |
| `uname -m` | Print CPU architecture. | 28.2 |
| `ls -lah` | List entries including dotfiles, sizes and permissions. | 27.3 |
| `cd DIR` | Change this shell's working directory. | 27.2 |
| `mkdir -p DIR` | Create a directory and missing parents. | 27.3 |
| `less FILE` | Read a long file without changing it. | 27.2 |
| `tail -f FILE` | Follow newly appended log lines. | 27.6 |
| `rg 'PATTERN' DIR` | Search text for a pattern. | 28b.3 |
| `COMMAND > FILE 2>&1` | Write output and errors into one log. | 27.2 |
| `pgrep -af PATTERN` | Find process IDs and full command lines. | 27.4 |
| `free -h` / `df -h` | Inspect RAM and filesystem capacity respectively. | 27.4 |

### SSH, tmux and rsync: keep the two machines straight

Source: [Chapter 27 §§27.5–6](27_linux_and_ssh.md), [Chapter 27b §§27b.6–7](27b_networking_for_ml.md), sync script (not included in public edition).

| Command / syntax | Meaning and gotcha | Chapter |
|---|---|---|
| `ssh -o BatchMode=yes learner@192.0.2.11` | Connect using configured keys without an interactive password prompt. | 27.5; AUTHORING |
| `ssh -v learner@192.0.2.11` | Print connection diagnostics. | 27.10 |
| `ssh -G spark` | Show resolved SSH configuration for the alias. | 28b.7 |
| `tmux new -s train` | Start a named remote terminal session. | 27.6 |
| `tmux ls` | List sessions on the current host. | 27.6 |
| `tmux attach -t train` | Rejoin the named session. | 27.6 |
| `rsync -az --exclude .venv SOURCE DEST` | Copy source/data while excluding the environment. | AUTHORING; 27b.6 |
| `sha256sum FILE` | Compute a content fingerprint. | 27b.6 |

### Git: inspect before recording

Source: [Day 0 Git](00_primer_git.md), [Chapter 28b §28b.13](28b_spark_workstation_setup.md), [Chapter 50 §50.6b](50_producing_public_work.md), [Chapter 51 §51.4](51_contributing_to_open_source.md).

| Command / syntax | Meaning and gotcha | Chapter |
|---|---|---|
| `git status --short` | Inspect changed and untracked paths before a task. | 28b.13 |
| `git diff` | Review unstaged changes. | 50.6b |
| `git add FILE` | Stage one intended file. | 28b.13; 50.6b |
| `git commit -m 'MESSAGE'` | Record staged contents with an explanation. | 50.6b |
| `git diff --check` | Detect whitespace errors in the diff. | 51.4 |

### Python, uv and pytest: use the intended interpreter

Source: [Chapter 4 §§4.2–9](04_coding_from_zero.md), [Chapter 29](29_nvidia_dev_environment.md), [Chapter 28b §28b.6](28b_spark_workstation_setup.md).

| Command / syntax | Meaning and gotcha | Chapter |
|---|---|---|
| `source .venv/bin/activate` | Put the project environment first on PATH in this shell. | 4.2; 29.3 |
| `.venv/bin/python -c 'import sys; print(sys.executable)'` | Print the actual interpreter path. | 28b.6; 29.7 |
| `uv pip install --python .venv/bin/python PACKAGE` | Install into the named environment after deciding the dependency is needed. | AUTHORING; 28b.6 |
| `uv pip freeze --python .venv/bin/python` | Record installed package versions. | 28b.6 |
| `OMP_NUM_THREADS=4 .venv/bin/python SCRIPT` | Bound CPU thread use for a local script. | AUTHORING; 28b.4 |
| `.venv/bin/python -m pytest code/test_transformer.py -q` | Run the core tests using the selected interpreter. | 29.6; 8.12 |
| `.venv/bin/python SCRIPT --help` | Read that script's supported arguments before adapting a chapter command. | 4.9; 36.2 |

### Docker and Compose: inspection without taking ownership of services

Source: [Chapter 30 §§30.3–6](30_containers_and_ngc.md) and [Chapter 27b §§27b.8–9](27b_networking_for_ml.md).

| Command | Meaning and gotcha | Chapter |
|---|---|---|
| `docker info` | Inspect the daemon and runtimes. | 30.4 |
| `docker images` | List local images. | 30.3–4 |
| `docker ps` | List running containers. | 30.7 |
| `docker compose version` | Check that the Compose subcommand is available. | 27b.8 |
| `docker network ls` | Inspect Docker networks. | 27b.8 |
| `docker compose -f code/nvidia/docker-compose.yml config` | Resolve the chapter configuration without launching its services. | 30.6 |

Day 0 execution is limited to `hello-world`, `alpine:3` and `python:3.12-slim`, with `day0-*` names and cleanup of those demonstrations only. This reference needs no containers. Never treat the author's existing image or service as disposable exercise material. Inspect Compose configuration before following a later chapter's startup instructions; its images and GPU use exceed the Day 0 scope.

### GPU inspection and cooperative ownership

Source: [Chapter 28 §§28.10–11](28_dgx_spark_and_nvidia_platform.md), [Chapter 29 §29.2](29_nvidia_dev_environment.md), [Chapter 31](31_cuda_for_pytorch_users.md), [AUTHORING.md](../AUTHORING.md).

| Command / pattern | Meaning and gotcha | Chapter |
|---|---|---|
| `nvidia-smi` | Inspect GPU identity, utilization and processes. | 28.11 |
| `nvidia-smi -L` | List GPU devices. | 34.10 |
| `uptime` | Inspect host load before work. | AUTHORING; 27.4 |
| `/usr/local/cuda-13.0/bin/nvcc --version` | Inspect the archived toolkit path on this Spark. | 29.2 |
| `flock ~/file.transformer/.gpu.lock timeout 300 COMMAND` | Serialize cooperating jobs and bound execution. | AUTHORING; 27.8 |
| `lslocks` | Inspect held locks. | 28b.12 |

### torchrun and DDP

Source: [Chapter 22 §§22.7–10](22_scaling_and_systems.md), [Chapter 36 §§36.7–8](36_experiments_one_gpu_to_many.md).

| Command / pattern | Meaning and gotcha | Chapter |
|---|---|---|
| `torchrun --standalone --nproc_per_node=4 code/train_gpu.py ...` | Chapter pattern for four local workers on an approved four-GPU host. | 34.10; 36.7 |
| `NCCL_DEBUG=INFO COMMAND` | Add communication diagnostics to a distributed launch. | 36.7–8 |
| `TORCH_DISTRIBUTED_DEBUG=DETAIL COMMAND` | Add distributed debugging detail temporarily. | 28b.4; 36.7 |
| `MULTIGPU_SESSION_APPROVED=1 bash code/nvidia/multi_gpu_session.sh` | Run the gated session only after explicit cloud approval. | 36.8 |

### Brev CLI and transfers

Source: [Chapter 34 §§34.3, 34.6, 34.8](34_brev_cloud_gpus.md), [brev_sync.sh](../code/nvidia/brev_sync.sh), [brev_bootstrap.sh](../code/nvidia/brev_bootstrap.sh).

| Command / pattern | Meaning and gotcha | Chapter |
|---|---|---|
| `brev ls` | Inspect instances in the active organization. | 34.3 |
| `brev search --gpu-name H100` | Search the live catalog. | 34.2–3 |
| `brev create NAME --type TYPE --dry-run` | Review matching allocation intent without creating the instance. | 34.3 |
| `brev create NAME --type TYPE` | Allocate only after explicit approval of cost and lifetime. | 34.3; AUTHORING |
| `brev shell NAME` | Connect to the selected instance. | 34.3 |
| `bash code/nvidia/brev_bootstrap.sh --dry-run` | Inspect bootstrap choices on the intended machine. | 34.6 |
| `bash code/nvidia/brev_sync.sh --help` | Read the project's push/pull interface before moving data. | 34.6–8 |
| `brev delete NAME` | End the instance after copying and checking needed artifacts. | 34.8 |

### Jupyter, TensorBoard and tunnels

Source: [Chapter 27 §27.7](27_linux_and_ssh.md), [Chapter 29 §29.7](29_nvidia_dev_environment.md), [Chapter 36 §36.4](36_experiments_one_gpu_to_many.md).

| Command / pattern | Meaning and gotcha | Chapter |
|---|---|---|
| `jupyter lab --no-browser --port 8888 --ip 127.0.0.1` | Start the server on the remote host's loopback interface using the intended environment. | 27.7 |
| `jupyter lab list` | Find your running server URL. | 27.7 |
| `ssh -N -L 8888:localhost:8888 learner@192.0.2.11` | On the laptop, forward its port to the Spark's Jupyter port. | 27.5 |
| `.venv/bin/tensorboard --logdir runs/36 --port 6006 --host 127.0.0.1` | Serve metrics from the named run directory on the host where those files exist. | 36.4 |
| `ssh -L 6006:localhost:6006 -L 8000:localhost:8000 spark` | Chapter tunnel pattern for metrics and a service. | 27b.9 |

### Codex launcher

Source: runs/codex_launch.sh (local/historical artifact omitted), not a generic command assumed to exist in every checkout. The launcher selects a job-specific prompt and output directory and invokes `codex exec` in the background. Non-interactive execution is documented in the [official OpenAI documentation](https://developers.openai.com/codex/noninteractive). This sheet's launcher descriptions are checked against the local script; no model job was launched during verification.

| Command / pattern | Meaning and gotcha | Source |
|---|---|---|
| `bash -n runs/codex_launch.sh` | Check Bash syntax without running the launcher. | Launcher; 27.8 |
| `less runs/codex_ch36_prompt.md` | Read the existing job prompt before choosing that job. | Launcher job `36` |
| `bash runs/codex_launch.sh 36` | Launch the existing Chapter 36 job intentionally. | Launcher case `36` |
| `tail -f runs/36/codex.log` | Follow that job's combined log. | Launcher output mapping |
| `MODEL=MODEL_ID bash runs/codex_launch.sh 36` | Override the script's default model only with an available model ID. | Launcher `MODEL` assignment |


## 3. Formulas

Read tensor dimensions before arithmetic. `⊙` means elementwise multiplication; `⊤` means transpose. Logs are natural unless a base is shown. Approximate capacity formulas are not benchmarks.

### Model and loss equations

| Quantity | Formula | Symbols, conditions and derivation |
|---|---|---|
| Scaled dot-product attention | $A=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)$; $O=AV$ | $Q,K,V$: queries, keys, values; $d_k$: key width; $M$: additive mask; normalize each query row. [6.3, 8.5](08_math_deep_dive.md). |
| Stable softmax | $p_i=e^{z_i-m}/\sum_j e^{z_j-m}$, $m=\max_j z_j$ | $z_i$: score/logit; $p_i$: probability. Subtracting the maximum preserves probabilities while reducing overflow. [2.9](02_math_from_zero.md). |
| Why scaling works | $\operatorname{Var}(q\cdot k)=d_k$ before division | Coordinates are independent, zero-mean and unit-variance in this argument; learned vectors need not exactly satisfy these assumptions. [8.2](08_math_deep_dive.md). |
| Causal or padding mask | $M_{ij}=0$ if allowed, $-\infty$ otherwise | $i$: query position; $j$: key position. A causal mask forbids future positions; padding uses validity. An entirely forbidden row has no valid softmax distribution. [6.5](06_attention_intuition.md). |
| Multi-head attention | $\operatorname{Concat}(O_1,\ldots,O_h)W^O$ | $h$: head count; $O_i$: attention result for head $i$; $W^O$: learned output projection. Concatenation joins features, not tokens. [8.8](08_math_deep_dive.md). |
| LayerNorm | $\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$ | $\mu,\sigma^2$: mean/variance across one token's features; $\gamma,\beta$: learned scale/shift; $\epsilon$: stabilizer. [3.10, 15.5](15_backprop_by_hand.md). |
| RMSNorm | $\gamma\odot x/\sqrt{d^{-1}\sum_i x_i^2+\epsilon}$ | $d$: feature width; $\gamma$: learned scale; no mean subtraction. This is not normalization across examples in a batch. [12.4](12_after_the_paper.md). |
| Original FFN | $\max(0,xW_1+b_1)W_2+b_2$ | $W_1,W_2$: expansion/contraction matrices; $b_1,b_2$: biases. The same network acts separately at every position. [7.5](07_transformer_architecture.md). |
| SwiGLU | $(\operatorname{SiLU}(xW_g)\odot xW_u)W_d$ | $W_g,W_u,W_d$: gate, up and down projections; $\operatorname{SiLU}(a)=a\operatorname{sigmoid}(a)$. [12.5](12_after_the_paper.md). |
| Sinusoidal position encoding | $PE_{p,2i}=\sin(p/10000^{2i/d})$, $PE_{p,2i+1}=\cos(p/10000^{2i/d})$ | $p$: position; $i$: feature pair; $d$: model width. Frequencies vary across pairs and the encoding is added to embeddings. [7.4, 8.7](08_math_deep_dive.md). |
| Rotary position embedding | $q'_p=R_pq_p$, $k'_s=R_sk_s$; $(q'_p)^\top k'_s=q_p^\top R_{s-p}k_s$ | $R_p$: blockwise planar rotation at position $p$; $s$: key position. Relative displacement enters the dot product. [17.4](17_linear_algebra_deeper.md). |
| Cross-entropy | $L=-\frac1n\sum_{t=1}^n\log p(y_t\mid x_{\le t})$ | $n$: scored target tokens; $y_t$: target; $p$: predicted probability with the appropriate shifted context. Exclude padding from numerator and denominator. [10.2, 16.4](16_probability_and_information_theory.md). |
| Label smoothing | $q_y=1-\epsilon_{ls}$; $q_{j\ne y}=\epsilon_{ls}/(V-1)$; $L=-\sum_j q_j\log p_j$ | $V$: vocabulary size; $y$: true class; $\epsilon_{ls}$: smoothing mass. This repo distributes mass over other classes; PyTorch's built-in convention differs. [10.3](10_training_and_inference.md); `label_smoothed_loss`. |
| Perplexity and bits/character | $\mathrm{PPL}=e^L$; $\mathrm{BPC}=L/\ln2$ for character targets | $L$: mean negative log-likelihood in nats. BPC needs a character denominator; token losses from different tokenizers are not directly comparable. [16.7–8](16_probability_and_information_theory.md). |
| LoRA update | $W'=W+(\alpha/r)BA$ | $W$: frozen output-by-input weight; $B,A$: trainable low-rank factors; $r$: rank; $\alpha$: scaling. Row-vector code transposes this convention. [17.9](17_linear_algebra_deeper.md). |

### Optimization equations

| Quantity | Formula | Symbols, conditions and derivation |
|---|---|---|
| Adam moments | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$; $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ | $g_t$: gradient; $m_t,v_t$: moving first/second moments; $\beta_1,\beta_2$: decay factors; operations are elementwise. [18.3](18_optimization_deep_dive.md). |
| Bias correction and Adam step | $\hat m_t=m_t/(1-\beta_1^t)$; $\hat v_t=v_t/(1-\beta_2^t)$; $\theta_t=\theta_{t-1}-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ | $t$: update index starting at one; $\theta$: parameters; $\eta_t$: learning rate; $\epsilon$: numerical stabilizer. [10.4](10_training_and_inference.md). |
| AdamW | $\theta_t=(1-\eta_t\lambda)\theta_{t-1}-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ | $\lambda$: decoupled weight decay; decay is outside the moment-normalized gradient. Parameter groups determine which tensors decay. [18.7](18_optimization_deep_dive.md). |
| Noam schedule | $\eta_t=d^{-1/2}\min(t^{-1/2},tw^{-3/2})$ | $d$: model width; $w$: warmup updates; $t>0$: update index. Optional implementation multipliers must be recorded separately. [10.5](10_training_and_inference.md). |
| Warmup then cosine | $\eta_t=\eta_{\max}t/w$ during warmup; then $\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})[1+\cos(\pi u)]$ | $u=(t-w)/(T-w)$: decay progress; $T$: final update; $w$: warmup boundary. Check code's indexing and endpoint clamps. [18.4](18_optimization_deep_dive.md); Chapter 19 Step 9. |
| Gradient clipping | $g'=g\min(1,c/\lVert g\rVert_2)$, with zero gradient unchanged | $g$: concatenated gradient; $c$: norm cap. This rescales a large gradient; it cannot repair incorrect loss masking. [18.6](18_optimization_deep_dive.md). |
| Effective batch | $B_{\mathrm{eff}}=B_{\mathrm{micro}}AW$ | $B_{\mathrm{micro}}$: examples per worker microbatch; $A$: accumulation count; $W$: workers; multiply by scored sequence length for tokens. [22.7](22_scaling_and_systems.md). |

### Compute, bytes and speed

A FLOP is one floating-point operation; these estimates count multiply-add as two. Bandwidth is bytes/second; arithmetic intensity is operations/byte. Activations are intermediate values needed for backward computation.

| Quantity | Formula / reference | Symbols, conditions and derivation |
|---|---|---|
| Dense training work | $F\approx6ND$ | $N$: trainable dense-model parameters; $D$: processed tokens; $F$: operations. Attention and other overhead can matter, especially at long contexts. [8.14, 22.5](22_scaling_and_systems.md). |
| Base encoder layer | $4d^2+2df+f+9d$ | $d$: model width; $f$: FFN width; includes attention/FFN biases and two affine LayerNorms. [8.12](08_math_deep_dive.md). |
| Base decoder layer | $8d^2+2df+f+15d$ | Same $d,f$; two attention modules and three affine LayerNorms, for the encoder–decoder implementation. [8.12](08_math_deep_dive.md). |
| Base parameter total | $6(4d^2+2df+f+9d)+6(8d^2+2df+f+15d)+Vd=63{,}082{,}496$ | $d=512$, $f=2048$, $V=37{,}000$ with tied embeddings; no learned sinusoidal parameters. Paper Table 3 says 65M; discrepancy unresolved. [8.12, 21.12](21_the_annotated_paper.md). |
| Adam training-state estimate | $M\approx16N+M_{\mathrm{act}}$ bytes | $N$: parameters; $M_{\mathrm{act}}$: activations. Budget assumes fp32 weights, gradients and two moments; precision/sharding/workspaces change actual memory. [22.2–3](22_scaling_and_systems.md). |
| KV-cache storage | $M_{KV}=2LBTH_{KV}d_hb$ | $L$: layers; $B$: sequences; $T$: cached tokens; $H_{KV}$: KV heads; $d_h$: head width; $b$: bytes/value; two stores for K and V. [22.4](22_scaling_and_systems.md). |
| Weight-bandwidth decode bound | $R\lesssim\mathrm{BW}/(Nb)$ at batch one | $R$: generated tokens/s; BW: effective bytes/s; $N$: weights read per token; $b$: bytes/weight. Ignores cache traffic and other overhead. [22.11, 33.4](33_nvidia_ai_frameworks.md). |
| Ring all-reduce traffic | $V_{\mathrm{sent}}=2(W-1)S/W$ per worker | $W$: workers; $S$: gradient payload bytes. Equal receive volume is separate; this is a ring model, not proof of NCCL's chosen algorithm. [36.8](36_experiments_one_gpu_to_many.md). |
| Roofline | $P\le\min(P_{\mathrm{compute}},\mathrm{BW}\times I)$ | $P$: operations/s; $I$: operations/byte; BW: bytes/s; $P_{\mathrm{compute}}$: compute ceiling for that precision. [31.3](31_cuda_for_pytorch_users.md). |
| Scaling efficiency | $E_W=(R_W/R_1)/W$ | $R_W$: aggregate throughput on $W$ workers; $R_1$: comparable baseline. Specify weak/strong scaling and cumulative/steady timing. [36.8](36_experiments_one_gpu_to_many.md). |

## 4. Canonical measured numbers

These are **archived measurements dated 2026-10-06**, transcribed from [AUTHORING's canonical table](../AUTHORING.md) and the named chapter evidence. No fresh GPU measurements were made. The authoring table contains Spark, H100 and parameter-count summaries; the L40S and test-count rows below are explicitly additional chapter records, not newly declared canonical values. TFLOPS means trillions of floating-point operations per second; GB/s uses decimal bytes in the bandwidth records.

| Platform / quantity | Recorded value | Workload and limitation | Source |
|---|---|---|---|
| Spark bf16 matrix multiplication | **98 TFLOPS** summary; raw **97.65** | Warmed square 8192³ multiplication. Earlier shapes/runs span 83–100; 4096³ measured 83.6. This is achievable measured throughput, not vendor peak. | AUTHORING; 28.8 |
| Spark memory bandwidth | **246 GB/s copy; 262 GB/s read** | Copy counts read plus write traffic. Chapter 28 raw values are 245.4 and 261.9; 246 is the author's cross-run summary convention. | AUTHORING; 28.4 |
| Spark eager training | **63.5K target tokens/s**; raw **63,524** | d384/L6, six query heads, two KV heads, FFN1024, B64/T512, character vocabulary, eager bf16, cumulative timing. | AUTHORING; 28.8 |
| Spark optimized training comparator | **≈315K tokens/s** | Separate SDPA+compile measurement after warmup; never replace the eager result with this number without changing the workload label. | AUTHORING; 32.9 |
| H100 bf16 matrix multiplication | **802 TFLOPS**; raw **802.1** | 4096³; 8192³ separately measured 742.5. Shape and warmup affect comparisons. | AUTHORING; 34.7; `runs/h100/session.log` |
| H100 copy bandwidth | **2767 GB/s** | Device-to-device read-plus-write traffic; compare with Spark copy, not read-only accounting. | AUTHORING; 34.7 |
| H100 WMT14 base rehearsal | **0.143 s/step; 43 s for 300 updates** | A bounded rehearsal, not a completed paper reproduction. Four hours for 100K steps is an extrapolation excluding overhead changes. | AUTHORING; 34.7 |
| Spark WMT14 step time | **No canonical measured value established** | Do not invent one by dividing the H100 result by the GEMM ratio; translation includes other work. | AUTHORING |
| Tied-vocabulary base model | **63,082,496 parameters** | V=37,000 implementation; paper Table 3's 65M discrepancy remains unresolved. | AUTHORING; 8.12; 21.12 |
| 4×L40S host, small per-GPU workload | **29,913 / 50,682 / 39,556 tokens/s** at one/two/four GPUs | Chapter 36 run 1, 1,024 tokens/GPU/step, cumulative rates; four GPUs were slower than two. | 36.8; `runs/multigpu/` |
| 4×L40S host, larger workload | **197,956 / 358,191 / 416,601 tokens/s** | Run 2, batch 32 × block 512 per GPU, 60 steps; four-GPU speedup 2.105× and efficiency 0.526. | 36.8; `runs/multigpu2/` |
| Spark environment test snapshot | **228 passed, 1 skipped in 41.32s** | Historical Chapter 29 suite snapshot. Added tests change totals; this is not today's checkout acceptance count. | 29.6 |
| H100 test snapshot | **234 passed, 2 skipped in 74.94s** | Historical cloud suite; Chapter 34 also retains an earlier Spark comparison of 169 passed, 1 skipped, 33 s. | 34.6–7 |
| Container-specific tests | **18 passed in 4.78s** | The Chapter 30 built-image scope; not the entire tutorial suite. No container was launched for this sheet. | 30.10 |
| Experiment helper tests | **10 passed in 1.48s** | Chapter 36 configuration/tracking helper scope; separate from model and distributed acceptance. | 36.3 |

## 5. File map

Directory purposes follow chapter Code headers and the local inventory. Use [`code/README.md`](../code/README.md) for the test contract and nested READMEs for individual labs. Imported caches and generated HTML may be absent from fresh clones.

```text
file.transformer/
├── AUTHORING.md       Writing rules, machine boundaries and canonical measurements.
├── MENTOR.md          Prediction, experiment, critique and feedback cadence.
├── README.md          Repository entry and project overview.
├── .git/              Git object/history metadata; not the experiment output store.
├── .venv/             This machine's Python environment; do not sync across architectures.
├── tutorial/          Chapters, companions, Day 0 pages and navigation material.
│   └── figures/       Figures referenced by the chapters.
├── code/              Executable lessons, reusable implementations and tests.
│   ├── day0/          Day 0 tools, including the map generator and its CPU tests.
│   ├── lab_solution/  Reference implementation for the original Transformer lab.
│   ├── lab_gpt/       Modern decoder-only GPT, training, generation and checkpoints.
│   ├── wmt14/         Translation data preparation, training, decoding and scoring.
│   ├── nvidia/        Spark, networking, containers, profiling, cloud and experiment tools.
│   ├── capstone/      Reader-run scaling and LoRA helpers, proofs and notes template.
│   ├── data/          Corpus inspection, cleaning, deduplication, shards and loading.
│   ├── numerics/      Floating-point formats, precision experiments and nonfinite checks.
│   ├── quant/         Quantization, quality evaluation and decode experiments.
│   ├── eval/          Perplexity, uncertainty, contamination and evaluation reporting.
│   ├── rl/            Policy-gradient, PPO and GRPO learning examples.
│   ├── debug/         Small reproductions of training failures.
│   ├── reading/       Source tours and cross-implementation inspection helpers.
│   ├── hf/            Hub/library versions of data, adaptation and post-training tasks.
│   ├── research/      Experiment scripts, logs, critique prompts, rubrics and portfolio templates.
│   └── prereq/        Short dependency-free bridges into the prerequisite material.
├── notebooks/         Notebook routes through the main and imported lessons.
├── paper/             Original Transformer paper, text extraction and indexed PDF library.
│   └── explainers/    Plain-language companions to the indexed papers.
├── prereq/            Imported mathematics, Python, Linux and reconstruction course.
│   ├── lessons/       Main prerequisite lesson sequence.
│   ├── projects/      Worked reconstruction and measurement projects.
│   ├── documents/     Scoped paper/mechanism recreations and their tutorials.
│   ├── research/      Deeper neural-network and classical-ML material.
│   ├── linux/         Linux lessons, projects and networking material.
│   └── harness/       State-machine and tool-execution lessons.
└── runs/              Logs, measurements, checkpoints, reports and job prompts.
    ├── day0/          This reference's generation, tests and source-check evidence.
    └── research/      Learner artifacts and logs organized by chapter.
```

## 6. Workflows

These are procedures to choose deliberately, not unattended automation. Commands below are **[expected] (unverified here)** except the map/test commands reported in section 1 and the verification report. A **checkpoint** stores training state for continuation; a **seed** controls pseudorandom choices. A reproducible experiment also needs the data, configuration, code revision and evaluation protocol.

### Run a chapter and know what you ran

| Step | Action | Visible evidence / source |
|---|---|---|
| Locate | Read the Level, Goal and Code header; repair the prerequisite blocking this task. | Header and section map; 1.10 |
| Orient | Check `hostname`, `pwd` and the interpreter path before launching. | Host, path and interpreter recorded; 27.1; 28b.6 |
| Predict | Write what should change and in which direction before execution; name the control and metric. | Dated prediction; MENTOR; 47.3 |
| Bound | Read the script's help and chapter budget. Prefer the documented smoke/quick mode where one exists. | Reviewed command; AUTHORING; 36.2 |
| Execute | Use the documented arguments, CPU thread bound and GPU lock when required. | Raw output under the chosen run directory; 36.3–4 |
| Verify | Run that component's tests and inspect its artifact. | Test scope and artifact check; 9; 44 |
| Interpret | Compare the result with the prediction and baseline; explain disagreement before enlarging the run. | Result table and limited claim; 47.6 |
| Critique | Submit the log, abstract and table using the fixed prompt, then write your response. | Critique and next decision; MENTOR |

### Run a bounded GPU job on the Spark

From the laptop, connect with the explicit SSH command in section 2. On the Spark, enter `~/file.transformer`, inspect `nvidia-smi` and `uptime`, and wait if another user's workload is active. Work only inside that project. The following is the documented lock pattern applied to the existing short environment verification script; it is an **unexecuted Day 0 recipe**, not a new measurement:

```bash
cd ~/file.transformer
flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/nvidia/verify_env.py
```

The script performs a short GPU check, so it belongs under the lock even though its name sounds like passive inspection. Keep GPU demonstrations below two minutes. A timeout limits the child after it starts; it does not limit how long `flock` waits. If the command fails, retain its diagnostics, check Chapter 29 §29.9, and do not reinstall drivers or use sudo as a reflex. Long training belongs to the reader's separately planned Chapter 37 session, with its own ownership and budget decisions.

### Sync laptop and Spark without moving the environment

The following **[expected]** recipes apply AUTHORING's rsync convention to the Day 0 source and evidence paths. Run them from the laptop root. A trailing slash on `code/day0/` means copy its contents into the destination directory. The first direction transfers source; the second retrieves the Spark's evidence into a separate local directory so it does not replace the laptop's evidence.

```bash
rsync -az --exclude .venv code/day0/ learner@192.0.2.11:~/file.transformer/code/day0/
rsync -az --exclude .venv learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/spark/
```

### Rent, bootstrap, save and delete a Brev box

Source: [Chapter 34 §§34.3–8](34_brev_cloud_gpus.md), [Chapter 37 §§37.9–11](37_capstone_training_runs.md). No instance was rented for this reference. These steps require a deliberate decision to spend money; the author's standing rule requires explicit approval before creation.

| Stage | What to do | Evidence needed before the next stage |
|---|---|---|
| Scope | Choose model, dataset, metric, stopping point and memory requirement before shopping. | Written plan and resource estimate, with assumptions. |
| Inspect | Check `brev ls`, search the live catalog and review the creation dry run. | Correct organization, instance count, type, region, price and lifetime. |
| Authorize | Obtain explicit approval for this allocation; historical approval does not carry over. | Approval for this allocation and budget. |
| Allocate | Create the selected instance; inspect its state before retrying a failed request. | Live instance identity, GPU count and architecture. |
| Transfer | Use `brev_sync.sh`; include required datasets and exclude the source machine's venv. | Source revision and data availability on the new host. |
| Bootstrap | Review `brev_bootstrap.sh --dry-run` on the instance, then follow the approved setup. | Working interpreter and bounded verification output. |
| Rehearse | Run the short intended workload before committing the full budget. Preserve configuration and timing boundaries. | Verified step, checkpoint and evaluation path. |
| Protect | Pull checkpoints and logs repeatedly; verify local copies before deleting remote storage. | Readable artifacts outside the rented machine. |
| End | Delete the intended instance with `brev delete NAME`; confirm with `brev ls`/the console. | Deletion confirmation; no reliance on terminal disconnect. |

### Launch a Codex job and review its result

Read the launcher (local/historical artifact omitted) and selected prompt first. Key `36` reads `runs/codex_ch36_prompt.md` and writes under `runs/36`. The case statement defines valid keys. Check syntax and `git status --short`, then launch deliberately. Follow the log and read `codex_last_message.md`; a launch PID proves startup, not completion. Review the diff and rerun relevant checks before accepting the result. Preserve execution evidence behind every claimed measurement.

### Research loop and critique protocol

| Habit | Keep this evidence | Why it matters / source |
|---|---|---|
| Think | Question, quantitative or directional prediction, and the result that would change your mind. | Prevents rewriting the hypothesis after seeing outputs; 47.3. |
| Do | Baseline, changed variable, controls, seeds, command, data identity and raw results. | Separates the effect of interest from changed conditions; 47.4. |
| Build | A reproducible artifact under `work/chapters/chNN/` with a concrete completion check. | Gives another person something to inspect; AUTHORING. |
| Speak | A short recorded explanation and a concise abstract: claim, evidence, limitation. | Makes missing definitions and unsupported leaps visible; 54.2, 54.6. |
| Act | Scored prediction, surprises, open questions and one next experiment. | Converts execution into a changed decision; MENTOR. |
| Submit for critique | Paste `code/research/critique_prompt.md`, your log, abstract and result table into Claude or Codex. | Request review against `code/research/rubric.md`, not generic encouragement; MENTOR. |
| Respond | Write three lines: agree; disagree with evidence; next step. | Close the feedback loop and retain the reasoning; MENTOR. |
| Revisit | Weekly discussion questions and portfolio update; monthly skills-matrix rescore. | Judge progress by observable evidence rather than pages read; MENTOR. |

### The capstone in ten lines

Each row is one decision-bearing line from [Chapter 37](37_capstone_training_runs.md), not a claim that these long runs have already been completed by you.

| Line | Action and completion evidence |
|---|---|
| 1 | Establish host, interpreter, code revision, data and output ownership before launching; §37.2. |
| 2 | Run the small GPT learning-rate comparison on matched conditions and inspect its curves; §37.3. |
| 3 | Grow the corpus before growing the model so repeated tiny data does not define the whole experiment; §37.4. |
| 4 | Scale the workload, diagnose memory and measure the actual speedup under a stated timing policy; §37.5. |
| 5 | Turn the raw GPT run files into a defensible throughput table and figure; §37.6. |
| 6 | Verify WMT14 preprocessing, vocabulary and data readiness, then complete a bounded rehearsal; §37.7. |
| 7 | Choose a deliberately exclusive Spark session or an explicitly approved H100 allocation; §§37.8–9. |
| 8 | Train with a stopping rule, budget guard and repeated checkpoint copies; §37.10. |
| 9 | Average checkpoints, decode and score the actual test protocol; preserve the evaluation signature; §37.11. |
| 10 | Complete the frozen-base LoRA comparison, check masking/merge behavior, account for all runs and select the next question; §§37.12–14. |

## 7. Environment variables that matter

An **environment variable** is a named string inherited by child processes. It changes behavior only if a program reads it. Prefer settings attached to one command over permanent shell exports while diagnosing. These ten rows summarize [Chapter 28b §28b.4](28b_spark_workstation_setup.md), the complete reference; they are not instructions to export every variable.

| Variable(s) | Meaning and practical boundary |
|---|---|
| `PATH` | Ordered executable search directories; activation changes which `python` a bare command finds. |
| `VIRTUAL_ENV` | Activation's environment path; do not hand-export it as a substitute for selecting the interpreter. |
| `OMP_NUM_THREADS` | OpenMP CPU thread pool bound; use the project's shared-host value of 4 for development runs. |
| `PYTHONUNBUFFERED` | Immediate Python output when set to 1; helps logs show progress while a process is running. |
| `CUDA_VISIBLE_DEVICES` | Restricts/reorders visible GPUs; changes the process's device numbering rather than creating more hardware. |
| `HF_HOME` / `HF_HUB_CACHE` | Hub state/cache locations; `HF_HOME` can include credentials, so a cache inventory is not automatically safe to publish. |
| `HF_TOKEN` | Hub credential override; keep it out of tracked files, command transcripts and screenshots. |
| `UV_CACHE_DIR` | uv download/build cache location; it is not the project environment itself. |
| `NCCL_DEBUG` / `TORCH_DISTRIBUTED_DEBUG` | Temporary communication/distributed diagnostics; keep the resulting logs with the failing run. |
| `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE`, `LOCAL_RANK` | Worker rendezvous and identities; let torchrun supply them for ordinary launches rather than globally exporting stale ranks. |

## 8. Troubleshooting one-liners

These are **[expected] (unverified here)** inspection steps. Start with the smallest observation that separates explanations. A failed diagnostic may itself be evidence, for example a missing command or an unreachable host. None of these rows licenses system-wide changes. Consult the chapter before applying a repair.

| Symptom | Inspect with | What the observation distinguishes / chapter |
|---|---|---|
| Edited the wrong checkout | `pwd` | Working-directory confusion before source or package debugging; 27.1. |
| Output names the wrong machine | `hostname` | Local shell versus remote shell; matching directory names do not prove host identity; 27.1. |
| `python` resolves unexpectedly | `command -v python` | Executable lookup; 28b.3. |
| Imports differ across terminals | `.venv/bin/python -c 'import sys; print(sys.executable)'` | Interpreter selection before installing another copy of the package; 28b.6. |
| Executable format error after copying | `uname -m` | Architecture mismatch; rebuild the environment on its destination; 34.6. |
| SSH key rejected | `ssh -v learner@192.0.2.11` | Offered key and connection stage; do not share private key material; 27.10. |
| Alias seems to use wrong settings | `ssh -G spark` | Effective alias configuration versus remembered dotfile content; 28b.7. |
| Server says address already in use | `ss -ltnp` | Which local TCP listeners own ports; inspect on the host where binding failed; 27b.3. |
| Laptop browser cannot reach notebook | `jupyter lab list` | Whether the server exists on the remote host before blaming its tunnel; 27.7. |
| Log appears frozen | `pgrep -af PATTERN` | Process existence and actual command line; buffering and computation can both look quiet; 27.4. |
| Session disappeared after reconnect | `tmux ls` | Correct host and session ownership; a laptop tmux list cannot inspect Spark sessions; 27.6. |
| Disk write fails | `df -h` | Filesystem capacity versus model RAM exhaustion; later inspect the owning run directory; 27.4. |
| Host feels memory-starved | `free -h` | Available system memory; Spark CPU and GPU share physical memory; 28.4–5. |
| GPU job seems stuck before starting | `lslocks` | Cooperative lock ownership versus a stale filename; never remove the lock to jump the queue; 28b.12. |
| CUDA unavailable in intended environment | `.venv/bin/python -c 'import torch; print(torch.__version__)'` | Installed torch build before any GPU smoke test; CPU-only local torch is expected here; 29.9. |
| CUDA versions disagree | `/usr/local/cuda-13.0/bin/nvcc --version` | Toolkit version versus driver capability and torch runtime; disagreement alone is not failure; 29.2. |
| Docker command cannot reach service | `docker info` | Client-to-daemon problem before image or application debugging; no sudo workaround in Day 0; 30.4. |
| Compose configuration fails | `docker compose -f code/nvidia/docker-compose.yml config` | Syntax/interpolation and resolved settings before startup; inspect without launching; 30.6. |
| Distributed workers stall at startup | `getent hosts HOSTNAME` | Whether the advertised rendezvous hostname resolves; replace HOSTNAME with the failed log's name; 36.8. |
| Cloud create timed out | `brev ls` | Whether an instance already exists and may be billing before you repeat creation; 34.11. |

## 9. Glossary pointers

Use [Chapter 0 §0.10](00_foundations_ai_ml_deep_learning.md) for the initial vocabulary, [Chapter 1 §1.7](01_the_big_picture.md) for the model family tree, and [Chapter 13 §13.2](13_exercises_glossary_references.md) for the compact technical glossary. A familiar word can refer to different objects: a language-model **token** is a data unit; an authentication token is a credential. A model **parameter** is a learned number; a command parameter is an argument. Read the surrounding operation before transferring an analogy.


## 10. Paper library quick index

An editorial reading route, checked against [paper/README.md](../paper/README.md). Links open explainers; consult the original PDF to verify claims. Chapter 43 associations follow its text and the library index.

| Paper → explainer | Reading purpose from library index | Chapters |
|---|---|---|
| [Attention Is All You Need](../paper/explainers/attention_is_all_you_need_1706.03762.md) | The original attention-and-FFN encoder–decoder; read with the annotated paper in Chapter 21. | all; esp. 07, 08, 21, 23 |
| [Neural Machine Translation by Jointly Learning to Align and Translate](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md) | Invents (additive) attention: the decoder learns a soft alignment over encoder states instead of squeezing the source into one vector. | 05, 06, 13, 21 |
| [Neural Machine Translation of Rare Words with Subword Units](../paper/explainers/sennrich_bpe_1508.07909.md) | Byte-pair encoding for open-vocabulary NMT; the paper's 37k shared BPE vocabulary comes from here. | 05, 07, 14, 21, 23, 13 |
| [Deep Residual Learning for Image Recognition](../paper/explainers/he_resnet_1512.03385.md) | Residual connections; every Transformer sublayer is `x + Sublayer(x)`. | 07, 13, 21, 26 |
| [Layer Normalization](../paper/explainers/ba_layer_normalization_1607.06450.md) | Per-token normalization that makes deep attention stacks trainable; used after every sublayer in the paper. | 07, 08, 09, 15, 18, 21, 13 |
| [Adam: A Method for Stochastic Optimization](../paper/explainers/kingma_adam_1412.6980.md) | Moving gradient moments and bias correction; the original Transformer uses the β₂ = 0.98 variant. | 10, 18, 22, 13 |
| [Root Mean Square Layer Normalization](../paper/explainers/zhang_sennrich_rmsnorm_1910.07467.md) | Normalization without mean subtraction; connect the equation to the Chapter 19 implementation. | 12, 19, 22, 13 |
| [GLU Variants Improve Transformer](../paper/explainers/shazeer_glu_variants_swiglu_2002.05202.md) | SwiGLU feed-forward layers; the standard FFN in LLaMA-style models. | 12, 19, 13 |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](../paper/explainers/su_roformer_rope_2104.09864.md) | Rotary position embeddings: encode relative position by rotating q and k; replaced sinusoidal/learned embeddings in most LLMs. | 12, 17, 19, 25, 13 |
| [Decoupled Weight Decay Regularization](../paper/explainers/loshchilov_hutter_adamw_1711.05101.md) | Decoupled weight decay; distinguish it from adding an L2 penalty before Adam normalization. | 10, 18, 19, 13 |
| [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](../paper/explainers/devlin_bert_1810.04805.md) | Encoder-only masked-LM pretraining; made "pretrain then fine-tune" the default for NLP. | 01, 11, 14, 26, 13 |
| [Language Models are Unsupervised Multitask Learners (GPT-2)](../paper/explainers/radford_gpt2_web.md) | Scaled-up decoder-only LM, byte-level BPE, pre-norm; the architecture the tutorial's "modern GPT" chapter builds. | 14, 17, 18, 19, 20 |
| [Scaling Laws for Neural Language Models](../paper/explainers/kaplan_scaling_laws_2001.08361.md) | Loss follows power laws in parameters, data, and compute; made scale a design variable. | 12, 13 |
| [Training Compute-Optimal Large Language Models (Chinchilla)](../paper/explainers/hoffmann_chinchilla_2203.15556.md) | Study joint data/model scaling under fixed compute; its approximate token ratio is workload-dependent, not a universal requirement. | 12, 22, 13 |
| [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](../paper/explainers/dao_flashattention_2205.14135.md) | Exact attention through tiling and online softmax; reduce memory traffic without changing the attention equation. | 08, 12, 15, 22, 25, 13 |
| [LoRA: Low-Rank Adaptation of Large Language Models](../paper/explainers/hu_lora_2106.09685.md) | Fine-tune by training low-rank updates to weight matrices; the standard PEFT method. | 11, 17, 22, 13 |
| [Training Language Models to Follow Instructions with Human Feedback (InstructGPT)](../paper/explainers/ouyang_instructgpt_2203.02155.md) | The SFT → reward model → PPO pipeline (RLHF) that turned GPT-3 into a chat assistant. | 01, 12, 13, 24, 43 |
| [Direct Preference Optimization](../paper/explainers/rafailov_dpo_2305.18290.md) | Optimizes preferences with a classification loss, no reward model or RL loop. | 12, 24, 43 |
| [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](../paper/explainers/gu_dao_mamba_2312.00752.md) | Input-dependent state-space updates; compare the selective-scan mechanism with attention in Chapter 25. | 12, 25, 13 |
| [An Image is Worth 16x16 Words (ViT)](../paper/explainers/dosovitskiy_vit_2010.11929.md) | Patches as tokens: the unmodified Transformer encoder works for images at scale. | 12, 26, 13 |
