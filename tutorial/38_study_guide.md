# Chapter 38: Study guide: how to learn all of this

> **Level:** all. Read §§38.1–38.4 on your first day; return every Friday and every month.
> **Goal:** Choose a realistic path through the program, know exactly when you are ready to move on, keep what you learn through spaced practice and critique, and track your growth as a researcher on a five-skill matrix.
> **Code:** `code/research/anki_export.py` (the spaced-practice deck), `code/research/diagnostic_check.py` (the entry diagnostic's coding checker), `code/research/skills_matrix.md`, `runs/38/path_audit.py` (checks any schedule against the chapters' declared prerequisites), `code/research/test_research_38.py`.

---

This program is large: 151 Markdown files under `tutorial/` (counted on 2026-12-08). Path D, Track M and Track R add up to 387 + 100 + 290 = 777 hours of study in the audit output printed in §38.2, plus training runs that you execute yourself. Nobody reads it front to back in one sitting, and nobody should try. This chapter is the plan: which chapters to read for which goal, in what order, how many hours a week that takes, how to study one chapter so it sticks, how to know you are ready for the next Part, and how to keep the whole thing in your head a year from now.

Start with the [entry diagnostic](00b_diagnostic.md) (60–90 minutes). Its score picks your path and your first chapter (§38.2). Take it again every three months; the change in score is your first piece of evidence that the program works for you.

### 🧠 Think: the question behind this chapter

Can a hand-built study schedule respect the prerequisite structure the chapter authors declared, and how much freedom does that structure leave? Every chapter header says what it assumes ("Assumes Chapters 8, 10, 18 and 19"). Together these lines form a graph. A schedule that reads a chapter before one of its prerequisites will feel like a wall; a schedule that respects the graph can still be reordered freely wherever the graph allows. The method is the one [Chapter 47](47_how_research_works.md) teaches: state the question, predict, measure against a control, and report what the measurement does not show.

Prediction: ____ (write it in your log before continuing): how many order violations (a chapter scheduled before one of its declared prerequisites) will the README's four "Suggested paths" contain? Also predict the number for the complete path's chapters in a random order.

## 38.1 The map

**🧭 Mental model**

```
 Day 0     primers (90 min each) · courses · Math textbook · NN course (after 4, before 15)
    │
 Part I    0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13   "I can derive it and type it"
    │
 Part II   14 · 15 · 16 · 17 · 18 → 19 (lab GPT) → 20 · 21 · 22 · 23 · 24 · 25 · 26
    │                                               "I can build a modern GPT and see inside it"
 Part III  27 · 27b · 28 · 28b · 28c · 29 · 30 · 31 · 32 · 33 · 34 · 35 · 56 · 57   "I can make a GPU do it fast"
    │
 Part IV   36 → 37 → 38                             "I can run, track and scale real runs"
    ├──► Part V    39 … 46                          "the engineering a lab expects"
    └──► Becoming a researcher: doing science in AI
           64 first, then Part VI 47 … 55 (craft) interleaved with Part VII 58 … 63 (evals and testing)
                                                    "I can find, measure, test, write up and defend a result"

 cross-Part edges that shape every schedule (from the headers):
   4 ──► 27 ──► 27b;   4 ──► 28b        Linux can start in your first month
   9, 10, 12, 18 ──► 19 ──► 22 ──► 28   the hardware chapter needs the systems chapter
   15, 22, 25 ──► 31 ──► 32             24, 30 ──► 33
   Part III ──► 39, 40, 41, 43, 44, 46  36 ──► every Part VI chapter
```

- **The model:** the program is a directed graph, not a list. Each chapter's header names its prerequisites; the Parts are layers of that graph, and every path in §38.2 is one walk through it.
- **Misconception it replaces:** "chapter numbers are the reading order." They are one valid order. Part III's Linux chapters (27, 27b) need only Chapter 4, so you can read them in your first month; Chapter 28 needs Chapter 22.
- **Prove it** (the graph, parsed from every header) **[run here]**:

```bash
.venv/bin/python work/chapters/ch38/path_audit.py --edges | tail -4
```

```
  62 <- 42, 58, 59, 60, 61
  63 <- 42, 47, 49, 52
  64 <- 0, 4, 36
chapters=67 edges=352
```

What happens when you run it: Python reads each `tutorial/NN_*.md` file's `> **Level:**` line as text, keeps only the clauses that start with "Assumes", "Uses" or "You need", deletes parenthesised asides (so "8 (…, $6ND$)" does not turn the 6 into Chapter 6), expands ranges such as "17–19", and maps "Part III" to Chapters 27–34 with their b/c companions. Nothing is imported or executed from the chapters.

**Every file in the program.** Hours are estimates for a beginner who types the code, runs it, answers Check yourself and does the researcher blocks; your times will differ by a factor of two either way. GPU wall-clock time for long training runs (Chapter 37) is extra. "Notebook" links the companion notebook; the Transformer reconstruction notebooks in [`notebooks/prereq_transformer/`](../notebooks/prereq_transformer/README.md) are a parallel route through Chapters 7–9 and 15.

| # | Chapter | Level | You can now… | Hours | Notebook | Key code |
|---|---|---|---|---|---|---|
| | **Day 0 primers (skip any you already know)** | | | | | |
| D0 | [Day 0 primer: Linux and bash](00_primer_linux_bash.md) | Day 0 · 90 min | reach the Spark, find files, read a log, keep a command alive after you disconnect | 2 | — | [`hello_spark.sh`](../code/day0/hello_spark.sh) |
| D0 | [Day 0 primer: Python, uv and virtual environments](00_primer_python_uv.md) | Day 0 · 90 min | run a program with the Python you intended and say where its packages came from | 2 | — | [`first_python.py`](../code/day0/first_python.py) |
| D0 | [Day 0 primer: Git](00_primer_git.md) | Day 0 · 90 min | inspect changes, commit, and recover a saved version | 2 | — | — |
| D0 | [Git and GitHub for research](00_git_and_github_for_research.md) | Day 0 course · 20–25 h over weeks 1–3 | audit and repair research history, recover experiments, use `gh`, connect results to evidence | 20–25 | — | [`code/day0/git/`](../code/day0/git/) |
| D0 | [Day 0 primer: Docker and Compose](00_primer_docker_compose.md) | Day 0 · 90 min | run a container that sees the repo, connect two containers, clean up | 2 | — | [`compose.yaml`](../code/day0/compose/compose.yaml) |
| D0 | [Day 0 primer: your GPU in 90 minutes](00_primer_gpu_quickstart.md) | Day 0 · 90 min | identify the GPU, move an array to it, measure and keep your first throughput number | 2 | — | [`gpu_hello.py`](../code/day0/gpu_hello.py) |
| D0 | [Day 0 primer: math](00_primer_math.md) | Day 0 · 90 min | read a formula aloud, estimate its size, check a small answer | 2 | — | [`math_check.py`](../code/day0/math_check.py) |
| D0 | [Day 0 primer: graphing](00_primer_graphing.md) | Day 0 · 90 min | read the tutorial's figures and draw honest plots of your own measurements | 2 | — | [`plot_basics.py`](../code/day0/plot_basics.py) |
| D0 | [Day 0 primer: Read, trace and debug a Python program](00_primer_python_tracing.md) | Day 0 · 101 | predict what a short program prints with a trace table; read a traceback bottom-up; debug with print, assert and pdb | one unit per sitting | — | [`trace_steps.py`](../code/day0/trace_steps.py) |
| D0 | [Day 0 primer: Python](00_primer_python.md) | Day 0 · 90 min | read and change the Python in this repo: names, objects, functions, arrays | 2 | — | [`python_tour.py`](../code/day0/python_tour.py) |
| D0 | [Day 0 primer: C](00_primer_c.md) | Day 0 · 90 min | compile C, explain a pointer, call C from Python, recognise a kernel | 2 | — | [`add.c`](../code/day0/add.c) |
| D0 | [Day 0 primer: CUDA](00_primer_cuda.md) | Day 0 · 90 min | compile and check three GPU programs and call a kernel from Python | 2 | — | [`vector_add.cu`](../code/day0/cuda/vector_add.cu) |
| D0 | [Day 0 primer: the NVIDIA ecosystem](00_primer_nvidia.md) | Day 0 · 90 min | inventory NVIDIA hardware, driver, libraries and frameworks with versions | 2 | — | [`nvidia_inventory.py`](../code/day0/nvidia_inventory.py) |
| D0 | [Day 0 primer: the internet for an ML engineer](00_primer_internet.md) | Day 0 · 90 min | inspect downloads, recognise network failures, query the course model server | 2 | — | [`internet.py`](../code/day0/internet.py) |
| D0 | [Day 0 primer: Linux systems programming](00_primer_linux_systems.md) | Day 0 · 90 min | see processes, descriptors, memory and exec beneath Python and PyTorch | 2 | — | [`systems.py`](../code/day0/systems.py) |
| D0 | [Day 0 primer: data tools](00_primer_data_tools.md) | Day 0 · 90 min | turn training logs into a table, query it in Python and SQL, plot it | 2 | — | [`logs_to_table.py`](../code/day0/logs_to_table.py) |
| D0 | [Day 0 primer: clusters and cloud](00_primer_clusters_and_cloud.md) | Day 0 · 90 min | tell where a command runs on a cluster or cloud and read a job's real cost | 2 | — | [`cloud_inventory.py`](../code/day0/cloud_inventory.py) |
| D0 | [Day 0 course: Git from the inside out, then Git for teams and enterprises](00_git_for_teams_and_enterprises.md) | 101 → 301 | explain every Git command as a change to the commit graph, then run a team's branching, review, protection, signing and release rules | 20 | — | [`git_teams/`](../code/day0/git_teams/) |
| D0 | [Day 0 course: AWS from zero](00_aws_from_zero.md) | 101 → 201 | read an IAM policy aloud, build S3, Lambda and a VPC against the mock, and write a sourced, dated cost estimate | 25 | — | [`aws/`](../code/cloud/aws/) |
| D0 | [Day 0 course: Terraform from zero](00_terraform_from_zero.md) | 101 → 301 | read, write, plan and apply Terraform; explain state, locking, modules and environments; test a module | 18–24 | — | [`terraform/`](../code/cloud/terraform/) |
| D0 | [Day 0 course: AWS + Terraform + Git together, with Amazon Bedrock applications](00_aws_terraform_git_enterprise.md) | 201 → 301 | explain an SCP decision, read an OIDC trust policy aloud, ship a change from dev to prod, and cost and threat-model a Bedrock application | 25–30 | — | [`enterprise/`](../code/cloud/enterprise/) |
| D0 | [Day 0 course: Amazon Bedrock from zero](00_bedrock_from_zero.md) | 101 → 301 | build a Converse request and read every field of the answer, run a tool loop and a retrieval pipeline, compute cost and retry schedules by hand, and check a least-privilege policy | 18–22 | — | [`bedrock/`](../code/cloud/bedrock/) |
| D0 | [Day 0 course: build and ship an AI application on AWS, one piece at a time](00_aws_applications_from_zero.md) | 201 → 301 | trace a request hop by hop (who calls whom, with which identity, what is stored, what fails, what it costs), make a queue worker idempotent, read a failure from structured logs, and price 1,000 requests by hand | 16–20 | — | [`app/`](../code/cloud/app/) |
| D0 | [Day 0 primer: the whole-program reference](00_cheat_sheet.md) | Day 0 · reference | find any command, file, number or chapter in one page | 1 | — | [`make_cheat_sheet_index.py`](../code/day0/make_cheat_sheet_index.py) |
| | **Day 0 courses and textbooks (as the diagnostic directs)** | | | | | |
| D0 | [Day 0 course: Bash fluency](00_bash_fluency.md) | 101 → 301 | write and debug correct scripts; explain the project's own launch scripts | 12 | — | [`bash/`](../code/day0/bash/) |
| D0 | [Day 0 course: Linux mastery](00_linux_mastery.md) | 101 → 301 | operate, diagnose and explain the Linux system under your research | 20 | — | [`linux/`](../code/day0/linux/) |
| D0 | [Math 1A: Arithmetic one idea at a time](00_math_foundations_1a_arithmetic.md) | 101 | explain arithmetic operations, reference wholes, units and represented values | one unit per sitting | — | [`arithmetic_steps.py`](../code/math/arithmetic_steps.py) |
| D0 | [Math 1B: Prime numbers, step by step](00_math_foundations_1b_prime_numbers.md) | 101 | test, sieve and factor primes; compute gcds and remainders by hand and in Python | one unit per sitting | — | [`primes.py`](../code/math/primes.py) |
| D0 | [Math 1C: Graphing, one idea at a time](00_math_foundations_1c_graphing.md) | 101 | draw, read and speak graphs of points, functions and training curves in Python | one unit per sitting | — | [`graphing.py`](../code/math/graphing.py) |
| D0 | [Math 1D: Exponents, roots and logarithms, one idea at a time](00_math_foundations_1d_exponents_and_logarithms.md) | 101 | compute and explain powers, roots and logarithms by hand and in Python; read exp and log in training numbers | one unit per sitting | — | [`exp_log_steps.py`](../code/math/exp_log_steps.py) |
| D0 | [Math 1E: Reading math notation, step by step](00_math_foundations_1e_reading_math_notation.md) | 101 | say aloud and compute every symbol the paper uses (subscripts, Σ, Π, ∈ ℝⁿ, argmax, 𝔼, ∂, big-O), then read six of its formulas with loops and NumPy | one unit per sitting (23 units) | — | [`notation_steps.py`](../code/math/notation_steps.py) |
| D0 | [Math 1F: Read Sigma and Pi one operation at a time](00_math_foundations_1f_sigma_pi.md) | 101 | expand finite sums and products, trace them in Python, and justify empty ranges, reindexing and nested bounds | one section per sitting | — | [`sigma_pi.py`](../code/math/sigma_pi.py) |
| D0 | [Math Foundations, part 1: Numbers, algebra and functions](00_math_foundations_1_numbers_algebra_functions.md) | 101 | reconstruct the scalar math behind Transformer formulas without a calculator | 20 | — | [`math1.py`](../code/math/math1.py) |
| D0 | [Math 2A: From a list of numbers to matrix multiplication](00_math_foundations_2a_lists_to_matrix_multiplication.md) | 101 | compute dot products, matrix×vector and matrix×matrix by hand, with loops and with NumPy; say every shape aloud | one unit per sitting | — | [`matmul_steps.py`](../code/math/matmul_steps.py) |
| D0 | [Math Foundations, part 2: Linear algebra](00_math_foundations_2_linear_algebra.md) | 101 → 301 | calculate and verify the geometry and array algebra behind attention and LoRA | 20 | — | [`math2.py`](../code/math/math2.py) |
| D0 | [Math Foundations, Part 3: Calculus and optimization](00_math_foundations_3_calculus_optimization.md) | 101 → 201 | derive and audit the derivatives that train a Transformer | 20 | — | [`math3.py`](../code/math/math3.py) |
| D0 | [Math 4A: From a chance to cross-entropy](00_math_foundations_4a_chance_to_cross_entropy.md) | 101 | count exact probabilities in Python, then compute and explain softmax, cross-entropy loss and perplexity | one unit per sitting | — | [`chance_steps.py`](../code/math/chance_steps.py) |
| D0 | [Math 4B: Statistics for experiments, one idea at a time](00_math_foundations_4b_statistics_for_experiments.md) | 101 | from repeated runs, compute a mean, SD, standard error, confidence interval, paired comparison and exact test in plain Python, and write one honest results sentence | two units per sitting (8–12 sittings) | — | [`stats_steps.py`](../code/math/stats_steps.py) |
| D0 | [Math Foundations, Part 4: Probability, statistics and information](00_math_foundations_4_probability_statistics_information.md) | 101 → 301 | derive the training loss from probability; attach uncertainty to results | 24 | — | [`math4.py`](../code/math/math4.py) |
| D0 | [Neural Networks Foundations, Part 1: From the neuron to trainable deep networks](00_nn_foundations_1_from_neuron_to_deep_mlp.md) | 101 → 301 | derive, implement and diagnose a dense network; train an MLP past 98% on MNIST | 20 | — | [`nn1.py`](../code/nn/nn1.py) |
| D0 | [Neural Networks Foundations, Part 2: Architectures — convolution, recurrence, and the road to attention](00_nn_foundations_2_architectures.md) | 201–301 | derive convolution and recurrence and their gradients; audit implementations | 20 | — | [`nn2.py`](../code/nn/nn2.py) |
| D0 | [Neural Networks Foundations, Part 3: Generalization, phenomena, and generative models](00_nn_foundations_3_generalization_and_generative_models.md) | 201 → 301 | separate fitting from generalization; train small generative models | 20 | — | [`nn3.py`](../code/nn/nn3.py) |
| D0 | [NN 4A: Pre-training a language model, one idea at a time](00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) | 101 | say and code what pre-training does, from a ten-character text to reading train and validation curves | 6–8 sittings | — | [`pretrain_steps.py`](../code/nn/pretrain_steps.py) |
| D0 | [NN 4B: Post-training and RLHF, one idea at a time](00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md) | 101 → 201 | explain, compute by hand and reproduce in Python each stage of fine-tuning, reward modelling, policy optimisation and DPO, and say why a rising reward-model score does not certify a better model | 10–14 sittings | — | [`posttrain_steps.py`](../code/nn/posttrain_steps.py) |
| D0 | [The Transformer, line by line 0: The map and how to read](00_transformer_line_by_line_0_map_and_how_to_read.md) | 101 | read any line of `transformer.py` aloud: imports, names, shapes, the call order of one forward pass | 4 | [nb00t_0](../notebooks/nb00t_0_map_and_how_to_read.ipynb) | [`part0.py`](../code/transformer_lbl/part0.py) |
| D0 | [The Transformer, line by line 1: Configuration, embeddings and positions](00_transformer_line_by_line_1_config_embeddings_positions.md) | 101 | explain every configuration field, an embedding lookup as a one-hot product, the √d_model scale and the sinusoid table, entry by entry | 5–7 | [nb00t_1](../notebooks/nb00t_1_config_embeddings_positions.ipynb) | [`part1.py`](../code/transformer_lbl/part1.py) |
| D0 | [The Transformer, line by line 2: Attention and masks](00_transformer_line_by_line_2_attention_and_masks.md) | 101 → 301 | compute scaled dot-product attention by hand, say why it divides by √d_k, and build the padding and causal masks | 4–6 | [nb00t_2](../notebooks/nb00t_2_attention_and_masks.ipynb) | [`part2.py`](../code/transformer_lbl/part2.py) |
| D0 | [The Transformer, line by line 3: Multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md) | 201 | follow one number through split, attend, merge and project; say what `view` and `transpose` do to its position | 4–6 | [nb00t_3](../notebooks/nb00t_3_multi_head_attention.ipynb) | [`part3.py`](../code/transformer_lbl/part3.py) |
| D0 | [The Transformer, line by line 4: Feed-forward, residual, normalisation and the encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) | 201 | compute the feed-forward layer and LayerNorm by hand, explain post-norm against pre-norm, and assemble an encoder layer | 4–6 | [nb00t_4](../notebooks/nb00t_4_ffn_residual_norm_encoder.ipynb) | [`part4.py`](../code/transformer_lbl/part4.py) |
| D0 | [The Transformer, line by line 5: The decoder and the full model](00_transformer_line_by_line_5_decoder_and_full_model.md) | 201 | explain teacher forcing, cross-attention, weight tying as object identity and Xavier initialisation; unfold `forward` into its 21 steps | 4–5 | [nb00t_5](../notebooks/nb00t_5_decoder_and_full_model.ipynb) | [`part5.py`](../code/transformer_lbl/part5.py) |
| D0 | [The Transformer, line by line 6: The loss, the learning-rate schedule and one training step](00_transformer_line_by_line_6_loss_schedule_training_step.md) | 201 | compute label-smoothed cross-entropy and its floor, Eq. 3 and three Adam steps by hand; trace one weight through one training step | 6–8 | [nb00t_6](../notebooks/nb00t_6_loss_schedule_training_step.ipynb) | [`part6.py`](../code/transformer_lbl/part6.py) |
| D0 | [The Transformer, line by line 7: Greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) | 201 | trace greedy decoding token by token, show where it can lose, and run beam search with the length penalty by hand | 4 | [nb00t_7](../notebooks/nb00t_7_greedy_and_beam_decoding.ipynb) | [`part7.py`](../code/transformer_lbl/part7.py) |
| D0 | [The Transformer, line by line 8: The backward pass, part 1](00_transformer_line_by_line_8_backward_pass_part_1.md) | 201 | derive and check the gradients of Linear, ReLU, Embedding and softmax cross-entropy, then one Adam update, against finite differences | 5–7 | [nb00t_8](../notebooks/nb00t_8_backward_pass_part_1.ipynb) | [`part8.py`](../code/transformer_lbl/part8.py) |
| D0 | [The Transformer, line by line 9: The backward pass, part 2](00_transformer_line_by_line_9_backward_pass_part_2.md) | 301 | derive LayerNorm, softmax, masked attention, multi-head attention and the block backward by index, and gradient-check the whole model | 6–8 | [nb00t_9](../notebooks/nb00t_9_backward_pass_part_2.ipynb) | [`part9.py`](../code/transformer_lbl/part9.py) |
| D0 | [The Transformer, line by line 10: The whole model by hand](00_transformer_line_by_line_10_whole_model_by_hand.md) | 201 | carry one tiny batch through all 464 parameters on paper: forward, loss, one gradient, one update, then scale the counts to the base model | 4–5 | [nb00t_10](../notebooks/nb00t_10_whole_model_by_hand.ipynb) | [`part10.py`](../code/transformer_lbl/part10.py) |
| D0 | [Algorithms & Data Structures, Part 1: Complexity and data structures](00_cs_foundations_1_complexity_and_data_structures.md) | 101–201 | choose, implement and measure data structures; explain their costs in an interview | 20 | — | [`cs1.py`](../code/cs/cs1.py) |
| D0 | [Algorithms & Data Structures, Part 2: algorithmic techniques and ML-relevant algorithms](00_cs_foundations_2_algorithms.md) | 201–301 | derive algorithms from invariants, test them, explain their limits | 30 | — | [`cs2.py`](../code/cs/cs2.py) |
| D0 | [Classical machine learning: models, geometry, and honest experiments](00_classical_ml_foundations.md) | 201–301 | derive classical estimators and design an honest comparison | 20 | — | [`ml1.py`](../code/ml/ml1.py) |
| | **PhD research: primer + five-part course (read after Chapter 47; Track R)** | | | | | |
| D0 | [Day 0 primer: What a PhD is, in 90 minutes](00_primer_phd_research.md) | 101 · 90 min | define the doctorate's vocabulary, draw its lifecycle (US, UK, ETH), and write a real AI thesis's one-sentence statement | 2 | — | [`milestones.py`](../code/research/phd/milestones.py) |
| D0 | [PhD research 1: What a PhD is](00_phd_research_1_what_a_phd_is.md) | 101–201 | turn real handbooks into a dated plan; compare funding, cost, attrition and outcomes from official data | 6 | — | [`milestones.py`](../code/research/phd/milestones.py) |
| D0 | [PhD research 2: The craft of doctoral research](00_phd_research_2_the_craft_of_doctoral_research.md) | 301–401 | find a thesis-scale question, map a literature, write a falsifiable proposal; know authorship, misconduct and IRB definitions | 6 | — | [`lit_map.py`](../code/research/phd/lit_map.py) |
| D0 | [PhD research 3: PhD research in AI](00_phd_research_3_phd_research_in_ai.md) | 301–401 | plan a year of submissions, write a NeurIPS-form review, and answer "do I need a PhD?" from the labs' own pages | 12 | — | [`review_form.py`](../code/research/phd/review_form.py) |
| D0 | [PhD research 4: A self-directed PhD](00_phd_research_4_a_self_directed_phd.md) | 401 | plan and check a gated 24–36-month research program with a month-18 decision | 10 | — | [`self_phd_plan.py`](../code/research/phd/self_phd_plan.py) |
| D0 | [PhD research 5: Citations and sources at the doctoral level](00_phd_research_5_citations_and_sources.md) | 401 | trace a claim to its primary source, pin identifiers and versions, catch retractions, read with the citation graph, keep a regenerable bibliography | 10 | — | [`cite_tool.py`](../code/research/phd/cite_tool.py) |
| | **Writing course: three parts (Part 1 early, before Chapter 50; Parts 2–3 before Chapters 50 and 54)** | | | | | |
| D0 | [Writing 1: Grammar and style for technical, thesis and AI writing](00_writing_1_grammar_and_style.md) | 101–401 | write sentences whose grammar, emphasis, quantities and hedges preserve the claim you intend | 14 | — | [`prose_lint.py`](../code/writing/prose_lint.py) |
| D0 | [Writing 2: The research paper — structure and every section](00_writing_2_the_research_paper.md) | Day 0 → research practice | turn an inspectable experiment into a paper whose claim, evidence and limits agree | — | — | [`paper_check.py`](../code/writing/paper_check.py) |
| D0 | [Writing 3: From draft to published](00_writing_3_from_draft_to_published.md) | 101 → 301 | take a draft through figures, LaTeX, submission and review response to a public version and a thesis chapter | — | — | [`submission_check.py`](../code/writing/submission_check.py) |
| | **Outside courses and books (side trips, one chapter, one source)** | | | | | |
| D0 | [Outside courses and open textbooks](00_outside_courses_and_books.md) | Day 0–401 | choose one outside explanation for a specific obstacle, apply it and return with evidence | 1 | — | [`download_courses.py`](../paper/README.md) |
| | **Part I: the paper, from zero** | | | | | |
| 0 | [Foundations: what AI, machine learning and deep learning actually are](00_foundations_ai_ml_deep_learning.md) | 101 | say what AI, ML and deep learning are; train four tiny learners on a CPU | 10 | — | [`00_foundations.py`](../code/00_foundations.py) |
| 1 | [The big picture](01_the_big_picture.md) | 101 | say what a Transformer is; run one three ways; start your research log | 8 | — | [`01_first_taste.py`](../code/01_first_taste.py) |
| 2 | [Math from zero](02_math_from_zero.md) | 101 | read and compute every symbol of softmax(QKᵀ/√d_k)V | 6 | [nb02](../notebooks/nb02_math_from_zero.ipynb) | [`01_attention_numpy.py`](../code/01_attention_numpy.py) |
| 3 | [Neural networks from zero](03_neural_networks_from_zero.md) | 101 | do backprop by hand; know residuals, LayerNorm, dropout, embeddings | 5 | — | [`00_neural_net_numpy.py`](../code/00_neural_net_numpy.py) |
| 4 | [Coding from zero: terminal, Python, NumPy, PyTorch](04_coding_from_zero.md) | 101 | set up Python + PyTorch; use shapes, autograd and nn.Module | 6 | — | [`00_neural_net_torch.py`](../code/00_neural_net_torch.py) |
| 5 | [Sequences before Transformers](05_sequences_before_transformers.md) | 101–201 | explain tokens, RNNs, seq2seq and the first attention, and their limits | 4 | — | — |
| 6 | [Attention, intuitively and by hand](06_attention_intuition.md) | 201 | compute self-attention with a pencil; masks; multi-head | 4 | [nb06](../notebooks/nb06_attention_by_hand.ipynb) | [`01_attention_numpy.py`](../code/01_attention_numpy.py) |
| 7 | [The Transformer architecture, walked through the paper](07_transformer_architecture.md) | 201–301 | trace every box of Figure 1 with exact shapes | 5 | — | [`transformer.py`](../code/transformer.py) |
| 8 | [The math, advanced](08_math_deep_dive.md) | 301–401 | derive √d_k, attention gradients, the PE proofs, parameter and FLOP counts | 8 | [nb08](../notebooks/nb08_math_deep_dive.ipynb) | [`test_transformer.py`](../code/test_transformer.py) |
| 9 | [LAB: build a Transformer yourself, from a blank terminal](09_build_it_yourself.md) | 201–301 | type the whole Transformer from an empty folder and train it to 100% | 10 | [nb09x](../notebooks/nb09x_lab_experiments.ipynb) | [`lab_solution/`](../code/lab_solution/) |
| 10 | [Training and inference in depth](10_training_and_inference.md) | 301 | explain label smoothing, Adam, warmup, beam search, sampling, KV cache, BLEU | 5 | — | [`transformer.py`](../code/transformer.py) |
| 11 | [Using Transformers in practice](11_using_transformers_in_practice.md) | 201–301 | use and fine-tune real models with Hugging Face | 4 | — | [`04_use_pretrained.py`](../code/04_use_pretrained.py) |
| 12 | [After the paper: how the Transformer evolved](12_after_the_paper.md) | 301–401 | connect 2017 to today: RoPE, SwiGLU, GQA, FlashAttention, MoE, scaling | 4 | — | [`07_modern_blocks.py`](../code/07_modern_blocks.py) |
| 13 | [Exercises, glossary, references](13_exercises_glossary_references.md) | 101–401 | practise 20 graded exercises; look any term up | 6 | — | — |
| | **Part II: going deeper** | | | | | |
| 14 | [Tokenization from scratch](14_tokenization_from_scratch.md) | 201 | implement BPE; read any tokenizer's output | 8 | — | [`08_bpe_from_scratch.py`](../code/08_bpe_from_scratch.py) |
| D0 | [Raw text, control identity and exact round trips](00_primer_tokenizer_text_contract.md) | 201 | explain literal markers, token identity and reconstruction | one sitting | — | [`tokenizer_text_contract.py`](../code/tokenizer_text_contract.py) |
| D0 | [Tokenizer builder 1: Text and UTF-8](00_tokenizer_build_1_text_and_bytes.md) | 101–201 | separate code points from UTF-8 bytes | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 2: IDs and payloads](00_tokenizer_build_2_ids_and_payloads.md) | 101–201 | build reversible integer IDs and payloads | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 3: Pairs and replacement](00_tokenizer_build_3_pairs_and_replacement.md) | 101–201 | count overlap and replace without overlap | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 4: Training a vocabulary](00_tokenizer_build_4_training_a_vocabulary.md) | 101–201 | train deterministic merges on weighted records | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 5: Frozen-rank encoding](00_tokenizer_build_5_frozen_rank_encoding.md) | 101–201 | encode unseen text with frozen rule ranks | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 6: Decoding and controls](00_tokenizer_build_6_decoding_and_controls.md) | 101–201 | reconstruct bytes and handle explicit controls | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 7: Saving and validation](00_tokenizer_build_7_saving_and_validation.md) | 101–201 | save and validate a bounded tokenizer model | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| D0 | [Tokenizer builder 8: Measure and transfer](00_tokenizer_build_8_measure_and_transfer.md) | 101–201 | measure held-out text and rebuild independently | — | — | [`tokenizer_build/`](../code/tokenizer_build/) |
| 15 | [Backpropagation through a whole Transformer, by hand](15_backprop_by_hand.md) | 301–401 | write forward and backward of a whole Transformer in NumPy, gradient-checked | 12 | [nb15](../notebooks/nb15_backprop_by_hand.ipynb) | [`09_transformer_numpy_backprop.py`](../code/09_transformer_numpy_backprop.py) |
| 16 | [Probability and information theory for language models](16_probability_and_information_theory.md) | 201–301 | say why cross-entropy is MLE; convert nats, bits, perplexity; calibrate | 8 | [nb16](../notebooks/nb16_information_theory.ipynb) | [`10_information_theory.py`](../code/10_information_theory.py) |
| 17 | [Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA](17_linear_algebra_deeper.md) | 301 | use rank, SVD and rotations; derive and implement LoRA | 8 | [nb17](../notebooks/nb17_linear_algebra_lora.ipynb) | [`11_linear_algebra_lora.py`](../code/11_linear_algebra_lora.py) |
| 18 | [Optimization deep dive: how Transformers actually get trained](18_optimization_deep_dive.md) | 301 | derive SGD→AdamW; show why warmup, clipping, init and bf16 matter | 9 | [nb18](../notebooks/nb18_optimization.ipynb) | [`12_optimization_experiments.py`](../code/12_optimization_experiments.py) |
| 19 | [LAB: build a modern GPT from scratch (decoder-only, Llama-style)](19_build_a_modern_gpt.md) | 301 | type a Llama-style GPT and its training script; train and sample it | 16 | [nb19x](../notebooks/nb19x_gpt_experiments.ipynb) | [`lab_gpt/`](../code/lab_gpt/) |
| 20 | [Inside a trained Transformer: what the heads and layers actually compute](20_inside_a_trained_transformer.md) | 301–401 | find and test induction heads, logit lens and probes on GPT-2 | 8 | [nb20](../notebooks/nb20_interpretability.ipynb) | [`13_interpretability.py`](../code/13_interpretability.py) |
| 21 | [The annotated paper: "Attention Is All You Need", read line by line](21_the_annotated_paper.md) | 301 | read the paper fluently and spot its quirks | 10 | — | [`14_paper_checks.py`](../code/14_paper_checks.py) |
| 22 | [Scaling and systems: memory, compute, parallelism, and training on your DGX Spark](22_scaling_and_systems.md) | 301–401 | predict and measure memory and time; explain DDP/FSDP/TP/PP | 10 | — | [`15_systems_memory_and_flops.py`](../code/15_systems_memory_and_flops.py) |
| 23 | [Reproducing the paper: English→German translation end to end](23_reproducing_the_paper.md) | 301 | run the paper's EN→DE pipeline end to end | 10 | — | [`wmt14/`](../code/wmt14/) |
| 24 | [Post-training: from language model to assistant (SFT, reward models, RLHF, DPO)](24_post_training.md) | 301–401 | explain and run SFT, a reward model, RLHF objective and DPO at small scale | 10 | — | [`16_post_training.py`](../code/16_post_training.py) |
| 25 | [Efficient attention, long context, and the alternatives (state-space models)](25_efficient_attention_and_ssms.md) | 301–401 | derive FlashAttention fwd+bwd; measure windows, linear attention, SSMs | 10 | [nb25](../notebooks/nb25_efficient_attention.ipynb) | [`17_efficient_attention.py`](../code/17_efficient_attention.py) |
| 26 | [Beyond text: Vision Transformers, audio, and multimodal models](26_beyond_text.md) | 301 | train a ViT, a CLIP-style model and a tiny vision-language model | 8 | — | [`18_vision_transformer.py`](../code/18_vision_transformer.py) |
| | **Part III: the machine** | | | | | |
| 27 | [Linux and SSH for working on a remote GPU machine](27_linux_and_ssh.md) | 101–201 | live on a remote Linux GPU box: keys, tunnels, rsync, tmux, scripts | 8 | — | `remote_run.sh` (not included in public edition) |
| 27b | [Networking for ML engineers: Linux networking, file transfer, port forwarding, Docker and Compose](27b_networking_for_ml.md) | 101–201 | diagnose connections layer by layer; forwards, Compose, all-reduce costs | 10 | — | [`net_check.sh`](../code/nvidia/net_check.sh) |
| 28 | [The DGX Spark and the NVIDIA platform: what you have and how it fits together](28_dgx_spark_and_nvidia_platform.md) | 201 | say what the Spark is, measured: SMs, memory, bandwidth, TFLOPS | 8 | — | [`bench_matmul.py`](../code/nvidia/bench_matmul.py) |
| 28b | [The working development environment: configuring the DGX Spark from first boot](28b_spark_workstation_setup.md) | 101–301 | rebuild the dev environment and say where every setting takes effect | 10 | — | [`spark_first_hour.sh`](../code/nvidia/spark_first_hour.sh) |
| 28c | [Spark command patterns and the three Brev runs](28c_spark_command_patterns.md) | Beginner → confident remote operator | replay the orchestrator's command patterns and the three Brev runs; run the configuration checklist | 10 | — | `gpuq` (not included in public edition) |
| 29 | [The NVIDIA development environment on the DGX Spark](29_nvidia_dev_environment.md) | 201 | build a reproducible PyTorch-CUDA venv with tests passing on the GPU | 6 | — | [`verify_env.py`](../code/nvidia/verify_env.py) |
| 30 | [Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog](30_containers_and_ngc.md) | 201 | run and extend NGC's PyTorch container with your code mounted | 8 | — | [`run_container.sh`](../code/nvidia/run_container.sh) |
| 31 | [CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton](31_cuda_for_pytorch_users.md) | 301–401 | reason with the roofline; write and benchmark three Triton kernels | 12 | — | [`triton_kernels.py`](../code/nvidia/triton_kernels.py) |
| 32 | [Profiling and optimizing training and inference on the GPU](32_profiling_and_optimization.md) | 301–401 | profile a training step and apply fixes in the right order | 12 | — | [`profile_train.py`](../code/nvidia/profile_train.py) |
| 33 | [NVIDIA's AI frameworks and the inference stack: NeMo, TensorRT-LLM, Triton Inference Server, NIM, vLLM, NCCL](33_nvidia_ai_frameworks.md) | 301 | pick the right NVIDIA framework; serve a local LLM and measure it | 8 | — | [`serve_hf_model.py`](../code/nvidia/serve_hf_model.py) |
| 34 | [Cloud GPUs with NVIDIA Brev: renting an H200 for the big runs](34_brev_cloud_gpus.md) | 201–301 | rent, bring up, use and shut down a cloud GPU on purpose | 8 | — | [`brev_bootstrap.sh`](../code/nvidia/brev_bootstrap.sh) |
| 35 | [After the paper II: reasoning, agents, retrieval, and mixture-of-experts](35_reasoning_agents_rag_moe.md) | 301–401 | implement MoE, RAG, a ReAct agent and verifiable-reward RL at small scale | 10 | — | [`19_moe_rag_agents.py`](../code/19_moe_rag_agents.py) |
| 56 | [Running local LLMs on the DGX Spark](56_running_local_llms.md) | 301 | launch, measure and stop a local LLM service; choose memory, format and runtime from evidence | 8 | — | [`local_llms/`](../code/local_llms/) |
| 57 | [Nemotron — NVIDIA's open model family, and Nemotron 3.5 Lightning on the DGX Spark](57_nemotron.md) | 301 | reconstruct a hybrid MoE/Mamba model's memory from its checkpoint; qualify a bounded local deployment | 10 | — | [`nemotron/`](../code/nemotron/) |
| D0 | [Speech-to-text on the Spark](00_speech_to_text_on_spark.md) | Day 0 course | transcribe, resume and search a lecture batch with Whisper; 25/25 measured transcripts | 6–8 | — | [`whisper_transcribe.py`](../code/nvidia/whisper_transcribe.py) |
| | **Part IV: experiments and the capstone** | | | | | |
| 36 | [Running your own experiments: one GPU to many](36_experiments_one_gpu_to_many.md) | 201–301 | design, track and compare experiments; go from one GPU to DDP/FSDP | 10 | — | [`experiment.py`](../code/nvidia/experiment.py) |
| 37 | [Capstone: your training runs](37_capstone_training_runs.md) | 401 | run, diagnose and evaluate three real training runs yourself | 20 | — | [`capstone/`](../code/capstone/) |
| | **Part V: going deeper into engineering** | | | | | |
| 39 | [Data engineering for pre-training: from raw text to a training-ready corpus](39_data_engineering.md) | 201–301 | turn raw text into an inspected, deduplicated, tokenized corpus | 9 | — | [`data/`](../code/data/) |
| 40 | [Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4](40_numerics_and_mixed_precision.md) | 301–401 | say where a step rounds and choose precision from measurements | 9 | — | [`numerics/`](../code/numerics/) |
| 41 | [Quantization and deployment: int8, int4 and NVFP4 on the Spark](41_quantization_and_deployment.md) | 301–401 | quantize by hand and choose a deployment format from measurements | 9 | — | [`quant/`](../code/quant/) |
| 42 | [Evaluation: how do you know a model is good?](42_evaluation.md) | 301 | evaluate with uncertainty and provenance attached to every number | 9 | — | [`eval/`](../code/eval/) |
| 43 | [Reinforcement learning for post-training: from policy gradient to PPO and GRPO](43_rl_for_post_training.md) | 401 | derive and implement REINFORCE, PPO and GRPO; tell reward from task | 10 | — | [`rl/`](../code/rl/) |
| 44 | [Debugging training runs: a bug gallery with reproductions](44_debugging_training_runs.md) | 301 | reproduce a training failure cheaply and verify the fix | 9 | — | [`debug/`](../code/debug/) |
| 45 | [Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built](45_reading_real_code.md) | 301 | trace nanoGPT, HF Llama and llama.cpp from token IDs to logits | 9 | — | [`reading/`](../code/reading/) |
| 46 | [The Hugging Face ecosystem end to end: hub, datasets, tokenizers, transformers, accelerate, peft, trl](46_huggingface_ecosystem.md) | 301 | rebuild the tutorial's pipeline with HF libraries and explain them | 9 | — | [`hf/`](../code/hf/) |
| | **Becoming a researcher: doing science in AI — start with Chapter 64** | | | | | |
| 64 | [AI research as science — epistemics, measurement and the researcher's standards](64_ai_research_as_science.md) | 301 | treat an eval as an instrument, separate observation from inference, adopt checkable standards | 4 | — | [`standards.md`](../code/research/standards.md) |
| | **Part VI: research craft** | | | | | |
| 47 | [How research actually works: an experiment, end to end](47_how_research_works.md) | 301–401 | turn a curiosity into a falsifiable experiment and a bounded claim | 8 | — | [`ch47_experiment.py`](../code/research/ch47_experiment.py) |
| 48 | [Research taste: finding questions worth answering](48_research_taste.md) | 301–401 | choose questions worth answering under your real constraints | 8 | — | [`taste_experiment.py`](../code/research/taste_experiment.py) |
| 49 | [Reproducing papers: the fastest way to learn, and your first public work](49_reproducing_papers.md) | 301–401 | reproduce one paper claim and explain the discrepancies publicly | 8 | — | [`scaling49.py`](../code/research/scaling49.py) |
| 50 | [Producing public work: repos, write-ups, posts, talks](50_producing_public_work.md) | 301–401 | package an experiment others can rerun, criticise and build on | 8 | — | [`build_public_50.py`](../code/research/build_public_50.py) |
| 51 | [Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton](51_contributing_to_open_source.md) | 301–401 | land a small, reviewable change in a real ML project | 8 | — | [`ch51_repro.py`](../code/research/ch51_repro.py) |
| 52 | [Your first original research project: a 12-week plan](52_your_research_project.md) | 301–401 | run a 12-week original project from pilot to public result | 8 | — | [`power_sim.py`](../code/research/power_sim.py) |
| 53 | [The path to a top research lab: roles, signals, preparation](53_path_to_a_research_lab.md) | 401 | choose a role and build evidence that matches it | 8 | — | [`ch53_evidence.py`](../code/research/ch53_evidence.py) |
| 54 | [Thinking and communicating like a researcher: claims, explanations, talks, discussions](54_communicating_like_a_researcher.md) | 301–401 | state, explain, defend and write up a result like a researcher | 10 | — | [`claim_tools.py`](../code/research/claim_tools.py) |
| 55 | [Safety, alignment and responsible research](55_safety_alignment_and_responsible_research.md) | 401 | state the alignment problem precisely; run a small refusal and judge-bias eval; write a model card | 8 | — | [`safety_eval.py`](../code/research/safety_eval.py) |
| | **Part VII: evals and testing** | | | | | |
| 58 | [Building evaluations from scratch](58_building_evals_from_scratch.md) | 301 | design an eval question, write its items, scorers and harness; defend the estimate with uncertainty | 10 | — | [`harness.py`](../code/evals/harness.py) |
| 59 | [Evaluating systems — judges, RAG, agents, long context, safety, code, humans](59_evaluating_systems.md) | 301–401 | evaluate judges, RAG, agents, long context and code component by component | 10 | — | [`ch59_run.py`](../code/evals/ch59_run.py) |
| 60 | [Testing ML code — unit, property, regression, training and inference tests](60_testing_ml_code.md) | 301 | build a CPU test suite; tell a software defect from sampling variation or a bad test | 8 | — | [`tests_examples/`](../code/evals/tests_examples/) |
| 61 | [Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost](61_eval_and_test_infrastructure.md) | 301–401 | turn an evaluation into an auditable gate: input checks, uncertainty, budgets, provenance | 6 | — | [`infra61/`](../code/evals/infra61/) |
| 62 | [Project — the test and eval suite for this repository, built](62_project_test_and_eval_suite_for_this_repo.md) | 301 | run, inspect and extend this repository's own test and eval suite | 8 | — | [`suite/`](../code/evals/suite/) |
| 63 | [Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics](63_evaluating_research_claims.md) | 401 | audit a results table, run a controlled ablation and write an auditable review | 7 | — | [`claims63.py`](../code/evals/claims63.py) |
| | **Return here: the study guide** | | | | | |
| 38 | [Study guide: how to learn all of this](38_study_guide.md) | all. Read §§38.1–38.4 on your first day; return every Friday and every month | choose a path, pass gates, keep spaced practice and critique going | 3 | — | [`anki_export.py`](../code/research/anki_export.py) |

## 38.2 Choose a path

**🧭 Mental model**

```
 diagnostic score ──► goal ──► path table (weeks × {read, run, produce, explainers, gate})
                                   │
                    hours/week you really have ──► stretch the weeks, never reorder past a prerequisite
                                   │
                    Friday gate passed? ──yes──► next week      no ──► repeat the week's weakest item
```

- **The model:** a path is a walk through the prerequisite graph with a weekly budget and a weekly gate. The budget sets the calendar; the gate decides whether you advance.
- **Misconception it replaces:** "if I fall behind the schedule I should skip ahead." Fall behind by stretching the week. The gate, not the date, says when you are ready.
- **Prove it** (the weekly load of every path below, computed from the map's hours) **[run here]**:

```bash
.venv/bin/python work/chapters/ch38/path_audit.py | grep -E "^(Path|Track)|per-week"
```

```
Path A: understand the paper (2 weeks)
  weeks=2 chapters=13 hours=77 per-week=[40 37]
Path B: build and train your own models (6 weeks)
  weeks=6 chapters=28 hours=192 per-week=[32 31 31 30 36 32]
Path C: work on NVIDIA hardware professionally (3 weeks)
  weeks=3 chapters=17 hours=114 per-week=[38 36 40]
Path D: the complete path (about 12 weeks, plus a capstone week)
  weeks=13 chapters=50 hours=387 per-week=[30 25 28 34 28 27 34 28 28 34 30 28 33]
Track M: math prerequisites (10 weeks, in parallel)
  weeks=10 chapters=7 hours=100 per-week=[12 10 10 10 10 10 12 12 6 8]
Track R: the research track (12 weeks after Path D)
  weeks=12 chapters=28 hours=290 per-week=[26 33 27 21 21 17 21 19 25 31 26 23]
```

Every path starts with the Day 0 primers it needs; **skip any primer whose ✅ Check yourself you can already answer**. The hour figures assume the weekly loads printed above. If you have 10–15 hours a week, double or triple the number of weeks and keep the order. "Explainers" are the beginner-friendly paper summaries in [`paper/explainers/`](../paper/explainers/); each week names the reading path (`_index_NN`) and the specific explainers. Open a paper's PDF only after its explainer, and only for the sections the explainer's "How to read the paper" names.

The [diagnostic](00b_diagnostic.md#scoring) maps your score to a path and a starting chapter. In short: total ≤ 15/40 → Path D from Day 0; 16–27 → Path B or D from Chapter 0 or 1; 28–35 → Path A, B or C by goal, starting where your weakest section points; 36+ → Path C or the research track.

### Path A: understand the paper (2 weeks)

For readers who want to read "Attention Is All You Need" fluently, derive its claims and type it once. About 38 hours a week (full time); at 15 hours a week, take five weeks.

**Entry assumed:** [Chapter 0](00_foundations_ai_ml_deep_learning.md) if you already know what training, a loss and a neural network are; otherwise read it first (+10 h).

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [Day 0 math primer](00_primer_math.md) (skip if known) · [1](01_the_big_picture.md) · [2](02_math_from_zero.md) · [3](03_neural_networks_from_zero.md) · [4](04_coding_from_zero.md) · [5](05_sequences_before_transformers.md) · [6](06_attention_intuition.md) · [7](07_transformer_architecture.md) | `code/01_first_taste.py --smoke`; `code/01_attention_numpy.py`; notebooks nb02, nb06 | Chapter 6's 3-token attention by hand on paper; log entries 1–5, each with a scored prediction | [_index_01](../paper/explainers/_index_01.md): [seq2seq](../paper/explainers/sutskever_seq2seq_1409.3215.md), [Bahdanau](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md), [BPE](../paper/explainers/sennrich_bpe_1508.07909.md), [ResNet](../paper/explainers/he_resnet_1512.03385.md), [LayerNorm](../paper/explainers/ba_layer_normalization_1607.06450.md) | Reproduce Chapter 6's worked example from memory; all Check-yourself answers for 2, 6, 7 correct |
| 2 | [8](08_math_deep_dive.md) · [9](09_build_it_yourself.md) · [10](10_training_and_inference.md) · [12](12_after_the_paper.md) · [21](21_the_annotated_paper.md) | `checkpoints.py 9` in your lab folder; `code/02_train_reverse_task.py`; `code/14_paper_checks.py`; nb08 | Your own lab folder passing all 9 checkpoints; a one-page "the paper in my words" with every symbol defined | [The paper](../paper/explainers/attention_is_all_you_need_1706.03762.md), [Adam](../paper/explainers/kingma_adam_1412.6980.md), [label smoothing](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md), [weight tying](../paper/explainers/press_wolf_weight_tying_1608.05859.md), [BLEU](../paper/explainers/post_clarity_bleu_1804.08771.md); then the PDF with Chapter 21 open | Part I gate items 1–3 (§38.3) |

Chapter 21 lists Chapters 11 and 13 among its prerequisites; this path leaves them out on purpose (Chapter 21 is readable when you follow its links). Read [11](11_using_transformers_in_practice.md) next if you want to use real models.

### Path B: build and train your own models (6 weeks)

Before Part V, complete Neural Networks foundations [part 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md), [part 2](00_nn_foundations_2_architectures.md), and [part 3](00_nn_foundations_3_generalization_and_generative_models.md); after [42](42_evaluation.md) and [47](47_how_research_works.md), continue the build track through [Part VII, 58–63](58_building_evals_from_scratch.md).

For readers who want to build, train and measure their own Transformers on the Spark. About 32 hours a week. The Neural Networks foundations course enters after Chapter 4 and before Chapter 15, as its authors intended.

**Entry assumed:** nothing beyond a terminal.

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [Linux/bash primer](00_primer_linux_bash.md) · [Python/uv primer](00_primer_python_uv.md) · [git primer](00_primer_git.md) (then start the [Git and GitHub course](00_git_and_github_for_research.md), spread over weeks 1–3) · [Python primer](00_primer_python.md) · [0](00_foundations_ai_ml_deep_learning.md) · [1](01_the_big_picture.md) · [2](02_math_from_zero.md) | `code/00_foundations.py --smoke`; `code/01_first_taste.py`; `.venv/bin/python -m pytest code/test_00_foundations.py -q` | A git repo of your own work; `work/` started; first 3 log entries | [Shannon](../paper/explainers/shannon_entropy_printed_english_web.md), [seq2seq](../paper/explainers/sutskever_seq2seq_1409.3215.md) | Day 0 fast-path gate (§38.3) |
| 2 | [3](03_neural_networks_from_zero.md) · [4](04_coding_from_zero.md) · [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) | `code/00_neural_net_numpy.py`; `code/nn/nn1.py` items; its MNIST lab on the Spark | A dense network with hand-written backward that passes a gradient check | [Glorot init](../paper/explainers/glorot_bengio_init_web.md), [Kaiming init](../paper/explainers/he_kaiming_init_1502.01852.md), [dropout](../paper/explainers/srivastava_dropout_web.md) | Re-derive softmax + cross-entropy gradient = p − y on paper in 10 min |
| 3 | [5](05_sequences_before_transformers.md) · [6](06_attention_intuition.md) · [7](07_transformer_architecture.md) · [8](08_math_deep_dive.md) · [9](09_build_it_yourself.md) | nb06, nb08; the lab with `checkpoints.py` after every step | Your lab Transformer trained to 100% on digit reversal | [_index_01](../paper/explainers/_index_01.md) to [the paper](../paper/explainers/attention_is_all_you_need_1706.03762.md) | Part I gate (§38.3) |
| 4 | [10](10_training_and_inference.md) · [12](12_after_the_paper.md) · [15](15_backprop_by_hand.md) · [18](18_optimization_deep_dive.md) | `code/09_transformer_numpy_backprop.py`; `code/12_optimization_experiments.py`; nb15, nb18 | A gradient-check table for every module you wrote by hand; the warmup/no-warmup loss figure, regenerated | [Adam](../paper/explainers/kingma_adam_1412.6980.md), [AdamW](../paper/explainers/loshchilov_hutter_adamw_1711.05101.md), [pre-LN](../paper/explainers/xiong_on_layer_normalization_2002.04745.md), [mixed precision](../paper/explainers/micikevicius_mixed_precision_1710.03740.md) | Derive attention backward (dV, dA, dS, dQ, dK) from memory and check it numerically |
| 5 | [GPU primer](00_primer_gpu_quickstart.md) · [14](14_tokenization_from_scratch.md) · [19](19_build_a_modern_gpt.md) · [22](22_scaling_and_systems.md) | `code/08_bpe_from_scratch.py`; the lab GPT from an empty folder; `code/15_systems_memory_and_flops.py` | Your lab GPT trained, sampled and checkpointed; a memory/time prediction for a 10M model written *before* measuring | [_index_02](../paper/explainers/_index_02.md): [RMSNorm](../paper/explainers/zhang_sennrich_rmsnorm_1910.07467.md), [SwiGLU](../paper/explainers/shazeer_glu_variants_swiglu_2002.05202.md), [RoPE](../paper/explainers/su_roformer_rope_2104.09864.md), [GQA](../paper/explainers/ainslie_gqa_2305.13245.md); [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) | Rebuild the lab GPT's attention block from a blank file in < 45 min |
| 6 | [27](27_linux_and_ssh.md) · [28](28_dgx_spark_and_nvidia_platform.md) · [29](29_nvidia_dev_environment.md) · [36](36_experiments_one_gpu_to_many.md) §§36.1–36.6 | `code/nvidia/bench_matmul.py` and `verify_env.py` on the Spark under `flock`; a 3-seed learning-rate sweep with `code/nvidia/sweep.py` | A tracked sweep with a results table, a figure, and a 150-word abstract | [Goyal](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md), [McCandlish](../paper/explainers/mccandlish_gradient_noise_scale_1812.06162.md) | Part II gate items 1–2 and Spark tasks 1, 5 (§38.8) |

Chapter 36 assumes 33 and 34 for its multi-GPU half (§§36.7–36.9); this path stops before it. Continue with Path C or Path D weeks 9–13 for the capstone.

**Karpathy companions.** Use the [per-lecture shelf](https://karpathy.ai/) beside Chapters 3, 9, 14 and 19, BatchNorm/backprop beside 15, GPT-2 systems beside 22/36, and the talk labs beside 24/56; the original guides and checked code now sit beside 25 locally generated, unreviewed ASR transcripts for private study. The [repository shelf](https://github.com/karpathy) adds minGPT, llm.c and nanochat with separate CPU evidence and unverified GPU plans.

**Python course companions.** Beside the [Python primer](00_primer_python.md), Python/uv and Chapter 4, use [Pattis](https://www.ics.uci.edu/~pattis/) ICS31 → [Thornton](https://www.ics.uci.edu/~thornton/) ICS32 → either ICS33 (mirrored notes and worked quizzes for private study, with documented source gaps and GUI verification limits), or [CS 61A](https://cs61a.org/) weeks 1–7 alongside CS foundations 1; pair Cats with CS foundations 2's memoization/edit distance and keep Chapter 4's NumPy/PyTorch route.

**Outside help for this path.** If systems are your weak side, the [systems-weak study plan](00_outside_courses_and_books.md#systems-weak-reader-path-b-then-path-c) attaches here: it spans Path B weeks 1–6 and Path C weeks 1–3, one outside source per obstacle. After the [Linux/bash primer](00_primer_linux_bash.md), the self-contained [Missing Semester (2020 and 2026 editions)](https://missing.csail.mit.edu/) reinforces the drill ladders: its shell, tools, scripting and data-wrangling lectures support [Bash fluency](00_bash_fluency.md) B.2–B.10 and the [B.13 ladder](00_bash_fluency.md#b13-the-drill-set); its command-line-environment and debugging lectures support [Linux mastery](00_linux_mastery.md) L.6–L.8 and L.14–L.15 and the [L.16 ladder](00_linux_mastery.md#l16-the-drill-set-and-the-mastery-ladder). The primary 2026 two-week route (with 2020 scripting, wrangling and security supplements) in its [MAP](https://missing.csail.mit.edu/) fits beside weeks 1–2. The ladders' gates still decide; Missing Semester's reference checks do not certify your work.

### Path C: work on NVIDIA hardware professionally (3 weeks)

For readers who will make GPUs go fast for a living: Linux under research, containers, kernels, profiling, serving, cloud. About 38 hours a week.

**Entry assumed:** Path B complete — Ch 0–10, Ch 12, Ch 14, Ch 15, Ch 18, Ch 19, Ch 22, Ch 27, Ch 28, Ch 29 and the first half of Chapter 36 — or diagnostic Part C (Linux/GPU) ≥ 8 with Part B (coding) ≥ 8.

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [Linux systems primer](00_primer_linux_systems.md) · [C primer](00_primer_c.md) · [Docker/Compose primer](00_primer_docker_compose.md) · [NVIDIA primer](00_primer_nvidia.md) · [27b](27b_networking_for_ml.md) · [28b](28b_spark_workstation_setup.md) · [28c](28c_spark_command_patterns.md) | `code/nvidia/net_check.sh`; `code/nvidia/spark_first_hour.sh`; the 28c configuration checklist | Your dotfiles and `~/.ssh/config` under git; a one-page diagram of every layer from keystroke to `/dev/nvidia0` | [Megatron-LM](../paper/explainers/shoeybi_megatron_lm_1909.08053.md), [ZeRO](../paper/explainers/rajbhandari_zero_1910.02054.md) | "Operate the machine" gate (§38.3) |
| 2 | [CUDA primer](00_primer_cuda.md) · [30](30_containers_and_ngc.md) · [25](25_efficient_attention_and_ssms.md) · [31](31_cuda_for_pytorch_users.md) · [11](11_using_transformers_in_practice.md) | NGC container with the test suite inside; `code/17_efficient_attention.py --quick`; `code/nvidia/triton_kernels.py` | Three Triton kernels with correctness checks and a block-size sweep; a roofline plot with your kernels on it | [_index_05](../paper/explainers/_index_05.md): [FlashAttention](../paper/explainers/dao_flashattention_2205.14135.md), [FlashAttention-2](../paper/explainers/dao_flashattention2_2307.08691.md) | Explain from the roofline why your softmax kernel is bandwidth-bound, with numbers |
| 3 | [clusters and cloud primer](00_primer_clusters_and_cloud.md) · [32](32_profiling_and_optimization.md) · [33](33_nvidia_ai_frameworks.md) · [34](34_brev_cloud_gpus.md) · [36](36_experiments_one_gpu_to_many.md) §§36.7–36.10 | `code/nvidia/profile_train.py`; `code/nvidia/bench_optimizations.py`; `code/nvidia/serve_hf_model.py` + `bench_decode.py`; `brev_bootstrap.sh --dry-run` | A profile-guided optimisation report (before/after ms per step, MFU); a decode-throughput table against the bandwidth bound | [Pope inference](../paper/explainers/pope_efficiently_scaling_inference_2211.05102.md), [PagedAttention](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md), [GPTQ](../paper/explainers/frantar_gptq_2210.17323.md) | Part III gate (§38.3) |

Chapter 33 lists Chapter 24 (post-training) as a prerequisite, and Chapter 34 lists Chapter 23 (the WMT14 scripts it runs on a rented GPU); read [24](24_post_training.md) if 33's alignment and NeMo sections lose you, and [23](23_reproducing_the_paper.md) before running 34's WMT14 commands. Continue with Part V's [40](40_numerics_and_mixed_precision.md), [41](41_quantization_and_deployment.md) and [44](44_debugging_training_runs.md); after 33 and 41, the NVIDIA path ends with [56](56_running_local_llms.md) (running local LLMs) and [57](57_nemotron.md) (Nemotron on the Spark). Add [Speech-to-text on the Spark](00_speech_to_text_on_spark.md) beside these chapters for the audio-to-transcript pipeline, then use the local service to summarize a transcript; the measured batch covers 25 lectures (40.60 audio hours, 74.3 GPU minutes).

### Path D: the complete path (about 12 weeks, plus a capstone week)

Everything in Parts I–IV in an order that respects every declared prerequisite, about 30 hours a week. At 15 hours a week it takes about six months; that is a normal pace for this much material. Parts V, VI and VII follow as the research track below, with the PhD research primer and course read alongside it.

**Entry assumed:** nothing beyond a terminal.

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [Linux/bash](00_primer_linux_bash.md) · [Python/uv](00_primer_python_uv.md) · [git](00_primer_git.md) (+ the [Git and GitHub course](00_git_and_github_for_research.md) over weeks 1–3) · [Python](00_primer_python.md) · [math](00_primer_math.md) · [GPU](00_primer_gpu_quickstart.md) primers · [0](00_foundations_ai_ml_deep_learning.md) · [1](01_the_big_picture.md) | primers' "Do it now" blocks; `code/00_foundations.py`; `code/01_first_taste.py` | Your repo under git; research log started; diagnostic baseline saved | [Shannon](../paper/explainers/shannon_entropy_printed_english_web.md) | Day 0 fast-path gate |
| 2 | [2](02_math_from_zero.md) · [3](03_neural_networks_from_zero.md) · [4](04_coding_from_zero.md) · [5](05_sequences_before_transformers.md) · [6](06_attention_intuition.md) | nb02, nb06; `code/research/experiments/ch02_softmax_controls.py` … `ch06_value_intervention.py` | Attention by hand; five 🔬 experiments with tables | [_index_01](../paper/explainers/_index_01.md) up to [Luong](../paper/explainers/luong_effective_attention_1508.04025.md) | Anki deck imported; daily reviews running |
| 3 | [7](07_transformer_architecture.md) · [8](08_math_deep_dive.md) · [9](09_build_it_yourself.md) · [10](10_training_and_inference.md) | the lab; nb08, nb09x; `code/02_train_reverse_task.py` | Lab folder, 9/9 checkpoints | [The paper](../paper/explainers/attention_is_all_you_need_1706.03762.md), [Adam](../paper/explainers/kingma_adam_1412.6980.md), [label smoothing](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md) | Part I gate items 1–2 |
| 4 | [11](11_using_transformers_in_practice.md) · [12](12_after_the_paper.md) · [13](13_exercises_glossary_references.md) · [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md) | `code/04_use_pretrained.py`; `code/07_modern_blocks.py`; `code/nn/nn1.py` | 20 exercises of Chapter 13 attempted before reading answers; MNIST MLP > 98% | [GPT-1](../paper/explainers/radford_gpt1_web.md), [BERT](../paper/explainers/devlin_bert_1810.04805.md), [GPT-2](../paper/explainers/radford_gpt2_web.md) | Part I gate (all items) |
| 5 | [14](14_tokenization_from_scratch.md) · [15](15_backprop_by_hand.md) · [16](16_probability_and_information_theory.md) | `code/08_bpe_from_scratch.py`; `code/09_transformer_numpy_backprop.py`; `code/10_information_theory.py`; nb15, nb16 | Your own BPE reproducing Chapter 5.2's toy merges; NumPy backward matching autograd | [SentencePiece](../paper/explainers/kudo_richardson_sentencepiece_1808.06226.md), [Shannon](../paper/explainers/shannon_entropy_printed_english_web.md) | Derive LayerNorm backward from memory |
| 6 | [17](17_linear_algebra_deeper.md) · [18](18_optimization_deep_dive.md) · [21](21_the_annotated_paper.md) | `code/11_linear_algebra_lora.py`; `code/12_optimization_experiments.py`; `code/14_paper_checks.py`; nb17, nb18 | LoRA from scratch; warmup-collapse figure; a quirks list for the paper | [LoRA](../paper/explainers/hu_lora_2106.09685.md), [RoPE](../paper/explainers/su_roformer_rope_2104.09864.md), [AdamW](../paper/explainers/loshchilov_hutter_adamw_1711.05101.md), [pre-LN](../paper/explainers/xiong_on_layer_normalization_2002.04745.md) | Monthly re-derivations (§38.4) pass |
| 7 | [19](19_build_a_modern_gpt.md) · [20](20_inside_a_trained_transformer.md) · [22](22_scaling_and_systems.md) | the lab GPT; `code/13_interpretability.py`; `code/15_systems_memory_and_flops.py`; nb19x, nb20 | Lab GPT from an empty folder; an induction-head ablation table | [_index_06](../paper/explainers/_index_06.md): [induction heads](../paper/explainers/olsson_induction_heads_2209.11895.md); [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md); [activation checkpointing](../paper/explainers/chen_activation_checkpointing_1604.06174.md) | Part II gate item 1 |
| 8 | [23](23_reproducing_the_paper.md) · [24](24_post_training.md) · [27](27_linux_and_ssh.md) | `code/wmt14/` on Multi30k (CPU, ~15 min); `code/16_post_training.py`; `remote_run.sh` in tmux on the Spark | A BLEU table with checkpoint averaging on/off; an SFT/DPO comparison | [InstructGPT](../paper/explainers/ouyang_instructgpt_2203.02155.md), [DPO](../paper/explainers/rafailov_dpo_2305.18290.md), [BLEU](../paper/explainers/post_clarity_bleu_1804.08771.md) | "Survive a disconnect" Spark task (§38.8) |
| 9 | [25](25_efficient_attention_and_ssms.md) · [26](26_beyond_text.md) · [35](35_reasoning_agents_rag_moe.md) | `code/17_efficient_attention.py`; `code/18_vision_transformer.py`; `code/19_moe_rag_agents.py --quick`; nb25 | FlashAttention forward+backward checked against autograd | [FlashAttention](../paper/explainers/dao_flashattention_2205.14135.md), [Mamba](../paper/explainers/gu_dao_mamba_2312.00752.md), [ViT](../paper/explainers/dosovitskiy_vit_2010.11929.md), [RAG](../paper/explainers/lewis_rag_2005.11401.md), [Switch](../paper/explainers/fedus_switch_transformers_2101.03961.md) | Part II gate (all items) |
| 10 | [27b](27b_networking_for_ml.md) · [28](28_dgx_spark_and_nvidia_platform.md) · [28b](28b_spark_workstation_setup.md) · [29](29_nvidia_dev_environment.md) | `net_check.sh`; `bench_matmul.py`, `verify_env.py`, `determinism_check.py` under `flock` | Your measured TFLOPS and GB/s next to the canonical ones | [Pope inference](../paper/explainers/pope_efficiently_scaling_inference_2211.05102.md) | "Operate the machine" gate |
| 11 | [28c](28c_spark_command_patterns.md) · [30](30_containers_and_ngc.md) · [31](31_cuda_for_pytorch_users.md) | NGC container + tests; Triton kernels | Three kernels, checked and benchmarked | [FlashAttention-2](../paper/explainers/dao_flashattention2_2307.08691.md) | Roofline explanation with numbers |
| 12 | [32](32_profiling_and_optimization.md) · [33](33_nvidia_ai_frameworks.md) · [34](34_brev_cloud_gpus.md) | `profile_train.py`; `serve_hf_model.py` + `bench_decode.py`; `brev_bootstrap.sh --dry-run` | Optimisation report; decode table | [PagedAttention](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md), [ZeRO](../paper/explainers/rajbhandari_zero_1910.02054.md) | Part III gate |
| 13 (capstone) | [36](36_experiments_one_gpu_to_many.md) · [37](37_capstone_training_runs.md) · [38](38_study_guide.md) | sweeps; DDP equivalence; the three capstone runs, launched by you | `runs/capstone/NOTES.md` complete; three run reports | [Goyal](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md), [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md) | Part IV gate |

### Track M: math prerequisites (10 weeks, in parallel)

For readers whose diagnostic math score is below 8/10, or who want the textbook depth that Chapters 2, 8 and 15–18 assume. About 10 hours a week alongside any path. The route is the Math Foundations textbook, parts 1–4, then Chapter 2 → Chapter 8 → Chapters 15–18, with the imported course's seven assessment gates (A–G, from [`prereq/`](../prereq/README.md)) as checkpoints. The gate table, thresholds and remediation lessons are in the [diagnostic](00b_diagnostic.md#prerequisite-gates-a-to-g); here is the schedule.

If the opening of Math 1 moves too quickly, first use [Arithmetic 1A](00_math_foundations_1a_arithmetic.md). Its unit prerequisites make the pace adjustable; extend the week table rather than compressing those steps into a deadline. The [teaching-depth contract](../TEACHING_DEPTH.md) applies across topics and records which expansions remain to be done.

For the slowest route of all, use the imported course's own lessons: each one listed in the [step-by-step notebook index](../notebooks/prereq_steps/README.md) works every idea by hand, says it aloud, runs it in Python and draws it.

**Entry assumed:** Ch 3, Ch 6 and Ch 7 read in your main path before week 10.

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [Math primer](00_primer_math.md) · [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) (first half) | `code/math/math1.py --item …` for each worked example | An error log: every mistake, the repaired version, a fresh example | — | Gate A attempt ([assessment 01](../prereq/assessments/01_foundations.md)) |
| 2 | [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) (second half) | `code/math/test_math_math1.py` | Exercises with solutions compared only after a closed-book attempt | — | Gate A ≥ 16/20; gate B ([02 algebra](../prereq/assessments/02_algebra_core.md)) ≥ 15/18 |
| 3 | [Math Foundations 2](00_math_foundations_2_linear_algebra.md) (first half) | `code/math/math2.py` | Shape-annotated derivations of a projection and a non-square product | — | — |
| 4 | [Math Foundations 2](00_math_foundations_2_linear_algebra.md) (second half) | `code/math/test_math_math2.py` | SVD of a small matrix by hand, checked in NumPy | [LoRA](../paper/explainers/hu_lora_2106.09685.md) | Gate C ([03 linear algebra](../prereq/assessments/03_linear_algebra.md)) ≥ 13/16 |
| 5 | [Math Foundations 3](00_math_foundations_3_calculus_optimization.md) (first half) | `code/math/math3.py` | Chain rule on a computation graph with a shared node | — | — |
| 6 | [Math Foundations 3](00_math_foundations_3_calculus_optimization.md) (second half) | `code/math/test_math_math3.py`; prereq lessons 047–048 | A JVP and a VJP by hand for the same function | [Adam](../paper/explainers/kingma_adam_1412.6980.md) | Gate E ([05 calculus](../prereq/assessments/05_calculus_core.md)) ≥ 16/20 |
| 7 | [Math Foundations 4](00_math_foundations_4_probability_statistics_information.md) (first half) | `code/math/math4.py` | A covariance derivation with its sampling assumptions stated | — | — |
| 8 | [Math Foundations 4](00_math_foundations_4_probability_statistics_information.md) (second half) | `code/math/test_math_math4.py` | MLE ⇒ cross-entropy, derived in your own words | [Shannon](../paper/explainers/shannon_entropy_printed_english_web.md) | Gate F ([06 probability](../prereq/assessments/06_probability_core.md)) ≥ 20/24 |
| 9 | [2](02_math_from_zero.md) (as a fluency check, not a first read) | nb02 | Every Chapter 2 Check-yourself answered in < 30 s each | — | Gates D ([04 Python](../prereq/assessments/04_python_core.md)) ≥ 12/15 and G ([07 scientific Python](../prereq/assessments/07_scientific_python.md)) ≥ 13/16 |
| 10 | [8](08_math_deep_dive.md) | nb08; `code/test_transformer.py` | The §38.9 checklist items 1–12 derived on paper | [The paper](../paper/explainers/attention_is_all_you_need_1706.03762.md) | Then Chapters [15](15_backprop_by_hand.md)–[18](18_optimization_deep_dive.md) in your main path |

**Outside help for this track.** The [math-weak study plan](00_outside_courses_and_books.md#math-weak-reader-path-d-with-track-m) attaches beside this week table and Path D weeks 1–7: one outside source (for example Axler or Blitzstein, both self-contained under `courses/`) per gap, then back to the Math Foundations item.

The [NN foundations course](00_nn_foundations_1_from_neuron_to_deep_mlp.md) and the imported NN01–NN12 lessons ([guide](../prereq/research/neural_networks/README.md)) are an alternative dense-network/autodiff route before Chapter 15.

### Track R: the research track (12 weeks after Path D)

The researcher thread runs through the whole program: Chapter [1](01_the_big_picture.md) starts the log (`code/01_first_taste.py`; your first artefact goes in `work/chapters/ch01/`); [9](09_build_it_yourself.md) is your first controlled experiment (memorisation versus generalisation); [19](19_build_a_modern_gpt.md) your first paired sweep; [36](36_experiments_one_gpu_to_many.md) makes runs reproducible; [37](37_capstone_training_runs.md) is your first long, real result. Track R then turns those habits into research practice under one heading, **Becoming a researcher: doing science in AI**: [Chapter 64](64_ai_research_as_science.md) first, then Part VI (research craft, 47–55) interleaved week by week with Part VII (evals and testing, 58–63), exactly as [Chapter 64 §64.10](64_ai_research_as_science.md#6410-how-parts-vi-and-vii-fit-together) lays out (design → measure → test → infer → communicate → publish). Part V chapters enter as each project needs them. The Neural Networks foundations parts 2 and 3 come first: this program treats them as the prerequisite for Part V. Before week 3, do Part VII's one-time model download ([Chapter 58 §"One-time setup"](58_building_evals_from_scratch.md#one-time-setup-download-the-models)). The "Gate" column is §64.10's "evidence required to proceed". About 24 hours a week on average (17–33 by §38.2's audit), plus project time in the "Produce" column.

**Entry assumed:** Path D complete (Ch 0–38 and [NN foundations 1](00_nn_foundations_1_from_neuron_to_deep_mlp.md)).

| Week | Read | Run | Produce | Explainers | Gate (end of week) |
|---|---|---|---|---|---|
| 1 | [64](64_ai_research_as_science.md) · [NN foundations 2](00_nn_foundations_2_architectures.md) · [47](47_how_research_works.md) (question design); revisit 36's run contract | `code/research/ch47_experiment.py` (Chapter 64's paired trials reuse it); `code/nn/nn2.py` | A pre-registered experiment record (question, prediction, decision rule) and Chapter 64's validity audit of it | [Nakkiran double descent](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) | Prediction, scope, baseline, and one complete run receipt |
| 2 | [47](47_how_research_works.md) (end to end) · [42](42_evaluation.md) · [NN foundations 3](00_nn_foundations_3_generalization_and_generative_models.md) | `code/research/ch47_experiment.py`; `code/eval/bootstrap_ci.py`; `code/nn/nn3.py` | Chapter 47's experiment with paired effects and intervals | [Toy models of superposition](../paper/explainers/elhage_toy_models_superposition_2209.10652.md) | Paired effects with the uncertainty source named; critique ≥ 3 on claim precision and design validity |
| 3 | [48](48_research_taste.md) · [58](58_building_evals_from_scratch.md) · [40](40_numerics_and_mixed_precision.md) | `code/research/taste_inventory.py`; `code/evals/build_items.py`; `pytest code/evals/test_ch58.py` | Three pitches with `pitch_template.md`, one chosen with reasons; your first eval's items and scorer | — | A question worth deciding and a scorer checked on known cases |
| 4 | [49](49_reproducing_papers.md) (plan and runs) · [60](60_testing_ml_code.md) · [44](44_debugging_training_runs.md) | `code/research/scaling49.py`; `code/research/run_scaling49.py` on the Spark under `flock`; `code/evals/tests_examples/`; `code/debug/bug_gallery.py` | Reproduction results with confidence intervals and a discrepancy ledger; tests for your reproduction code | [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md), [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) | An agreement criterion, independent checks, and an honest mismatch log |
| 5 | [52](52_your_research_project.md) (question and framing) · [59](59_evaluating_systems.md) · [39](39_data_engineering.md) | `code/research/power_sim.py`; `pytest code/evals/test_ch59.py`; `code/data/` pipeline | A project plan with a pilot that can kill the premise | [_index_03](../paper/explainers/_index_03.md) or the index nearest your question | Frozen system boundary and a pilot that could kill the idea |
| 6 | [52](52_your_research_project.md) (design and pilot) · [61](61_eval_and_test_infrastructure.md) · [45](45_reading_real_code.md) | the pilot; `pytest code/evals/test_ch61.py`; `code/reading/` | Pilot result and go/no-go decision in the log; a registered endpoint and stop rule | — | Registered endpoint, stop rule, data identities, and automated receipts |
| 7 | [49](49_reproducing_papers.md) (extension) · [62](62_project_test_and_eval_suite_for_this_repo.md) · [41](41_quantization_and_deployment.md) | `OMP_NUM_THREADS=4 make test eval-smoke`; `code/quant/` as your project needs | A regression test and an eval for your own change | [GPTQ](../paper/explainers/frantar_gptq_2210.17323.md) | A meaningful regression test and an eval sensitive to the proposed change |
| 8 | [52](52_your_research_project.md) (main runs and inference) · [63](63_evaluating_research_claims.md) · [43](43_rl_for_post_training.md) | project runs; `pytest code/evals/test_ch63.py`; `code/rl/` as your project needs | A claim audit of your own result | [GRPO](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md) | A claim audit including selection and alternative explanations |
| 9 | [54](54_communicating_like_a_researcher.md) · [CS foundations 1](00_cs_foundations_1_complexity_and_data_structures.md); revisit 58–59 validity | `code/research/claim_tools.py lint`; `code/cs/cs1.py` drills | Start Chapter 54's 6-week communication plan; caption, abstract and 2-minute explanation of your result | — | Caption, abstract, and spoken explanation with the same bounded claim |
| 10 | [50](50_producing_public_work.md) · [51](51_contributing_to_open_source.md) · [46](46_huggingface_ecosystem.md) · [CS foundations 2](00_cs_foundations_2_algorithms.md); revisit 60–62 checks | `code/research/build_public_50.py`; `ch51_fetch_issues.py`; `ch51_repro.py`; `code/hf/`; [`code/cs/schedule.md`](../code/cs/schedule.md) weeks 1–2 | Your first public write-up (repo + post); one issue reproduced in a clean environment and a PR draft | — | Fresh reconstruction and a reviewable artifact or contribution; Part VI gate item 1 |
| 11 | [53](53_path_to_a_research_lab.md) · [55](55_safety_alignment_and_responsible_research.md) · [CS foundations 2](00_cs_foundations_2_algorithms.md); revisit 63's critique | `ch53_evidence.py`; `code/research/safety_eval.py`; schedule weeks 3–4 | Role choice; CV and research statement drafts; your project's safety checklist and model card | — | Credit, disclosure, limitations, and a response to substantive criticism |
| 12 | [50](50_producing_public_work.md) (release) · [52](52_your_research_project.md) (closure) · [54](54_communicating_like_a_researcher.md) (revision) · [64](64_ai_research_as_science.md) (standards audit) · [CS foundations 2](00_cs_foundations_2_algorithms.md) | schedule weeks 5–6; a mock interview | Project: a 10-minute talk rehearsed with rubric D | — | A publication-ready package, correction plan, and next question; Part VI and Part VII gates |

**PhD research alongside Track R.** Read the [PhD research primer](00_primer_phd_research.md) after week 2 (it assumes [Chapter 47](47_how_research_works.md) §47.1–47.2). [Part 2](00_phd_research_2_the_craft_of_doctoral_research.md) fits after 47 and 48 (weeks 3–4); its living literature review and proposal feed Chapter 52's §52.3–52.4 in weeks 5–6. [Part 3](00_phd_research_3_phd_research_in_ai.md) follows Part 2, and [Part 1](00_phd_research_1_what_a_phd_is.md) comes before week 11's [Chapter 53](53_path_to_a_research_lab.md) (alongside §53.2 and §53.8). After week 12, continue with [Part 4](00_phd_research_4_a_self_directed_phd.md) to plan the next 24–36 months, before 53's §53.7 roadmap, then [Part 5](00_phd_research_5_citations_and_sources.md) (citations and sources), whose Next returns you to [Chapter 64](64_ai_research_as_science.md) for a second reading of its standards. Budget the parts' own times (about 2, 6, 6, 12, 10 and 10 hours) on top of the weekly loads.

**Writing alongside the program.** [Writing 1](00_writing_1_grammar_and_style.md) needs only a text file and a terminal, so start it early: an hour or two a week from Path D's first month (12–16 hours in all), finished before [Chapter 50](50_producing_public_work.md). [Writing 2](00_writing_2_the_research_paper.md) and [Writing 3](00_writing_3_from_draft_to_published.md) need a small result of your own; read them alongside PhD research 3 (Track R weeks 5–8), so that Writing 2 is done before week 9's [Chapter 54](54_communicating_like_a_researcher.md) and Writing 3 before week 10's Chapter 50. Revisit W2.8–W2.12 while drafting your capstone or project write-up. Writing 2 and 3 progress by their gates and state no hour budget.

**Outside courses for this track.** The [research-track study plan](00_outside_courses_and_books.md#research-track-reader-track-r-after-path-d) attaches beside the week table above: it follows weeks 1–12 and keeps Chapter 64 first. Every outside course it names that has a self-contained copy is listed in the hub's [Day 0 box](00_START_HERE.md#day-0) under "Courses (self-contained mirrors)".

Chapter 52's own plan runs 12 weeks; weeks 5–12 here cover its framing, pilot, main runs and closure at a faster pace, so expect to continue it afterwards. Interview preparation follows [`code/cs/schedule.md`](../code/cs/schedule.md) (six weeks of drills with a Friday gate each) and [Chapter 53 §53.5](53_path_to_a_research_lab.md#535-interviews-rehearse-reasoning-under-constraints).

**How the blocks become a portfolio.** Every chapter's 🛠 Build block saves one artefact under `work/chapters/chNN/` with a one-line "done when" test, and adds a line to `work/chapters/README.md` (local/historical artifact omitted). 🔬 Do supplies the evidence (raw output, results table); 🗣 Speak adds the abstract and recording; 📓 Act adds the scored log entry and the critique with your response. [Chapter 50](50_producing_public_work.md) selects from these and packages them into a public portfolio; [Chapter 53](53_path_to_a_research_lab.md) maps them to the role you want. A chapter is not done until its directory holds artefact, abstract, log entry and critique response.

## 38.3 Gates: you may proceed when…

**🧭 Mental model**

```
 Part content ──► gate items (observable, timed, checkable by someone else)
                     │ all pass ─────────────────► next Part
                     │ any fail ─► the one chapter section it names ─► retry in ≤ 1 week
```

- **The model:** a gate is a set of things you can *do*, under a clock, that someone else could check: a script that passes, a derivation on a whiteboard, a log with scored predictions.
- **Misconception it replaces:** "I have read the chapters, so I know it." Recognition is not recall. A gate tests recall and construction.
- **Prove it** (what a passing gate check looks like; the reference lab solution here) **[run here]**:

```bash
cd code/lab_solution && OMP_NUM_THREADS=4 ../../.venv/bin/python checkpoints.py 9 | tail -3
```

```
  [ok] paper-sized model (vocab 37000) has 63,082,496 parameters (paper: ~65M)

All checks up to step 9 passed!
```

What happens: `checkpoints.py` does `import my_transformer` from the current directory (Python puts the script's directory first on `sys.path`), so the same checker grades whatever file sits next to it: the reference here, *your* file in your lab folder. Each step builds tiny tensors with a fixed seed and asserts shapes, row sums, causality and the exact parameter count of the paper-sized model.

| Gate | You may proceed when… (all items) |
|---|---|
| **Day 0, fast path** | Every primer you were routed to: its ✅ Check yourself answered without notes, and its "Do it now" finish condition reproduced. The CPU test suite runs (`OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/ -q`, the contract in [`code/README.md`](../code/README.md)); you can say why each skip is a skip. |
| **Day 0, "operate the machine"** (before Part III, or for Path C) | Bash course ladder **level 3 "author"** ([B.13](00_bash_fluency.md#b13-the-drill-set): drills 25–32 and 39–48 pass `--check`) and Linux course ladder **level 3** ([L.16](00_linux_mastery.md#l16-the-drill-set-and-the-mastery-ladder): drills 25–36 pass, plus its closed-book gate "diagnose a failed launch without reinstalling"). Fast path: the Linux/bash, Linux systems and GPU primers' finish conditions. |
| **Part I** | (1) Rebuild Chapter 9's model from a blank terminal in under 2 hours with `checkpoints.py 9` passing and the digit-reversal task at 100%. (2) Explain attention at a whiteboard in 5 minutes, scored ≥ 7/10 on rubric B of [`rubrics.md`](../code/research/rubrics.md). (3) Your log has ≥ 8 entries, each with a prediction written before the run and scored after. (4) Diagnostic math ≥ 8/10 on a fresh attempt, or Track M gates A–C passed. |
| **Part II** | (1) Rebuild the lab GPT ([Chapter 19](19_build_a_modern_gpt.md)) from an empty folder in under 4 hours; `code/lab_gpt/checkpoints.py` passes against your files. (2) Derive attention backward and LayerNorm backward from memory; your NumPy versions pass a gradient check at relative error < 1e-6. (3) Part II cards in the Anki deck ≥ 85% "Good" over two weeks. (4) Every Part II 🔬 experiment has a critique and a 3-line response in its log. |
| **Part III** | (1) The full suite on the Spark under the lock, exactly as [`code/README.md`](../code/README.md) prescribes (`flock … timeout 1500 … pytest code/ -q -rs`), with every skip explained. (2) Spark tasks 1, 4, 5 and 6 of §38.8 done, outputs in `work/`. (3) From the roofline, predict whether a given kernel is compute- or bandwidth-bound and confirm with a measurement. (4) Draw the path of `ssh spark 'nvidia-smi'` from keystroke to GPU and back without notes. |
| **Part IV** | (1) Two-process CPU `torchrun` gradient equivalence passes (§38.8 task 3). (2) The three capstone runs of [Chapter 37](37_capstone_training_runs.md) have run records another person could rerun, and `runs/capstone/NOTES.md` is complete. (3) A 2-minute explanation of one capstone result scores ≥ 7/10 on rubric A. |
| **Part V** | Per chapter: its 🛠 artefact's "done when" test passes. Overall: given a planted bug from [Chapter 44](44_debugging_training_runs.md)'s gallery, find and verify the fix within 30 minutes. |
| **Part VI** | (1) A public reproduction report ([Chapter 49](49_reproducing_papers.md)) another person has read and rerun at least partly. (2) Three consecutive critiques at level ≥ 3 on all five rubric dimensions ([`rubric.md`](../code/research/rubric.md)). (3) A 10-minute talk scored ≥ 7/10 on rubric D. (4) The skills matrix at ≥ 3 on every row (§38.7). |
| **Part VII** | (1) An eval you built ([Chapter 58](58_building_evals_from_scratch.md)) with items, a scorer checked on known cases, and an interval on its estimate. (2) `OMP_NUM_THREADS=4 make test eval-smoke` passes on your checkout and you can say why every skip and expected failure is one ([Chapter 62](62_project_test_and_eval_suite_for_this_repo.md)). (3) A claim audit ([Chapter 63](63_evaluating_research_claims.md)) of one of your own results, naming selection and alternative explanations. |

The self-directed PhD of [PhD research 4 §P4.5](00_phd_research_4_a_self_directed_phd.md#p45-milestones-with-observable-gates) uses the Part I–VII gates above as the syllabus of its qualifying-exam gate G2.

A gate failure is information, not a verdict. Write which item failed in the log, reread only the section it names, and retry within a week.

## 38.4 How to study a chapter

**🧭 Mental model**

```
 read ──► run ──► modify ──► explain back ──► check yourself ──► (24 h later) recall
  │        │        │            │                  │                    │
 text    real     one change,   2 min, no notes,   answers hidden,     Anki card
         output   predicted     recorded           scored              reviews
            └──────── notes: work/chapters/chNN/notes.md; log: work/chapters/chNN/log.md ────────┘
```

- **The model:** understanding is the ability to *predict* what a change will do and to *reconstruct* the idea without the text. Each step above forces one of those.
- **Misconception it replaces:** "reading carefully twice is studying." Re-reading feels productive and builds recognition. Retrieval (closing the book and producing the answer) builds recall.
- **Prove it** (what you already accumulated by doing chapters this way; the author's reference artefacts) **[run here]**:

```bash
ls runs/research | head -5; ls runs/research | wc -l; ls runs/research/reference/ch06
```

```
ch00
ch10
ch11
ch12
ch13
51
metadata.json
raw.txt
README.md
reference_abstract.md
results.json
results.md
```

**The five steps, per section.**

1. **Read** one section, not a whole chapter. Stop at every worked example and do it on paper before reading its solution.
2. **Run** the section's code exactly as printed. Compare your output with the pasted output; any difference is either an environment difference (write it down) or a misunderstanding (find it).
3. **Modify** one thing, after writing a prediction: a shape, a seed, a learning rate, a mask. Run it. Score the prediction (hit / near / miss).
4. **Explain back**: close the file and explain the section aloud in two minutes. Record it on your phone. Listen once.
5. **Check yourself**: at the chapter's end, cover the italic answers, answer every question in writing, then compare.

**The lab notebook habit.** Keep one plain Markdown notes file per chapter at `work/chapters/chNN/notes.md` (for example `work/chapters/ch19/notes.md`; Chapter 37 uses `runs/capstone/NOTES.md`, copied from `code/capstone/notes_template.md` by that chapter's first command). This is the layout created by `code/research/start.py`. Each entry: date, command, what you expected, what you saw, what you changed. Keep raw outputs in the same chapter directory, following the chapter's named paths. The research log (`work/chapters/chNN/log.md`, template [`research_log_template.md`](../code/research/research_log_template.md)) is the curated version: one entry per experiment with the prediction scored. The notes file is the messy truth; the log is the claim.

**Notebooks.** Use the [companion notebooks](../notebooks/README.md) *after* the chapter's own code, to play: each one's first cell says what you can change. For the two labs (9 and 19), the notebook is for experiments on *your* lab code once it exists, not a substitute for typing it. Run them with `jupyter lab notebooks/` in the project venv; on the Spark, tunnel the port (Chapter 27 §27.5).

**Paper explainers and the PDF.** Read the explainer named in the chapter's 🧠 Think block before the chapter, the PDF after it. Each explainer's "How to read the paper" tells you which sections and figures to open first. The PDF earns its time when you can predict what its next table will show.

**Monthly re-derivations** (first weekend of each month, closed book, timed, on paper; check against the chapter afterwards):

| Re-derive | Time budget | Check against |
|---|---|---|
| Attention backward: dV, dA, dS (softmax VJP), dQ, dK with the $1/\sqrt{d_k}$ scale | 20 min | [Chapter 8 §8.5](08_math_deep_dive.md#85-backpropagation-through-attention-), [Chapter 15 §15.7](15_backprop_by_hand.md) |
| Adam with bias correction, then AdamW's decoupled decay; first-step arithmetic with $g=2$ | 10 min | [Chapter 18 §18.3](18_optimization_deep_dive.md), [Adam explainer](../paper/explainers/kingma_adam_1412.6980.md) |
| DDP all-reduce: bytes sent per rank $= 2(n-1)S/n$, and the time on a 1 Gb/s versus a 10 GbE link for a 60M-parameter fp32 model | 10 min | [Chapter 22 §22.9](22_scaling_and_systems.md), [Chapter 27b](27b_networking_for_ml.md) |
| The memory formula: 16 B/param for fp32 weights + gradients + two Adam moments, plus activations; apply it to 7B | 10 min | [Chapter 22 §22.2–22.3](22_scaling_and_systems.md) |
| One item you missed in last month's self-assessment (§38.8) | 15 min | the chapter it names |

## 38.5 Spaced practice: the Anki deck

**🧭 Mental model**

```
 tutorial/*.md ──► anki_export.py ──► work/skills/anki/tutorial_deck.txt ──► Anki: File → Import
  (✅ Q&A,           (regex parse,        (guid · front · back · tags,     (one note per row;
   whiteboard)        no code run)          tab-separated)                  re-import updates by guid)
                                                                             │
                                             daily reviews, 10–20 min ◄──────┘
```

- **The model:** every chapter already contains its own flashcards (the ✅ Check yourself items and the 🗣 whiteboard tasks). The exporter only moves them into a scheduler that shows each card just before you would forget it.
- **Misconception it replaces:** "flashcards are for vocabulary, not for derivations." A card can ask for the dQ derivation on its front; the back says how to check it. The schedule is what matters.
- **Prove it** **[run here]**:

```bash
.venv/bin/python code/research/anki_export.py
```

```
files=151 cards=1200 check=1114 whiteboard=86 check_without_inline_answer=101 files_without_cards=12
wrote work/skills/anki/tutorial_deck.txt
```

What happens when you run it: the script reads each `tutorial/*.md` as text; blanks out fenced code blocks so a numbered line inside code is never taken as a question; collects the numbered items under every "✅ Check yourself" heading; splits question from answer in each format the chapters use (`*(answer)*`, `*answer*`, `**question** answer`, `**Answer:**`, `**1. question** answer`); finds whiteboard tasks in 🗣 Speak blocks; converts `$…$` to Anki's `\(…\)`; and writes one tab-separated row per card with a stable `guid` (a hash of file, kind and question). The file's first lines (`#separator:tab`, `#guid column:1`, `#tags column:4`, `#deck:…`) are Anki's own import settings, so the import dialog needs no choices. Re-running after the chapters change and re-importing updates existing cards instead of duplicating them. That output is from 2026-12-08. On 2026-12-08, the twelve files without cards are the hub, diagnostic, cheat sheet, Math Foundations 1–4, CS foundations 1–2, classical ML, Math 1A and Math 3A; their practice is not in numbered ✅ Check yourself items or whiteboard tasks that this exporter collects.

**How to use it.** Import once; then add the chapters you have finished to an active filtered deck (search `tag:ch06 or tag:ch07`), so you never review a chapter you have not studied. Ten to twenty minutes a day, before new material. Mark a whiteboard card "Good" only if you produced the whole derivation and it checked. Cards whose back says "Answer in …" are the ones counted as `check_without_inline_answer`: the exporter found no answer it could pair with certainty, either inline or in an attached solution block. On 2026-12-08 that is 101 of the 1,114 check cards, in 19 files: 29 questions without a matching answer key and 72 numbered solution or bibliography rows retained to preserve existing cards. The largest groups are Chapter 14 (15 bibliography rows), NN 1 (13 bibliography rows), and AWS from zero and NN 4B (8 solution rows each). Write your own answer on the card the first time. Daily reviews beat a weekly cram session; the Ebbinghaus forgetting curve and the "testing effect" literature (Roediger and Karpicke, 2006) are the usual references (not in this repository's paper library; not verified here).

## 38.6 The critique protocol

**🧭 Mental model**

```
 experiment ──► log entry + abstract + results table + raw output
                      │
                      ▼  render_template.py fills critique_prompt.md's slots
               a fresh Claude/Codex session (a reviewer with no stake in your result)
                      │  scores 5 dimensions against rubric.md, quotes your sentences
                      ▼
               wait ≥ 1 hour ──► 3-line response in the log: agree / disagree with evidence / next step
```

- **The model:** feedback is part of the experiment, not a reward after it. A fixed prompt and a fixed rubric make critiques comparable across months, so your scores become data.
- **Misconception it replaces:** "ask the AI whether my result is good." Asking for an opinion invites praise. The prompt asks for a scored review with quotes, a number check and one highest-leverage fix.
- **Prove it** (the filled prompt is plain text you can inspect before sending) **[run here]**:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="(log)" ABSTRACT="(abstract)" RESULTS="(table)" RAW="(raw)" | grep -c ""
```

```
40
```

(40 lines: the script prints only the pasteable part between the template's two `=====` lines; `--whole` prints the instructions too.)

**After every 🔬 experiment:**

1. Fill the slots (`render_template.py` reads a file when the value names one, otherwise uses the text) and paste the prompt, with [`rubric.md`](../code/research/rubric.md), into a *fresh* session. A session that helped you build the experiment is not a reviewer.
2. Read the critique. Do not reply in the same message.
3. After at least an hour, write three lines in the log under the critique: **agree** (what you accept), **disagree, with evidence** (a number or a run, not a feeling), **next step** (one action, dated).
4. Keep the critique and response in `work/chapters/chNN/log.md`. Monthly, ask the mentor for the patterns across the last four weeks of logs ([MENTOR.md](../MENTOR.md) lists the exact prompts).

Variants in [`critique_prompt.md`](../code/research/critique_prompt.md) cover an abstract alone, a talk outline, and a "research discussion" drill in which the reviewer asks you three questions one at a time and grades your answers.

## 38.7 The skills matrix

**🧭 Mental model**

```
            level 1      2        3         4          5
 think    ─ follows ─ predicts ─ designs ─ chooses ─ sets agendas
 do       ─ runs    ─ modifies ─ controls ─ scales ─ runs programs of experiments
 build    ─ copies  ─ rebuilds ─ extends ─ designs ─ maintains for others
 speak    ─ (rubrics.md medians: 0–3, 4–5, 6–7, 8–9, 10 ×3 with an outside listener)
 act      ─ logs    ─ predicts ─ scores ─ reviews ─ publishes and responds
             evidence for every score: a file under runs/ or a public link
```

- **The model:** five skills to practise (think, do, build, speak, act), five levels each, every level described by something observable. Re-score monthly; the evidence column, not your mood, sets the number.
- **Misconception it replaces:** "I feel more confident, so I improved." Confidence is not evidence. A score without a linked artefact does not count.
- **Prove it:** open [`code/research/skills_matrix.md`](../code/research/skills_matrix.md), score yourself now with one link per row, and save the row in `work/chapters/ch38/skills.md`. The diagnostic's [mapping](00b_diagnostic.md#scoring) gives your starting levels.

The matrix also lists which chapters and which researcher blocks train each cell, so a low row tells you where to go next. The "speak" row uses the communication rubrics of Chapter 54 directly: the median of your last four rubric totals sets the level.

## 38.8 Self-assessment: 40 questions and 8 tasks on the Spark

**🧭 Mental model**

```
 question ──► answer in writing, closed book, ≤ 5 min ──► open the chapter named ──► mark ✓ / ✗
                                                                 ✗ ──► that section this week + an Anki card
```

- **The model:** these questions cut across chapters; the chapters' own Check-yourself questions test one chapter at a time. Use these every three months, with the diagnostic.
- **Misconception it replaces:** "if I can follow the answer, I knew it." Write your answer before you look.
- **Prove it:** the deck in §38.5 already holds 542 single-chapter questions; these 40 are the cross-chapter layer it lacks.

No answers here on purpose: each question names where to check.

**Day 0**
1. After `ssh spark`, you type `cd /tmp`. Which machine's working directory changed, and how do you prove it? ([Linux/bash primer](00_primer_linux_bash.md))
2. What exactly does `source .venv/bin/activate` change, and what does it leave alone? ([Python/uv primer](00_primer_python_uv.md); [27 §27.2](27_linux_and_ssh.md))
3. What does `flock ~/file.transformer/.gpu.lock cmd` guarantee, and what can it not prevent? ([28b §28b.14](28b_spark_workstation_setup.md); [`code/README.md`](../code/README.md))
4. What does a git commit record, and why is the laptop checkout the one you commit from? ([git primer](00_primer_git.md))

**Part I**
5. Why divide scores by $\sqrt{d_k}$, and which assumption gives $\operatorname{Var}(q\cdot k)=d_k$? ([8 §8.2](08_math_deep_dive.md))
6. Draw the paper's encoder and decoder layers; where do residuals and LayerNorm sit? ([7](07_transformer_architecture.md))
7. Why are masked weights exactly zero, and what breaks if a whole row is masked? ([6](06_attention_intuition.md); [19 ✅](19_build_a_modern_gpt.md))
8. Count the parameters of one base-model encoder layer. ([8 §8.12](08_math_deep_dive.md))
9. Why is the gradient of softmax + cross-entropy $p-y$? ([8 §8.4](08_math_deep_dive.md))
10. What does label smoothing do to the loss's optimum, and why can it raise perplexity yet help BLEU? ([10 §10.3](10_training_and_inference.md))
11. Where does the Noam schedule peak for $d_\text{model}=512$, warmup 4000, and why warm up at all? ([10 §10.5](10_training_and_inference.md))
12. You tuned 20 learning rates on the test set. What is the number you report now worth? ([0](00_foundations_ai_ml_deep_learning.md))

**Part II**
13. Trace two BPE merges on a tiny corpus of your choice; where does an unseen character go? ([14](14_tokenization_from_scratch.md))
14. Why does the LayerNorm input gradient sum to zero across features? ([15 §15.5](15_backprop_by_hand.md))
15. Convert 1.2 nats per character to bits per character and to perplexity. ([16 §16.7](16_probability_and_information_theory.md))
16. Why does RoPE make $q\cdot k$ depend only on the position difference? ([17 §17.4](17_linear_algebra_deeper.md))
17. Why did the post-LN model fail without warmup in Chapter 18's experiment, and what does pre-LN change? ([18 §18.4–18.5](18_optimization_deep_dive.md))
18. What evidence distinguishes an induction head from a pretty heatmap? ([20](20_inside_a_trained_transformer.md))
19. From which objective is DPO derived, and what does its loss compare? ([24](24_post_training.md))
20. FlashAttention is exact. What does it save, and why is that the bottleneck? ([25](25_efficient_attention_and_ssms.md))

**Part III**
21. `nvidia-smi` says CUDA 13.2; `torch.version.cuda` says 13.0. Explain both. ([29 §29.2](29_nvidia_dev_environment.md))
22. Which survives closing your laptop: a foreground job, `nohup cmd &`, a tmux job? Why? ([27](27_linux_and_ssh.md))
23. In `ssh -L 6006:localhost:6006 spark`, which machine listens, and which interprets `localhost`? ([27b](27b_networking_for_ml.md))
24. Is a row softmax over 4096 bf16 values compute- or bandwidth-bound on the Spark? Use the ridge point. ([31 §31.3](31_cuda_for_pytorch_users.md))
25. Why does `time.time()` around a CUDA op mislead, and what do you use instead? ([31 §31.4](31_cuda_for_pytorch_users.md))
26. In what order do you apply optimisations to a slow training step, and why that order? ([32](32_profiling_and_optimization.md))
27. Estimate single-stream decode tokens/s for a 7B bf16 model on the Spark from bandwidth alone. ([22 §22.11](22_scaling_and_systems.md); [33](33_nvidia_ai_frameworks.md))

**Part IV**
28. DDP with 2 ranks and accumulation 2: how many examples make one update, and how must the loss be scaled? ([36](36_experiments_one_gpu_to_many.md))
29. What must a run record contain for someone else to rerun it? ([36 §36.3–36.4](36_experiments_one_gpu_to_many.md))
30. In the capstone scaling study, what is held fixed across sizes, and why? ([37](37_capstone_training_runs.md))
31. When does a run belong on Brev rather than the Spark? ([34](34_brev_cloud_gpus.md))

**Part V**
32. Why deduplicate before you tokenize and split, and what does MinHash estimate? ([39](39_data_engineering.md))
33. Why does fp16 training need loss scaling while bf16 usually does not? ([40](40_numerics_and_mixed_precision.md))
34. What does int4 weight-only quantization speed up during decode, and why? ([41](41_quantization_and_deployment.md))
35. When do you need a paired bootstrap instead of comparing two means? ([42](42_evaluation.md))
36. The loss is NaN at step 3,000. Name your first three observations, in order. ([44](44_debugging_training_runs.md))

**Part VI**
37. Turn "does warmup matter?" into a falsifiable question with a decision rule. ([47](47_how_research_works.md))
38. A reproduction misses the paper's number by 2 points. What makes the report still useful? ([49](49_reproducing_papers.md))
39. What should a pilot be able to kill? ([52](52_your_research_project.md))
40. Rewrite "our method significantly improves training" as a bounded, hedged claim. ([54](54_communicating_like_a_researcher.md))

**Eight tasks to do on the Spark** (each under the GPU lock, each ≤ 10 minutes of GPU time; keep outputs in `work/chapters/ch38/`):

| # | Task | Done when | Chapter |
|---|---|---|---|
| 1 | Measure bf16 matmul TFLOPS and memory bandwidth with `code/nvidia/bench_matmul.py` | your numbers sit next to the canonical 98 TFLOPS (range 83–100) and 246/262 GB/s, with clocks and load recorded | [28 §28.8](28_dgx_spark_and_nvidia_platform.md) |
| 2 | Compute the MFU of the 10M lab-GPT configuration from its measured tokens/s and $6N$ FLOPs per token | your MFU, with the denominator stated (98 achievable), compared with Chapter 28's 4.6% | [22 §22.5](22_scaling_and_systems.md), [28](28_dgx_spark_and_nvidia_platform.md), [32](32_profiling_and_optimization.md) |
| 3 | Launch a 2-process CPU `torchrun` and verify gradient equivalence with accumulation | `gradient equivalence PASS` (reference below) | [36 §36.7](36_experiments_one_gpu_to_many.md) |
| 4 | Tunnel TensorBoard (port 6006) or Jupyter to your laptop | the laptop browser shows it; `ss -tlnp` shows the laptop listener on 127.0.0.1 | [27 §27.5](27_linux_and_ssh.md), [27b](27b_networking_for_ml.md) |
| 5 | Run the full suite exactly as [`code/README.md`](../code/README.md) says, with `-rs` | pass/skip counts recorded; one sentence per skip reason | [29](29_nvidia_dev_environment.md) |
| 6 | Profile one training step of the lab GPT | the top three kernels by GPU time named, with the fix each suggests | [32](32_profiling_and_optimization.md) |
| 7 | Serve a small model with `serve_hf_model.py` and measure decode tokens/s at batch 1 and 8 | a table next to the bandwidth bound | [33](33_nvidia_ai_frameworks.md) |
| 8 | Launch a short run with `remote_run.sh` in tmux, disconnect, reconnect | the log continued while you were away; you can say which process owned the job | [27](27_linux_and_ssh.md) |

Reference for task 3, run on this x86 laptop on CPU (the same commands as Chapter 36, writing to `runs/38/`) **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
  code/nvidia/multigpu_train.py --device cpu --steps 1 --batch 4 --block 32 --dump-grad work/chapters/ch38/ddp.pt
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/multigpu_train.py --device cpu --steps 1 --batch 4 \
  --accum 2 --block 32 --dump-grad work/chapters/ch38/accum.pt
.venv/bin/python code/nvidia/compare_gradients.py work/chapters/ch38/accum.pt work/chapters/ch38/ddp.pt
```

```
world 2, device cpu, matmul dtype float32, DDP; 1,120,896 params; 256 tokens/step (2 ranks x 4 x 32 x accum 1)
saved all-reduced gradient of step 0 (56 tensors) to runs/38/ddp.pt
world 1, device cpu, matmul dtype float32, single process; 1,120,896 params; 256 tokens/step (1 ranks x 4 x 32 x accum 2)
saved all-reduced gradient of step 0 (56 tensors) to runs/38/accum.pt
tensors=56 max_abs_grad_diff=0 loss_diff=0
gradient equivalence PASS
```

What happens in the first command: `torch.distributed.run` starts a rendezvous store on a free local port, forks two Python workers with `RANK`, `WORLD_SIZE` and `MASTER_PORT` in their environment, and each worker joins a process group over the `gloo` backend (CPU). Each computes gradients on its 4 sequences; DDP's backward hooks all-reduce (sum, then divide by 2) every gradient bucket; rank 0 saves the result. The second command computes the same 8 sequences in one process as 2 accumulated micro-batches. Equal gradients mean the two arrangements perform the same update.

## 38.9 The math you must own

**🧭 Mental model**

```
 formula ──► where it comes from (derivation) ──► a number you can check by hand ──► a script that checks it
             "own" = all three, from memory
```

- **The model:** you own a formula when you can derive it, evaluate a small case by hand, and write the three-line check that confirms it numerically.
- **Misconception it replaces:** "I recognise the formula." Recognition fails at a whiteboard.
- **Prove it** (the check for item 3, $\operatorname{Var}(q\cdot k)=d_k$, with 100,000 random pairs per $d_k$, seed 0) **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c "
import numpy as np
rng=np.random.default_rng(0)
for dk in (4,64,512):
    q=rng.standard_normal((100000,dk)); k=rng.standard_normal((100000,dk)); s=(q*k).sum(1)
    print(f'd_k={dk:4d}  Var(q.k)={s.var():8.2f}  Var(q.k/sqrt(d_k))={(s/np.sqrt(dk)).var():.3f}')"
```

```
d_k=   4  Var(q.k)=    4.03  Var(q.k/sqrt(d_k))=1.007
d_k=  64  Var(q.k)=   64.09  Var(q.k/sqrt(d_k))=1.001
d_k= 512  Var(q.k)=  514.18  Var(q.k/sqrt(d_k))=1.004
```

Tick an item only when you can do all three from memory.

| # | Formula or derivation | Where |
|---|---|---|
| 1 | Dot product, matrix product shapes: $(m\times k)(k\times n)=m\times n$ | [2 §2.3–2.6](02_math_from_zero.md) |
| 2 | Softmax; shift invariance; $-\infty$ masking gives exact zeros | [2 §2.9](02_math_from_zero.md) |
| 3 | $\operatorname{Var}(q\cdot k)=d_k$ for independent unit-variance components; hence $1/\sqrt{d_k}$ | [8 §8.2](08_math_deep_dive.md) |
| 4 | Softmax Jacobian $J=\operatorname{diag}(p)-pp^\top$, and $J\mathbf 1=0$ | [8 §8.3](08_math_deep_dive.md) |
| 5 | Cross-entropy gradient at the logits: $p-y$ (divided by $B$ for a batch mean) | [8 §8.4](08_math_deep_dive.md) |
| 6 | Attention backward: $dV=A^\top dO$, $dA=dO\,V^\top$, $dS$ row-wise softmax VJP, $dQ=dS\,K/\sqrt{d_k}$, $dK=dS^\top Q/\sqrt{d_k}$ | [8 §8.5](08_math_deep_dive.md), [15 §15.7](15_backprop_by_hand.md) |
| 7 | LayerNorm backward | [15 §15.5](15_backprop_by_hand.md) |
| 8 | Self-attention is permutation-equivariant, so positions are needed | [8 §8.6](08_math_deep_dive.md) |
| 9 | Sinusoidal PE: $PE_{p+k}$ is a fixed rotation of $PE_p$; RoPE scores depend only on $n-m$ | [8 §8.7](08_math_deep_dive.md), [17 §17.4](17_linear_algebra_deeper.md) |
| 10 | Multi-head = block-structured single projection; heads sum into the residual | [8 §8.8](08_math_deep_dive.md) |
| 11 | Exact parameter count of the base model: 63,082,496 | [8 §8.12](08_math_deep_dive.md), [21](21_the_annotated_paper.md) |
| 12 | Per-layer cost $O(n^2d)$ for attention vs $O(nd^2)$ for projections and FFN | [8 §8.13](08_math_deep_dive.md) |
| 13 | Training FLOPs $\approx 6ND$; inference $\approx 2N$ per token | [8 §8.14](08_math_deep_dive.md), [22 §22.5](22_scaling_and_systems.md) |
| 14 | Maximum likelihood ⇔ minimum cross-entropy; $H(p,q)=H(p)+D_\text{KL}(p\Vert q)$ | [16 §16.4–16.6](16_probability_and_information_theory.md) |
| 15 | Perplexity $=e^{\text{loss}}$; bits $=$ nats$/\ln 2$; bits per byte from summed log-probabilities | [16 §16.7](16_probability_and_information_theory.md) |
| 16 | Temperature: softmax$(z/T)$ and what it does to entropy | [16 §16.9](16_probability_and_information_theory.md) |
| 17 | Label smoothing target: $1-\epsilon$ on the correct class, $\epsilon/(V-1)$ elsewhere; its optimum is the smoothed distribution | [10 §10.3](10_training_and_inference.md) |
| 18 | Adam with bias correction; AdamW's decoupled weight decay ≠ L2 | [10 §10.4](10_training_and_inference.md), [18 §18.3, §18.7](18_optimization_deep_dive.md) |
| 19 | Noam schedule $d^{-0.5}\min(s^{-0.5}, s\,w^{-1.5})$, peak at $s=w$ | [10 §10.5](10_training_and_inference.md) |
| 20 | Initialisation variance: Xavier, Kaiming, residual-output scale $1/\sqrt{2L}$ | [18 §18.8](18_optimization_deep_dive.md), [19](19_build_a_modern_gpt.md) |
| 21 | LoRA: $\Delta W=BA$, $r(d_\text{in}+d_\text{out})$ trainable parameters, merge $W+\frac{\alpha}{r}BA$ | [17 §17.9](17_linear_algebra_deeper.md) |
| 22 | Memory: 16 B/param (fp32 weights, gradients, two Adam moments) plus activations | [22 §22.2–22.3](22_scaling_and_systems.md) |
| 23 | KV-cache bytes $=2\cdot L\cdot T\cdot H_{kv}d_k\cdot$ bytes per value; the GQA saving | [22 §22.4](22_scaling_and_systems.md), [19](19_build_a_modern_gpt.md) |
| 24 | Ring all-reduce: bytes sent per rank $=2(n-1)S/n$ | [22 §22.9](22_scaling_and_systems.md), [27b](27b_networking_for_ml.md), [36 §36.8](36_experiments_one_gpu_to_many.md) |
| 25 | Bandwidth-bound decode: tokens/s $\lesssim$ bandwidth ÷ bytes read per token | [22 §22.11](22_scaling_and_systems.md), [33](33_nvidia_ai_frameworks.md) |
| 26 | Roofline: attainable FLOP/s $=\min(\text{peak},\ \text{intensity}\times\text{bandwidth})$; the ridge point | [31 §31.3](31_cuda_for_pytorch_users.md) |
| 27 | Bradley–Terry preference probability; the DPO loss; the policy-gradient estimator | [24](24_post_training.md), [43](43_rl_for_post_training.md) |
| 28 | Bootstrap confidence interval for a paired difference | [42](42_evaluation.md) |

## 38.10 The code you must be able to write from a blank terminal

**🧭 Mental model**

```
 attention (NumPy) ─► full Transformer (PyTorch) ─► training loop ─► BPE ─► modern GPT
        ─► DDP launcher ─► profiling harness ─► serving endpoint
 each artefact = an empty folder + your memory + the chapter's checker as the only judge
```

- **The model:** this is the author's goal stated as tests. Each item has a "done when" that a script decides, not your impression.
- **Misconception it replaces:** "I could write it if I had to." Prove it under the clock, without the chapter open.
- **Prove it** (the test suite that judges item 2 and the paper's mathematical claims) **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_transformer.py -q | tail -1
```

```
18 passed in 3.42s
```

What happens: pytest imports `code/test_transformer.py`, collects every `test_*` function, runs each with small float64 configurations and fixed seeds, and reports one character per test; the last line is the summary. The same command is the CPU half of the contract in [`code/README.md`](../code/README.md).

| # | Artefact (from an empty folder) | Taught by | Done when | Time box |
|---|---|---|---|---|
| 1 | Scaled dot-product attention with masks, NumPy | [6](06_attention_intuition.md), [9 step 1](09_build_it_yourself.md) | diagnostic items c02–c04 pass in `diagnostic_check.py`; output matches `code/01_attention_numpy.py` | 20 min |
| 2 | The full encoder–decoder Transformer, PyTorch | [9](09_build_it_yourself.md) | `checkpoints.py 9` passes against your `my_transformer.py`; 63,082,496 parameters at paper size | 2 h |
| 3 | A training loop with label smoothing, Noam schedule, greedy decoding | [9](09_build_it_yourself.md), [10](10_training_and_inference.md) | digit reversal at 100% exact match on held-out sequences | 45 min |
| 4 | Forward and backward of every block in NumPy | [15](15_backprop_by_hand.md) | gradient check relative error < 1e-6 per module; matches autograd | 4 h |
| 5 | BPE train/encode/decode | [14](14_tokenization_from_scratch.md) | reproduces Chapter 5.2's toy merges; `decode(encode(s)) == s` on the paper text | 1 h |
| 6 | A Llama-style GPT (RMSNorm, RoPE, GQA + KV cache, SwiGLU) with its training script | [19](19_build_a_modern_gpt.md) | `code/lab_gpt/checkpoints.py` passes against your files; cached and uncached generation agree | 4 h |
| 7 | A DDP launcher and gradient-equivalence check | [22 §22.9](22_scaling_and_systems.md), [36](36_experiments_one_gpu_to_many.md) | `compare_gradients.py` reports PASS for 2 ranks vs accumulation 2 | 1 h |
| 8 | A profiling harness around one training step | [32](32_profiling_and_optimization.md) | a Chrome trace you can open; top kernels listed by `trace_stats.py` | 1 h |
| 9 | An OpenAI-compatible serving endpoint for a small model | [33](33_nvidia_ai_frameworks.md) | `curl` returns a completion; `bench_decode.py`-style tokens/s measured | 1 h |
| 10 | The experiment harness: config → run directory → metrics → plot | [36](36_experiments_one_gpu_to_many.md) | a 3-seed sweep reproduces from its saved configs | 2 h |

Do item 1 in your first month and repeat the list every three months. The [diagnostic](00b_diagnostic.md)'s coding part is items 1 and 4 in miniature.

## 38.11 Where to go next

**🧭 Mental model**

```
 this repo ──► the paper library (9 reading paths) ──► courses and books ──► communities
     │                                                                          │
     └── keep it alive: git, tests, versions ◄──── your own contributions ◄─────┘
```

- **The model:** the program ends where your own reading, building and conversation take over. The library is already sorted by theme; the tests tell you when the code has rotted.
- **Misconception it replaces:** "after the capstone I need a new course." You need a question (Chapter 48), a reading path for it, and people to argue with.
- **Prove it** (how much is already here) **[run here]**:

```bash
ls paper/0*/*.pdf | wc -l; ls paper/explainers/*.md | grep -vc _index
```

```
155
157
```

(Snapshot rerun 2026-10-06 after the research-craft shelf landed; before it, 113 and 114; ten Karpathy essay explainers were added later, bringing the current explainer count to 167.)

**The paper library by theme** ([`paper/README.md`](../paper/README.md) has the full index; each reading path orders its folder):
[1 Foundations](../paper/explainers/_index_01.md) · [2 Architecture](../paper/explainers/_index_02.md) · [3 Pre-training and scaling](../paper/explainers/_index_03.md) · [4 Post-training and reasoning](../paper/explainers/_index_04.md) · [5 Efficiency and systems](../paper/explainers/_index_05.md) · [6 Interpretability](../paper/explainers/_index_06.md) · [7 Multimodal](../paper/explainers/_index_07.md) · [8 Mixture of experts](../paper/explainers/_index_08.md) · [9 Research craft](../paper/explainers/_index_09.md). Two more shelves: the [documents the lessons cite](../paper/README.md), each mapped back to its citing lines, and the [outside courses and books](../paper/README.md).

**Courses and books.** The [outside courses guide](00_outside_courses_and_books.md) says which section of which course or book to take for a given chapter, and what to skip; most of the titles below also have a self-contained copy under `courses/`, listed in the hub's [Day 0 box](00_START_HERE.md#day-0) ("Courses (self-contained mirrors)"):
- Courses: Stanford CS224N (NLP with deep learning) and CS336 (language modelling from scratch); Andrej Karpathy's "Neural Networks: Zero to Hero" video series; fast.ai's "Practical Deep Learning for Coders"; MIT 6.S191 (introduction to deep learning).
- Books: Goodfellow, Bengio and Courville, *Deep Learning*; Bishop and Bishop, *Deep Learning: Foundations and Concepts*; Zhang, Lipton, Li and Smola, *Dive into Deep Learning*; Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*; Murphy, *Probabilistic Machine Learning*; Kirk and Hwu, *Programming Massively Parallel Processors*; Sutton and Barto, *Reinforcement Learning: An Introduction*.

**Communities**: the PyTorch forums and GitHub discussions; the Hugging Face forums; the GPU MODE community (lectures and a Discord on GPU programming); EleutherAI's Discord; NVIDIA's developer forums (there is a DGX Spark section); r/LocalLLaMA for local inference. Read for a month before you post; when you post, bring a minimal reproduction (Chapter 51).

**Keep this repo alive.**
- *Git.* Put your copy under version control on the laptop ([git primer](00_primer_git.md), then the [Git and GitHub course](00_git_and_github_for_research.md) for history repair, `gh` and CI); commit after every chapter; sync to the Spark with rsync as Chapter 27 shows, never the other way.
- *Tests.* Re-run the suite monthly and after any upgrade, exactly as [`code/README.md`](../code/README.md) says (CPU on the laptop; on the Spark under `flock` with `-rs`). Save the summary line in `runs/gpu_tests/` with the date. The root [`pytest.ini`](../pytest.ini) (strict markers) and [`Makefile`](../Makefile) also run the repository's own suite and eval gate: `OMP_NUM_THREADS=4 make test eval-smoke` ([Chapter 62](62_project_test_and_eval_suite_for_this_repo.md)). Known, deferred defects are listed in the hub's [Known issues](00_START_HERE.md#known-issues).
- *Versions.* The environment is pinned in `requirements.txt` and `code/nvidia/requirements-spark.txt`. To upgrade, change one package, rerun the suite, and record the new versions and the test result together. Take driver updates only through the DGX Dashboard ([29 §29.2](29_nvidia_dev_environment.md)).
- *Your deck.* Re-run `anki_export.py` after chapters change and re-import; the guids keep your review history.

### 🔬 Do: an experiment, end to end

**Hypothesis.** A study schedule written by hand, without looking at the declared prerequisites as a graph, breaks at least one of them, because the declarations live in 50-odd separate header lines that nobody reads together.

**Prediction.** Use the numbers you wrote in the 🧠 Think block.

**Design.** The unit is one (chapter, prerequisite) pair inside one schedule; the outcome is the number of *order violations* (a chapter read before a prerequisite that the same schedule reads later). Secondary outcome: *absent prerequisites* (a prerequisite neither scheduled nor in the schedule's declared entry set). Arms: (1) **treatment**: the four "Suggested paths" in the root `README.md`, written before this audit existed, encoded verbatim in `runs/38/readme_paths.md` (local/historical artifact omitted); (2) **construction check**: the six schedules of §38.2, which were written with the parsed graph open, so 0 is expected and anything else is a bug; (3) **baseline**: each schedule's chapters in numeric order; (4) **control**: the same chapters in 200 random orders (seeds 0–199), which shows how much the graph constrains a schedule of that size. Nothing is trained; the script is deterministic given the files.

**Commands** (CPU, about one second each) **[run here]**:

```bash
.venv/bin/python work/chapters/ch38/path_audit.py --plan work/chapters/ch38/readme_paths.md | grep -E "^Plan|violations|absent|control"
.venv/bin/python work/chapters/ch38/path_audit.py | grep -E "^(Path|Track)|violations|absent|control"
```

**Reference output, treatment (README paths)**:

```
Plan: complete beginner
  order violations=0 
  absent prerequisites=0 
  numeric-order baseline violations=0; random-order control mean=20.0 sd=5.2 min=8 (200 seeds)
Plan: programmer new to ML
  order violations=1 [('19', '18')]
  absent prerequisites=4 [('1', '0'), ('19', '10'), ('19', '12'), ('18', '10')]
  numeric-order baseline violations=0; random-order control mean=8.5 sd=2.7 min=2 (200 seeds)
Plan: knows ML, wants the Transformer deeply
  order violations=0 
  absent prerequisites=17 [('6', '2'), ('6', '5'), ('8', '2'), ('8', '3'), ('9', '4'), ('15', '3'), ('17', '2'), ('20', '11'), ('21', '1'), ('21', '2'), ('21', '3'), ('21', '4'), ('21', '5'), ('21', '10'), ('21', '11'), ('21', '12'), ('21', '13')]
  numeric-order baseline violations=0; random-order control mean=6.7 sd=2.6 min=0 (200 seeds)
Plan: wants to train real models
  order violations=5 [('36', '27'), ('36', '28'), ('36', '29'), ('36', '33'), ('36', '34')]
  absent prerequisites=28 [('9', '4'), ('9', '6'), ('9', '7'), ('10', '3'), ('10', '7'), ('18', '3'), ('18', '8'), ('19', '12'), ('36', '22'), ('20', '7'), ('20', '8'), ('20', '11'), ('27', '4'), ('27b', '4'), ('28', '4'), ('28', '22'), ('29', '4'), ('30', '4'), ('33', '11'), ('33', '22'), ('33', '24'), ('34', '22'), ('34', '23'), ('37', '17'), ('37', '22'), ('37', '23'), ('37', '24'), ('37', '32')]
  numeric-order baseline violations=0; random-order control mean=14.2 sd=3.4 min=5 (200 seeds)
TOTAL order violations across paths: 6
```

**Reference output, construction check (§38.2)**:

```
Path A: understand the paper (2 weeks)
  order violations=0 
  absent prerequisites=2 [('21', '11'), ('21', '13')]
  numeric-order baseline violations=0; random-order control mean=12.1 sd=4.0 min=2 (200 seeds)
Path B: build and train your own models (6 weeks)
  order violations=0 
  absent prerequisites=2 [('36', '33'), ('36', '34')]
  numeric-order baseline violations=0; random-order control mean=22.1 sd=3.5 min=13 (200 seeds)
Path C: work on NVIDIA hardware professionally (3 weeks)
  order violations=0 
  absent prerequisites=2 [('33', '24'), ('34', '23')]
  numeric-order baseline violations=0; random-order control mean=3.0 sd=1.1 min=1 (200 seeds)
Path D: the complete path (about 12 weeks, plus a capstone week)
  order violations=0 
  absent prerequisites=0 
  numeric-order baseline violations=0; random-order control mean=66.7 sd=9.8 min=44 (200 seeds)
Track M: math prerequisites (10 weeks, in parallel)
  order violations=0 
  absent prerequisites=0 
  numeric-order baseline violations=0; random-order control mean=0.5 sd=0.5 min=0 (200 seeds)
Track R: the research track (12 weeks after Path D)
  order violations=0 
  absent prerequisites=0 
  numeric-order baseline violations=0; random-order control mean=18.6 sd=5.0 min=6 (200 seeds)
TOTAL order violations across paths: 0
```

**Results** (from the outputs above):

| Schedule | Order violations | Absent prerequisites | Numeric baseline | Random-order control, mean (sd) |
|---|---|---|---|---|
| README: complete beginner | 0 | 0 | 0 | 20.0 (5.2) |
| README: programmer new to ML | 1 (19 before 18) | 4 | 0 | 8.5 (2.7) |
| README: knows ML | 0 | 17 (entry knowledge never stated) | 0 | 6.7 (2.6) |
| README: wants to train real models | 5 (36 before 27, 28, 29, 33, 34) | 28 | 0 | 14.2 (3.4) |
| §38.2 Path A | 0 | 2 (documented) | 0 | 12.1 (4.0) |
| §38.2 Path B | 0 | 2 (documented) | 0 | 22.1 (3.5) |
| §38.2 Path C | 0 | 2 (documented) | 0 | 3.0 (1.1) |
| §38.2 Path D | 0 | 0 | 0 | 66.7 (9.8) |
| §38.2 Track M | 0 | 0 | 0 | 0.5 (0.5) |
| §38.2 Track R | 0 | 0 | 0 | 18.6 (5.0) |

**Reading the result.** The prediction "at least one violation" held for the README: 6 violations in 2 of its 4 paths. Five come from one line, "36 §§36.1–5" placed before Chapters 27–29, 33 and 34: the audit counts a partial read as the whole chapter, and Chapter 36's header lists the prerequisites of its multi-GPU half. That is a limitation of the measurement, not necessarily of the path; it does say that a reader of §§36.1–5 must know which sections are safe. The sixth is real: the programmer path reads 19 before 18, while Chapter 19's header needs 18 for its Step 9 (the training script). The many absent prerequisites of the "knows ML" path are the entry knowledge that path assumes; the README never states it, which is the actionable finding. §38.2's schedules show 0 order violations, as constructed; they document their absent prerequisites in the text. Numeric order gives 0 in every arm because every declared prerequisite points to a lower-numbered chapter. The random control's mean grows with schedule size; for the 49-chapter Path D a random order breaks dozens of declared dependencies.

**Results table for your log** (fill from your own run of your own plan): schedule · chapters · order violations · absent prerequisites (with your reason for each) · numeric baseline · random-order control.

**Analysis questions.** Why is the numeric baseline 0 everywhere, and what does that say about how the headers were written? Which absent prerequisites are deliberate, and where should a schedule say so? What does a 0 *not* show? (That the headers are complete: a header can omit a real dependency, and the audit cannot see it. Nor does it test the hours.)

**What would change your mind.** If a reader following a 0-violation schedule still hits a wall in a chapter, the header under-declares its prerequisites; record the chapter and the missing concept, and propose the edit. If random orders produced near-zero violations, the declared graph would be too sparse to guide anyone.

**Your extension.** Write your own plan in a file with a heading starting `## Plan` and the same table columns, then run `.venv/bin/python work/chapters/ch38/path_audit.py --plan work/chapters/ch38/my_plan.md`.

### 🛠 Build: the artefact

Create `work/chapters/ch38/` holding: `my_plan.md` (your schedule for the next 12 weeks, in the path-table format, with your real hours per week), `audit.txt` (the audit of your plan), `diagnostic/` (your [diagnostic](00b_diagnostic.md) files and `score.json`), and `skills.md` (this month's [skills-matrix](../code/research/skills_matrix.md) row with one evidence link per skill). **Done when** `path_audit.py --plan work/chapters/ch38/my_plan.md` prints `order violations=0` and every absent prerequisite has a one-line reason in the plan. Add the line to `work/chapters/README.md` (local/historical artifact omitted).

### 🗣 Speak: explain it out loud

1. **Two-minute script.** Claim: "The program is a prerequisite graph of N chapters and E declared edges; my plan respects all of them." Why: chapters are written assuming specific earlier results. Evidence: your audit numbers and the random-order control. Caveat: the audit checks only what headers declare.
2. **Whiteboard, from memory:** draw the six Parts as boxes and the five cross-Part edges that most constrain scheduling (19 → 22 → 28; 15, 22, 25 → 31; 24 and 30 → 33; Part III → six of the eight Part V chapters; 36 → every Part VI chapter). Mark where Chapters 27 and 27b could move earlier and why.
3. **Abstract (150 words, paper voice).** "We parsed the prerequisite declarations in 57 chapter headers into a directed graph of 289 edges and audited study schedules against it. The README's four suggested paths, written before the audit, contain 6 order violations: 5 arise because a partial read of Chapter 36 is counted as the whole chapter, and 1 places Chapter 19 before its declared prerequisite, Chapter 18. The six schedules of Chapter 38, written with the graph visible, contain 0, as constructed; numeric order also gives 0 because every declared prerequisite points to an earlier chapter. For the 49-chapter complete path, 200 random orders average 61.4 violations, so the graph strongly constrains long schedules. The audit checks declared dependencies only; whether the declarations are complete, and whether the hours are realistic, needs readers' reports." Rewrite it with your own plan's numbers.
4. **Research-discussion questions.**
   - "Why not just read in numeric order, since it has zero violations?" *Numeric order is one valid order but not the only one: Linux (27, 27b) needs only Chapter 4 and helps from month one; the NN course belongs after Chapter 4. The audit lets you reorder safely for your goal.*
   - "What breaks this audit?" *Under-declared headers, partial reads counted as whole chapters, and hour estimates that are guesses. A chapter read in two halves is counted once; the audit cannot tell that §§36.1–36.6 avoid Chapter 33.*
   - "How would you test that the gates predict success?" *Record gate results and later chapter outcomes (time to finish, Check-yourself scores) for several readers or several of your own Parts; check whether failing a gate predicts trouble in the next Part. One reader is an anecdote; keep the data anyway.*

### 📓 Act: the researcher's log

Add to `work/chapters/ch38/log.md` (format of [`research_log_template.md`](../code/research/research_log_template.md)):

```
date: YYYY-MM-DD
question: does my plan respect the declared prerequisites, and is its weekly load realistic for me?
prediction: order violations = __; my real hours/week = __
result: violations = __ (audit); hours/week planned = __; diagnostic = __/40; skills row = T_ D_ B_ S_ A_
surprise:
next: first chapter and date; first Friday gate
```

Score the prediction (hit / near / miss). Open questions to carry forward: Do the gates in §38.3 predict how hard the next Part feels for you? (Check at each Part boundary.) Which header under-declares its prerequisites? (Report it.) Does your monthly re-derivation time fall? (Track it in the table of §38.4.)

**Submit for critique.** Render [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, plan and audit output, paste it with [`rubric.md`](../code/research/rubric.md) into a fresh session, and record the critique and your three-line response in the log.

## ✅ Check yourself

1. Your diagnostic total is 24/40 with math 3/10. Which path and which track? *(Path B or D from Chapter 0 or 1, plus Track M from week 1; math below 8 routes you to the Math Foundations textbook and gates A–C before Chapter 8.)*
2. You failed the Part I gate on "rebuild Chapter 9 in under 2 hours" at 3 hours. What do you do? *(Log which step was slow, redo only that step's section and its checkpoint, retry the whole rebuild within a week; do not start Part II's labs first.)*
3. Which chapters must precede Chapter 28, and why does that surprise people? *(4 and 22; 28 uses Chapter 22's memory and FLOP arithmetic to interpret the measurements, so the hardware chapter needs a systems chapter.)*
4. How would you debug "my Anki import made duplicates"? *(Check the file's header: `#guid column:1` must be present and the guid column unchanged; re-importing a deck generated by the same script updates by guid; duplicates mean a different file or a changed question text.)*
5. What makes a gate item observable? *(Someone else can check it: a script's pass/fail, a timed derivation scored on a rubric, a file with scored predictions; not "I understand X".)*
6. Why re-derive Adam and the all-reduce bytes monthly when you passed them once? *(Recall decays without retrieval; monthly closed-book derivations keep them available at a whiteboard and show which ones are slipping.)*
7. A critique says your claim exceeds its scope. Where does the response go and what does it contain? *(Under the critique in `work/chapters/chNN/log.md`: agree / disagree with evidence / next step, written at least an hour later.)*
8. The audit reports 0 order violations for your plan. What does that not establish? *(That headers declare every real dependency, that the hours fit your week, or that you will pass the gates; it checks declared order only.)*

Previous: [Chapter 37: Capstone: your training runs ←](37_capstone_training_runs.md)

Next: [Return to the learning hub →](00_START_HERE.md)
