# The Transformer, from zero


## Public edition scope

This is a fresh-history teaching edition. Original course Markdown, prerequisite lessons, reference code, clean notebook sources, synthetic diagrams, and interactive exercises are included where reviewed. Private learner records, machine transcripts, historical agent prompts and run evidence, and model/checkpoint binaries are deliberately omitted. The [paper source shelf](paper/README.md) now includes selected original PDFs, and the [course reference shelf](courses/README.md) includes separately attributed third-party educational material with the owner’s confirmed redistribution permission. Four machine-specific chapters are replaced with portable lessons. The source repository has no root license; this edition declares no new license and keeps existing notices. Refer to `PUBLIC_EDITION.md` for exact scope and verification limitations.


A learning program for the mathematics, Python and experiments behind Transformers.
The main route follows *Attention Is All You Need* (Vaswani et al., 2017), then
builds toward modern language models, model evaluation and AI research.

Start with the foundations you need. Prior mathematics or machine learning
knowledge is not required to begin. If you already work with Linux, use the
entry checks to skip familiar systems material and spend that time on mathematics.
The aim is to explain a calculation, reconstruct it in Python, and understand
what an experiment establishes.

## Start here

1. Open the [course hub](tutorial/00_START_HERE.md). It holds the full lesson index.
2. Use the [entry diagnostic](tutorial/00b_diagnostic.md) to find specific gaps.
   If the terms are unfamiliar, begin with
   [Chapter 0: AI, machine learning and deep learning](tutorial/00_foundations_ai_ml_deep_learning.md)
   and return to the diagnostic later.
3. Choose a route in the [study guide](tutorial/38_study_guide.md#382-choose-a-path).
   Pick one small unit for your next sitting. Read its prerequisites and goal
   before running code.

You can read the Markdown lessons on GitHub without installing anything.
Use [Quick start](#quick-start) when you are ready to run Python examples.

## Build the foundations at your pace

The foundation lessons connect plain-language explanations, mental models,
worked calculations, defined symbols and Python checks. Use these smaller steps
when a main chapter combines too many new ideas:

| Start with | What you will work through | Continue to |
|---|---|---|
| [Arithmetic 1A](tutorial/00_math_foundations_1a_arithmetic.md) | Quantities, place value, operations, fractions and units | [Math Foundations 1](tutorial/00_math_foundations_1_numbers_algebra_functions.md): algebra and functions |
| [NN1A: One prediction and one update](tutorial/00_nn_foundations_1a_prediction_and_update.md) | Inputs, weights, a prediction and one mistake update | [Neural Networks Foundations 1](tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) and [Chapter 3](tutorial/03_neural_networks_from_zero.md) |
| [Math 3A: From a change to a gradient](tutorial/00_math_foundations_3a_change_to_gradient.md) | Change, rates, slopes, one input held fixed and one smooth learning step | [Math Foundations 3](tutorial/00_math_foundations_3_calculus_optimization.md): calculus and optimization |
| [Read, trace and debug a Python program](tutorial/00_primer_python_tracing.md) | Trace tables, tracebacks, print/assert/pdb, one line at a time | [Python primer](tutorial/00_primer_python.md) and [Chapter 4](tutorial/04_coding_from_zero.md) |
| [Math 1B: Prime numbers](tutorial/00_math_foundations_1b_prime_numbers.md) | Divisibility, trial division, the sieve, factorization, gcd and remainders, each rebuilt in Python | [Math Foundations 1](tutorial/00_math_foundations_1_numbers_algebra_functions.md) |
| [Math 1C: Graphing](tutorial/00_math_foundations_1c_graphing.md) | Points, axes, lines, curves, log scales and training curves, drawn and read aloud in Python | [Graphing primer](tutorial/00_primer_graphing.md) and Math Foundations 1 |
| [Math 1D: Exponents, roots and logarithms](tutorial/00_math_foundations_1d_exponents_and_logarithms.md) | Powers, roots, logs, exp and ln as they appear in losses and learning rates | Math Foundations 1 and [Math 4A](tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) |
| [Math 1E: Reading math notation](tutorial/00_math_foundations_1e_reading_math_notation.md) | Every symbol in the paper said aloud and computed, then six real formulas read with loops and NumPy | Math Foundations 1 and [Chapter 2](tutorial/02_math_from_zero.md) |
| [Math 1F: Sigma and Pi](tutorial/00_math_foundations_1f_sigma_pi.md) | Index labels, sum and product accumulators, empty ranges, reindexing, nested bounds and sequence loss, traced in Python | Math Foundations 1 (items 24–25) and [Math 2A](tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md) |
| [Math 2A: From a list of numbers to matrix multiplication](tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md) | Vectors, dot products, matrix×vector and matrix×matrix by hand, with loops and with NumPy | [Math Foundations 2](tutorial/00_math_foundations_2_linear_algebra.md): linear algebra |
| [Math 4A: From a chance to cross-entropy](tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) | Counting chances, distributions, softmax, cross-entropy and perplexity | [Math Foundations 4](tutorial/00_math_foundations_4_probability_statistics_information.md) |
| [Math 4B: Statistics for experiments](tutorial/00_math_foundations_4b_statistics_for_experiments.md) | Mean, spread, standard error, intervals, paired comparisons, exact tests and multiple comparisons, from repeated runs | [Chapter 42](tutorial/42_evaluation.md) and Chapter 63 |
| [NN 4A: Pre-training, one idea at a time](tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) | Tokens, shifted targets, a bigram table, the training step, train and validation curves | [Chapter 19](tutorial/19_build_a_modern_gpt.md) |
| [NN 4B: Post-training and RLHF, one idea at a time](tutorial/00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md) | Chat template, masked loss, reward model, policy gradient, KL penalty, PPO clip, DPO, reward hacking | [Chapter 24](tutorial/24_post_training.md) and Chapter 43 |

These are local bridges, not a new course order. Follow each lesson's stated
prerequisites. Return to your chosen route when you can explain the calculation
and solve an exercise with changed inputs. The
[mathematics and Python companion](prereq/README.md) offers deeper derivations,
assessments and a chapter-by-chapter return map. You do not need to finish it
before starting the main program. Its lessons carry a step-by-step layer:
every idea worked by hand, said aloud, run in Python and drawn, with one
changeable notebook per lesson ([index](notebooks/prereq_steps/README.md)).

### The Transformer, line by line

Eleven lessons that read every line of [`code/transformer.py`](code/transformer.py), the reverse-task training
script and the NumPy backward pass, one or two lines at a time. Each line is read aloud, given its shapes,
computed by hand on a 464-parameter model and checked against the code; each part has a companion notebook.

| Part | Source lines it teaches |
|---|---|
| [0 The map and how to read](tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md) | `transformer.py` 1–22 and the map of the file |
| [1 Configuration, embeddings and positions](tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md) | `transformer.py` 23–45, 211–245, 412–427 |
| [2 Attention and masks](tutorial/00_transformer_line_by_line_2_attention_and_masks.md) | `transformer.py` 46–71, 246–264 |
| [3 Multi-head attention](tutorial/00_transformer_line_by_line_3_multi_head_attention.md) | `transformer.py` 72–109 |
| [4 Feed-forward, residual, normalisation and the encoder](tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) | `transformer.py` 110–175 |
| [5 The decoder and the full model](tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) | `transformer.py` 176–210, 265–314 |
| [6 The loss, the learning-rate schedule and one training step](tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) | `transformer.py` 315–351 and all of `02_train_reverse_task.py` |
| [7 Greedy and beam decoding](tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md) | `transformer.py` 352–411 |
| [8 The backward pass, part 1](tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) | `09_transformer_numpy_backprop.py`: the module contract, Linear, ReLU, Embedding, the loss, Adam |
| [9 The backward pass, part 2](tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md) | `09_transformer_numpy_backprop.py`: LayerNorm, attention, the block, the whole model, gradient checks |
| [10 The whole model by hand](tutorial/00_transformer_line_by_line_10_whole_model_by_hand.md) | `09_transformer_numpy_backprop.py` 615–883 and one batch through the whole model |

### Git, AWS and Terraform for teams

Six Day 0 courses, read in order. Everything runs offline: Git in scratch repositories, AWS against the moto
mock, Amazon Bedrock against a stub client, Terraform with local providers. No account, no cost.

| Course | What you can do afterwards |
|---|---|
| [Git from the inside out, then Git for teams and enterprises](tutorial/00_git_for_teams_and_enterprises.md) | Explain every command as a change to the commit graph; run branching, review, protection, signing and releases for a team |
| [AWS from zero](tutorial/00_aws_from_zero.md) | Read an IAM policy aloud; build S3, Lambda and a VPC against the mock; write a sourced, dated cost estimate |
| [Terraform from zero](tutorial/00_terraform_from_zero.md) | Plan and apply with real Terraform on local providers; explain state, locking, modules and environments; test a module |
| [AWS + Terraform + Git together, with Amazon Bedrock applications](tutorial/00_aws_terraform_git_enterprise.md) | Organizations and SCPs, keyless CI with OIDC, team-scale Terraform, and a Bedrock Q&A service built, tested, costed and threat-modelled |
| [Amazon Bedrock from zero](tutorial/00_bedrock_from_zero.md) | Build and read a Converse request field by field; run a tool loop and a retrieval pipeline; compute token cost and retry schedules by hand; check a least-privilege policy; test an assistant offline against a stub |
| [Build and ship an AI application on AWS, one piece at a time](tutorial/00_aws_applications_from_zero.md) | Trace a request hop by hop (who calls whom, with which identity, what is stored, what fails, what it costs); make a queue worker idempotent; read a failure from structured logs; price 1,000 requests by hand; tear everything down and prove it |

<a id="explore-with-change-lab"></a>

### Explore with the offline labs

These optional visual companions let you make a prediction, inspect a calculation
and change the inputs:

- [Change Lab](interactive/change-lab/change-lab.html): change and slope, one input
  held fixed, and a learning step alongside Math 3A. [Guide](interactive/change-lab/README.md).
- [Circle Lab](interactive/circle-lab/circle-lab.html): radius and coordinates,
  circumference, area, signed projections and rotation. [Guide](interactive/circle-lab/README.md).
- [Recursion Lab](interactive/recursion-lab/recursion-lab.html): base cases, call
  frames, loops, memoization and weighted trees. [Guide](interactive/recursion-lab/README.md).

- [Tokenizer Workshop](interactive/tokenizer-lab/tokenizer-lab.html): Python-generated byte BPE traces,
  frozen-rank encoding and byte reconstruction. [Eight-part builder course](tutorial/00_tokenizer_build_1_text_and_bytes.md) · [Guide](interactive/tokenizer-lab/README.md).

- **Local checkout:** open the linked `.html` file from your checkout in a browser.
- **GitHub:** each HTML link opens a source-file viewer. Use **Download raw file**
  to save the chosen `.html` file, then open that saved file in your browser.

Each lab is self-contained and works offline with JavaScript enabled; it needs
no server, account or Python installation. Python is needed only to run the
copied snippets yourself.

Page state and predictions are temporary. They disappear when the page closes
and are not saved to learner files. These labs do not award completion credit.
Return to your lesson for its required explanation, artifacts and checks.

## How to study a lesson

Study one idea before moving to the next. Read the concrete example, say each
symbol aloud, and repeat the calculation on paper. Use Python to check your
answer. Then try a boundary case or an exercise with different inputs.

The main chapters use five recurring blocks:

1. **Think:** record a prediction before seeing the experiment's result.
2. **Do:** run the experiment and keep its raw output.
3. **Build:** create your own artifact and run its “done when” check.
4. **Speak:** explain the result aloud and write a short abstract.
5. **Act:** finish the log, request critique and choose the next step.

Most Day 0 primers and textbook courses use Do and Act with their own exercises.
The PhD research primer and course use all five blocks.
The [mentor guide](MENTOR.md) explains the critique loop.

Keep your work in the portfolio (local/historical artifact omitted) under `work/`. Keep modified
script copies in your lesson folder. Historical author evidence is deliberately omitted; copying an old reference result does not satisfy a completion check. A passed program check
is one part of completion. Follow the lesson's explanation, artifact and critique
requirements too. Browser activity in these optional labs does not replace them.

After Python setup, the terminal reader can list lessons without starting one:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py list
```

To read Chapter 0, use the following command. It creates a blank portfolio
scaffold and saves your reading position. You fill in the predictions and notes.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py ch00
```

See Working in the terminal (local/historical artifact omitted) for keys,
lesson IDs, command review and completion checks. For the coding labs in
[Chapter 9](tutorial/09_build_it_yourself.md) and
[Chapter 19](tutorial/19_build_a_modern_gpt.md), build in files from a blank
terminal first. Use the [companion notebooks](notebooks/README.md) afterward
to change inputs and inspect your implementation.

<a id="the-chapters"></a>
<a id="return-here-the-study-guide"></a>
## Choose a manageable route

The [hub's four paths](tutorial/00_START_HERE.md#the-four-paths) summarize the
routes. The [study guide](tutorial/38_study_guide.md#382-choose-a-path) gives the
weekly reading, experiments, outputs and readiness checks.

| Route | Goal |
|---|---|
| A | Understand the paper and build its Transformer once |
| B | Build, train and measure your own models |
| C | Work with NVIDIA hardware, after the build route |
| D | Follow the full foundations, engineering and capstone route |
| Track M | Repair mathematics prerequisites alongside a route |
| Track R | Study research craft and evaluation after the full route |

The published week counts assume substantial weekly study time. Use your actual
hours to stretch the schedule. Keep prerequisite order and repeat the weakest
item when a readiness check fails. You do not need to read every outside course.

<a id="part-iii--nvidia-the-dgx-spark-and-the-cloud"></a>
<a id="part-iv--experiments-and-capstone"></a>
<a id="part-v--going-deeper"></a>
<a id="becoming-a-researcher-doing-science-in-ai-parts-vi-and-vii"></a>
<a id="part-vi--research-craft"></a>
<a id="part-vii--evals-and-testing"></a>
For later study, use the hub's [complete chapter index](tutorial/00_START_HERE.md#every-chapter)
for hardware, cloud, capstone and engineering topics. Begin the
[research route](tutorial/00_START_HERE.md#becoming-a-researcher-doing-science-in-ai)
with [Chapter 64](tutorial/64_ai_research_as_science.md), then interleave research
craft and evaluation as Track R directs. Chapter 58 has a
[separate model-download setup](tutorial/58_building_evals_from_scratch.md#one-time-setup-download-the-models);
those downloads are not needed to start the foundations.

## Quick start

Use these commands from a local checkout on **x86 Linux with CPU Python**.
The recorded CPU environment used Python 3.13. Other Python versions need
compatible dependency packages; the repository does not promise every version
will work. You need Python's `venv` module and network access for installation.

```bash
cd file.transformer
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` includes later-chapter and notebook packages. Installation
can take time and disk space. Activate `.venv` again in each new terminal.
Check the environment, then run one small attention example:

```bash
python -c "import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())"
OMP_NUM_THREADS=4 python code/01_attention_numpy.py
```

`False` for CUDA availability is expected on a CPU machine.
[Chapter 4.2](tutorial/04_coding_from_zero.md#42-setting-up-python-and-pytorch-do-this-once)
explains the commands and a smaller core installation.

For a **DGX Spark or another CUDA machine**, follow the CUDA installation in
[Chapter 4.2](tutorial/04_coding_from_zero.md#42-setting-up-python-and-pytorch-do-this-once)
and the [Spark environment guide](tutorial/29_nvidia_dev_environment.md).
The Spark uses Arm Linux and needs compatible CUDA packages or an NVIDIA
PyTorch container. Take the shared GPU lock and use a timeout as
[the test guide](code/README.md) specifies.
The small foundation experiments have CPU routes; GPU training, serving and
cloud chapters have additional hardware, model and data requirements.

This setup covers the root program. `prereq/` declares Python 3.14 in its own
project. Its [README](prereq/README.md#run-here) documents the sampled Python 3.13
fallback and its limits. Use the [reconstruction notebook guide](notebooks/prereq_transformer/README.md)
for that companion's kernel requirements.

<a id="whats-here"></a>
## Companion material

| When you need | Open |
|---|---|
| A command, symbol or chapter lookup | [Whole-program reference](tutorial/00_cheat_sheet.md) |
| More mathematics or Python practice | [Companion course and assessment map](prereq/README.md); start from its [study guide](prereq/STUDY_GUIDE.md), which also lists the [moving pictures](prereq/viz/index.html) |
| Editable notebook experiments | [Notebook guide](notebooks/README.md) |
| Paper reading and source traceability | [Paper source shelf](paper/README.md), [research-craft reading path](paper/explainers/_index_09.md) |
| An outside course or textbook | [Selection guide](tutorial/00_outside_courses_and_books.md), [course hub](tutorial/00_START_HERE.md#day-0), [selected PDF shelf](paper/README.md) |
| Local language-model deployment context | Research notes (local/historical artifact omitted) |
| Study records and feedback | Portfolio guide (local/historical artifact omitted), artifact index (local/historical artifact omitted), [mentor protocol](MENTOR.md) |

External course copies, downloaded PDFs and model binaries are not bundled. Follow primary-source links and each provider's terms when obtaining authorized material separately.

## What was verified

Verification records describe specific environments and dated file sets.
The 2026-10-08 CPU integration report (local/historical artifact omitted)
records **3,278 passed, 12 skipped and 4 expected failures**, with `code/hf`
excluded. That run used restored local reference assets and permitted local
sockets. It does not promise that a fresh checkout or GPU run will pass.
The 2026-12-09 record (local/historical artifact omitted)
is the latest: **7,339 passed, 109 skipped and 3 expected failures** on the
x86 CPU, and 5,160 passed with 164 skipped on the DGX Spark, with the
prerequisite course's 2,637 checked programs among them.
The verification history (not included in public edition) retains earlier CPU
results, GPU sessions, notebook checks and implementation measurements with
their sources.

Use [the test guide](code/README.md) for CPU tests, optional GPU tests and
`make test eval-smoke`. The root `pytest.ini` uses strict markers.
Some fresh-clone tests need omitted assets or cached models. Read the failure
and skip reasons. Open defects are listed in the
[hub's known issues](tutorial/00_START_HERE.md#known-issues).

For maintenance, read [AGENTS.md](AGENTS.md), [AUTHORING.md](AUTHORING.md) and
the [teaching-depth contract](TEACHING_DEPTH.md). The contract distinguishes
implemented foundation bridges from future editorial work.
Optional history cleanup is documented in the
integration maintenance notes (local/historical artifact omitted).

## The paper in one paragraph

A Transformer builds a representation of each token, a unit in a sequence.
Attention compares that token's query with other tokens' keys, converts the
scores to weights, and combines their values using those weights. A query,
key or value is a vector: an ordered list of numbers. Several attention heads
perform these calculations alongside networks that transform each token's
representation. Position information supplies sequence order. The 2017 paper
uses these components in an encoder and decoder for translation. Start with
the [paper explainer](paper/explainers/attention_is_all_you_need_1706.03762.md);
use [Chapter 21](tutorial/21_the_annotated_paper.md) for the annotated paper,
reported results and unresolved implementation differences.
