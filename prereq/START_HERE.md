# Starting the mathematics and Python course

> **Reading this inside the `file.transformer` repository?** This is the start page of the original author copy, kept as it was written. Its setup commands and its link to an HTML textbook do not hold here. Start with the [study guide](STUDY_GUIDE.md): it gives the commands that work in this repository, the way to study one lesson (by hand, aloud, in Python, in a notebook and with moving pictures), and the whole path from lesson 001 through calculus to the last lesson. (Note added 2026-12-08. No line below it was changed.)

Start reading in the **interactive textbook (not included in public edition)**. It includes
all 79 main lessons, their complete original text, and additional experiments
and deeper explanations. Open the HTML file directly for reading and local
calculation panels; P06 saved-result views use the local textbook server (not included in public edition). Python setup below is for running
the original programs yourself. The browser experiments do not execute Python.

Your first goal is to explain each arithmetic step and make a short program produce the same answer. Work in order at first. Mathematics becomes easier when earlier skills are reliable; coding becomes easier when you can predict what a program should do.

## What you need

You need a terminal, `uv`, Python 3.14, a text editor, paper, and a place to record your mistakes. The initial lessons use no external packages. The course environment is checked on Linux `example-gpu-host`, ARM64, with Python 3.14.8. Follow the environment guide (not included in public edition) if setup is needed. `uv run --offline python --version` shows the course interpreter; bare `python3 --version` can show a different system interpreter.

A terminal accepts shell commands. Python accepts Python statements. The shell prompt might end in `$`; the Python prompt is `>>>`. Prompts are not part of commands in this course. Copy only the contents of a code block.

```bash
cd /home/learner/file.oai
uv run --offline python
```

At the Python prompt, type `2 + 3`, press Enter, and expect `5`. Type `exit()` to return to the shell. `cd` changes the shell's current directory. `uv run --offline python` starts the course interpreter, a program that reads and executes Python, through the project environment. The [official Python introduction](https://docs.python.org/3.12/tutorial/introduction.html) explains the interactive interface used here.

## Your first week

Treat this as a sequence of sessions rather than a deadline. If a session takes longer, spend the time.

1. Read lesson 001. Run the arithmetic lab. Record a prediction before every calculation.
2. Read lessons 002 and 003. Draw a number line and do signed arithmetic on paper.
3. Read lesson 004. Explain why fractions need a common denominator when added.
4. Read lesson 005. Convert percentages and units with the units written down.
5. Read lesson 006. Estimate large and small quantities using powers of ten.
6. Read lesson 007. Solve equations and check answers by substitution.
7. Review all errors, solve new examples, then move to lesson 008.

Python lessons 031–036 explain the basic language used in these labs. Before that, short Python examples are calculator experiments: copying them is fine, but copying is not the learning checkpoint. Advanced lesson numbers will be assigned as their material is built; the course map distinguishes delivered lessons from planned extensions.

## How to use a lesson

Read the prerequisites, goals, and mental model. Read the notation aloud, then explain its meaning, domain, and units. Close the file and restate the idea. Work through the example with your own pencil, then execute its code. Change an input and predict the result. Attempt every exercise before reading the worked solutions. At the checkpoint, explain the result aloud or in writing without looking. Use [the language guide](references/LANGUAGE_AND_MENTAL_MODELS.md) and [language assessment](assessments/01_language.md) alongside the numerical problems.

If you cannot explain a step, return to the specific earlier lesson. Do not interpret a syntax error as a failure to understand mathematics, or a successful program as proof that the mathematics is right. Both need independent checks.

## Continue after the foundations

Work through algebra lessons 009–020 in the [course map](COURSE_MAP.md). They cover proof, equations, logarithms, sequences, geometry, trigonometry, complex numbers, counting, and graphs. Complete the [algebra assessment](assessments/02_algebra_core.md) and [resource growth project](projects/02_resource_growth/README.md).

Continue through linear algebra 021–030: vectors, matrices, systems, bases, projections, eigenvalues, singular values, PCA, conditioning, and tensors. The [linear algebra assessment](assessments/03_linear_algebra.md) checks the hand reasoning; the [exact computation project](projects/03_linear_algebra/README.md) connects it to implementations. Then study Python 031–036 and complete its [assessment](assessments/04_python_core.md). You can revisit the earlier programs with a clearer understanding of names, mutation, control flow, contracts, files, and tests.

Calculus 037–050 starts with real-number limits, develops derivative and integration proofs, and reaches multivariable gradients, reverse mode, Hessians, the spectral theorem, optimization, constraints, and differential equations. Complete the [core calculus assessment](assessments/05_calculus_core.md) after 046, then work through 047's proof and exercises. Lessons 048–050 have their own worked exercises for the optimization and differential-equation extensions. The [scalar autodiff lab](research/neural_networks/autodiff/README.md) makes the chain rule executable, and the [first paper tutorial](documents/01_automatic_differentiation/README.md) develops forward/reverse mode through a published example.

Continue through [probability 051–058](lessons/06_probability/051_sample_spaces_events_and_probability.md): conditioning and Bayes, random variables, expectation, covariance, distribution families, densities, and scoped concentration and sampling laws. Complete the [exact finite-probability project](projects/04_probability/README.md) after 055 and the [24-problem probability assessment](assessments/06_probability_core.md) after 058. Statistical inference, additional distribution families, general measure foundations, and broader sampling results remain under construction.

Scientific-Python [059–060](lessons/07_scientific_python/059_iterators_generators_and_batching.md) teach iteration and ordinary object contracts after the Python foundations. Array lessons [061–062](lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) connect those skills to storage, shapes, and derived reverse rules. Complete the [exact array project](projects/05_array_algebra/README.md) and [scientific-Python assessment](assessments/07_scientific_python.md) to inspect and test those identities. Its rational reference runs in the existing environment; the separate NumPy network now has verified CPU execution. Continue with [063 rounding](lessons/07_scientific_python/063_floating_point_rounding_and_error.md) and [064 NumPy semantics](lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md).

Use the [feature pipeline project02 guide](research/machine_learning/projects/02_feature_pipeline/README.md) after the Python and scientific-Python prerequisites. Derive training-only imputation and population scaling, distinguish missing and observed values, and reason about known and internal unknown categories before exploring recorded cases. Its [complete worked companion](research/machine_learning/projects/02_feature_pipeline/TUTORIAL.md) and [code guide](research/machine_learning/projects/02_feature_pipeline/CODE_GUIDE.md) connect twelve full solutions to actual Python and retained records. Follow the delivered classical-ML sequence: [ML01 tasks and risk](research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md) → [ML02 regression](research/machine_learning/lessons/ml02_linear_regression_with_qr.md) → [ML03 owned features](research/machine_learning/lessons/ml03_features_and_owned_preprocessing.md) → [ML04 regularization](research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md). These four chapters have their own tally and add no main or neural-network lesson.

The [neural-network research area](research/neural_networks/README.md) begins with neuron calculations and a small network whose derivatives and training can be inspected. Read its mathematical prerequisites first. The calculus core supplies the fuller chain-rule foundation and the new array sequence extends the finite derivative mathematics; advanced analysis, the broader probability/statistics sequence, larger numerical experiments, and advanced neural-network stages remain under construction.

## Choosing a pace

One careful lesson plus its exercises may take several sessions. Advanced chapters and projects will take longer. Use demonstrated competence to advance: solve an unfamiliar problem, implement a small version, and explain an assumption or failure case. There is no prescribed speed and no promise of a job title after a fixed number of weeks.

See the [course map](COURSE_MAP.md) for how arithmetic connects to model training, and the [study method](references/STUDY_METHOD.md) for spaced review. The full curriculum remains in progress; the build status (not included in public edition) is the authoritative list of delivered stages.

For the general determinant proofs deferred in 026, work through [lesson 065](lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md) after its listed prerequisites. After array reverse mode, [document 02](documents/02_adam/README.md) derives Adam and tests its moments, updates, and checkpoint state. It is a scoped algorithm recreation with small training demonstrations.

After the array derivatives, NumPy semantics, probability, and Adam prerequisites,
study the [Transformer paper tutorial](documents/03_transformer/TUTORIAL.md), then
follow the [twelve-notebook reconstruction guide](documents/03_transformer/notebooks/README.md).
Its sequence starts with tokens and shapes, exposes each forward and reverse
operation, and reaches training, held-out diagnostics, EOS-aware decoding, and a
capstone where you write your own functions before checking the solutions. The
notebook guide launches its separate project environment; the HTML book itself
does not execute notebook Python.

After the probability and array prerequisites, [research chapter 07](research/neural_networks/07_minibatches_and_held_out_evaluation.md) connects minibatch normalization to validation selection, baselines, exact training continuation, and a fixed-sample test-error bound. Read its [laboratory protocol](research/neural_networks/generalization/PROTOCOL.md) before its observed report; the result concerns one declared synthetic sampling plan.

After exact least squares/conditioning and rounding/NumPy semantics, use [lesson 067](lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) and [numerical QR project 06](projects/06_numerical_qr/README.md) to connect reflections, cancellation, orthogonality defects and computed least squares. Predict before using its textbook controls; inspect the protocol/report after the hand derivations.

For initialization signals, continue to [NN08](research/neural_networks/08_initialization_and_signal_propagation.md), attempt its [fourteen transfer exercises](research/neural_networks/initialization/EXERCISES.md), then read the [paper05 tutorial](documents/05_initialization/TUTORIAL.md) and solve its [24 reconstruction exercises](documents/05_initialization/EXERCISES.md). The desktop textbook (not included in public edition) places four analytic panels and the lazy all-seed recorded explorer after their derivations; [code, protocol and observed report](documents/05_initialization/README.md) remain connected. These are initialization-only observations, with no training or benchmark claim.

For the sigmoid chain rule and stateful optimization, read the [Nature symmetry tutorial](documents/04_backpropagation/TUTORIAL.md), solve its 24 [exercises](documents/04_backpropagation/EXERCISES.md), and use the interactive textbook chapter (not included in public edition). Its supplied snapshot, scalar momentum and frozen five-run panels connect the mathematics to [actual code and results](documents/04_backpropagation/README.md). Four failed initializations remain alongside the successful one; reading or moving controls does not establish mastery.

After numerical QR, continue through [pivoting and backward error](lessons/08_deeper_linear_algebra/068_numerical_elimination_pivoting_and_backward_error.md) and [singular-value uncertainty and rank](lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md). These extend the numerical reasoning path without completing numerical SVD or general PCA.

Use the Linux and agent-harness textbook contents (not included in public edition) for the accepted systems learning paths and scoped browser mechanism companions. Browser models illustrate declared mechanisms; executable projects and frozen reports retain their separate evidence. Harness004 remains a draft with missing/stale evidence.

Continue from uncertainty-aware rank to [070 numerical SVD](lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md), then [071 general PCA and frozen transforms](lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md). Work the exact examples and exercises before comparing the bounded control states. A taught algorithm or confidence bound does not establish a completed general numerical library.

The Information and learning path continues through [072 finite entropy, cross entropy and KL](lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md), [073 stable log-sum-exp, softmax and log loss](lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md), and [074 finite-class uniform convergence and ERM](lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md). Work the proofs and solved exercises before comparing the controls. [The stable-logits project](projects/09_stable_logits/README.md) provides an actual root/external demo and tests. Source/conversion and integrated desktop controls/navigation are independently accepted. These finite-scope chapters do not complete information theory or learning theory.

Continue to [075 complex inner products, normal spectra and eigenpair residuals](lessons/08_deeper_linear_algebra/075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) for conjugation, spectral geometry and the limits of residual diagnostics. The [numerical SVD project](projects/07_numerical_svd/README.md) connects the derivations to actual code, a hand demo and retained accepted/unresolved/range-rejected cases; a small residual alone does not certify a reliable factorization.

Continue from [071 general PCA](lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) to the [numerical PCA learner project](projects/08_numerical_pca/README.md). Derive the hand example, read the actual implementation, and reuse the training mean, scales and coordinates on later rows. The observed report (not included in public edition) retains weak-mode disagreements and range/rejection cases; finite numerical checks do not supply a population-confidence or prediction guarantee.

Continue from initialization to [NN09 trainable dense networks](research/neural_networks/09_trainable_deep_dense_networks.md). Derive the stable batch-mean objective and every bank adjoint before using its four hand-sized desktop panels. Attempt the [sixteen transfers](research/neural_networks/deep_training/EXERCISES.md), check [full solutions](research/neural_networks/deep_training/SOLUTIONS.md), then read [the manual numerical code](research/neural_networks/deep_training/README.md) and all five retained training outcomes (not included in public edition). The recorded explorer shows existing curves, snapshots and sealed predictions; it performs no training. The weakest selected seed still has 64 errors out of 512; this one shared synthetic task supplies no general depth or accuracy guarantee.


Continue to [NN10 regularization, dropout and stopping](research/neural_networks/10_regularization_dropout_and_stopping.md). Derive penalties and plain-SGD/Adam distinctions, enumerate the finite mask law, reverse the stored multiplier and trace a designed validation/stopping policy before using its four desktop panels. Attempt [all 24 transfers](research/neural_networks/regularization_mechanisms/EXERCISES.md), check [the full solutions](research/neural_networks/regularization_mechanisms/SOLUTIONS.md), then read [actual code and API limits](research/neural_networks/regularization_mechanisms/README.md). These are mathematical mechanisms and designed traces, not a new training study or performance observation.

Continue to [076 ideal power, inverse and Rayleigh quotient iteration](lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) to derive exact iteration behavior, distinguish nonzero-start and spectral-gap premises, and compare bounded exact-family calculations with project-derived numerical results that remain unavailable. Read the helper and panel code through the textbook links beside the experiment.

## Complex QR and Schur learning path

Continue to [077 complex Householder QR and Schur factorization](lessons/08_deeper_linear_algebra/077_complex_householder_qr_and_schur_factorization.md) after complex inner products and real QR. Derive conjugated reflectors, two-stage factorization, empty-shape relationships, known Schur blocks and real/complex coordinate changes before using the six desktop explorations. Check the 22 complete lesson solutions and four depth solutions, then follow the actual source and bounded-helper links. These exact fixture families do not supply a general numerical QR or Schur solver.

For the historical perceptron, derive threshold activity, overlapping source-set scores and alpha gain in the [P06 tutorial](documents/06_perceptron/TUTORIAL.md), then calculate the [eight hand events](documents/06_perceptron/WORKED_TRACE.md) and work the [24 exercises and solutions](documents/06_perceptron/EXERCISES.md). Read the [actual code guide](documents/06_perceptron/CODE_GUIDE.md) before the retained report (not included in public edition). Its four saved-result views require the local textbook server (not included in public edition); the complete reading remains available offline. These are finite alpha-mechanism observations, not the modern mistake-update perceptron or an original-scale benchmark.

Continue to [078 QR eigenvalue iteration](lessons/08_deeper_linear_algebra/078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md) after complex QR and normal spectral geometry. Derive accumulated similarity, the normal convergence hypotheses, exact Hessenberg structure and perturbative deflation before comparing six closed-family explorations. Work the 24 lesson exercises, four translation practices and four complete depth examples and solutions. Real chapter/helper/panel sources are linked beside the reading; these exact families supply no general numerical eigensolver or recorded study.

Continue from exact QR and floating-point premises to [079 polynomial root residuals, conditioning and Newton methods](lessons/08_deeper_linear_algebra/079_polynomial_root_residuals_conditioning_and_newton_methods.md). Distinguish degree/exceptional inputs, coefficient backward error, root-distance bounds and exact local Newton behavior before comparing eight bounded views. Work the 24 lesson exercises, four translation practices and all four complete depth examples and solutions; follow the real helper/panel/depth source links beside the reading. These declared closed families are not a general root solver, computed basin or numerical root-finding study.
