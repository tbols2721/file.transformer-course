# Mathematics and Python curriculum

This is the construction plan for the complete course. Mathematics comes first in the teaching sequence. Mental models, mathematical speech, Python semantics, and precise terminology are required throughout. Short calculator experiments support the early mathematics; the later Python sequence teaches their programming details. The tables below link to the delivered main lessons. The dedicated neural-network area also contains introductory chapters and tested laboratories. Planned extensions remain work to build; the build status records the evidence.

## Mathematical foundations

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [001](lessons/01_foundations/001_learning_and_running_python.md) | Learning and running Python calculations | Distinguish a shell from Python, predict a calculation, and check a result |
| [002](lessons/01_foundations/002_numbers_and_place_value.md) | Numbers and place value | Decompose numbers, use the four operations, and interpret remainders |
| [003](lessons/01_foundations/003_signed_numbers_and_order.md) | Signed numbers and operation order | Calculate with negatives and explain parentheses and absolute value |
| [004](lessons/01_foundations/004_fractions.md) | Fractions and rational numbers | Compare, simplify, add, multiply, and divide fractions |
| [005](lessons/01_foundations/005_ratios_percentages_and_units.md) | Ratios, percentages, and units | Choose a denominator, compute weighted rates, and convert measurements |
| [006](lessons/01_foundations/006_powers_roots_and_scale.md) | Powers, roots, and scientific notation | Apply exponent laws and estimate compute and storage scales |
| [007](lessons/01_foundations/007_expressions_equations_and_inequalities.md) | Expressions, equations, and inequalities | Solve while preserving equivalence and check domains |
| [008](lessons/01_foundations/008_functions_coordinates_and_lines.md) | Functions, coordinates, and lines | Read a function, use slope, interpolate, and recognize extrapolation |

Complete the [foundation assessment](assessments/01_foundations.md) and the [measurement project](projects/01_measurement/README.md) before treating this stage as mastered.

## Algebra and mathematical reasoning

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [009](lessons/02_algebra/009_sets_intervals_and_logic.md) | Sets intervals and logic | State domains and negate quantified claims |
| [010](lessons/02_algebra/010_proofs_and_counterexamples.md) | Proofs and counterexamples | Use direct reasoning contradiction induction and valid counterexamples |
| [011](lessons/02_algebra/011_polynomials_factoring_and_domains.md) | Polynomials and rational domains | Expand factor and preserve exclusions |
| [012](lessons/02_algebra/012_simultaneous_equations.md) | Simultaneous equations | Solve classify and examine identifiability and sensitivity |
| [013](lessons/02_algebra/013_quadratics_and_completing_the_square.md) | Quadratics and objectives | Derive roots extrema and squared-error minima |
| [014](lessons/02_algebra/014_exponentials_and_logarithms.md) | Exponential functions and logarithms | Track domains and solve growth thresholds |
| [015](lessons/02_algebra/015_sequences_sums_and_recurrences.md) | Sequences sums and recurrences | Derive finite sums and inspect iterative updates |
| [016](lessons/02_algebra/016_geometry_distance_and_similarity.md) | Geometry and distance | Explain scale distance and coordinate circles |
| [017](lessons/02_algebra/017_trigonometry_and_radians.md) | Trigonometry and radians | Read rotations waves identities and inverse-angle domains |
| [018](lessons/02_algebra/018_complex_numbers_and_rotations.md) | Complex numbers | Calculate conjugates roots and rotations |
| [019](lessons/02_algebra/019_counting_and_combinatorics.md) | Counting and combinatorics | Distinguish ordering replacement and subset counts |
| [020](lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) | Graphs and algorithm growth | Reason about dependencies and prove resource bounds |

Complete the [algebra assessment](assessments/02_algebra_core.md) and [resource growth project](projects/02_resource_growth/README.md). Derive a formula with its domain, provide a counterexample, explain a code translation, and distinguish a resource model from a benchmark.

## Linear algebra and tensors

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [021](lessons/03_linear_algebra/021_vectors_and_shapes.md) | Vectors and shapes | Distinguish coordinates, dimensions, and linear combinations |
| [022](lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) | Dot products, norms, and projections | Derive projection and explain orthogonal error |
| [023](lessons/03_linear_algebra/023_matrices_and_linear_maps.md) | Matrices and linear maps | Calculate matrix products as composition and track shapes |
| [024](lessons/03_linear_algebra/024_elimination_and_linear_systems.md) | Elimination and systems | Classify unique, inconsistent, and underdetermined systems |
| [025](lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md) | Spaces, bases, rank, and null space | Explain representation, degrees of freedom, and identifiability |
| [026](lessons/03_linear_algebra/026_determinants_and_eigenvalues.md) | Determinants and eigenvalues | Interpret invertibility, eigenvectors, and defective matrices |
| [027](lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) | Least squares and QR | Derive normal equations and construct an orthonormal basis |
| [028](lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md) | Symmetric matrices and SVD | Connect quadratic forms, singular values, and minimum-norm solutions |
| [029](lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) | PCA and conditioning | Derive a small PCA example and separate rank, scale, and sensitivity |
| [030](lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md) | Tensors and contractions | Track semantic axes, broadcasting, reductions, and batched dense layers |

Complete the [linear algebra assessment](assessments/03_linear_algebra.md). The [exact linear algebra project](projects/03_linear_algebra/README.md) implements products, elimination, classified solution families, and full-column-rank least squares with rational arithmetic. Its recorded experiments check projection identities, a fitted line, and sensitivity of a nearly dependent system.

[Lesson 065](lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md) now constructs the determinant from multilinearity and proves uniqueness, cofactor expansion, transpose and row/column rules, multiplicativity, and the adjugate inverse criterion. [Lesson 066](lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) now proves complex polynomial root existence and factorization, then eigenvalue existence and trace/product identities without diagonalization. [Lesson 067](lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) now derives numerical orthogonality and Householder QR/least squares, with 16 solved exercises and the source-preserving [float64 project 06](projects/06_numerical_qr/README.md). Still to build: numerical root/eigenvalue and SVD/rank-revealing algorithms, general runnable PCA, wider array-library implementations, and geometric tensor transformations. The spectral theorem accepted in lesson 028 is proved after its analysis prerequisites in lesson 047; the truncated-SVD optimality argument then has its existence premise supplied. The present tensor lesson uses indexed arrays and loop implementations. It does not implement a numerical array framework or finish the full linear algebra research track.

## Python from first principles

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [031](lessons/04_python/031_values_names_and_types.md) | Values, names, and types | Trace binding, arithmetic, truth, and floating-point representation |
| [032](lessons/04_python/032_control_flow_and_invariants.md) | Control flow and invariants | Explain branches, loop state, termination, and loop correctness |
| [033](lessons/04_python/033_collections_mutation_and_copying.md) | Collections and mutation | Track aliases, shallow copies, slices, dictionaries, and sets |
| [034](lessons/04_python/034_functions_scope_and_contracts.md) | Functions and contracts | Trace scope, defaults, return values, and explicit input rules |
| [035](lessons/04_python/035_errors_modules_and_testing.md) | Errors, modules, and tests | Handle expected failures and verify tests actually ran |
| [036](lessons/04_python/036_files_and_data_validation.md) | Files and data validation | Parse CSV/JSON, enforce schemas, reject invalid computed totals, and preserve inputs |

Complete the [Python assessment](assessments/04_python_core.md), including predictions, small implementations, rejection cases, and a data-reading task. Examples run independently using the standard library. No Python knowledge is assumed at entry beyond the earlier calculator experiments.

The scientific-Python continuation 059–062 below now teaches iteration, generators, ordinary classes, object contracts, array storage, and reverse rules. Still to build: deeper Unicode and binary formats; advanced class/data-model features; command-line interfaces; dependency management in depth; test design for larger systems; profiling; version control; and larger reproducible scientific programs. The full stage project remains a validated data-processing CLI with an explicit schema and reproducible report; the small assessment parser is not that completed project.

## Calculus and analysis

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [037](lessons/05_calculus/037_real_numbers_sequences_and_completeness.md) | Real numbers and convergent sequences | Use completeness, epsilon definitions, subsequences, and Cauchy reasoning |
| [038](lessons/05_calculus/038_limits_and_continuity.md) | Limits and continuity | Prove limits and apply intermediate/extreme-value and uniform-continuity arguments |
| [039](lessons/05_calculus/039_derivatives_as_local_linear_maps.md) | Derivatives as local linear maps | Relate difference quotients to controlled local remainders |
| [040](lessons/05_calculus/040_product_quotient_and_chain_rules.md) | Derivative rules | Derive product, quotient, and chain rules while preserving domains |
| [041](lessons/05_calculus/041_elementary_and_inverse_derivatives.md) | Elementary and inverse derivatives | Construct the exponential and derive log, trig, inverse, and activation derivatives |
| [042](lessons/05_calculus/042_mean_value_and_taylor_theorems.md) | Mean-value and Taylor theorems | Prove interval results and quantify polynomial approximation error |
| [043](lessons/05_calculus/043_integrals_as_limits_of_sums.md) | Integrals as limits of sums | Build accumulation from upper and lower bounds |
| [044](lessons/05_calculus/044_fundamental_theorem_and_integration_methods.md) | Fundamental theorem and integration | Prove the derivative/integral connection, transform integrals, and inspect improper limits |
| [045](lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) | Multivariable differentiability | Distinguish partials, total derivatives, gradients, and Jacobians |
| [046](lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) | Chain rule and reverse mode | Derive shared-path accumulation and batched dense-layer gradients |
| [047](lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) | Hessians, extrema, and the spectral theorem | Relate curvature to local classification and prove symmetric eigenbasis existence |
| [048](lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md) | Convexity and gradient descent | Prove descent and convergence bounds under explicit global assumptions |
| [049](lessons/05_calculus/049_constraints_and_lagrange_multipliers.md) | Constraints and multipliers | Construct feasible coordinates and derive first- and second-order conditions |
| [050](lessons/05_calculus/050_differential_equations_and_euler_error.md) | Differential equations and Euler error | Prove scalar local existence/uniqueness and distinguish numerical error from stability |

The [calculus core assessment](assessments/05_calculus_core.md) covers 037–046 with worked solutions. The [scalar autodiff laboratory](research/neural_networks/autodiff/README.md) implements graph derivatives, compares them with manual formulas and independent finite differences, and trains the small neural network. Lesson 047 extends the core into second-order reasoning and closes the earlier spectral-theorem proof obligation; its own exercises form its checkpoint.

Lessons 048–050 add convex optimization guarantees, a multiplier theorem with supplied regular parametrizations, constrained curvature, scalar ODE existence/uniqueness, and Euler error/stability. Still to build: the general implicit function theorem and KKT theory; further vector calculus; vector differential-equation theory and implicit/adaptive/stiff solvers; systematic numerical integration and differentiation; convergence and interchange theorems; and a broader gradient project including regression and general arrays. The advanced analysis track retains metric and normed spaces, general compactness, measure and Lebesgue integration, and dominated and monotone convergence. The present finite-dimensional proofs and scalar AD engine do not complete those areas.

## Probability and statistics

| Lesson | Focus | Evidence of understanding |
| --- | --- | --- |
| [051](lessons/06_probability/051_sample_spaces_events_and_probability.md) | Sample spaces, events, and probability | Validate finite weights, derive event identities, construct a countable model, and distinguish models from frequencies |
| [052](lessons/06_probability/052_conditional_probability_bayes_and_independence.md) | Conditioning, Bayes, and independence | Derive conditional identities and expose selection and dependence mistakes |
| [053](lessons/06_probability/053_random_variables_joint_and_marginal_laws.md) | Random variables and distributions | Construct joint, marginal, conditional, CDF, and transformed discrete laws |
| [054](lessons/06_probability/054_expectation_and_conditional_expectation.md) | Expectation and conditional means | Prove weighted-sum, product, tower, and integrability rules |
| [055](lessons/06_probability/055_variance_covariance_and_correlation.md) | Variance, covariance, and estimation | Derive covariance bounds, PSD matrices, independent averaging, and Bessel's correction |
| [056](lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) | Discrete distribution families | Derive masses, moments, a Poisson limit, and the without-replacement correction |
| [057](lessons/06_probability/057_continuous_laws_densities_and_transformations.md) | Densities and transformations | Integrate probabilities, transform supports and scales, and handle atoms and infinite means |
| [058](lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) | Concentration and sampling laws | Prove scoped weak/strong laws and finite-valued bounds; account for evaluation selection |

Counting prerequisites are in lesson 019. Lessons 051–058 deliver finite/countable probability foundations, finite-partition conditional expectation, moments and covariance, seven discrete/continuous distribution families, one-dimensional density transformations, and scoped concentration and sampling laws. The density models assume their interval-probability representation; the general measure-construction theorem is not claimed. The weak law is proved for iid discrete finite-variance variables, and the exponential bound/strong law for finite-valued bounded variables.

The [exact probability project](projects/04_probability/README.md) implements finite model validation, events, conditioning, distributions, moments, and independence checks. Its recorded results and negative examples test consequences of stipulated weights, not real-world sampling or held-out performance. After 058, complete the [24-problem probability assessment](assessments/06_probability_core.md) and explain the assumptions behind the calculations, counterexamples, and sampling guarantees.

Still to develop: general conditional expectation and integration/interchange results; normal, gamma, beta, Dirichlet and multivariate distribution families; continuous joint, marginal, and conditional laws; multivariate changes of variables; broader laws of large numbers; characteristic functions and the central limit theorem with proof; statistical estimation; likelihood and maximum likelihood; MAP and Bayesian inference; further bias/variance analysis; confidence and credible intervals; hypothesis tests; effect sizes and power; bootstrap; multiple comparisons; missing data; causal reasoning and experimental design; sequential evaluation; concentration beyond the proved finite-valued bounds; stochastic processes; Markov chains; and Markov decision processes for reinforcement learning. Stochastic differential equations and their required stochastic calculus remain in the advanced diffusion track.

The stage project will estimate performance with uncertainty on a held out dataset and explain why a correlation or a leaderboard difference may not establish a causal or reliable effect.

## Scientific Python and array mathematics

| Lesson | Subject | What you should be able to do |
| --- | --- | --- |
| [059](lessons/07_scientific_python/059_iterators_generators_and_batching.md) | Iterators, generators, and batching | Trace consumption and failure timing; prove a finite batching invariant |
| [060](lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) | Classes and object contracts | Explain method binding, ownership, validated updates, representation, equality, and hashing |
| [061](lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) | Array storage and strides | Derive coordinate addresses, transpose views, reshape order, and scalar/empty cases |
| [062](lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) | Broadcasting and reverse rules | Prove coordinate-reuse adjoints, reduction rules, and matrix/affine derivatives |
| [063](lessons/07_scientific_python/063_floating_point_rounding_and_error.md) | Floating point and error | Derive rounding and summation bounds; separate conditioning from arithmetic |
| [064](lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) | NumPy numerical contracts | Predict dtype, ownership, strides, broadcast/reduction behavior, and checked affine gradients |

Lessons 059–060 can follow Python036 directly. Lessons 061–062 connect that programming foundation to linear algebra030 and calculus046. The [exact array project](projects/05_array_algebra/README.md) executes these finite array and derivative rules with rational arithmetic, immutable element-stride views, independent hand values, and exact adjoint checks. Its 47 gates, three controls, and ten tests passed. It does not measure numerical-library execution or speed. Complete the [sixteen-problem scientific-Python assessment](assessments/07_scientific_python.md) after these lessons and the project; trace program state and derive the new array fixtures independently.

The [NumPy network implementation](research/neural_networks/arrays/README.md) now passes ten tests, 148 declared comparison groups, four wrong controls, and five XOR training gates on NumPy 2.5.3. Its source-hashed record replays from an external directory. Lessons 063–064 supply rounding and actual ndarray semantics. The [array reverse-mode chapter](research/neural_networks/06_array_reverse_mode.md) and [array tape laboratory](research/neural_networks/array_autodiff/README.md) now implement first-order array autodiff with explicit shape, seed, and ownership contracts. Higher-order autodiff, profiling, accelerator work, and broader tasks remain unfinished.

## Information theory and optimization

Lesson 048 establishes convex sets/functions, smoothness, gradient-descent bounds, and exact quadratic stability; lesson 049 covers explicitly parametrized equality constraints and selected boundary examples. Lessons 072–074 add finite entropy, cross entropy/KL with support conditions, stable log-sum-exp/log loss and fixed finite-class uniform convergence/class-relative ERM. To be developed: mutual information; coding intuition; stochastic gradients; minibatches; momentum and adaptive methods; line search; schedules; regularization; general constrained and proximal optimization; duality; deeper conditioning and floating-point error analysis beyond the delivered foundations; broader floating-point and log-domain algorithms; Monte Carlo; importance sampling; optimization failures; broader empirical risk minimization and PAC learning; VC dimension; Rademacher complexity; and broader generalization bounds with their assumptions and limits.

The stage project will compare optimizers on a controlled problem, measure convergence across seeds, and connect likelihood to a training loss.

## Classical machine learning

The separate four-chapter route delivers [ML01 tasks, risk and splits](research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md), [ML02 regression with QR](research/machine_learning/lessons/ml02_linear_regression_with_qr.md), [ML03 owned features](research/machine_learning/lessons/ml03_features_and_owned_preprocessing.md) and [ML04 regularization and capacity](research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md). Use the [finite-regression learner project](research/machine_learning/projects/01_finite_regression/README.md) to read its retained protocol and independently accepted first result. Remaining topics include logistic regression; nearest neighbors; naive Bayes; decision trees and ensembles; clustering; kernel methods; calibration; threshold choice; cross validation; error analysis; distribution shift; imbalance; fairness and subgroup measurements.

The [feature pipeline project02 guide](research/machine_learning/projects/02_feature_pipeline/README.md), [worked companion](research/machine_learning/projects/02_feature_pipeline/TUTORIAL.md) and [code guide](research/machine_learning/projects/02_feature_pipeline/CODE_GUIDE.md) provide bounded practice in training-only imputation/scaling, missing and category descriptors, owned replay state and finite arithmetic. Four textbook panels select retained Python cases after their explanations; they do not fit a model or prove collection provenance. ML01–04 are now delivered in the separate classical-ML track; this standalone companion adds no chapter. Broader classical ML lessons and studies remain under construction.

The stage project will build a transparent baseline before a neural model and report data provenance, uncertainty, failure slices, and decision costs.

## Neural networks and scientific computing

The dedicated [neural-network research area](research/neural_networks/README.md) now delivers thirteen chapters, regularization and stopping mechanisms, hand calculations, a proof of the affine XOR limitation, explicit backpropagation, a tested dense network, five-seed training records, checkpoint recovery, a deeper gradient audit, and scalar plus first-order array reverse-mode autodiff engines. Its 20-stage research program expands this into deep implementation, testing, training, architecture, evaluation, theory, and systems work. This substantial area is a continuing requirement, not a replacement for the mathematical sequence.

The [first document recreation](documents/01_automatic_differentiation/README.md) adds scalar forward-mode pairs and a published forward/reverse trace comparison. Lessons 061–062 and the exact array project establish and execute finite array derivative rules. The NumPy network now has real CPU float64 comparison and training evidence. The first-order array graph follows in research chapter 06. [Document 02](documents/02_adam/README.md) implements Adam Algorithm 1, with moment correction, owned optimizer state, independent numerical references, and exact resume experiments. Further work includes additional dtype experiments; GPU frameworks; higher-order automatic differentiation; deeper training studies; initialization comparisons beyond the delivered initialization-only mechanism study; normalization; dropout; residual connections; convolutions; embeddings; recurrent networks; broader loss design; seed-robust minibatch studies; additional optimizers; filesystem and distributed experiment recovery; mixed precision; gradient clipping; and diagnosis on meaningful held-out tasks.

[Chapter 07](research/neural_networks/07_minibatches_and_held_out_evaluation.md) and its [held-out laboratory](research/neural_networks/generalization/README.md) now derive weighted minibatch loss/gradients, seal validation selection, freeze two training-only baselines, resume at an interior-epoch checkpoint, and apply a conditional fixed-sample test-error bound. The accepted synthetic experiment uses one initialization and one data-seed plan; broader inference, seed variation, real datasets and regularization remain further work.

[Chapter 08](research/neural_networks/08_initialization_and_signal_propagation.md) adds fourteen transfer exercises with complete solutions and connects four hand-sized analytic panels to all 330 retained initialization cells. Its [paper05 tutorial](documents/05_initialization/TUTORIAL.md), [24 reconstruction exercises](documents/05_initialization/EXERCISES.md), [solutions](documents/05_initialization/SOLUTIONS.md), [actual code and report](documents/05_initialization/README.md) form one math-first route. The recorded explorer retains all five seeds and labels missing interventions; it does not train or redraw networks.

The stage project will train a network implemented first from small numerical components and then in a framework. It must verify gradients, recover from a checkpoint, and report held out performance.

## Data collection and dataset engineering

To be developed: specifying a data need; source selection; permission, licensing, privacy, consent, and provenance; collection interfaces; schemas; validation; annotation; label agreement; sampling; data mixtures; deduplication and near duplicates; contamination checks; content filters; synthetic data; versioning and hashes; streaming and sharding; tokenization; packing; padding and loss masks; data quality ablations; dataset documentation; retention and deletion procedures.

The stage project will create a small documented dataset with reproducible collection and processing. The code must validate records, track exclusions, and preserve the evaluation boundary.

## Language modeling and pretraining

To be developed: autoregressive likelihood; language model objectives; tokenizers and vocabularies; attention; positional information; Transformer blocks; causal masks; decoding; small character models; subword models; model configuration; pretraining data and packing; parameter and token budgets; scaling laws and their limits; compute accounting; validation; training stability; checkpoints; continued pretraining; evaluation beyond perplexity; multilingual and domain adaptation; ablations.

The stage project will pretrain a small language model end to end, with a data manifest, training record, held out evaluation, and an explanation of every tensor shape and loss mask.

## Fine tuning and post training

To be developed: instruction datasets; chat templates; supervised fine tuning; full parameter updates; adapters and LoRA; quantization and QLoRA; distillation; preference data; reward models; reinforcement learning basics; policy gradients; PPO; KL regularization; DPO and its assumptions; evaluation of preference learning; reward hacking; verifiable rewards; tool use; agent trajectories; model behavior and safety evaluation; catastrophic forgetting.

The stage project will compare a pretrained baseline, supervised fine tuning, and a small preference optimization run. It must account for data, compute, changing behavior, and uncertainty.

## Training systems and deployment

To be developed: memory budgets; profiling; data parallelism; gradient accumulation; distributed reduction; model and optimizer sharding; tensor and pipeline parallelism; communication costs; checkpoint portability; resumability; serving; batching; KV caches; quantization; latency and throughput; retrieval systems; tool interfaces; monitoring; feedback data; security boundaries; experiment tracking and budget control.

The stage project will profile a training run and an inference service, explain bottlenecks, and validate an interrupted run's recovery. Larger experiments will specify hardware rather than assume it.

## Supporting memory management C AArch64 and GDB

To be developed after the relevant mathematical and Python prerequisites: a C refresher covering types, pointers, arrays, structures, ownership, lifetimes, allocation, deallocation, undefined behavior, and numerical representations; memory management covering stack and heap, virtual memory, paging, locality, caches, strides, leaks, and tensor storage; AArch64 assembly covering registers, loads and stores, arithmetic, branches, the calling convention, stack frames, and the relation between source code and generated instructions; GDB covering breakpoints, stepping, call stacks, variables, memory examination, watchpoints, and debugging an incorrect numerical kernel.

These are supporting lessons. Their projects will implement and inspect small mathematical kernels, compare C/Python results, explain memory access patterns, and diagnose deliberate bugs in learner owned programs. They will not displace calculus, linear algebra, probability, statistics, or optimization. Every example will identify its architecture and ABI assumptions, and no live production process needs to be attached or modified.

## Advanced models and research practice

To be developed: variational inference and VAEs; adversarial training; diffusion and score models; multimodal learning; contrastive learning; retrieval augmented generation; mixture of experts; representation analysis; interpretability; robustness; evaluation design; benchmark validity; literature search; reading and reviewing papers; replication versus reproduction; falsifiable hypotheses; ablations; power and compute planning; negative results; writing a paper; artifacts and reproducibility; peer review; ethics and impact.

The final research project must pose a specific question, replicate a baseline, test alternatives with controlled experiments, report uncertainty and limitations, release a usable artifact, and defend what the evidence supports. This is a progression toward research competence, not a credential granted by finishing a book.

## The 30 document recreation area

The [Transformer reconstruction notebooks](documents/03_transformer/notebooks/README.md)
extend document 03 into twelve executable studies, from tokens, embeddings,
positions, attention, masks, residual blocks, and configurable stacks through
the full manual reverse graph, token-normalized loss, smoothing/tying, Adam and
dropout state, a frozen variable-length experiment, and greedy/beam EOS-aware
generation. The final capstone provides learner implementations, checks, defect
controls, and complete solutions. Read the mathematical prerequisites before
beginning; execution checks alone do not establish reconstruction mastery or
original-width translation results.

The user requested 30 selected research papers or articles, each in its own folder with a tutorial, explanation, code, and recreation. The [document index](documents/README.md) now contains six completed scoped examples: Baydin et al.'s forward/reverse instructional traces, Kingma and Ba's Adam Algorithm 1, and Vaswani et al.'s original-style encoder–decoder Transformer mechanisms, [Rumelhart, Hinton and Williams's six-bit symmetry task](documents/04_backpropagation/README.md), [Glorot–Bengio initialization signals](documents/05_initialization/README.md), and [Rosenblatt’s alpha mechanism](documents/06_perceptron/README.md). Each has a substantive tutorial, solved exercises (18, 18, 24, 24, 24 and 24 respectively), tested code, a fixed protocol, and observed results. The [Transformer tutorial](documents/03_transformer/TUTORIAL.md) also has browser experiments for scaled attention and shifted/causal decoder visibility. Its three-seed length-four reversal study does not reproduce translation benchmarks. Twenty-four documents remain to be selected and developed across foundations, architecture, data, pretraining, post training, evaluation, and systems. Each recreation must state which equation, mechanism, or result is reproduced and which published claims remain untested. Primary sources will be verified before their material is taught.

## Additional linked engineering tracks

The user added a full [Linux course](linux/COURSE_MAP.md), with Bash priority and projects building a shell and terminal, plus a [coding-agent harness](harness/COURSE_MAP.md) with comparable implementation depth. These supplement the math/Python/neural-network/LLM sequence. Workspace scope (not included in public edition) retains all requirements.

## Numerical error and uncertainty

[068: pivoting and backward error](lessons/08_deeper_linear_algebra/068_numerical_elimination_pivoting_and_backward_error.md) derives row swaps, multiplier/growth bounds and distinct normwise/componentwise error models. [069: singular-value perturbations and uncertainty-aware rank](lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) derives compatible-rank statements from stated uncertainty. Use the topic-specific textbook controls after the derivations and solve the checkpoints. Numerical SVD algorithms and general PCA remain subsequent work.

## Numerical SVD and general PCA

[070](lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md) connects accumulated bidiagonal transformations, Jacobi column rotations, stopping criteria and reconstruction/orthogonality evidence. [071](lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) derives arbitrary-dimensional PCA, training-only fit/frozen held-out transforms and conditional uncertainty bounds. Each preserves its proofs, exact examples and worked solutions, with a separate bounded topic lab. Their source/copy and canonical desktop browser gates are accepted. Separate runnable SVD/PCA studies retain their own evidence.

## Delivered Information and learning path

[072 finite entropy, cross entropy and KL](lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md), [073 stable log-sum-exp, softmax and log loss](lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md), and [074 finite-class uniform convergence and ERM](lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) preserve the complete source proofs, exercises and solutions, with topic-specific interactive labs. The [stable-logits helper](projects/09_stable_logits/README.md) links executable code, actual demo commands and retained numerical checks. Independent conversion and integrated desktop controls/navigation are accepted. General measures/continuous entropy, mutual information/coding, infinite-class complexity, dependent data and distribution shift remain separate obligations.

## Complex spectral reasoning and executable SVD

Continue to [075 complex inner products, normal spectra and eigenpair residuals](lessons/08_deeper_linear_algebra/075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) for conjugation, spectral geometry and the limits of residual diagnostics. The [numerical SVD project](projects/07_numerical_svd/README.md) connects the derivations to actual code, a hand demo and retained accepted/unresolved/range-rejected cases; a small residual alone does not certify a reliable factorization.

The fixed study checks 24 inputs and 96 attempts: 76 accepted factorizations, 12 explicitly unresolved stops and 8 range rejections. Its full read-only replay passes 909 declared groups. General numerical eigenvalue algorithms, broader SVD/PCA studies and full curriculum obligations remain open.

## Executable PCA learning path

Continue from [071 general PCA](lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) to the [numerical PCA learner project](projects/08_numerical_pca/README.md). Derive the hand example, read the actual implementation, and reuse the training mean, scales and coordinates on later rows. The observed report (not included in public edition) retains weak-mode disagreements and range/rejection cases; finite numerical checks do not supply a population-confidence or prediction guarantee.

Continue from initialization to [NN09 trainable dense networks](research/neural_networks/09_trainable_deep_dense_networks.md). Derive the stable batch-mean objective and every bank adjoint before using its four hand-sized desktop panels. Attempt the [sixteen transfers](research/neural_networks/deep_training/EXERCISES.md), check [full solutions](research/neural_networks/deep_training/SOLUTIONS.md), then read [the manual numerical code](research/neural_networks/deep_training/README.md) and all five retained training outcomes (not included in public edition). The recorded explorer shows existing curves, snapshots and sealed predictions; it performs no training. The weakest selected seed still has 64 errors out of 512; this one shared synthetic task supplies no general depth or accuracy guarantee.


Continue to [NN10 regularization, dropout and stopping](research/neural_networks/10_regularization_dropout_and_stopping.md). Derive penalties and plain-SGD/Adam distinctions, enumerate the finite mask law, reverse the stored multiplier and trace a designed validation/stopping policy before using its four desktop panels. Attempt [all 24 transfers](research/neural_networks/regularization_mechanisms/EXERCISES.md), check [the full solutions](research/neural_networks/regularization_mechanisms/SOLUTIONS.md), then read [actual code and API limits](research/neural_networks/regularization_mechanisms/README.md). These are mathematical mechanisms and designed traces, not a new training study or performance observation.

Continue to [076 ideal power, inverse and Rayleigh quotient iteration](lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) to derive exact iteration behavior, distinguish nonzero-start and spectral-gap premises, and compare bounded exact-family calculations with project-derived numerical results that remain unavailable. Read the helper and panel code through the textbook links beside the experiment.

## Normalization and complete state

Continue to [NN11 normalization and state](research/neural_networks/11_normalization_and_state.md). Specify the reduction groups, derive both statistic paths and parameter reuse, and distinguish a proposed buffer update from committed inference state before using the four designed panels. Work [ten hand examples](research/neural_networks/normalization_mechanisms/HAND_EXAMPLES.md) and [24 transfers](research/neural_networks/normalization_mechanisms/EXERCISES.md), check [the complete solutions](research/neural_networks/normalization_mechanisms/SOLUTIONS.md), then read [the standalone code bridge](research/neural_networks/normalization_mechanisms/README.md). The actual Transformer model, notebook equations and [postnorm reconstruction notebook](documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb) remain linked sources; normalization calculations alone do not establish training or generalization improvements.

## Complex Householder QR and Schur factorization

Continue to [077 complex Householder QR and Schur factorization](lessons/08_deeper_linear_algebra/077_complex_householder_qr_and_schur_factorization.md) after complex inner products and real QR. Derive conjugated reflectors, two-stage factorization, empty-shape relationships, known Schur blocks and real/complex coordinate changes before using the six desktop explorations. Check the 22 complete lesson solutions and four depth solutions, then follow the actual source and bounded-helper links. These exact fixture families do not supply a general numerical QR or Schur solver.

## Complete dense-training connection

After NN09, NN10 and NN11, follow the [dense-training supplement](research/neural_networks/dense_training_extensions/README.md). Derive the whole forward/reverse/update/continuation path, work twelve examples and 24 solved transfers, then read the actual model/trainer code. Four retained-value views inspect fixed development observations; they do not run a study or demonstrate a task improvement.

## Residual connections and complete reverse paths

Continue to [NN12 residual connections and path sums](research/neural_networks/12_residual_connections_and_path_sums.md). Derive both shortcut and branch adjoints, ordered depth paths and local singular-value bounds before using the four supported hand/saved views. Work [all twelve reconstructions](research/neural_networks/residual_mechanisms/HAND_EXAMPLES.md), attempt [24 transfers](research/neural_networks/residual_mechanisms/EXERCISES.md), then compare [complete solutions](research/neural_networks/residual_mechanisms/SOLUTIONS.md) and [actual standalone code](research/neural_networks/residual_mechanisms/CODE_GUIDE.md). Missing retained records are refused; these finite observations do not establish improved training or a general residual trainer.

## Spatial layers and shared derivatives

Continue to [NN13 convolutions, shared weights and pooling](research/neural_networks/13_convolutions_shared_weights_and_pooling.md). Name every input, kernel and output coordinate before summing shared uses backward. Work [twelve complete calculations](research/neural_networks/convolution_mechanisms/HAND_EXAMPLES.md), attempt [24 transfers](research/neural_networks/convolution_mechanisms/EXERCISES.md), then compare [all solutions](research/neural_networks/convolution_mechanisms/SOLUTIONS.md) and [actual code](research/neural_networks/convolution_mechanisms/README.md). The four hand mechanisms expose declared bounded functions; they supply no trained image model or benchmark result.

## Recorded eigen-iteration outcomes and coordinate angles

Continue from lessons 063, 075 and 076 to [the eigen-iterations project guide](projects/10_eigen_iterations/README.md), then work through [R04](projects/10_eigen_iterations/R04_WORKED_EXAMPLE.md), read [the source versions](projects/10_eigen_iterations/CODE_GUIDE.md), and compare the recorded report (not included in public edition). The original 26 outcomes retain finite caps, residual gates, rank refusals and geometry observations; their original acos accuracy claims are excluded. The separate 13-row coordinate-angle supplement is evidence for its isolated function, while the included corrected full reporter remains source-only and unexecuted. Rounded table displays link the exact retained ledger.

Continue to [078 QR eigenvalue iteration](lessons/08_deeper_linear_algebra/078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md) after complex QR and normal spectral geometry. Derive accumulated similarity, the normal convergence hypotheses, exact Hessenberg structure and perturbative deflation before comparing six closed-family explorations. Work the 24 lesson exercises, four translation practices and four complete depth examples and solutions. Real chapter/helper/panel sources are linked beside the reading; these exact families supply no general numerical eigensolver or recorded study.

Continue from exact QR and floating-point premises to [079 polynomial root residuals, conditioning and Newton methods](lessons/08_deeper_linear_algebra/079_polynomial_root_residuals_conditioning_and_newton_methods.md). Distinguish degree/exceptional inputs, coefficient backward error, root-distance bounds and exact local Newton behavior before comparing eight bounded views. Work the 24 lesson exercises, four translation practices and all four complete depth examples and solutions; follow the real helper/panel/depth source links beside the reading. These declared closed families are not a general root solver, computed basin or numerical root-finding study.

The required desktop Linux networking extension develops the existing [packet-to-application and network-operations roadmap](linux/COURSE_MAP.md): packet paths, sockets and DNS; SSH local, remote and SOCKS forwarding; kernel routing, NAT and nftables; namespaces, bridges and container paths; diagnosis and disposable forwarding/routing labs with complete solutions. This is planned curriculum construction; it adds no delivered lesson or permission to alter the everyday host network.

## Networking browser publication — 2026-10-06

Read the [networking learning path](linux/networking/README.md) from address bits and request/reply routes through sockets, DNS/DHCP/TLS, SSH sessions and forwarding, kernel policy/NAT, virtual networks, tunnel capacity and diagnosis. Its 10 separately numbered units and 7 complete SSH readings retain 166 worked cases and 147 solved exercises, plus the historical 12/24 companion. Twenty-six bounded mechanisms are reused in 36 reading placements; predictions and calculations send no packets or operate a host. Model/control code and all complete readings are linked. The two guest SSH/routing protocols remain future specifications, not observed network labs. Start at [address bits and prefixes](linux/networking/units/01_address_bits_and_prefixes.md).
