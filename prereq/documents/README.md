# Research papers tutorials and recreations

This area develops the requested 30 research papers or articles, each with its own tutorial, code, explanation, and recreation. Six scoped recreations are complete; 24 remain. Mathematics supplies the prerequisites for each entry. The initial request for 100 was revised to 30.

## Delivered documents

| Document | Prerequisites | Recreated target and evidence |
| --- | --- | --- |
| [01 Automatic differentiation](01_automatic_differentiation/README.md), Baydin et al., JMLR 2018 | Calculus through 046, Python foundations, scalar reverse-mode chapter 05 | Tables 2 and 3: seven-node forward/reverse traces, three directions and reverse seeds, independent finite differences, a detected accumulation defect, 29 comparison groups and eight tests |
| [02 Adam](02_adam/README.md), Kingma and Ba, ICLR 2015 / pinned arXiv v9 | Gradient descent, rounding/NumPy semantics, array reverse mode | Algorithm 1: corrected moments and updates, independent Decimal histories, quadratic/XOR demonstrations, 18 tests, 240 comparisons, six controls, four exact resumes |
| [03 Attention Is All You Need](03_transformer/README.md), Vaswani et al., NeurIPS 2017 | Tensor shapes, softmax/chain rules, array derivatives, Adam | Original-style encoder–decoder mechanisms and manual reverse pass; 24 solved exercises, 17 tests, all 395 coordinates in a tiny gradient audit, three fixed-seed held-out reversal runs, exact replay; no WMT/BLEU recreation |
| [04 Learning representations by back-propagating errors](04_backpropagation/README.md), Rumelhart, Hinton and Williams, Nature 1986 | Sigmoid chain rule, summed loss, momentum state, numerical audits | Figure 1 six-bit symmetry task/algorithm with explicit local conventions; 24 solved exercises, 15 tests, five fixed initializations, exact continuations, preserved failures and three textbook panels; no historical seed-level or held-out claim |
| [05 Understanding the difficulty of training deep feedforward neural networks](05_initialization/README.md), Glorot and Bengio, AISTATS 2010 | Second moments/covariance, dense reverse maps, numerical QR and singular-value uncertainty | Initialization-only signal mechanism study: 330 fixed cells, five seeds, manual/reference derivatives, all-outcome retained record and exact replay; 24 reconstruction plus 14 NN transfer solutions, four analytic panels and a lazy retained-record explorer; no benchmark training recreation |
| [06 The perceptron: a probabilistic model for information storage and organization in the brain](06_perceptron/README.md), Rosenblatt, Psychological Review 1958 | Exact rational state, threshold activity, overlapping source sets, finite counts and Python ownership | Alpha active-cell/source-set mechanism with explicit local conventions; eight hand events, 24 complete solutions, actual scalar code, one retained 25-trajectory finite study and four recorded views; no modern mistake-update, original benchmark or population claim |

Read the [tutorial](01_automatic_differentiation/TUTORIAL.md), solve its eighteen [exercises](01_automatic_differentiation/EXERCISES.md), and inspect the [protocol](01_automatic_differentiation/PROTOCOL.md) before the observed report (not included in public edition). This is an actual recreation of the selected published calculations. It does not reproduce the survey's broader benchmarks or complete advanced AD.

## Selecting the documents

“Top” will mean a curated learning selection, not a claim of a universal ranking. Selection must cover mathematical and computational foundations, architectures, data, pretraining, fine tuning, post training, evaluation, and training systems. Priority goes to primary sources that teach a reusable research idea, have enough methodological detail to reconstruct a meaningful experiment, and connect to the full course. Chronological order and dependency order may differ; the learning index will explain both.

## Required contents of every folder

Each selected document will receive a source record with title, authors, date, venue or preprint version, original URL, and verification date. Its tutorial will explain the problem, prerequisites, notation, assumptions, derivation, algorithm, and what the original evidence supports. The code will implement the stated mechanism or experiment, include necessary data instructions, and run with documented dependencies and compute requirements.

Every folder must also contain exercises and worked solutions, an experiment protocol, and a recreation report with actual observed results. The report must distinguish a hand example, a mechanism demonstration, a scaled experiment, and a published scale result. A folder name, a source link, or unexecuted code does not satisfy the recreation requirement.

The final index will link each tutorial to prerequisite mathematics and Python lessons. Sources will be verified before teaching their technical claims. Full source texts will be linked; any locally stored copies must have an appropriate basis for redistribution.

[Full course map](../COURSE_MAP.md) · Construction status (not included in public edition)

The [Adam tutorial](02_adam/TUTORIAL.md), [exercises](02_adam/EXERCISES.md), [solutions](02_adam/SOLUTIONS.md), and observed report (not included in public edition) distinguish the implemented update mechanism from the paper's benchmarks and broader convergence claims.
