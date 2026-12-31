# Primary references and source use

The course's explanations, small examples, exercises, and synthetic datasets are authored for this tutorial. The references below verify language behavior and unit conventions and provide further reading. They do not replace the self contained lessons. No full paper or textbook has been copied into this folder.

## Sources checked for the foundation

These sources were checked on 2026 October 03. Initial arithmetic references target the 3.12 documentation used during the first checks; the language guide uses 3.14 references for the selected course environment. All delivered examples were subsequently checked on Python 3.14.8. The relevant evidence is both the source and the actual behavior. See the environment record (not included in public edition) for the version choice.

| Primary reference | What it supports |
| --- | --- |
| [Python interactive introduction](https://docs.python.org/3.12/tutorial/introduction.html) | Interpreter prompts, arithmetic operators, integer division and remainder |
| [Python expressions and precedence](https://docs.python.org/3.12/reference/expressions.html) | Grouping, powers, comparisons, and precedence |
| [Python fractions](https://docs.python.org/3.12/library/fractions.html) | Exact fraction construction and the distinction between decimal text and stored floats |
| [Python mathematical functions](https://docs.python.org/3.12/library/math.html) | Square root behavior |
| [Python CSV module](https://docs.python.org/3.12/library/csv.html) | Reading the measurement project's CSV fields |
| [Python argparse module](https://docs.python.org/3.12/library/argparse.html) | The project's optional input path and command line error handling |
| [NIST binary prefixes](https://physics.nist.gov/cuu/Units/binary.html) | Bytes, decimal prefixes, and binary prefixes |
| [Python 3.14 assignments](https://docs.python.org/3.14/reference/simple_stmts.html#assignment-statements) | Name binding and evaluating the right hand side |
| [Python 3.14 data model](https://docs.python.org/3.14/reference/datamodel.html) | Objects, identity, types, and mutability |
| [Python 3.14 truth value testing](https://docs.python.org/3.14/library/stdtypes.html#truth-value-testing) | Boolean interpretation of values |
| [Python 3.14 function definitions](https://docs.python.org/3.14/reference/compound_stmts.html#function-definitions) | Definitions, parameters, calls, and return behavior |
| [uv project execution](https://docs.astral.sh/uv/concepts/projects/run/) | Running commands through the project environment |
| [uv Python selection](https://docs.astral.sh/uv/concepts/python-versions/) | Version requests and interpreter discovery |

## Research document policy

The [documents area](../documents/README.md) will contain 30 curated primary papers or articles. Selection, source verification, original tutorials, mathematical prerequisites, code, and recreation evidence are required for every entry. A secondary blog may aid understanding but cannot stand in for the original method or establish a paper's reported result.

Published results and local results must remain separate. Each recreation will state its dataset, scale, dependencies, compute, seed handling, tested claim, and limitations. A small mechanistic demonstration will never be labeled a reproduction of an unrun large scale benchmark.

## Algebra and neural-network continuation

On 2026 October 04, the Python 3.14 math, fractions, control-flow, built-in types, and itertools references were checked for the functions used by the new material. All embedded examples were also executed in CPython 3.14.8. The explanations, proofs, synthetic data, and exercises remain original course material.

| Primary reference | Scope |
| --- | --- |
| [Python 3.14 math](https://docs.python.org/3.14/library/math.html) | Logs, trig, tolerances, distance, and counting APIs |
| [Python 3.14 control flow](https://docs.python.org/3.14/tutorial/controlflow.html) | Loop and range semantics |
| [Python 3.14 types](https://docs.python.org/3.14/library/stdtypes.html) | Sets, complex components, and numeric behavior |
| [Python 3.14 itertools](https://docs.python.org/3.14/library/itertools.html) | Enumeration of position-based combinations |
| [Python 3.14 complex math](https://docs.python.org/3.14/library/cmath.html) | Principal complex square-root reference; direct web retrieval timed out, search indexing and local execution confirmed the example |
| [Stanford CS231n training notes](https://cs231n.github.io/neural-networks-3/) | Practical gradient-check limitations and training diagnostics; original course notes |
| [Glorot and Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html) | Primary paper for later initialization study; the present lab does not claim a reproduction of its experiments |

The neural-network laboratory is an authored mechanism demonstration, not counted toward the 30 required document recreations. Its [report](../research/neural_networks/EXPERIMENT_REPORT.md) contains actual observed results and the untested claims. Later paper tutorials still require verified primary sources, derivations, code, exercises, and scoped recreation evidence.

## Linear algebra and Python foundations

Checked on 2026 October 04. The linear algebra derivations and synthetic examples are authored here. NumPy documentation establishes the array conventions used for later comparison; the exact linear-algebra lessons did not execute NumPy. The later 064 lesson and batched-network lab now do.

| Primary reference | Scope |
| --- | --- |
| [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) | Matching axes from the right and singleton expansion |
| [NumPy singular value decomposition](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) | Singular-value counts and full/reduced factor shapes |
| [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) | Later numerical least-squares API; the current project instead uses exact Fractions |
| [Python 3.14 CSV](https://docs.python.org/3.14/library/csv.html) | Logical records, quoting, field-count behavior, and newline handling |
| [Python 3.14 JSON](https://docs.python.org/3.14/library/json.html#standard-compliance-and-interoperability) | Duplicate names, nonfinite values, reader hooks, and serialization limits |
| [Python 3.14 pathlib](https://docs.python.org/3.14/library/pathlib.html#pathlib.Path.open) | Path objects and explicit file-opening modes |
| [Python 3.14 unittest](https://docs.python.org/3.14/library/unittest.html) | Test cases, testsRun, failures/errors, and result interpretation |

The exact-computation report (not included in public edition) states what was run. General determinant theory, numerical PCA, and stable numerical decompositions remain explicit obligations; citing an API does not discharge those mathematical requirements. Lesson 028 derives truncated-SVD optimality using finite projections and the spectral theorem; [lesson 047](../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) supplies the latter's existence proof after the analysis prerequisites.

## Calculus and scalar automatic differentiation

The calculus lessons construct their arguments from explicitly stated real completeness, finite-dimensional algebra, limits, and proved derivative rules. Their original examples distinguish finite computations from universal proofs. The scalar autodiff lab contains an authored implementation, a separate forward expression, and observed comparisons; it is not counted among the thirty required document recreations.

Checked on 2026 October 04: [Baydin, Pearlmutter, Radul, and Siskind, Automatic Differentiation in Machine Learning: a Survey (JMLR, 2018)](https://jmlr.org/papers/v18/17-468.html), including its linked paper. It supplies primary literature context for the distinction among numerical, symbolic, and automatic differentiation and for forward/reverse accumulation. Its Tables 2 and 3 are now the target of [document 01](../documents/01_automatic_differentiation/README.md): a verified scoped recreation with original tutorial, eighteen worked exercises, forward pairs, reverse trace, protocol, tests, and recorded results. This recreates the published instructional calculations, not the whole survey or its benchmarks. The earlier local autodiff report (not included in public edition) separately records the authored network-training experiment. Lessons 048–058 add original derivations of optimization guarantees, explicitly parametrized constraints, scalar ODE/Euler reasoning, probability laws, expectations, covariance, and scoped concentration and sampling results. The [exact probability project](../projects/04_probability/README.md) uses authored finite models and rational arithmetic, with no imported dataset or paper-recreation claim. Assumptions and deferred generalizations are stated in the lessons: in particular, general density-measure construction and integration theorems remain open, and the Hoeffding/strong-law derivations use finite-valued bounded variables.

## Iteration objects and array semantics

Checked on 2026 October 04: the Python 3.14 [iterator protocol](https://docs.python.org/3.14/library/stdtypes.html#iterator-types), [built-in operations](https://docs.python.org/3.14/library/functions.html), [yield semantics](https://docs.python.org/3.14/reference/expressions.html#yield-expressions), [class tutorial](https://docs.python.org/3.14/tutorial/classes.html), and [data model](https://docs.python.org/3.14/reference/datamodel.html) support the language contracts taught in 059–060. [PEP 618](https://peps.python.org/pep-0618/) supplies the strict-zip design context. The batching and count-vector examples, their invariants, and their exercises are authored for this course.

Array lessons 061–062 derive finite coordinate and adjoint rules from the earlier algebra and calculus. The [exact array project](../projects/05_array_algebra/README.md) executes an authored rational reference, with observed results (not included in public edition). NumPy's official [copies and views](https://numpy.org/doc/2.5/user/basics.copies.html), [indexing](https://numpy.org/doc/2.5/user/basics.indexing.html), [broadcasting](https://numpy.org/doc/2.5/user/basics.broadcasting.html), and [reshape](https://numpy.org/doc/2.5/reference/generated/numpy.reshape.html) documentation identifies separate library contracts. A custom exact reference does not establish those library behaviors.

The [NumPy release list](https://numpy.org/news/) and [2.5.3 package metadata](https://pypi.org/pypi/numpy/2.5.3/json) were initially inspected as dependency sources. The earlier package check failed; continuation now verifies NumPy 2.5.3 installed in the existing locked course environment. The observed NumPy report (not included in public edition) records executed comparisons, controls, training, source hashes, and replay. Lesson 064 cites the versioned primary API pages supporting each taught library contract. No library speed benchmark or paper recreation is claimed for these authored array projects.
