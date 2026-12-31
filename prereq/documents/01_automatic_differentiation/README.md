# 01 Automatic differentiation: a tutorial and scoped trace recreation

This folder recreates two instructional calculations from **Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul, and Jeffrey Mark Siskind, “Automatic Differentiation in Machine Learning: a Survey,” Journal of Machine Learning Research 18(153):1–43, 2018**. The selected target is Tables 2 and 3 on printed pages 10 and 13: forward and reverse differentiation of `ln(x₁)+x₁x₂−sin(x₂)` at (2,5). [JMLR article](https://jmlr.org/papers/v18/17-468.html) · [Primary PDF](https://jmlr.org/papers/volume18/17-468/17-468.pdf)

This is the course's first paper tutorial and scoped recreation. It reconstructs those mathematical traces and checks additional explicitly declared seeds and diagnostics. It does not reproduce the whole survey, a neural-network training result, or its performance benchmarks. A trace calculation is a mechanism demonstration, with a narrower evidential scope than a benchmark or published-scale experiment.

The source is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its selected function and trace structure are adapted with attribution; our explanatory prose, derivations, exercises, code organization, and additional checks are original course work. We retain node labels to make comparison possible, use higher-precision local arithmetic, and add seeded directions, numerical audits, and a deliberately faulty control. The [source record](SOURCE.md) records verification and scope.

## Prerequisites and reading order

Complete [calculus 037–046](../../lessons/05_calculus/037_real_numbers_sequences_and_completeness.md), Python 031–036, and [the scalar autodiff chapter](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md). The tutorial introduces formal dual-number algebra and uses explicit tuple functions; it assumes no classes or operator overloading.

1. Read the [tutorial](TUTORIAL.md) and predict its primal values, tangents, and adjoints by hand.
2. Read the [protocol](PROTOCOL.md), including the fixed seeds, tolerances, and failure conditions.
3. Inspect [recreate.py](recreate.py), run its checks, and compare with the observed report (not included in public edition) and saved record (not included in public edition).
4. Attempt the [eighteen exercises](EXERCISES.md) before consulting their [worked solutions](SOLUTIONS.md).

The paper supplies the selected research example. The tutorial supplies original teaching derivations and extensions. The report supplies actual execution evidence. These three roles should remain distinct when describing what you learned or reproduced.

## Run from the course root

Use the project's existing Python environment. The recreation requires only the standard library; it downloads no dataset, contacts no service, and needs no accelerator. From the directory containing COURSE_MAP.md:

```bash
.venv/bin/python -B documents/01_automatic_differentiation/recreate.py
.venv/bin/python -B documents/01_automatic_differentiation/test_recreate.py
.venv/bin/python -B documents/01_automatic_differentiation/recreate.py --check
```

The first command prints a new JSON record to standard output. It does not replace the saved evidence. The second runs the tests. The final command recomputes the declared experiment and compares it with the adjacent saved record; it distinguishes numerical disagreement from source-hash or runtime changes. Investigate a mismatch before deciding whether a new record is justified. Copying fresh output over the old file merely to obtain a match would erase the evidence you intended to examine.

For a direct mathematical reference, the source-point output is `ln 2+10−sin 5` and its gradient is `(11/2,2−cos 5)`. The source's rounded output and derivative displays are presentation checks, not full-precision equality targets. The analytical expressions and declared tolerances govern the more precise local comparisons.

## What to inspect in the code

| Entry point | Meaning |
|---|---|
| `dual(primal, tangent=0)` | Construct a value/tangent pair. |
| `d_add`, `d_sub`, `d_mul` | Apply forward arithmetic to two pairs. |
| `d_log`, `d_sin` | Apply an elementary function and its local derivative. |
| `forward_trace(point, direction)` | Return named primal/tangent records for the selected scalar function. |
| `reverse_trace(point, seed)` | Return the output, input gradient, node records, and accumulated reverse updates for one output sensitivity. |

The default point is (2,5), the default forward direction is (1,0), and the default reverse seed is one. A direction changes the derivative question while retaining the point. A reverse seed scales output sensitivity while retaining the forward values. Use the code's validation contract for accepted numeric representations and domain failures.

Follow one shared input through both of its uses. Then inspect the faulty overwrite control and explain why its forward value can be correct while its gradient is wrong. Finally, inspect the separate analytical and numerical comparison routes, including where they still share elementary functions or mathematical assumptions.

## Evidence and limits

The [protocol](PROTOCOL.md) specifies the experiment before its numerical execution. The report (not included in public edition) records outcomes; results.json (not included in public edition) preserves the machine-readable values, source hashes, and runtime metadata. [test_recreate.py](test_recreate.py) checks the implementation's stated contracts and selected examples. Consult those files for the current observed test count and numerical discrepancies rather than treating prose here as a second result database.

Passing establishes agreement for the declared fixtures and detection of the deliberately introduced fault. It does not prove every derivative rule for every input, validate arbitrary branch behavior, measure large-model speed, or complete higher-order automatic differentiation. The exercises deliberately include failures that a smooth interior trace cannot settle.

[Tutorial](TUTORIAL.md) · [Document program](../README.md) · [Course map](../../COURSE_MAP.md)
