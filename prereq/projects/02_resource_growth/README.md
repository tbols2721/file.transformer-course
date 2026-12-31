# Resource growth from counts to bounds

This project compares four explicitly defined enumeration rules. Predict how many objects each rule visits, derive the formulas, and verify them with integer arithmetic. It connects the algebra stage to compute planning without pretending that an operation count measures elapsed time.

## Prerequisites and protocol

Complete lessons 015, 019, and 020. Read [analyze.py](analyze.py), whose `counts(n)` function returns a Python dictionary mapping descriptive names to exact integers. The `report` function chooses the displayed inputs. `first_exceeding` increments n until the selected count is strictly greater than a fixed budget; its `while` loop repeats as long as the current count remains at most the budget. It is a transparent search for small teaching inputs, not a fast large-integer capacity solver.

1. For n=0,1,2,4,8,16, predict one visit per item, one per ordered pair including self-pairs, one per distinct unordered pair, and one per subset.
2. Derive n, n², n(n−1)/2, and 2^n from the actual rules. Explain the empty input, including its one empty subset.
3. Find the first n exceeding a budget of 100 visits for each rule. Check the previous input and explain monotonicity.
4. Prove a Θ(n²) bound for the unordered-pair rule with explicit constants. Refute a proposed O(n) bound for n².
5. Run the command and compare every predicted row. Save your own explanation in `learner/resource_growth.md`.

```bash
uv run --offline python projects/02_resource_growth/analyze.py
uv run --offline python tools/check_algebra.py
```

## Interpretation and limits

The code uses only the standard library and requires no dataset, network, or GPU. It computes counts rather than enumerating exponential collections. A single visit is the declared unit, so the output cannot by itself estimate seconds, bytes, accelerator throughput, or the cost of printing every member of every subset. Python's integer arithmetic is exact here, while the time and storage for very large integers still grow.

The source deliberately prioritizes clarity over a fast threshold algorithm: it computes all four counts in each search iteration. That implementation work differs from the modeled counts. Derive a faster threshold method using integer square roots or bit lengths as an extension, retaining boundary checks; do not confuse that extension with the behavior being modeled.

## Exercises and worked answers

For n=8, the four counts are 8,64,28,256. Doubling to 16 doubles the linear count, quadruples ordered pairs, changes unordered pairs to 120, and raises subsets to 65,536. The unordered-pair ratio is 120/28=30/7, not exactly four because of the lower-order term. Its limiting scaling remains quadratic.

With budget 100, the first exceeding n values should be 101,11,15,7. Their preceding counts are 100,100,91,64; the first exceeding counts are 101,121,105,128. Equality remains within budget, so using `>=` in the wrong place would change answers at exact boundaries.

The worked report (not included in public edition) records the actual run and the argument's scope. A successful checker establishes its enumerated cases and boundary tests; it is not proof of a model's suitability for a real training workload.

[Algebra assessment](../../assessments/02_algebra_core.md) · [Course map](../../COURSE_MAP.md)
