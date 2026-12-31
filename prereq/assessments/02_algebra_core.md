# Algebra geometry and reasoning assessment

Complete lessons 009–020 before attempting this assessment. Use paper first. For each answer, state the domain, explain your reasoning aloud, and translate at least one step into Python. Use code only afterward to check a prediction. This is an assessment of the delivered algebra stage, not of later linear algebra, calculus, or research competence.

## Problems

1. Express the domain of `(x+1)/(x²−4)` as exclusions and intervals over the reals. Negate “every allowed x produces a positive output.”
2. Prove directly that the sum of two odd integers is even. Refute “the product of two irrational real numbers is always irrational.”
3. Prove by induction `Σ_{k=1}^n 2k=n(n+1)` for every positive integer n.
4. Factor `3x²+11x+6`, then expand to verify. Solve it equal to zero. Explain what changes when the expression is divided by x+3.
5. Solve `3x+2y=12`, `x−y=−1`. Then classify `3x+2y=12`, `6x+4y=25`.
6. Complete the square in `2t²−12t+23`. Give its minimum and minimizer over all reals and over t≥5.
7. Solve `log_2(x−1)+log_2(x+1)=3`, preserving the original domains.
8. A count starts at 30 and triples each integer step. Find the first step at which it reaches at least 2000 and check both neighboring steps.
9. Derive the sum of the first n terms starting with five and multiplying by three. Evaluate it for n=4. State how a ratio-one sequence must be handled separately.
10. For `u_0=0`, `u_(n+1)=u_n/3+2`, find the fixed point and u_3. Explain whether the sequence reaches the fixed point in a finite number of exact updates.
11. Find distance and midpoint between (−3,−1) and (5,5). Give a circle centered at the first point and passing through the second.
12. Solve `sin θ=−1/2` on `[0,2π)` and then over all real θ. Explain why a principal inverse value is insufficient.
13. Compute `(1+3i)/(2−i)`, and find all roots of `z²−4z+13=0`.
14. Count unordered three-element subsets of seven records and ordered selections of three distinct records. Count all subsets and nonempty proper subsets separately.
15. Give a directed dependency graph with two different valid topological orders. Explain why adding a directed cycle prevents any such order.
16. Give constants establishing `2n²+5n+4=Θ(n²)` for n≥1. Explain what this does and does not predict about execution time.
17. Trace four loop iterations starting `term=2,total=0`, with `total = total + term` followed by `term = 3 * term`. State both final values and interpret them mathematically.
18. Explain these distinctions in complete sentences: example versus proof; minimum versus minimizer; sum of squares versus square of a sum; assignment versus comparison; operation count versus benchmark.

## Advancement gate

Check with the [worked solutions](02_algebra_core_solutions.md) only after your attempt. Correct answers without domain and reasoning count as unfinished. Repair every error, then solve a changed version without looking. Before advancing, you should be able to derive a new formula, recognize an invalid cancellation, produce a valid counterexample, and explain an unfamiliar loop's index bounds.

For problems 1–3 revisit 009–010; 4–6 revisit 011–013; 7–10 revisit 014–015; 11–13 revisit 016–018; 14–16 revisit 019–020. Problem 17 checks the mathematics-to-code bridge; problem 18 checks semantics across the stage. Complete the [resource growth project](../projects/02_resource_growth/README.md) for applied evidence. The optional [neural-network research entry](../research/neural_networks/README.md) starts with familiar affine calculations, while its later chapters name the additional prerequisites they teach or require.

[Course map](../COURSE_MAP.md)
