# Mathematical foundation assessment

Use this after lessons 001 through 008. Work without the lesson text or a calculator first, then check arithmetic with Python. Write reasoning and units, not just final numbers. The [solutions and remediation guide](01_foundations_solutions.md) should be opened after your attempt.

## Arithmetic and representation

1. Decompose 5083 by place value. Explain the zero's role.
2. Divide 173 records into complete groups of 15. State quotient, remainder, and the number of groups needed if the last can be incomplete.
3. Evaluate `-4 × (3 - 8) - (-2)^2`.
4. Explain why `-5^2` and `(-5)^2` differ.

## Fractions and rates

5. Simplify `54/72`. Calculate `3/8 + 5/12` exactly.
6. You remove one third of a total, then one quarter of what remains. What fraction of the original total remains?
7. Convert 0.0625 to a fraction and percentage. Show the integer numerator before simplifying.
8. Accuracy rises from 48 percent to 60 percent. Give percentage point change and relative increase.
9. One group has 3 correct answers out of 4; another has 45 out of 60. Find the pooled accuracy. Explain why the equal group average happens to match in this case.
10. One run processes 12 records in 2 seconds and another processes 12 records in 10 seconds. Find sustained sequential throughput. Explain why equally averaging their individual throughputs answers a different question.

## Scale and algebra

11. Convert 2.75 minutes into seconds, keeping units in the derivation.
12. A 200 by 300 table stores one two byte value per cell. Compute raw bytes. If both dimensions double, compute the new size. State one omitted memory cost.
13. Write 0.000081 in scientific notation. Simplify `10^5 × 10^(-2)`.
14. Solve `5(x - 1) = 2x + 10` and check by substitution.
15. Solve `7 - 3x < 16`. Explain the comparison reversal.
16. Solve `x^2 = 6x` without losing a zero solution.
17. What is the original domain of `(x - 4)/(x - 4)`? Does simplifying to one change that domain?

## Functions and interpretation

18. Find the slope and intercept of the line through `(0, 5)` and `(4, 13)`. Predict at x equal to two and x equal to twenty. Identify interpolation and extrapolation.
19. Does squaring over all real numbers have an inverse function? Explain using two inputs with the same output.
20. You fit a straight line exactly through two measured times. What additional evidence would you need before trusting it for a much larger workload?

## The gate

Every domain, denominator, sign, and unit question matters. Correct all mistakes, write their causes in your error log, and solve a fresh problem of the same type on a later session. A total score can conceal a prerequisite gap; do not advance with unresolved misconceptions about division by zero, fraction addition, inequality reversal, pooled rates, or model extrapolation.

**Added 2026-12-09.** Keep the error log in `work/prereq/log.md` at the repository root. If the folder does not exist, run `mkdir -p work/prereq` from the repository root, or `mkdir -p ../work/prereq` from the course folder `prereq/`. Then create or open `log.md` there in your text editor. For each mistake, record the question, your original reasoning, its cause, the corrected reasoning, and a fresh example to try in a later session. Pass this gate when every original answer is corrected and explained, and you can solve a fresh example for each missed idea in that later session without the solution text. A percentage score alone is not the gate.

Use the [extra worksheet](../exercises/README.md) for additional practice and the [measurement project](../projects/01_measurement/README.md) to combine these ideas. Passing this gate supports readiness for further algebra. It is not evidence of completing advanced mathematics or AI research training.
