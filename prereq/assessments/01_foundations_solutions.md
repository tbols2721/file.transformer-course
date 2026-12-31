# Foundation assessment solutions and remediation

Read this after completing the [assessment](01_foundations.md). Compare each step with your own work. A corrected result without an explanation should go back into your review questions.

1. `5083 = 5 × 1000 + 0 × 100 + 8 × 10 + 3`. The zero marks an empty hundreds place. Removing it gives a different number. Review lesson 002 for place value.
2. `173 = 15 × 11 + 8`, so eleven complete groups and remainder eight. Twelve groups are needed to hold all records if the last is incomplete. Review lesson 002 for quotient and remainder.
3. `3 - 8 = -5`; `-4 × (-5) = 20`; `(-2)^2 = 4`. The result is sixteen. Review lesson 003 for signs and grouping.
4. `-5^2` is the negative of twenty five, while `(-5)^2` multiplies negative five by negative five and gives positive twenty five. Review lessons 003 and 006.
5. Divide 54 and 72 by eighteen to get `3/4`. For the sum, denominator 24 gives `9/24 + 10/24 = 19/24`. Review lesson 004 for equivalent parts.
6. Two thirds remains after the first removal. Keeping three quarters of that gives `(2/3) × (3/4) = 1/2`. Review lessons 004 and 005 for changing bases.
7. `0.0625 = 625/10000 = 1/16`, and the percentage is 6.25 percent. Review lesson 005 for decimal places and percent.
8. Change is twelve percentage points. Relative increase is `(0.60 - 0.48)/0.48 = 0.12/0.48 = 1/4`, or 25 percent. Review lesson 005 for the baseline denominator.
9. Pooled accuracy is `48/64 = 3/4 = 75%`. Both group rates are already 75 percent, so either weighting preserves that shared rate. Equal and pooled rates do not generally agree for different group rates. Review lesson 005.
10. Total throughput is `24 records / 12 seconds = 2 records/s`. Individual rates are 6 and 1.2 records/s, whose equal mean is 3.6 records/s. That gives each run equal weight, while sequential sustained throughput reflects total work and total elapsed time. Review lesson 005.
11. `2.75 min × (60 s/min) = 165 s`. The minute units cancel. Review lesson 005.
12. There are 60,000 cells; at two bytes each they require 120,000 bytes. Doubling both dimensions gives four times as many cells and 480,000 raw bytes. Metadata, temporary arrays, or other model state could add costs. Review lesson 006.
13. `0.000081 = 8.1 × 10^(-5)`. The product is `10^(5-2) = 10^3 = 1000`. Review lesson 006.
14. Expand to `5x - 5 = 2x + 10`, then `3x = 15`, so `x = 5`. Both original sides equal twenty. Review lesson 007.
15. Subtract seven to get `-3x < 9`. Divide by negative three and reverse order: `x > -3`. The boundary is excluded. Review lesson 007.

**Added 2026-12-09.** For question 15, negating reflects the number line across zero and reverses left-to-right order. Dividing by negative three combines this reflection with a positive rescaling. You can also avoid negative division: add `3x` and subtract `9` on both sides of `-3x < 9` to get `-9 < 3x`; divide by positive three to get `-3 < x`, the same as `x > -3`. Check the original: at `x = 0`, `7 < 16` is true; at `x = -3`, `16 < 16` is false; at `x = -4`, `19 < 16` is false.

16. `x^2 - 6x = x(x - 6) = 0`, so x is zero or six. Dividing by x without a zero case would lose zero. Review lesson 007.
17. Domain is all real x except four. The simplified expression represents the same original function only if this exclusion remains. Review lesson 007.
18. Slope is `(13 - 5)/(4 - 0) = 2`, and intercept is five. The rule is `y = 2x + 5`. At two it predicts nine, an interpolation; at twenty it predicts forty five, an extrapolation. Review lesson 008.
19. No. Positive three and negative three both produce nine, so the output does not determine one original input. Restricting the input domain to nonnegative reals would permit the square root inverse. Review lesson 008.
20. Measure more workload sizes, repeat timings under controlled conditions, inspect deviations, and test whether overhead or per record cost changes. A held out large workload would directly test the extrapolation. A straight line is an assumption whose credibility depends on observations. Review lesson 008.

After correction, choose new numbers and solve at least one new example for every mistaken idea. Returning to the same memorized answer is weaker evidence than transferring the method.
