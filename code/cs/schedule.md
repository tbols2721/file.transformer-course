# Six weeks: algorithm fluency as research evidence

Use [Chapter 53 §53.5](../../tutorial/53_path_to_a_research_lab.md#535-interviews-rehearse-reasoning-under-constraints) for the interview standard and [§53.4](../../tutorial/53_path_to_a_research_lab.md#534-the-portfolio-make-inspection-easy) for presenting inspectable work. This plan covers the [forty drills](drills2/README.md); it is a proposed schedule, not an empirical claim that everyone learns at the same rate.

A new-problem session: restate the contract, sketch a correct baseline and complexity, derive a better invariant/state, implement, test, and explain a limitation. Aim for a focused 45–60-minute attempt; mark unresolved work honestly and finish it before calling the drill complete. Hide solutions during attempts. On the next day and the next week, rederive earlier failures before reading them. Reviews do not count as new drills.

| Week | New drills (IDs) | Chapter items | Evidence and Friday gate |
|---|---|---|---|
| 1 | 01–06 (six) | Divide and conquer, greedy, beam | Explain an exchange argument and a greedy counterexample. Save an FFT timing prediction before measurement. |
| 2 | 07–12 (six) | DP, edit distance, LCS, knapsack, memoization | Derive a fresh recurrence aloud; state base cases and recover a witness. Compare at least one DP with tiny exhaustive enumeration. |
| 3 | 13–18 (six) | Backtracking, sampling, MinHash, Bloom | Separate a deterministic invariant from a probabilistic guarantee. Show one constraint change that invalidates pruning. |
| 4 | 19–24 (six) | Sketches, numerical algorithms, shortest paths | Report approximation direction, numerical error and a shortest-path proof. Rerun the FFT experiment and explain changes without overwriting the first record. |
| 5 | 25–32 (eight) | Connectivity, flow, ranking, strings, selection | Give a residual-network explanation; demonstrate collision verification and a correct top-p crossing rule. Two days may contain two shorter drills; extend the week if needed. |
| 6 | 33–40 (eight) | Packing, concurrency, caches, rate limiting, hashing | Run a mock coding interview and a systems discussion. Produce a concise artifact linking tests, benchmark and an honest limitation. |

The cumulative new-drill totals are 6, 12, 18, 24, 32 and 40, verified by `cs2.py --item schedule`. Each week reserves a mixed-review session: choose one previous failure, one unfamiliar variant and one proof. Do not replace all review time with new problems merely to hit the count.

For a mock interview, ask a partner to select an unseen variant. Use the six-step protocol from CS Part 2 §34. Your observer records whether the contract became explicit before coding, whether the complexity claim named its assumptions, whether the code matched the invariant, and whether tests attacked failure modes. Record assistance received. These are evidence categories, not an invented numerical hiring score.

Your weekly log in `work/day0/cs2/log.md` should contain date, question, prediction, attempts, result, surprise and next action. Link a failing input as well as its repair. A portfolio candidate is the FFT crossover report with raw samples, a correctness tolerance and a hardware limitation; another is the single-flight cache with a forced concurrency test. Neither should be presented as production experience you did not have.

At the end of each week, submit the log and a short explanation using [the critique prompt](../research/critique_prompt.md) and [rubric](../research/rubric.md). Record one disagreement supported by evidence or one accepted correction, then state the next experiment. If a week remains unfinished, carry its tasks forward and shift the date; preserve retrieval sessions. The completion gate is demonstrable reasoning, not elapsed calendar time.
