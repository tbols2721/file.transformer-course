# CS Part 2: forty medium/hard drills

All prompts are original course exercises. Difficulty labels are editorial. Read the prompt, write a fresh implementation, then consult the answer. Inputs outside a stated contract need not be accepted unless the prompt requests validation. M = medium; H = hard.

Run from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/cs/drills2/test_drills2.py -q -p no:cacheprovider
```

Each `test_NN` in [test_drills2.py](test_drills2.py) exercises the matching answer in [solutions.py](solutions.py). For a personal attempt, temporarily redirect that test’s function import in your own copy. The supplied tests include examples, boundary cases, and independent oracles; they are not universal proofs.

## Index

- [01. Count strict inversions (M)](#drill-01)

- [02. Merge sorted shards (M)](#drill-02)

- [03. Bounded-block convolution (H)](#drill-03)

- [04. Weighted scheduling (M)](#drill-04)

- [05. Construct a prefix code (M)](#drill-05)

- [06. Forbidden-substring beam (M)](#drill-06)

- [07. Recover an edit alignment (M)](#drill-07)

- [08. Return an LCS witness (M)](#drill-08)

- [09. Return selected item IDs (M)](#drill-09)

- [10. Minimum palindrome cuts (M)](#drill-10)

- [11. Recover a dictionary segmentation (M)](#drill-11)

- [12. Count unordered coin combinations (M)](#drill-12)

- [13. Enumerate N-queens (H)](#drill-13)

- [14. Grid word search (M)](#drill-14)

- [15. Weighted sampling without replacement (H)](#drill-15)

- [16. Build comparable signatures (M)](#drill-16)

- [17. Generate band candidates (M)](#drill-17)

- [18. Safe counted deletion (H)](#drill-18)

- [19. Count-Min frequency sketch (M)](#drill-19)

- [20. Exact greater-than-one-third hitters (M)](#drill-20)

- [21. Compensated float32 dot (M)](#drill-21)

- [22. Power iteration from sparse triples (M)](#drill-22)

- [23. Matrix powers by squaring (M)](#drill-23)

- [24. A* on a blocked grid (M)](#drill-24)

- [25. Connectivity after deletions (H)](#drill-25)

- [26. Maximum flow with residual reversal (H)](#drill-26)

- [27. PageRank with dangling nodes (M)](#drill-27)

- [28. Verified multi-pattern search (M)](#drill-28)

- [29. Longest repeated substring (H)](#drill-29)

- [30. Apply learned merges in order (M)](#drill-30)

- [31. Worst-case linear selection (H)](#drill-31)

- [32. Deterministic nucleus draw (M)](#drill-32)

- [33. Pack an odd count of int4 values (M)](#drill-33)

- [34. Bounded producer/consumer pipeline (H)](#drill-34)

- [35. Coalesce concurrent cache misses (H)](#drill-35)

- [36. LRU with a byte budget (M)](#drill-36)

- [37. Exact sliding-window limiter (M)](#drill-37)

- [38. Stable virtual-node hashing (M)](#drill-38)

- [39. Sliding medians with honest costs (H)](#drill-39)

- [40. Shortest superstring by subset DP (H)](#drill-40)


<a id="drill-01"></a>
## 01. Count strict inversions — M

**Contract.** Accept a sequence; count pairs i<j with a[i]>a[j], preserving the caller input. Equal values are not inversions.

**Example.** [3,1,2] → 2. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d01_inversions`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d01_inversions` in [solutions.py](solutions.py); it is an answer, not a stub.

Use merge sort. When the right head wins, it is smaller than every remaining left element, so add the remaining left length. Recursive counts cover pairs within halves; the merge covers cross pairs exactly once.

**Complexity.** O(n log n) time, O(n) peak auxiliary space.

**Validation.** Run `test_drills2.py::test_01`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-02"></a>
## 02. Merge sorted shards — M

**Contract.** Return the sorted multiset union of sorted sequences, including empty runs. Preserve duplicates.

**Example.** [[],[1,4],[1,2,5]] → [1,1,2,4,5]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d02_merge_runs`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d02_merge_runs` in [solutions.py](solutions.py); it is an answer, not a stub.

Keep each nonempty run head in a heap tagged by run and position. The minimum unseen element must be a head. Emitting it and advancing only its run preserves the invariant.

**Complexity.** O(N log(k+1)) time and O(k) heap space, excluding output.

**Validation.** Run `test_drills2.py::test_02`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-03"></a>
## 03. Bounded-block convolution — H

**Contract.** Compute full linear convolution of real arrays using overlap-add and a positive block size. Empty operands return an empty array.

**Example.** [1,2] * [3,4] → [3,10,8]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d03_block_convolution`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d03_block_convolution` in [solutions.py](solutions.py); it is an answer, not a stub.

Convolution distributes over the sum of shifted input blocks. Convolve each block with the whole kernel and add its output at the block offset; overlapping tails must be added, never overwritten.

**Complexity.** For block B and kernel K, O(ceil(N/B) L log L), L the FFT padded length at least B+K-1; output plus O(L) workspace.

**Validation.** Run `test_drills2.py::test_03`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-04"></a>
## 04. Weighted scheduling — M

**Contract.** Given positive-duration half-open (start,end,value) jobs, return maximum total value of compatible jobs; choosing none is permitted.

**Example.** [(0,3,9),(0,1,2),(1,2,3),(3,4,5)] → 14. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d04_weighted_intervals`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d04_weighted_intervals` in [solutions.py](solutions.py); it is an answer, not a stub.

Sort by finish time. Binary-search the count of earlier jobs finishing by the current start. Either skip this job or add its value to the optimum over that compatible prefix. These cases partition all solutions.

**Complexity.** O(n log n) time, O(n) space.

**Validation.** Run `test_drills2.py::test_04`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-05"></a>
## 05. Construct a prefix code — M

**Contract.** Map distinct string symbols with nonnegative weights to binary codewords. Empty input returns {}; a singleton gets code 0.

**Example.** weights 5,2,1,1 → weighted length 15. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d05_huffman_codes`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d05_huffman_codes` in [solutions.py](solutions.py); it is an answer, not a stub.

The heap builds the contracted tree from least weights. Traverse left/right edges appending bits. Leaves cannot prefix one another because no leaf has descendants. The exchange proof in §4 establishes weighted-length optimality for multiple symbols.

**Complexity.** O(n log n + total code length) time; tree O(n), plus returned strings.

**Validation.** Run `test_drills2.py::test_05`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-06"></a>
## 06. Forbidden-substring beam — M

**Contract.** Expand a finite prefix transition tree to fixed depth, retaining width B>0. Reject any prefix containing a forbidden substring before selecting the next beam. Return probability/string pairs.

**Example.** Forbid a in root choices a:.6,b:.4 with deterministic x children → bx:.4. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d06_constrained_beam`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d06_constrained_beam` in [solutions.py](solutions.py); it is an answer, not a stub.

Filter before truncation; otherwise forbidden candidates can consume all beam slots. Every descendant of a substring-violating prefix still violates the constraint, so this pruning is sound. Beam truncation remains heuristic.

**Complexity.** O(TBV log(BV)) score-selection work plus string/filter costs.

**Validation.** Run `test_drills2.py::test_06`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-07"></a>
## 07. Recover an edit alignment — M

**Contract.** Return (=,old,new), (S,old,new), (D,old,empty), or (I,empty,new) operations converting source to target with minimum unit edit cost.

**Example.** cat → cut has one substitution. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d07_edit_script`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d07_edit_script` in [solutions.py](solutions.py); it is an answer, not a stub.

Build the distance table and walk backward along an edge realizing its recurrence. Each edge reduces a prefix index. Reversing the recorded operations yields an executable alignment whose cost equals the optimal terminal cell.

**Complexity.** O(mn) time and space.

**Validation.** Run `test_drills2.py::test_07`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-08"></a>
## 08. Return an LCS witness — M

**Contract.** Return any longest common subsequence string, including empty output when appropriate.

**Example.** abc, ac → ac. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d08_lcs`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d08_lcs` in [solutions.py](solutions.py); it is an answer, not a stub.

Trace matching last characters diagonally; otherwise follow a predecessor with equal optimal length. The maintained table value is the remaining recoverable witness length.

**Complexity.** O(mn) time and space.

**Validation.** Run `test_drills2.py::test_08`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-09"></a>
## 09. Return selected item IDs — M

**Contract.** For positive integer weights and integer capacity, return maximum value and a tuple of distinct selected indices; negative values may be skipped.

**Example.** [(2,3),(3,4),(4,5)], C=5 → value 7, IDs 0 and 1. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d09_knapsack_witness`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d09_knapsack_witness` in [solutions.py](solutions.py); it is an answer, not a stub.

Memoize item index and remaining capacity. Store the witness with each optimum. Advancing the index in both branches prevents reuse; compare take/skip values. Tuple-copy overhead is explicit in this pedagogical answer.

**Complexity.** O(nC) states; up to O(n²C) time/storage including copied witnesses, rather than claiming value-only bounds.

**Validation.** Run `test_drills2.py::test_09`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-10"></a>
## 10. Minimum palindrome cuts — M

**Contract.** Partition a string into palindromic substrings using the fewest cuts. Empty text needs zero cuts.

**Example.** aab → 1. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d10_palindrome_cuts`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d10_palindrome_cuts` in [solutions.py](solutions.py); it is an answer, not a stub.

Compute whether each interval is a palindrome from its interior. For every palindrome ending at j, append it to an optimal partition of the preceding prefix. Base -1 makes a whole-prefix palindrome require zero cuts.

**Complexity.** O(n²) time and space.

**Validation.** Run `test_drills2.py::test_10`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-11"></a>
## 11. Recover a dictionary segmentation — M

**Contract.** Return a list of nonempty dictionary words concatenating to the input, or None. Empty input returns [].

**Example.** abc with {a,bc} → [a,bc]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d11_word_break`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d11_word_break` in [solutions.py](solutions.py); it is an answer, not a stub.

Mark reachable prefix endpoints and store a predecessor boundary. Every accepted last word extends a reachable prefix; conversely any segmentation provides such a last boundary.

**Complexity.** O(n²) boundary pairs, up to O(n³) character work with Python slicing; O(n) predecessor storage.

**Validation.** Run `test_drills2.py::test_11`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-12"></a>
## 12. Count unordered coin combinations — M

**Contract.** Positive denominations may repeat in the input but are deduplicated. Count multisets making a nonnegative amount; unlimited use is allowed.

**Example.** [1,2,5], amount 5 → 4. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d12_coin_combinations`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d12_coin_combinations` in [solutions.py](solutions.py); it is an answer, not a stub.

Process denominations outside the increasing-amount loop. A combination has a largest denomination processed so far and is counted once; reversing loop nesting would count ordered sequences.

**Complexity.** O(CA) arithmetic operations and O(A) entries; integer bit costs grow with counts.

**Validation.** Run `test_drills2.py::test_12`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-13"></a>
## 13. Enumerate N-queens — H

**Contract.** Return tuples of column indices, one per row, with no shared column or diagonal. n=0 has one empty placement.

**Example.** n=4 → two placements. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d13_queens`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d13_queens` in [solutions.py](solutions.py); it is an answer, not a stub.

At each row track occupied columns and the two diagonal identifiers row-column and row+column. Only legal extensions recurse. Every valid board has a unique row-by-row decision path, establishing completeness.

**Complexity.** Exponential search; output itself may be large. Set copying adds O(n) per visited node; O(n²) peak copied path state plus output.

**Validation.** Run `test_drills2.py::test_13`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-14"></a>
## 14. Grid word search — M

**Contract.** In a rectangular character grid, find whether a word has an orthogonally adjacent path with no cell reused. Empty word succeeds.

**Example.** grid [ab,cd], word abd → True. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d14_word_search`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d14_word_search` in [solutions.py](solutions.py); it is an answer, not a stub.

DFS tracks both next character and visited cells. Bounds, character match and nonreuse checks establish soundness; enumerating every start and direction establishes completeness.

**Complexity.** O(RC·4^L·L) conservative time including copied visited sets, O(L²) copied-path space.

**Validation.** Run `test_drills2.py::test_14`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-15"></a>
## 15. Weighted sampling without replacement — H

**Contract.** For positive weights, return k distinct indices in exponential-race order using a seed. This defines successive size-biased sampling, not inclusion probability exactly proportional to k times each weight.

**Example.** Same weights and seed → same distinct sample. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d15_weighted_sample`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d15_weighted_sample` in [solutions.py](solutions.py); it is an answer, not a stub.

Draw exponential arrival E_i=-log(1-U_i)/w_i and select smallest times. For the first arrival, integration of w_i exp(-sum(w)t) gives probability w_i/sum(w). Exponential memorylessness gives successive proportional selection among survivors.

**Complexity.** O(n log n) time, O(n) storage; a size-k heap can reduce selection storage.

**Validation.** Run `test_drills2.py::test_15`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-16"></a>
## 16. Build comparable signatures — M

**Contract.** Given a nonempty set and shared rank dictionaries representing permutations, return its minimum rank in each permutation.

**Example.** {1,2}, ranks {1:0,2:1,3:2} → minimum 0. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d16_minhash`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d16_minhash` in [solutions.py](solutions.py); it is an answer, not a stub.

Taking the same ranked minimum definition on every set makes equality meaningful. Different rankings between documents invalidate the collision interpretation. The chapter proves the shared-permutation probability.

**Complexity.** O(s|A|) time, O(s) output for s rankings.

**Validation.** Run `test_drills2.py::test_16`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-17"></a>
## 17. Generate band candidates — M

**Contract.** Given equal-length signatures and a positive rows-per-band dividing their length, return unique sorted document-index pairs matching in at least one band.

**Example.** [(1,2,3,4),(1,2,8,9),(0,0,3,4)], r=2 → [(0,1),(0,2)]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d17_lsh`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d17_lsh` in [solutions.py](solutions.py); it is an answer, not a stub.

Bucket by both band position and band contents. Emit pairs with existing bucket members, deduplicating across bands. Position belongs in the key so different bands do not spuriously match.

**Complexity.** O(ns + candidate emissions + sorting output) expected hashing work; worst-case pair output is quadratic.

**Validation.** Run `test_drills2.py::test_17`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-18"></a>
## 18. Safe counted deletion — H

**Contract.** Support multiset insertion and deletion with counting Bloom cells. Reject deletion of absent keys using an exact side ledger; collisions must never cause false negatives for retained keys.

**Example.** Insert a twice and b, remove a twice → b still present. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `D18CountingBloom`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `D18CountingBloom` in [solutions.py](solutions.py); it is an answer, not a stub.

Increment all hash draws, including duplicate locations, and decrement the identical draws only for known occurrences. Each cell counts remaining contributions exactly. The ledger deliberately sacrifices sublinear identity storage to enforce the deletion contract.

**Complexity.** O(k) per operation plus hashing; O(m+D) storage including exact distinct-key ledger.

**Validation.** Run `test_drills2.py::test_18`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-19"></a>
## 19. Count-Min frequency sketch — M

**Contract.** Support nonnegative integer increments and approximate queries with a fixed stable hash per row. No deletion.

**Example.** Query an inserted key must not undercount its true frequency. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `D19CountMin`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `D19CountMin` in [solutions.py](solutions.py); it is an answer, not a stub.

Each row cell accumulates the key plus colliding nonnegative contributions, so each is an upper bound. Taking their minimum remains an upper bound. This answer claims no probabilistic epsilon guarantee for the chosen digest family.

**Complexity.** O(depth) per update/query, O(width·depth) storage.

**Validation.** Run `test_drills2.py::test_19`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-20"></a>
## 20. Exact greater-than-one-third hitters — M

**Contract.** Return sorted keys whose frequency is strictly greater than n/3. Input values are orderable.

**Example.** [a,a,a,b,b,c] → [a]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d20_thirds`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d20_thirds` in [solutions.py](solutions.py); it is an answer, not a stub.

Misra–Gries with two counters guarantees candidate recall. A second pass counts candidates exactly, removing false candidates. At most two candidates keep verification linear.

**Complexity.** O(n) expected time, O(1) candidate state excluding input/output.

**Validation.** Run `test_drills2.py::test_20`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-21"></a>
## 21. Compensated float32 dot — M

**Contract.** Multiply corresponding values in float32, then Kahan-sum those rounded products in float32. Reject different lengths.

**Example.** [1e8,1,…,1] dot all ones, eight ones → 100000008. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d21_compensated_dot`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d21_compensated_dot` in [solutions.py](solutions.py); it is an answer, not a stub.

Separate product rounding from reduction rounding. Kahan compensates losses during accumulation; it cannot undo errors in the already-rounded products. State this distinction in your answer.

**Complexity.** O(n) time; this vectorized product implementation uses O(n) temporary storage.

**Validation.** Run `test_drills2.py::test_21`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-22"></a>
## 22. Power iteration from sparse triples — M

**Contract.** Interpret (row,column,value) triples additively, apply a square n-dimensional matrix repeatedly, and normalize. Reject zero initial vector or zero product.

**Example.** diag(2,1), start [1,1], two steps → direction [4,1]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d22_sparse_power`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d22_sparse_power` in [solutions.py](solutions.py); it is an answer, not a stub.

Scatter each triple contribution into a zero output vector. This is exactly the sparse matrix-vector product, including duplicate entries. Normalization preserves direction; convergence needs the chapter assumptions.

**Complexity.** O(t(n+E)) time, O(n) workspace excluding triples.

**Validation.** Run `test_drills2.py::test_22`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-23"></a>
## 23. Matrix powers by squaring — M

**Contract.** Return a square integer matrix to a nonnegative power, including identity at zero. Inputs in tests stay within integer range.

**Example.** Fibonacci transition [[1,1],[1,0]] powers match repeated products. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d23_matrix_power`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d23_matrix_power` in [solutions.py](solutions.py); it is an answer, not a stub.

Maintain result times current-base-to-remaining-exponent equal to the original power. Multiplications involve powers of the same matrix, so associativity suffices. Fixed-width overflow remains the caller’s numerical concern.

**Complexity.** O(log p) dense products, O(n²) storage; conventional multiplication gives O(n³ log p) arithmetic work.

**Validation.** Run `test_drills2.py::test_23`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-24"></a>
## 24. A* on a blocked grid — M

**Contract.** Return shortest four-neighbor unit-step distance between open start and goal cells in a nonempty rectangular grid; blocked or unreachable terminals return infinity.

**Example.** [0,1,0;0,0,0], top-left to top-right → 4. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d24_grid_path`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d24_grid_path` in [solutions.py](solutions.py); it is an answer, not a stub.

Use Manhattan distance. A legal step changes it by at most one, so the heuristic is consistent. The chapter A* proof applies; constructing all adjacency lists is a clarity-first choice.

**Complexity.** O(RC log(RC)) time, O(RC) space.

**Validation.** Run `test_drills2.py::test_24`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-25"></a>
## 25. Connectivity after deletions — H

**Contract.** Given distinct undirected edges, a distinct deletion sequence and queries (t,a,b), report connectivity after the first t deletions.

**Example.** 0-1-2, delete 1-2: 0 reaches 2 before but not after. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d25_offline_deletions`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d25_offline_deletions` in [solutions.py](solutions.py); it is an answer, not a stub.

Build the final graph, then reverse time, adding deleted edges with union–find. At reverse step t the represented graph equals the forward graph after t deletions. Answer queries before undoing the next deletion.

**Complexity.** O((E+Q) alpha(V)) amortized union/find work plus O(E+Q+V) state.

**Validation.** Run `test_drills2.py::test_25`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-26"></a>
## 26. Maximum flow with residual reversal — H

**Contract.** Given a nonnegative integer capacity matrix and distinct terminals, return maximum flow. Opposite-direction original edges may coexist.

**Example.** Check tiny graphs against exhaustive minimum cuts. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d26_maxflow`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d26_maxflow` in [solutions.py](solutions.py); it is an answer, not a stub.

BFS finds an augmenting path in the residual graph. Augment by its bottleneck, reducing forward residual capacity and adding reverse capacity. At termination the source-reachable residual set defines a cut whose capacity equals current flow, certifying optimality.

**Complexity.** Edmonds–Karp has O(VE) augmentations; this matrix BFS costs O(V²), so conservative O(V³E) time and O(V²) space.

**Validation.** Run `test_drills2.py::test_26`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-27"></a>
## 27. PageRank with dangling nodes — M

**Contract.** Accept a nonnegative adjacency matrix with source rows. Replace each empty outgoing distribution with uniform probability, then iterate damped PageRank.

**Example.** Two-node edge 0→1 with node 1 dangling retains total probability one. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d27_pagerank_dangling`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d27_pagerank_dangling` in [solutions.py](solutions.py); it is an answer, not a stub.

Transpose to the chapter column convention. Normalize each column or fill it uniformly if empty. The resulting stochastic matrix meets the contraction theorem’s premise.

**Complexity.** O(tV²) dense time, O(V²) storage.

**Validation.** Run `test_drills2.py::test_27`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-28"></a>
## 28. Verified multi-pattern search — M

**Contract.** Return all start positions for each requested pattern, allowing empty patterns and overlapping matches. Begin with a correct per-pattern rolling-hash baseline.

**Example.** ababa with aba,ba,z → [0,2],[1,3],[]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d28_multi_pattern`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d28_multi_pattern` in [solutions.py](solutions.py); it is an answer, not a stub.

Apply verified Rabin–Karp separately and preserve pattern keys. This is the explicit baseline; the extension is to group equal lengths and share rolling scans while still verifying collisions.

**Complexity.** For P patterns, rolling work O(PN + sum lengths); worst-case verification adds O(N·sum lengths).

**Validation.** Run `test_drills2.py::test_28`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-29"></a>
## 29. Longest repeated substring — H

**Contract.** Return a longest substring occurring at distinct starts, allowing overlap; break ties lexicographically.

**Example.** banana → ana; aaaa → aaa. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d29_repeated`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d29_repeated` in [solutions.py](solutions.py); it is an answer, not a stub.

Sort suffixes and compare adjacent pairs’ common prefixes. All suffixes sharing any repeated prefix form an interval, so an adjacent pair attains at least that prefix length. Taking the longest is therefore sufficient.

**Complexity.** Teaching suffix slicing/sorting has conservative O(n² log n) time and O(n²) storage.

**Validation.** Run `test_drills2.py::test_29`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-30"></a>
## 30. Apply learned merges in order — M

**Contract.** Given initial string symbols and a sequence of learned pair merges, apply each left-to-right without overlap. Do not recount frequencies.

**Example.** abab with (a,b),(ab,ab) → [abab]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d30_apply_bpe`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d30_apply_bpe` in [solutions.py](solutions.py); it is an answer, not a stub.

Training fixed the merge order; inference executes it. Each scan consumes either one unmatched symbol or two matched symbols, so no input symbol is consumed twice in a round.

**Complexity.** O(MN) symbol visits; concatenation and string comparisons add character costs.

**Validation.** Run `test_drills2.py::test_30`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-31"></a>
## 31. Worst-case linear selection — H

**Contract.** Return zero-based rank k, preserving input, including repeated values. Use median-of-medians groups of five.

**Example.** Every rank agrees with sorted(a)[k]. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d31_deterministic_select`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d31_deterministic_select` in [solutions.py](solutions.py); it is an answer, not a stub.

Find each small group median, recursively select their median, then three-way partition. Apart from a constant-sized boundary, at least three tenths of entries lie on either side. The recurrence in the chapter yields worst-case linear comparisons.

**Complexity.** O(n) comparisons and O(n) peak auxiliary entries for this copying implementation.

**Validation.** Run `test_drills2.py::test_31`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-32"></a>
## 32. Deterministic nucleus draw — M

**Contract.** Given normalized probabilities, threshold p and supplied uniform u in [0,1), return the sampled original index. Use stable index tie order and include the crossing token.

**Example.** [.5,.3,.2], p=.7, u=.9 → index 1. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d32_nucleus_draw`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d32_nucleus_draw` in [solutions.py](solutions.py); it is an answer, not a stub.

Select the nucleus, renormalize, then locate u in half-open cumulative intervals. Supplying u separates deterministic transformation tests from random-number-generation tests.

**Complexity.** O(V log V) sorting time and O(V) space.

**Validation.** Run `test_drills2.py::test_32`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-33"></a>
## 33. Pack an odd count of int4 values — M

**Contract.** Return packed bytes plus logical length, padding the last high nibble with zero when necessary.

**Example.** [-1,7,-8] → bytes [127,8], length 3. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d33_pack_odd`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d33_pack_odd` in [solutions.py](solutions.py); it is an answer, not a stub.

Reuse the exact signed-nibble representation and carry length as metadata. Decode both nibbles, then truncate to logical length; padding must never become an extra weight.

**Complexity.** O(n) time, ceil(n/2) bytes of logical packed content; Python integer objects use more physical memory.

**Validation.** Run `test_drills2.py::test_33`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-34"></a>
## 34. Bounded producer/consumer pipeline — H

**Contract.** Use a bounded queue and positive worker count to square values, preserve original output order, drain workers, and propagate task errors after cleanup.

**Example.** range(30) → squares in original order. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d34_pipeline`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d34_pipeline` in [solutions.py](solutions.py); it is an answer, not a stub.

Tag each job with its output index. Workers always call task_done, even for errors and stop sentinels. Join the queue and every thread before returning or raising, preventing abandoned background work.

**Complexity.** O(n) task work plus synchronization, bounded queue and O(n) output storage.

**Validation.** Run `test_drills2.py::test_34`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-35"></a>
## 35. Coalesce concurrent cache misses — H

**Contract.** Concurrent requests for the same key compute once on success. Other keys may compute concurrently. A failed computation wakes waiters and permits retry. Recursive requests for the same key are outside the contract.

**Example.** Eight simultaneous same-key requests → one computation and eight results. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `D35SingleFlight`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `D35SingleFlight` in [solutions.py](solutions.py); it is an answer, not a stub.

A condition protects cached values and a pending-key set. Elect one owner, compute outside the lock, then publish and notify. Waiters recheck in a loop because wakeups do not imply their key is ready. On failure remove pending status and notify before reraising.

**Complexity.** Expected O(1) metadata operations per request, excluding waiting/compute; unbounded cache storage by key count.

**Validation.** Run `test_drills2.py::test_35`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-36"></a>
## 36. LRU with a byte budget — M

**Contract.** Store declared nonnegative entry weights under a total budget. Updates replace prior weights; an oversized replacement removes the old key and is not cached.

**Example.** budget 5, a:3,b:2,get a,put c:3 → only c remains. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `D36WeightedLRU`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `D36WeightedLRU` in [solutions.py](solutions.py); it is an answer, not a stub.

Maintain used weight exactly as the sum of retained weights. After inserting, evict oldest entries until the sum fits. One put may evict many entries, so do not promise worst-case constant time.

**Complexity.** Expected O(1) lookup; put O(1+evictions), amortized by inserted entries.

**Validation.** Run `test_drills2.py::test_36`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-37"></a>
## 37. Exact sliding-window limiter — M

**Contract.** Admit at most L successful requests in (now-W,now], using nondecreasing timestamps; rejected attempts do not consume quota.

**Example.** L=2,W=1 at 0,0,.5,1,1 → T,T,F,T,T. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `D37SlidingLimiter`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `D37SlidingLimiter` in [solutions.py](solutions.py); it is an answer, not a stub.

Evict timestamps at or before now-W. The deque then contains exactly the accepted requests in the active half-open window; append only below capacity.

**Complexity.** Amortized O(1) per request and O(L) retained timestamps.

**Validation.** Run `test_drills2.py::test_37`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-38"></a>
## 38. Stable virtual-node hashing — M

**Contract.** Build sorted stable digest coordinates for each distinct server and a positive number of replicas. Input server order must not matter.

**Example.** Servers A,B with three replicas → six positions. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d38_virtual_ring`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d38_virtual_ring` in [solutions.py](solutions.py); it is an answer, not a stub.

Hash each server/replica label with SHA-256, not process-randomized hash(). Sort position/name pairs for deterministic tie resolution. Adding one server only moves keys to its new positions.

**Complexity.** O(SR log(SR)) construction and O(SR) storage; a stored sorted ring permits O(log(SR)) lookup.

**Validation.** Run `test_drills2.py::test_38`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-39"></a>
## 39. Sliding medians with honest costs — H

**Contract.** Return the median of every contiguous length-k window, averaging the middle values for even k. Support duplicates. Start with the sorted-list baseline, then explain a heap optimization.

**Example.** [2,1,4,4,0,9], compare each window to a sorted oracle. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d39_window_medians`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d39_window_medians` in [solutions.py](solutions.py); it is an answer, not a stub.

Maintain a sorted multiset. Remove one occurrence of the outgoing value with bisect_left, insert the incoming value with insort. The list is exactly the current window by induction. A two-heap extension needs lazy deletion and logical sizes.

**Complexity.** O(nk) time due to list shifts, O(k) workspace plus output; do not claim logarithmic updates for this baseline.

**Validation.** Run `test_drills2.py::test_39`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>


<a id="drill-40"></a>
## 40. Shortest superstring by subset DP — H

**Contract.** For small input strings return a shortest string containing all of them, lexicographically least on equal length. Remove duplicates and contained strings first.

**Example.** abc,bcd,cde → abcde. These small fixtures are checked by the supplied tests or chapter arithmetic audit.

**Deliverable.** Implement `d40_shortest_superstring`; explain correctness, resource use, one boundary case and one adversarial case before opening the solution.

<details><summary>Full solution and analysis</summary>

The complete executable implementation is `d40_shortest_superstring` in [solutions.py](solutions.py); it is an answer, not a stub.

After containment removal, order occurrences by start: no occurrence can finish inside an earlier one. Thus some optimum is obtained by an ordering and suffix-prefix overlaps. DP state is used-word mask and last word; append each unused word using maximal overlap, retaining the shortest then lexicographically least prefix for that state. Future additions depend only on last word, so dominated prefixes cannot win.

**Complexity.** O(n²2^n) transitions plus overlap preprocessing and string-copy/comparison costs; stored strings add a length factor.

**Validation.** Run `test_drills2.py::test_40`. Explain why its cases would expose a plausible incorrect implementation, then add a tiny independent oracle or a constraint-changing variant.

</details>
