# Algorithms & Data Structures, Part 2: algorithmic techniques and ML-relevant algorithms

> **Level:** 201–301. Assumes the Part 1 complexity/data-structure course, Python functions, arrays, heaps, hash tables, elementary probability and matrix multiplication.
> **Goal:** derive algorithms from contracts and invariants, implement and test them on CPU, and explain their limits in research and interview settings.
> **Code:** [cs2.py](../code/cs/cs2.py), [CPU tests](../code/cs/test_cs2.py), [forty drills](../code/cs/drills2/README.md), [six-week schedule](../code/cs/schedule.md). · notebook: [notebooks/nb00k_cs2_algorithms.ipynb](../notebooks/nb00k_cs2_algorithms.ipynb)
> **Time:** plan several study sessions plus the six-week practice schedule; timing is a study allocation, not a measured learner outcome.

Research engineers use these techniques when building tokenizers, comparing transcripts, sampling streams and serving cached results. State what can be reused, prove what can be discarded, and test the claim's boundary.

Part 1 is [Algorithms & Data Structures, Part 1](00_cs_foundations_1_complexity_and_data_structures.md). The listed prerequisite concepts remain required; [prereq lesson 020](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) supplies fallback notation without replacing Part 1.

Each short Python block is the exact body selected by `cs2.py --item NAME`, using that module's imports and functions. **[run here]** identifies captured x86 CPU output; **[from docs]** identifies external support. Tests verify examples, not universal theorems.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cs/cs2.py --item all
OMP_NUM_THREADS=4 .venv/bin/python code/cs/cs2.py --item fft
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/cs/test_cs2.py code/cs/drills2/test_drills2.py -q -p no:cacheprovider
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

### 🧠 Think: the question behind this chapter

When does better asymptotic growth become better runtime? [Chapter 25 §25.8](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution) and the [S4 explainer](../paper/explainers/gu_s4_2111.00396.md) motivate fixed-kernel FFT convolution. Direct convolution already computes the right answer; the research question is comparative cost under the same contract.

Prediction: ____ (write it in your log before continuing). Predict the first tested length where FFT wins and an acceptable numerical error.

## Contents

- [Chapter A: Decompose the problem](#chapter-a)
  - [1. Divide and conquer: merge sort](#item-merge)
  - [2. FFT: convolution by changing coordinates](#item-fft)
  - [3. Greedy choices and exchange arguments](#item-greedy)
  - [4. Huffman coding: a greedy algorithm that is right](#item-huffman)
  - [5. Beam search: greedy in breadth](#item-beam)

- [Chapter B: Remember the right state](#chapter-b)
  - [6. Dynamic programming: specify the state first](#item-dp)
  - [7. Edit distance and WER/CER](#item-edit)
  - [8. Longest common subsequence](#item-lcs)
  - [9. Knapsack and update direction](#item-knapsack)
  - [10. Memoization in Python](#item-memo)
  - [11. Viterbi, CTC and the limits of the KV-cache analogy](#item-seqdp)

- [Chapter C: Search and reason under uncertainty](#chapter-c)
  - [12. Backtracking, pruning and agent search](#item-backtrack)
  - [13. Reservoir sampling from an unknown-length stream](#item-reservoir)
  - [14. Random projections and Johnson–Lindenstrauss](#item-jl)
  - [15. MinHash and locality-sensitive hashing](#item-minhash)
  - [16. Bloom filters: an asymmetric membership answer](#item-bloom)
  - [17. Streaming distinct counts](#item-distinct)
  - [18. Heavy hitters with Misra–Gries](#item-heavy)

- [Chapter D: Compute with finite resources and finite precision](#chapter-d)
  - [19. Kahan compensated summation](#item-kahan)
  - [20. Power iteration and an eigenpair residual](#item-power)
  - [21. Binary exponentiation](#item-binexp)

- [Chapter E: Traverse relationships](#chapter-e)
  - [22. Dijkstra and A*: shortest paths with a contract](#item-dijkstra)
  - [23. Union–find and a boundary with max-flow](#item-union)
  - [24. PageRank as a convergent power iteration](#item-pagerank)

- [Chapter F: Index, select and represent](#chapter-f)
  - [25. KMP and Rabin–Karp](#item-strings)
  - [26. Suffix arrays as a reusable text index](#item-suffix)
  - [27. BPE merge-loop complexity](#item-bpe)
  - [28. Order statistics, quickselect and nucleus sampling](#item-select)
  - [29. Masks, population count and int4 packing](#item-bits)

- [Chapter G: Coordinate shared state](#chapter-g)
  - [30. Threads, processes, async and data-loader workers](#item-concurrency)
  - [31. LRU caches and recency invariants](#item-lru)
  - [32. Rate limiting with a token bucket](#item-limiter)
  - [33. Consistent hashing and changing ownership](#item-hashing)

- [Chapter H: Practise explanation and transfer](#chapter-h)
  - [34. A six-step interview protocol](#item-interview)
  - [35. Forty medium/hard drills with executable solutions](#item-drills)
  - [36. A six-week practice schedule with research evidence](#item-schedule)

- [Experiment and researcher practice](#experiment)
- [Prerequisite provenance and further reading](#sources)

<a id="chapter-a"></a>
## Chapter A: Decompose the problem

> **Mental model.** A design technique earns its name through its correctness argument: combine independent solutions, exchange a choice, merge equivalent states, or rule out a branch. Ask what information can safely be forgotten.

<a id="item-merge"></a>
### 1. Divide and conquer: merge sort

**Definition.** Divide and conquer recursively solves smaller instances and combines their answers. Merge sort splits a sequence into nearly equal halves, sorts them, then merges.

**Why it exists / intuition.** Once each half is sorted, its head is its smallest remaining entry. Recursion helps only when dividing and combining are economical.

```text
[4 1 3 2] -> [4 1] [3 2] -> [4] [1] [3] [2]
            [1 4] [2 3] <- compare the two current heads
[1 2 3 4] <- take 1, then 2, then 3, then the remainder 4
```

**Worked example, by hand.** Split [4,1,3,2] into [4,1] and [3,2], then singletons. Two comparisons produce [1,4] and [2,3]. Compare 1 with 2, 4 with 2, then 4 with 3; append remaining 4. Five comparisons produce [1,2,3,4]. Theorem: merging preserves sorted union. Its minimum remaining entry is a head; emitting the smaller head preserves order and removes one occurrence. Induction proves the merge, then induction on input length proves sorting. Each recursion level processes $O(n)$ entries over $O(\log n)$ levels: $O(n\log n)$ time, $O(n)$ peak auxiliary space.

Strassen replaces eight half-size matrix products with seven plus additions: $T(n)=7T(n/2)+O(n^2)=O(n^{\log_2 7})$. This operation bound promises neither numerical stability nor small-matrix speed; identities and proof are [from docs: MIT algorithms](https://live.ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/7c15f31b5a1aa1991313d1b4544cc137_MIT6_046JS15_Recitation1.pdf).

**In Python.**
Run `--item merge`.

```python
a = [4, 1, 3, 2]
print(merge_sort(a[:2]), merge_sort(a[2:]))
print(merge_sort(a))
```

**[run here]**

```text
[1, 4] [2, 3]
[1, 2, 3, 4]
```

**Common mistakes.**
- Popping the first Python-list element makes repeated shifting expensive.
- Choosing the right equal key first destroys stability across halves.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): sorted records enable external deduplication.

**Exercises.**
1. ★ Give the two intermediate sorted halves above.
2. ★★ Explain how to preserve the order of equal keys.
3. ★★ Why can external sorting merge disk runs sequentially?
4. ★★★ Prove the merge comparison bound $a+b-1$ for nonempty runs of lengths $a,b$.

<details><summary>Solutions</summary>

1. [1,4] and [2,3].
2. Take the left entry on equality. Each half is stable inductively, and left-half occurrences originally preceded right-half occurrences.
3. Sorted runs expose their smallest remaining entries at buffered heads. Reading advances sequentially; a heap chooses among runs.
4. Each comparison emits an entry while both runs are nonempty. Before the last entry, one run is exhausted; the remainder needs no comparisons. Hence at most $a+b-1$ comparisons, attained by interleaving runs.

</details>

Combination can become cheaper after a coordinate change.

<a id="item-fft"></a>
### 2. FFT: convolution by changing coordinates

**Definition.** For $N$ complex inputs, the DFT is $X_k=\sum_{j=0}^{N-1}x_j e^{-2\pi i jk/N}$. Its inverse reverses the exponent and divides by $N$. A radix-two FFT computes it in $O(N\log N)$ operations.

**Why it exists / intuition.** Fourier coordinates turn circular convolution into coordinatewise multiplication. Padding makes that identity usable for linear convolution.

```text
zero pad -> FFT -> multiply corresponding frequencies -> inverse FFT -> trim
```

**Worked example, by hand.** For $a=[1,2]$ and $b=[3,4]$, linear convolution has entries $1·3=3$, $1·4+2·3=10$, $2·4=8$. Pad to length four. The transforms are $A=[3,1-2i,-1,1+2i]$ and $B=[7,3-4i,-1,3+4i]$. Their product is $[21,-5-10i,1,-5+10i]$. Inverting gives [3,10,8,0]; trimming removes the padding. Theorem: the transform of circular convolution equals the product of transforms. Proof: substitute $c_j=\sum_l a_l b_{j-l\bmod N}$ into the DFT, set $r=j-l\bmod N$, and separate the sums into $A_kB_k$. Padding to $N\ge |a|+|b|-1$ prevents distinct linear coefficients from wrapping together.

The radix-two recurrence follows by separating even and odd input indices: $X_k=E_k+\omega_N^k O_k$, $X_{k+N/2}=E_k-\omega_N^k O_k$. Two half transforms plus linear combination yield the stated cost. Floating-point FFTs approximate this exact identity.

**In Python.**
Run `--item fft`.

```python
a, b = np.array([1., 2.]), np.array([3., 4.])
print(np.convolve(a, b).tolist())
print(np.round(fft_convolve(a, b), 8).tolist())
```

**[run here]**

```text
[3.0, 10.0, 8.0]
[3.0, 10.0, 8.0]
```

The question this check answers is correctness only: does the padded FFT route compute the same linear convolution? Two identical lines answer yes for this input and rule out the circular-wrap mistake below. They say nothing about cost. The $O(N\log N)$ claim is an operation count. Whether it beats $O(nk)$ direct work at the sizes you use, and what padding to a power of two does to that comparison, is measured in the [🔬 Do block](#experiment).

**Common mistakes.**
- Omitting padding computes circular convolution.
- Forgetting inverse normalization introduces a factor of $N$.
- Comparing a Python-loop baseline with a compiled FFT confounds algorithm and language.

**Where you will use this.** [Chapter 25 §25.8](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution) derives the time-invariant SSM convolution. Input-dependent Mamba transitions generally do not give that same fixed kernel.

**Exercises.**
1. ★ What output length is required above?
2. ★★ What happens with length-two circular convolution?
3. ★★ What must a fair crossover benchmark hold fixed?
4. ★★★ Derive the even/odd FFT decomposition.

<details><summary>Solutions</summary>

1. $2+2-1=3$; pad to four for radix two.
2. The coefficient eight wraps onto three, producing [11,10].
3. Hold inputs, dtype, output contract, thread budget, tolerances, warmup and allocation policy fixed; retain repeated timings.
4. Split indices into $2r$ and $2r+1$. Both sums contain the half-transform exponent $-2\pi irk/(N/2)$; the odd sum additionally has $e^{-2\pi ik/N}$. Replacing $k$ by $k+N/2$ leaves half transforms unchanged and negates that multiplier.

</details>

Greedy methods instead save work by discarding choices.

<a id="item-greedy"></a>
### 3. Greedy choices and exchange arguments

**Definition.** A greedy algorithm makes irrevocable locally preferred feasible choices. An exchange argument proves an optimum can include the chosen action without worsening its objective.

**Why it exists / intuition.** The question is whether committing preserves an optimum. Positive-duration unweighted scheduling permits that proof; arbitrary coin denominations do not.

```text
long:  [---------)
short: [--) [--)
choose earliest finish, then solve the remaining time suffix
```

**Worked example, by hand.** For [0,3), [0,1), [1,2), earliest finish selects the two short intervals; longest duration selects only the long one. With coins [1,3,4], greedy makes six as $4+1+1$, whereas $3+3$ needs fewer coins.

Theorem: earliest-finish scheduling maximizes cardinality. Let $g$ finish earliest and $o$ start an optimum's selected sequence. Replace $o$ by $g$: since $g$ finishes no later, all subsequent selected jobs remain feasible. Thus an optimum starts with $g$. Induct on the remaining jobs beginning after its finish. Unequal rewards invalidate this cardinality argument. Sorting costs $O(n\log n)$; scanning is linear.

**In Python.**
Run `--item greedy`.

```python
jobs = [(0, 3), (0, 1), (1, 2)]
print(intervals(jobs))
print(min_coins([1, 3, 4], 6))
```

**[run here]**

```text
[(0, 1), (1, 2)]
2
```

**Common mistakes.**
- Applying the unweighted scheduling proof to weighted jobs.
- Treating one successful example as proof of optimality.

**Where you will use this.** [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer): an agent's next action is often heuristic, so distinguish its score from a proved objective.

**Exercises.**
1. ★ List the selected intervals.
2. ★★ Give the greedy and optimal coin counts above.
3. ★★ Change the long job's reward so cardinality and reward disagree.
4. ★★★ Explain precisely why earliest-start scheduling lacks this exchange proof.

<details><summary>Solutions</summary>

1. [0,1), then [1,2); half-open intervals may touch.
2. Greedy uses three coins. Two threes suffice, and no single denomination is six, proving optimality.
3. Give the long job reward three and each short job one; rewards favor the long job.
4. Earlier start does not imply earlier finish. Replacing an optimum’s first job with a long earlier-start job can overlap its later jobs. The exchange proof needs no-later finish to preserve feasibility.

</details>

Prefix coding gives another exchange argument.

<a id="item-huffman"></a>
### 4. Huffman coding: a greedy algorithm that is right

**Definition.** A binary prefix code assigns words with none prefixing another. Huffman minimizes $\sum_iw_i\ell_i$, for nonnegative symbol weights $w_i$ and code lengths $\ell_i$, by merging least weights.

**Why it exists / intuition.** Think of symbols as tree leaves. Smaller weights tolerate greater depth; contracting two sibling leaves creates a smaller coding problem.

```text
1 + 1 -> 2
2 + 2 -> 4
4 + 5 -> 9
weighted path length = sum of merge weights
```

**Worked example, by hand.** Merge weights [5,2,1,1]: $1+1=2$, then $2+2=4$, then $4+5=9$. Merge cost is $2+4+9=15$. Leaf lengths [1,2,3,3] give $5+4+3+3=15$, averaging $15/9$.

Theorem: Huffman minimizes weighted prefix-code length. A full optimal tree has deepest sibling leaves. Swapping smaller weights deeper cannot increase cost: for $w_a\le w_b$, $d_a\le d_b$, the change is $(w_a-w_b)(d_b-d_a)\le0$. Hence the two least weights can occupy those siblings. Contracting them subtracts their combined weight from cost; an improved contracted tree would improve the original. Induction proves optimality. Each merge charges every descendant one extra depth, explaining the merge-cost identity. Heap implementation costs $O(n\log n)$.

**In Python.**
Run `--item huffman`.

```python
weights = [5, 2, 1, 1]
print(huffman_cost(weights))
print(huffman_cost(weights)/sum(weights))
```

**[run here]**

```text
15
1.6666666666666667
```

**Common mistakes.**
- Confusing minimum expected length with equal length for every symbol.
- Forgetting to communicate the codebook to the decoder.

**Where you will use this.** [Chapter 16 §16.8](16_probability_and_information_theory.md#168-language-modelling-is-compression) explains entropy coding and arithmetic coding. Huffman imposes integer symbol lengths; it does not exactly realize every $-\log_2 p_i$.

**Exercises.**
1. ★ Compute the total weight.
2. ★★ Supply one code with the stated lengths.
3. ★★ Why can equal weights produce different optimal codes?
4. ★★★ Prove the merge-cost identity.

<details><summary>Solutions</summary>

1. $5+2+1+1=9$.
2. Use 0, 10, 110 and 111 respectively; none prefixes another.
3. Swapping equal-weight leaves preserves weighted depth, even when their bitstrings differ.
4. Charge each internal node its descendant-leaf weight. Each leaf is charged once per ancestor, exactly its depth. Summing by leaves gives $\sum_iw_i\ell_i$; summing by internal nodes gives the merge-cost sum.

</details>

Beam search resembles greedy optimization but lacks that guarantee.

<a id="item-beam"></a>
### 5. Beam search: greedy in breadth

**Definition.** Width-$B$ beam search expands retained prefixes and keeps the $B$ highest-scoring candidates at each depth. It does not generally maximize complete-sequence probability.

**Why it exists / intuition.** A fixed frontier budget limits exponential expansion. Discarding a prefix permanently removes every descendant, including potentially better future continuations.

```text
root -> a (.6) -> ax (.30), ay (.30)
     -> b (.4) -> bx (.36), by (.04)
width one loses b before seeing bx
```

**Worked example, by hand.** Greedy keeps a since $.6>.4$. Its children score $.6·.5=.30$ each. Discarded b would yield $.4·.9=.36$ and $.4·.1=.04$. Width two retains b and returns bx before ax. This counterexample refutes greedy optimality without proving any fixed beam optimal.

Real decoding adds log probabilities to avoid underflow. With vocabulary $V$, cap $T$, and width $B$, full candidate sorting costs $O(TBV\log(BV))$ comparisons, excluding model evaluation. A bounded heap can reduce selection work. Completion rules and length penalties belong in the score contract.

**In Python.**
Run `--item beam`.

```python
tree = {'': [('a', .6), ('b', .4)], 'a': [('x', .5), ('y', .5)], 'b': [('x', .9), ('y', .1)]}
print(beam_paths(tree, 1, 2))
print(beam_paths(tree, 2, 2))
```

**[run here]**

```text
[(0.3, 'ax')]
[(0.36000000000000004, 'bx'), (0.3, 'ax')]
```

**Common mistakes.**
- Calling beam search dynamic programming without a valid state-merging rule.
- Comparing length-normalized scores with raw log probabilities as if identical.
- Assuming a larger beam guarantees better human judgments.

**Where you will use this.** [Chapter 16 §16.9](16_probability_and_information_theory.md#169-sampling-is-an-operation-on-a-distribution); the Transformer paper §6.1 describes beam search, rather than a beam-search theorem or numbered equation.

**Exercises.**
1. ★ Give the highest-probability complete sequence in the example.
2. ★★ Why are ax and ay tied?
3. ★★ What information must a finished hypothesis retain?
4. ★★★ Construct the general reason any fixed beam can miss an optimum.

<details><summary>Solutions</summary>

1. bx has probability .36, exceeding .30.
2. Both multiply prefix probability .6 by conditional probability .5.
3. Tokens, accumulated score, length and completion status; apply the declared normalization consistently.
4. Create more than $B$ prefixes. Give the discarded prefix slightly smaller probability but one deterministic continuation. Split each retained prefix’s mass among sufficiently many continuations. Then every retained complete path can have lower probability than the pruned path.

</details>

Equivalent future questions suggest merging search states.

<a id="chapter-b"></a>
## Chapter B: Remember the right state

> **Mental model.** A DP table is a set of precise questions and their answers. Name one cell in a complete sentence before writing its recurrence. Changing max to sum changes the question even when the graph stays the same.

<a id="item-dp"></a>
### 6. Dynamic programming: specify the state first

**Definition.** Dynamic programming stores values of overlapping subproblems governed by a recurrence. A sufficient state retains everything affecting future feasible choices and costs.

**Why it exists / intuition.** Repeated questions in a search tree can become one node in a dependency graph. Omitting relevant information makes that merger invalid.

```text
amount 6 -> amount 5, amount 3, amount 2
amount 5 -> amount 4, amount 2, amount 1
                           ^ same subproblem
```

**Worked example, by hand.** For coins [1,3,4], let $D(s)$ count minimum coins totaling $s$. Set $D(0)=0$ and unreachable states to infinity. Increasing amounts zero through six yield [0,1,2,1,1,2,2]. At six compare $1+D(5)=3$, $1+D(3)=2$, $1+D(2)=3$. Coin two alone cannot make three.

Theorem: $D(s)=1+\min_{c\le s}D(s-c)$ for positive denominations. Every solution has a last coin; replacing its remainder with a better solution would improve it. Conversely each finite candidate constructs a solution. Induction on amount proves equality. Count $O(SC)$ work for amount $S$ and $C$ denominations. Recipe: define state, final decision, recurrence, boundaries, dependency order, witness and cost.

**In Python.**
Run `--item dp`.

```python
coins = [1, 3, 4]
print([min_coins(coins, n) for n in range(7)])
print(min_coins([2], 3))
```

**[run here]**

```text
[0, 1, 2, 1, 1, 2, 2]
inf
```

**Common mistakes.**
- Giving unreachable states the empty solution's cost.
- Dropping a constraint from the state to make the table smaller.

**Where you will use this.** [Chapter 14 §14.6](14_tokenization_from_scratch.md#146-wordpiece-and-unigram-sentencepiece): unigram tokenization selects paths through token boundaries.

**Exercises.**
1. ★ Why is $D(0)=0$?
2. ★★ Explain the value at amount five.
3. ★★ How do you recover actual coins?
4. ★★★ Prove that positive denominations make the dependency graph acyclic.

<details><summary>Solutions</summary>

1. The empty multiset makes zero with zero coins; negative counts are impossible.
2. Four plus one uses two coins, and no denomination equals five.
3. Store a minimizing coin for each finite state and repeatedly subtract it until reaching zero.
4. Every dependency decreases amount: $s-c<s$ for positive $c$. A directed cycle would strictly decrease an integer and return to its original value, impossible. Zero denominations remove this strict-decrease argument.

</details>

Alignment makes the DP recipe concrete.

<a id="item-edit"></a>
### 7. Edit distance and WER/CER

**Definition.** Unit-cost Levenshtein distance $D(i,j)$ is the minimum insertions, deletions and substitutions converting reference prefix $a[:i]$ into hypothesis prefix $b[:j]$.

**Why it exists / intuition.** Alignment allows later positions to shift after insertion. WER uses words; CER uses characters. Both depend on the chosen tokenization.

```text
       empty c u t
empty     0 1 2 3
c         1 0 1 2
a         2 1 1 2
t         3 2 2 1
```

**Worked example, by hand.** The boundary row/column count prefix insertions/deletions. For cat versus cut, matching c gives cell (1,1)=0. Cell (2,2) compares deletion $1+1=2$, insertion $1+1=2$, substitution $0+1=1$. Matching final t inherits one. The displayed table follows these choices. Distance is one; CER is $1/3$. WER uses $(S+D+I)/N$ with reference-word count $N$; specify an empty-reference policy.

Theorem: $D(i,j)=\min(D(i-1,j)+1,D(i,j-1)+1,D(i-1,j-1)+[a_i\ne b_j])$. Every alignment ends with deletion, insertion or an aligned pair. These exhaustive cases combine an optimal smaller alignment with a feasible final step, proving the recurrence by induction on $i+j$. Time is $O(mn)$; distance needs two rows, straightforward traceback the full table.

**In Python.**
Run `--item edit`.

```python
a, b = 'cat', 'cut'
d = edit_table(a, b)
print(d.tolist())
print(int(d[-1, -1]), round(int(d[-1, -1])/len(a), 6))
```

**[run here]**

```text
[[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 1, 2], [3, 2, 2, 1]]
1 0.333333
```

**Common mistakes.**
- Dividing WER by hypothesis length.
- Reporting an alignment's substitution count as the total edit distance.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii) motivates text comparisons; speech evaluation adds WER. The Transformer paper reports BLEU in §6.1, a different metric.

**Exercises.**
1. ★ Name the needed edit above.
2. ★★ Give distance from empty text to cat.
3. ★★ Can WER exceed one?
4. ★★★ Prove symmetry of unit-cost Levenshtein distance.

<details><summary>Solutions</summary>

1. Substitute u for a; c and t match.
2. Three insertions are necessary and sufficient, since each adds one character.
3. Yes. Insertions can exceed the reference word count, so the numerator can exceed the denominator.
4. Reverse any script: exchange insertion with deletion and reverse substitutions. Its cost is unchanged, so reverse distance is no larger. Apply the same argument in the other direction to establish equality.

</details>

A shared witness asks a different question on the prefix grid.

<a id="item-lcs"></a>
### 8. Longest common subsequence

**Definition.** A subsequence deletes symbols without changing their order. $L(i,j)$ is the maximum common-subsequence length of prefixes $a[:i]$ and $b[:j]$.

**Why it exists / intuition.** A shared ordered witness may contain gaps. Unlike a substring, a subsequence need not be contiguous.

```text
abc -> a-c
ac  -> a c
common ordered witness: ac
```

**Worked example, by hand.** For abc versus ac, start with [0,0,0]. Row a becomes [0,1,1]; row b retains [0,1,1]; row c becomes [0,1,2]. Following diagonal matches reconstructs ac.

Theorem: equal final symbols give $L(i,j)=1+L(i-1,j-1)$; otherwise take $\max(L(i-1,j),L(i,j-1))$. Unequal final symbols cannot both form the last matched pair, so at least one is omitted. For equal symbols, an optimum can match the final positions: move an earlier final-symbol match to the end, or append the symbol if neither was used. Removing that match leaves an optimal smaller problem. The table costs $O(mn)$ time and space.

**In Python.**
Run `--item lcs`.

```python
a, b = 'abc', 'ac'
d = lcs_table(a, b)
print(d.tolist())
print(int(d[-1, -1]))
```

**[run here]**

```text
[[0, 0, 0], [0, 1, 1], [0, 1, 1], [0, 1, 2]]
2
```

**Common mistakes.**
- Using “substring” when gaps are allowed.
- Returning only a length when the caller needs an actual alignment.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): ordered overlap can help inspect near duplicates.

**Exercises.**
1. ★ Give the witness above.
2. ★★ Is ac a substring of abc?
3. ★★ Relate LCS length to insertion/deletion-only edit distance.
4. ★★★ Prove your relation.

<details><summary>Solutions</summary>

1. ac uses positions zero and two in abc.
2. No; the intervening b prevents contiguity.
3. Insertion/deletion-only distance equals $m+n-2L$ for lengths $m,n$ and LCS length $L$.
4. Keeping an LCS uses $m-L$ deletions and $n-L$ insertions. Conversely any script retaining $k$ original symbols retains a common subsequence, so $k\le L$; cost is at least $m+n-2k\ge m+n-2L$. Bounds match. Unit-cost substitutions change this problem.

</details>

A budget supplies another kind of state.

<a id="item-knapsack"></a>
### 9. Knapsack and update direction

**Definition.** 0/1 knapsack maximizes $\sum_i v_ix_i$ subject to $\sum_iw_ix_i\le C$, with $x_i\in\{0,1\}$, positive integer weights $w_i$, real values $v_i$ and integer capacity $C\ge0$.

**Why it exists / intuition.** An indivisible resource choice suggests knapsack only when rewards add and one capacity adequately describes feasibility.

```text
one item, weight 2 value 3
capacity scan: 4 <- 3 <- 2     uses previous-item values
ascending:    2 -> 3 -> 4     accidentally reuses this item
```

**Worked example, by hand.** For (weight,value) pairs (2,3),(3,4),(4,5) and capacity five, rows are initially [0,0,0,0,0,0], then [0,0,3,3,3,3], [0,0,3,4,4,7], and [0,0,3,4,5,7]. Value seven takes the first two items.

Theorem: when item $i$ fits, $F(i,c)=\max(F(i-1,c),v_i+F(i-1,c-w_i))$; otherwise keep the first term. An optimum either omits or includes the item once; removing an included item leaves the smaller-capacity subproblem. Conversely both candidates are feasible. Descending in-place updates retain previous-item values at smaller capacities. Cost is $O(nC)$ time and $O(C)$ space: pseudo-polynomial because encoding $C$ needs only $O(\log C)$ bits.

**In Python.**
Run `--item knapsack`.

```python
items = [(2, 3), (3, 4), (4, 5)]
print(knapsack(items, 5))
print(knapsack([(2, 3)], 4))
```

**[run here]**

```text
[0, 0, 3, 4, 5, 7]
[0, 0, 3, 3, 3]
```

**Common mistakes.**
- Scanning upward for a 0/1 problem.
- Calling $O(nC)$ polynomial in the bit length of the input.

**Where you will use this.** [Chapter 41 §41.9](41_quantization_and_deployment.md#419-choosing-and-deploying-on-the-spark): resource choices can suggest knapsack models, but actual latency and quality need measurement.

**Exercises.**
1. ★ Which subset attains seven?
2. ★★ What does one (2,3) item yield at capacity four?
3. ★★ What variant does ascending capacity implement?
4. ★★★ Prove the descending in-place update is equivalent to two rows.

<details><summary>Solutions</summary>

1. The first two items have total weight five and value seven.
2. Three; the one item cannot be reused.
3. Unbounded knapsack: the newly updated smaller capacity can already include the current item.
4. When scanning downward at capacity $c$, smaller index $c-w_i$ still holds the previous-item row. The current entry also retains that row’s $F(i-1,c)$. Thus both recurrence operands match the two-row formulation.

</details>

Tables can also be filled on demand.

<a id="item-memo"></a>
### 10. Memoization in Python

**Definition.** Memoization stores function results under argument keys, reusing them on later calls. A terminating recursive dependency graph gives top-down dynamic programming.

**Why it exists / intuition.** A cache fills its table on demand. It avoids unreachable states but retains recursive-call overhead and requires mathematically sufficient keys.

```text
f(6) -> f(5), f(4)
f(5) -> f(4), f(3)
          ^ first evaluation stored, second call reuses it
```

**Worked example, by hand.** Fibonacci starts $f(0)=0,f(1)=1$ and adds the previous two values. Distinct results through six are 0,1,1,2,3,5,8. A cold evaluation visits seven keys once each; repeated requests hit the cache. Our wrapper creates a fresh cache each run.

Theorem: memoizing a terminating pure function preserves its answer when equal keys identify equal subproblems. Induction in dependency order proves first evaluations unchanged; later calls reuse those results. Fibonacci has $n+1$ states and constant arithmetic operations per state, but integer bit costs grow. Recursive depth is linear, making iteration preferable for large indices.

**In Python.**
Run `--item memo`.

```python
answer, misses = memo_fib(6)
print(answer, misses)
print([memo_fib(n)[0] for n in range(7)])
```

**[run here]**

```text
8 7
[0, 1, 1, 2, 3, 5, 8]
```

**Common mistakes.**
- Caching a function whose answer depends on mutable global model weights.
- Ignoring the memory retained by cached arrays or the recursion limit.

**Where you will use this.** [Chapter 19 §Step 3](19_build_a_modern_gpt.md#step-3-causal-grouped-query-attention-with-a-kv-cache) makes cache validity visible through model state and prefix identity.

**Exercises.**
1. ★ What is $f(6)$?
2. ★★ Why are list arguments unsuitable for `functools.cache`?
3. ★★ What changes when model weights change?
4. ★★★ Explain why caching cannot repair a cyclic recursion without a base case.

<details><summary>Solutions</summary>

1. Eight, from five plus three.
2. Lists are mutable and unhashable. An immutable tuple works only if it fully defines the subproblem.
3. Invalidate results or include a reliable model-version identity in the key.
4. A normal cache entry is stored after return. Cyclic recursion revisits an unfinished state before any value exists, so caching does not stop the cycle. Cycle detection or fixed-point solving needs additional semantics.

</details>

Not every reused computation is a best-path DP.

<a id="item-seqdp"></a>
### 11. Viterbi, CTC and the limits of the KV-cache analogy

**Definition.** Viterbi computes maximum-probability state paths using $V_t(j)=e_t(j)\max_i[V_{t-1}(i)T_{ij}]$, with transition probabilities $T_{ij}$ and observation likelihoods $e_t(j)$.

**Why it exists / intuition.** Histories sharing a sufficient state share future transition laws. Maximizing their scores answers best-path questions; summing answers total-probability questions.

```text
previous states i -> transition i,j -> state j -> emit current observation
          max over incoming paths: best path
          sum over incoming paths: total probability
```

**Worked example, by hand.** Previous scores [.6,.4], transition rows [.7,.3],[.2,.8], and emissions [.5,.25] give incoming pairs (.42,.08) and (.18,.32). Maxima times emissions yield [.21,.08]. Sums instead yield [.25,.125]. Backpointers record maximizing predecessors.

CTC sums alignments collapsing blanks and repeats to a target. Its state is time and position in the blank-extended target. Transitions stay, advance one, or skip a blank when labels permit; see [from docs: Graves et al., §4.1](https://www.cs.toronto.edu/~graves/icml_2006.pdf). KV caching reuses prefix-specific layer keys/values, but equal final tokens do not make different prefixes equivalent states. Transformer caching is not a best-path recurrence.

**In Python.**
Run `--item seqdp`.

```python
p = np.array([.6, .4])
T = np.array([[.7, .3], [.2, .8]])
print(np.round(viterbi_step(p, T, np.array([.5, .25])), 4).tolist())
print(np.round((p @ T)*np.array([.5, .25]), 4).tolist())
```

**[run here]**

```text
[0.21, 0.08]
[0.25, 0.125]
```

**Common mistakes.**
- Replacing a sum with a maximum when computing likelihood.
- Reusing a KV cache for different prefixes, positions or weights.

**Where you will use this.** [Chapter 14 §14.6](14_tokenization_from_scratch.md#146-wordpiece-and-unigram-sentencepiece) and [Chapter 19 §Step 3](19_build_a_modern_gpt.md#step-3-causal-grouped-query-attention-with-a-kv-cache); Transformer Eq. 1 consumes cached keys and values but is not itself Viterbi.

**Exercises.**
1. ★ Which predecessor wins for state one?
2. ★★ Why does the forward result exceed the Viterbi result?
3. ★★ What stops CTC from skipping directly between identical labels?
4. ★★★ Prove Viterbi's recurrence under the Markov-state assumption.

<details><summary>Solutions</summary>

1. Previous state one: $.4·.8=.32>.18$.
2. The forward step sums nonnegative contributions instead of taking their maximum.
3. CTC forbids the skip between equal labels; without an intervening blank they would collapse into one.
4. Partition paths ending at $j$ by predecessor $i$. Within each group the final transition/emission factor is common, so the best prefix maximizes the full path. Maximizing over groups proves the recurrence. Insufficient state would invalidate the common-factor premise.

</details>

When states cannot merge, search remains necessary.

<a id="chapter-c"></a>
## Chapter C: Search and reason under uncertainty

> **Mental model.** Exhaustive search needs sound pruning; randomized algorithms need a probability model. Keep three separate statements: what always holds, what holds with stated probability, and what happened in one seeded run.

<a id="item-backtrack"></a>
### 12. Backtracking, pruning and agent search

**Definition.** Backtracking explores partial assignments and restores state after each branch. Exact pruning excludes only branches proved unable to contain an acceptable solution.

**Why it exists / intuition.** DFS chooses exploration order. A bound justifies exclusion; a confident heuristic score alone does not.

```text
choose/exclude 2 -> choose/exclude 3 -> choose/exclude 5
current sum > target: prune only when future additions cannot be negative
```

**Worked example, by hand.** With [2,3,5], target five, excluding two and three yields [5]; including both yields [2,3]. Including two and five gives seven and is pruned. A branch whose current sum plus every remaining entry is below five also fails. Emit only at leaves: remaining zeros create distinct solutions, so [0,2] yields [2] and [0,2].

Theorem: for nonnegative entries, every completion lies between the current sum and that sum plus all remaining entries. A target outside this interval is impossible, proving both pruning rules sound. Search remains exponential; precomputed suffix sums avoid repeatedly summing remaining entries.

**In Python.**
Run `--item backtrack`.

```python
a = [2, 3, 5]
print(subsets_sum(a, 5))
print(subsets_sum([0, 2], 2))
```

**[run here]**

```text
[[5], [2, 3]]
[[2], [0, 2]]
```

**Common mistakes.**
- Keeping a shared mutable path without undoing or copying it.
- Applying a nonnegative bound when negative entries are permitted.
- Treating an LLM's low score as a proof that a branch cannot succeed.

**Where you will use this.** [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer): tool-using agents can explore action trees, but learned pruning changes completeness.

**Exercises.**
1. ★ Give both target-five witnesses.
2. ★★ Why keep exploring after reaching the target when zeros remain?
3. ★★ What is wrong with pruning sum seven if a remaining entry is minus two?
4. ★★★ Prove completeness of binary include/exclude search without pruning.

<details><summary>Solutions</summary>

1. [5] and [2,3].
2. Including or excluding a remaining zero gives different index subsets with equal sum.
3. Seven minus two reaches five; nonnegative monotonicity no longer holds.
4. Every index subset determines one include/exclude decision per position, hence exactly one leaf. Every leaf conversely defines a subset. Exhausting these branches enumerates all index subsets without duplication.

</details>

Sampling asks for a representative subset rather than every solution.

<a id="item-reservoir"></a>
### 13. Reservoir sampling from an unknown-length stream

**Definition.** Reservoir sampling maintains a uniform size-$k$ subset of the first $t\ge k$ stream positions in one pass using $O(k)$ storage.

**Why it exists / intuition.** Unknown final length prevents choosing all indices in advance. Give each arrival its correct inclusion chance and occasionally evict an old position.

```text
first k items fill reservoir
item t arrives -> choose j uniformly from 0,...,t-1
j < k: replace slot j; otherwise keep reservoir
```

**Worked example, by hand.** For positions zero through seven and capacity three, the seeded output is [5,1,6]. At arrival four, admission probability is $3/4$ and each old slot survives with probability $3/4$. At arrival five, old-position inclusion becomes $(3/4)(4/5)=3/5$.

Theorem: the reservoir is uniform over size-$k$ subsets after $t\ge k$ arrivals. Induct on $t$. A subset excluding the new position has probability $(1-k/t)/\binom{t-1}{k}=1/\binom tk$. A subset including it has $t-k$ possible prior reservoirs, each replacing its designated slot with probability $1/t$, giving the same probability. Initialization has one possible subset. Repeated values remain distinct stream positions.

**In Python.**
Run `--item reservoir`.

```python
sample = reservoir(range(8), 3, seed=0)
print(sample)
print(reservoir(range(2), 3, seed=0))
```

**[run here]**

```text
[5, 1, 6]
[0, 1]
```

**Common mistakes.**
- Drawing a replacement index only from the reservoir slots, admitting every arrival.
- Resetting the arrival counter at each data shard.

**Where you will use this.** [Chapter 39 §39.8](39_data_engineering.md#398-mixing-curriculum-repetition-and-contamination): bounded samples for inspecting a long corpus.

**Exercises.**
1. ★ What happens if the stream ends before $k$?
2. ★★ Distinguish sampling positions from sampling distinct values.
3. ★★ Why does a fixed seed help testing but not prove uniformity?
4. ★★★ Derive the old-position inclusion probability at arrival $t$.

<details><summary>Solutions</summary>

1. Return all observed positions when fewer than $k$ arrive.
2. Repeated values represent multiple positions. Distinct-value sampling instead requires changing the population, such as deduplicating first.
3. A seed reproduces one trace; uniformity quantifies over all possible traces.
4. An old position is present with probability $k/(t-1)$ and survives replacement with probability $1-1/t$. Their product is $k/t$, equal to the new position’s admission probability.

</details>

Projection reduces coordinates instead of examples.

<a id="item-jl"></a>
### 14. Random projections and Johnson–Lindenstrauss

**Definition.** A random projection maps $x\in\mathbb R^d$ to $Rx\in\mathbb R^k$; independent Gaussian entries with variance $1/k$ approximately preserve fixed finite-set distances.

**Why it exists / intuition.** Fewer measurements can preserve a fixed point cloud. When $k<d$, some nonzero direction always collapses, so preservation cannot cover the entire space.

```text
fixed finite point cloud -> sample projection -> check pairwise distortions
entire ambient space     -> some nonzero direction necessarily collapses
```

**Worked example, by hand.** For $R=[1,1]/\sqrt2$, vector [1,1] has squared norm two and projects to $\sqrt2$, preserving that norm. Vector [1,-1] also has squared norm two but projects to zero. This example illustrates limits, not a probabilistic test.

Theorem (Johnson–Lindenstrauss): for a fixed set of $n\ge2$ points and $0<\epsilon,\delta<1$, Gaussian projection dimension $k\ge C\epsilon^{-2}\log(n/\delta)$, for a universal $C$, preserves all squared pair distances within $1\pm\epsilon$ with probability at least $1-\delta$. Concentration for one distance plus a union bound proves the finite-set statement; full proof [from docs: Dasgupta–Gupta](https://web.stanford.edu/class/cs114/readings/JL-Dasgupta.pdf). Points must be independent of the sampled projection. Expected squared-norm preservation is derived in exercise 4.

**In Python.**
Run `--item jl`.

```python
x = np.array([1., 1.])
R = np.array([[1., 1.]])/np.sqrt(2)
print(float(x @ x), float(np.sum((R @ x)**2)))
print(float(np.sum((R @ np.array([1., -1.]))**2)))
```

**[run here]**

```text
2.0 1.9999999999999996
0.0
```

**Common mistakes.**
- Dropping the $1/\sqrt{k}$ scale from Gaussian entries.
- Claiming the theorem preserves every future adversarially chosen vector.

**Where you will use this.** [Chapter 35 §35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library): approximate vector comparison. This differs from the learned attention projections $W_i^Q,W_i^K,W_i^V$ in Transformer §3.2.2.

**Exercises.**
1. ★ Compute the projection of [1,-1].
2. ★★ Why does correct expectation not imply low failure probability?
3. ★★ How does increasing the number of points affect required dimension?
4. ★★★ Prove expected squared-norm preservation for Gaussian $R$.

<details><summary>Solutions</summary>

1. $(1-1)/\sqrt2=0$.
2. Opposing deviations can cancel in expectation; concentration controls individual deviations.
3. Logarithmically in point count when distortion and failure probability stay fixed.
4. Expand each output square. Independent zero-mean matrix entries eliminate cross terms; diagonal terms sum to $\|z\|^2/k$. Summing over $k$ rows gives $\mathbb E\|Rz\|^2=\|z\|^2$. This expectation calculation does not prove simultaneous concentration.

</details>

For sets, random rankings expose overlap.

<a id="item-minhash"></a>
### 15. MinHash and locality-sensitive hashing

**Definition.** For nonempty sets, Jaccard similarity is $J=|A\cap B|/|A\cup B|$. MinHash records minima under shared random rankings; LSH groups signatures to propose similar-set pairs.

**Why it exists / intuition.** Short signatures avoid all-pairs full-document comparison. Candidate generation trades recall against verification cost; it does not establish semantic duplication.

```text
text -> set of shingles -> MinHash rows -> bands -> candidate pairs -> verify
```

**Worked example, by hand.** For $A=\{1,2\},B=\{2,3\}$, intersection size is one and union size three, so $J=1/3$. Of six permutations, the two beginning with 2 have matching minima. Three independent bands of two rows give candidate probability $1-(1-J^2)^3=1-(1-1/9)^3$.

Theorem: MinHash collision probability equals $J$. The first union element is uniform on the union; minima agree exactly when it belongs to the intersection. Independent bands therefore give $1-(1-J^r)^b$. Real hash families approximate permutations; correlated rows invalidate the independent-band formula. Empty sets need a policy. Background: [from docs: Broder](https://skeptric.com/resources/broder97resemblance.pdf).

**In Python.**
Run `--item minhash`.

```python
hits, total = minhash_exact({1, 2}, {2, 3})
print(hits, total, round(hits/total, 6))
print(round(1-(1-(1/3)**2)**3, 6))
```

**[run here]**

```text
2 6 0.333333
0.297668
```

**Common mistakes.**
- Using independent permutations for the two documents being compared.
- Treating candidate generation as final deduplication.
- Mixing shingle definitions across corpus versions.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii).

**Exercises.**
1. ★ What is the intersection here?
2. ★★ What does increasing rows per band do at fixed band count?
3. ★★ How do you estimate Jaccard from independent signature rows?
4. ★★★ Derive the variance of that estimator.

<details><summary>Solutions</summary>

1. $\{2\}$, of size one.
2. For $0<J<1$, increasing $r$ decreases $J^r$ and therefore candidate probability.
3. Use the fraction of equal signature rows, each a Bernoulli variable with mean $J$.
4. Independent row indicators have variance $J(1-J)$. Their sum has variance $sJ(1-J)$; dividing by $s^2$ gives the mean’s variance $J(1-J)/s$. Correlation would introduce covariance terms.

</details>

Membership needs a different error contract.

<a id="item-bloom"></a>
### 16. Bloom filters: an asymmetric membership answer

**Definition.** A Bloom filter sets $k$ hashed locations in an $m$-bit array per insertion and answers “possibly present” when every queried bit is set.

**Why it exists / intuition.** A negative answer avoids an exact lookup; a positive requires verification. The insertion-only structure never clears evidence.

```text
insert a -> set locations 3,4
insert b -> set locations 6,3
bits set: {3,4,6}; collisions share storage
```

**Worked example, by hand.** The measured digest positions are a:[3,4], b:[6,3]. Inserting both sets bits {3,4,6}; repeated setting of bit three changes nothing. Both inserted keys query true; c queries false.

Theorem: insertion-only Bloom filters have no false negatives, since insertion sets every future queried bit and nothing clears it. Under independent uniform hashes, a bit remains zero with probability $(1-1/m)^{kn}$. The usual false-positive approximation $(1-e^{-kn/m})^k$ also ignores dependence between query bits, treating them as independent. Its continuous optimum is $k\approx(m/n)\ln2$ before integer rounding; it is not an exact finite-size theorem. Historical source: [from docs: Bloom](https://doi.org/10.1145/362686.362692).

**In Python.**
Run `--item bloom`.

```python
f = Bloom(8, 2)
f.add('a'); f.add('b')
print(f.positions('a'), f.positions('b'))
print('a' in f, 'b' in f, 'c' in f, f.bits.bit_count())
```

**[run here]**

```text
[3, 4] [6, 3]
True True False 3
```

**Common mistakes.**
- Deleting a key by clearing its bits, possibly erasing another key's evidence.
- Treating “possibly present” as proof of membership.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): front-end filters before exact deduplication.

**Exercises.**
1. ★ How many bits are set in the example?
2. ★★ Why is reinsertion idempotent?
3. ★★ What happens when all bits are set?
4. ★★★ Derive the probability a fixed bit remains zero under the ideal hash model.

<details><summary>Solutions</summary>

1. Three: positions three, four and six.
2. Repeatedly setting the same bits leaves them set.
3. Every query becomes positive. The filter remains free of false negatives but saves no lookups.
4. Each independent uniform draw avoids a chosen bit with probability $1-1/m$. Multiplying over $kn$ draws gives $(1-1/m)^{kn}$. Independence and uniformity are assumptions, not consequences of using a deterministic digest.

</details>

Occupancy can also estimate cardinality.

<a id="item-distinct"></a>
### 17. Streaming distinct counts

**Definition.** Linear counting estimates distinct cardinality by $\widehat D=-m\log(Z/m)$, where $m$ buckets contain $Z>0$ zero bits after stable hashing.

**Why it exists / intuition.** Store occupied buckets instead of identities. Repeated keys revisit their bucket; new keys may fill empty ones.

```text
keys -> uniform stable hash -> occupancy bitmap -> count empty buckets
                                     duplicates do not create new evidence
```

**Worked example, by hand.** Eight buckets with two occupied leave six empty, fraction $6/8=3/4$. Estimate $-8\ln(3/4)$ as checked below. All-zero occupancy estimates zero; all-one occupancy reports infinity, meaning saturation rather than infinite true cardinality.

Independent uniform key hashes give expected empty fraction $(1-1/m)^D\approx e^{-D/m}$. Invert the approximation to obtain linear counting. A nonlinear inverse of an expectation is not generally an unbiased estimator. HyperLogLog instead combines registers of extreme leading-zero counts; it is not this formula applied to arbitrary registers. Its analysis is [from docs: Flajolet et al.](https://algo.inria.fr/flajolet/Publications/FlFuGaMe07.pdf).

**In Python.**
Run `--item distinct`.

```python
bits = [1, 0, 1, 0, 0, 0, 0, 0]
print(round(linear_count(bits), 6))
print(linear_count([0]*8), linear_count([1]*8))
```

**[run here]**

```text
2.301457
-0.0 inf
```

**Common mistakes.**
- Hashing each occurrence with a fresh random hash and thereby counting duplicates.
- Ignoring saturation or claiming unbiasedness from the occupancy derivation.

**Where you will use this.** [Chapter 39 §39.8](39_data_engineering.md#398-mixing-curriculum-repetition-and-contamination): estimating corpus diversity before storing every identity.

**Exercises.**
1. ★ What fraction of buckets remains empty?
2. ★★ How can compatible occupancy sketches be merged?
3. ★★ Why does a different hash seed prevent that merge?
4. ★★★ Prove that repeated identical keys do not affect the occupancy bitmap.

<details><summary>Solutions</summary>

1. $6/8=3/4$.
2. OR bitmaps with identical dimensions and hashes: a union bucket is occupied exactly when either input occupies it.
3. Different seeds can send one key to different positions, falsely creating additional occupancy evidence.
4. A stable hash always gives the key the same location. Its first occurrence sets that bit; later occurrences only set an already-set bit, changing nothing.

</details>

Heavy hitters retain selected identities.

<a id="item-heavy"></a>
### 18. Heavy hitters with Misra–Gries

**Definition.** Misra–Gries with parameter $k\ge2$ retains at most $k-1$ counters and every stream key whose frequency exceeds $N/k$, for stream length $N$.

**Why it exists / intuition.** Cancel groups of distinct occurrences when the table fills. A sufficiently frequent key cannot disappear entirely; retained counts are lower bounds.

```text
tracked key -> increment
free slot   -> insert count one
full table, unseen key -> decrement every counter, drop zeros
```

**Worked example, by hand.** With two counters, abacada reaches {a:2,b:1}, then c cancels a,b,c, leaving {a:1}. Next a increments, d occupies the free slot, and final a gives {a:3,d:1}. Exact verification gives a:4,d:1; only a exceeds $7/3$.

Theorem: every frequency above $N/k$ survives. Each decrement cancels $k$ distinct occurrences, so at most $N/k$ decrements occur. A key loses at most one occurrence per decrement; a heavier key cannot disappear. Counters undercount by at most that decrement count. Each decrement costs $O(k)$, but total decremented counters are bounded by stream length, giving amortized linear dictionary work and $O(k)$ storage. Original: [Misra–Gries](https://www.cs.utexas.edu/~misra/scannedPdf.dir/FindRepeatedElements.pdf).

**In Python.**
Run `--item heavy`.

```python
stream = list('abacada')
candidates = misra_gries(stream, 3)
print(candidates)
print({x:stream.count(x) for x in candidates})
```

**[run here]**

```text
{'a': 3, 'd': 1}
{'a': 4, 'd': 1}
```

**Common mistakes.**
- Returning candidate counters as exact corpus frequencies.
- Assuming every surviving candidate is above the threshold.

**Where you will use this.** [Chapter 39 §39.8](39_data_engineering.md#398-mixing-curriculum-repetition-and-contamination): identify dominant sources or repeated records using bounded state. This is not MoE load balancing itself.

**Exercises.**
1. ★ Which example candidate is not heavy?
2. ★★ Why is a second pass useful?
3. ★★ What is the maximum number of strictly-above-$N/k$ keys?
4. ★★★ Prove that maximum.

<details><summary>Solutions</summary>

1. d occurs once, below $7/3$.
2. Exact candidate counts remove survivors that fail the threshold.
3. At most $k-1$.
4. If $k$ distinct keys each exceeded $N/k$, their total frequencies would exceed $N$, contradicting stream length. Strict inequality matters: exactly-threshold keys can number $k$.

</details>

Finite precision introduces approximation even without discarding inputs.

<a id="chapter-d"></a>
## Chapter D: Compute with finite resources and finite precision

> **Mental model.** An exact algebraic identity is a specification, not a floating-point error bound. Report the arithmetic representation, work count and measured error separately. A small residual certifies an equation, not necessarily your intended eigenvalue.

<a id="item-kahan"></a>
### 19. Kahan compensated summation

**Definition.** Kahan summation maintains sum $s$ and correction $c$: compute $y=x-c$, $t=s+y$, $c=(t-s)-y$, then $s=t$, in the selected floating-point format.

**Why it exists / intuition.** Small increments can round away beside a large sum. Compensation carries lost low-order information into later additions, without guaranteeing exactness.

```text
large sum + tiny increment -> rounded sum unchanged
lost increment -> correction -> next update carries it forward
```

**Worked example, by hand.** Float32 spacing near $10^8$ is eight. Adding eight isolated ones sequentially loses every increment. Kahan's first one gives $y=1$, unchanged $t$, correction $c=-1$; the second gives $y=2,c=-2$. Accumulated correction eventually crosses a rounding boundary, producing $100000008$, the exact represented-input sum. Use an explicit sequential baseline because NumPy reductions may reorder additions.

This demonstrates compensation, not universal correct rounding. Overflow, underflow, cancellation and compiler reassociation need separate analysis. Rigorous summation bounds are [from docs: Higham, Accuracy and Stability of Numerical Algorithms](https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/).

**In Python.**
Run `--item kahan`.

```python
values = np.array([1e8, 1., 1., 1., 1., 1., 1., 1., 1.], dtype=np.float32)
s = np.float32(0)
for x in values: s = np.float32(s+x)
print(float(s), kahan(values), math.fsum(map(float, values)))
```

**[run here]**

```text
100000000.0 100000008.0 100000008.0
```

**Common mistakes.**
- Allowing an optimizer to reassociate the correction expression away.
- Comparing sums of different already-rounded input arrays.

**Where you will use this.** [Chapter 40 §40.2](40_numerics_and_mixed_precision.md#402-rounding-and-error-where-the-information-disappears): reduction order and precision. Transformer Eq. 1 contains reductions whose numerical evaluation is a separate concern from their exact formula.

**Exercises.**
1. ★ What is the exact sum of the represented example inputs?
2. ★★ Why does ordinary sequential float32 lose each one?
3. ★★ Does a float64 accumulator repair errors already present in stored data?
4. ★★★ Prove permutation invariance in exact arithmetic and explain why its proof fails for rounded addition.

<details><summary>Solutions</summary>

1. $100000008$.
2. One is below half the local spacing; each isolated update rounds back to the old sum.
3. No; wider accumulation reduces new error but cannot reconstruct previously discarded input information.
4. Exact associativity and commutativity permit adjacent exchanges and regroupings, hence every permutation. Rounded addition can violate associativity because intermediate rounding depends on magnitude, so that proof step fails.

</details>

Repeated matrix products reveal convergence and residuals.

<a id="item-power"></a>
### 20. Power iteration and an eigenpair residual

**Definition.** Power iteration computes $x_{t+1}=Ax_t/\|Ax_t\|_2$ for nonzero products. Its Rayleigh quotient is $\rho=x^\top Ax/(x^\top x)$; eigenpair residual is $Ax-\rho x$.

**Why it exists / intuition.** Multiplication amplifies eigen-directions by their eigenvalue magnitudes. Normalization controls scale but cannot restore a missing initial component.

```text
A = diag(2,1)
[1,1] -> direction [2,1] -> direction [4,1] -> ...
ratio of unwanted to wanted coordinate halves each step
```

**Worked example, by hand.** Start with [1,1]. After two normalized products the direction is $[4,1]/\sqrt{17}$. Its quotient is $(2·16+1)/17=33/17$. Subtracting that multiple from $Ax$ gives coordinates $[4,-16]/(17\sqrt{17})$, so residual norm is $4/17$. The printed decimal values check these exact expressions. Starting instead at [0,1] stays in the wrong eigendirection forever, even though its residual is zero.

Theorem: for a real symmetric matrix with $|\lambda_1|>|\lambda_2|\ge\cdots$, a nonzero initial component in the first eigendirection, and nonzero $\lambda_1$, the normalized iterates converge in direction to that eigenspace. Expand $x_0=\sum_i c_iq_i$ in an orthonormal eigenbasis. After $t$ products, relative unwanted coefficients are $(c_i/c_1)(\lambda_i/\lambda_1)^t$, which tend to zero. A negative dominant eigenvalue can flip the vector sign; the line still converges. Non-normal matrices require more careful analysis.

**In Python.**
Run `--item power`.

```python
A = np.diag([2., 1.])
x = power(A, [1., 1.], 2)
print(np.round(x, 6).tolist())
print(round(float(x @ A @ x), 6), round(float(np.linalg.norm(A@x-(x@A@x)*x)), 6))
```

**[run here]**

```text
[0.970143, 0.242536]
1.941176 0.235294
```

**Common mistakes.**
- Reporting the iteration cap as convergence.
- Forgetting to test a zero start or zero product before normalizing.

**Where you will use this.** [Math 2 §Chapter C](00_math_foundations_2_linear_algebra.md#chapter-c-geometry-of-a-map); the [prereq eigen-iteration lesson](../prereq/lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) gives fuller conditions. This is separate from Transformer attention normalization.

**Exercises.**
1. ★ Give the direction after one product.
2. ★★ What fails for the start [0,1]?
3. ★★ What happens for diag(1,-1) and start [1,1]?
4. ★★★ Prove the geometric rate in eigenbasis coordinates.

<details><summary>Solutions</summary>

1. $[2,1]/\sqrt5$.
2. The dominant component starts zero and remains zero.
3. Directions alternate between [1,1] and [1,-1]; strict magnitude dominance fails.
4. Divide coefficients of $A^tx_0$ by $c_1\lambda_1^t$. The outside norm is at most $(\sum_{i>1}|c_i/c_1|^2)^{1/2}|\lambda_2/\lambda_1|^t$. Normalization preserves this component ratio, proving geometric direction convergence under the stated premises.

</details>

Known exponents permit faster multiplication schedules.

<a id="item-binexp"></a>
### 21. Binary exponentiation

**Definition.** Binary exponentiation computes a nonnegative integer power by repeated squaring and multiplication according to exponent bits, for any associative multiplication with identity.

**Why it exists / intuition.** Squaring doubles the represented exponent. Process binary places rather than repeating one multiplication per exponent unit.

```text
5 = binary 101
3^5 = 3^(1+4) = 3 * (3^2)^2
```

**Worked example, by hand.** Start accumulator one, base three, exponent five (binary 101). Its low bit sets accumulator three; squaring gives base nine, exponent two. The zero bit leaves accumulator unchanged; squaring gives 81, exponent one. Multiply $3·81=243$ and finish. Modulo seven the result is five; exponent zero returns one.

Theorem: invariant $ra^n=a_0^{n_0}$ proves correctness. For $n=2q$, square $a$ and replace $n$ by $q$. For $n=2q+1$, additionally multiply $r$ by $a$. Both preserve the invariant; at zero exponent $r$ is the answer. There are $O(\log n)$ multiplications, not constant-cost bit operations. Modular reduction controls operand size.

**In Python.**
Run `--item binexp`.

```python
print(binary_power(3, 5))
print(binary_power(3, 5, 7))
print(binary_power(3, 0))
```

**[run here]**

```text
243
5
1
```

**Common mistakes.**
- Claiming logarithmic bit complexity from a logarithmic multiplication count.
- Applying the identity to a nonassociative rounded operation without discussing error.

**Where you will use this.** [Chapter 25 §25.8](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution): powers of a fixed transition matrix describe state propagation. Transformer §3.5 uses powers $10000^{2i/d_\text{model}}$ in positional frequencies, but does not prescribe this algorithm.

**Exercises.**
1. ★ Write five in binary.
2. ★★ Why reduce after every modular product?
3. ★★ What changes for matrix powers?
4. ★★★ Prove correctness for an associative noncommutative multiplication.

<details><summary>Solutions</summary>

1. 101, representing one plus four.
2. Modular reduction preserves residues while limiting intermediate bit lengths.
3. Use square matrix multiplication and an identity matrix; count each product’s own cost.
4. All factors are powers of the same base. Associativity establishes $a^pa^q=a^{p+q}$ without exchanging unrelated factors. The even/odd invariant proof therefore applies even when general multiplication is noncommutative.

</details>

Graph structure changes how partial results are organized.

<a id="chapter-e"></a>
## Chapter E: Traverse relationships

> **Mental model.** Graph algorithms organize partial knowledge. A frontier entry, a component representative and a probability vector each has a different invariant. Prove the invariant for the representation you actually use.

<a id="item-dijkstra"></a>
### 22. Dijkstra and A*: shortest paths with a contract

**Definition.** Dijkstra settles minimum tentative source distances with nonnegative edge weights. A* instead prioritizes $f(v)=g(v)+h(v)$, with discovered cost $g$ and remaining-cost estimate $h$.

**Why it exists / intuition.** A priority queue selects a promising route. A* needs a justified lower-bound heuristic; an arbitrary learned score supplies no shortest-path certificate.

```text
s --2--> a --1--> t
 \-------5------>/
first tentative t=5; relaxation through a improves it to 3
```

**Worked example, by hand.** Expanding s finds a at two and t at five. Pop a, relax $2+1=3$, then pop t at three. Consistent heuristic values $h(s)=3,h(a)=1,h(t)=0$ give optimal-prefix priorities three. Ignore stale entries whose stored distance is obsolete.

Theorem: Dijkstra's minimum tentative unsettled distance is final. An allegedly shorter path has a first unsettled vertex after a settled predecessor; relaxation already gives that prefix's cost. Nonnegative remaining edges contradict the selected minimum. A* inherits this proof under reweighting $w'=w+h(v)-h(u)\ge0$ when $h(u)\le w+h(v)$ and $h(goal)=0$. Lazy heap duplicates give $O((V+E)\log(V+E))$ time.

**In Python.**
Run `--item dijkstra`.

```python
g = {'s':[('a', 2), ('t', 5)], 'a':[('t', 1)], 't':[]}
print(shortest(g, 's', 't'))
print(shortest(g, 's', 't', {'s':3, 'a':1, 't':0}.__getitem__))
```

**[run here]**

```text
3
3
```

**Common mistakes.**
- Returning as soon as the goal is discovered rather than popped.
- Using a heuristic that can overestimate without changing the guarantee.

**Where you will use this.** [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer): bounded-cost planning. Language-model scores are not automatically admissible cost heuristics.

**Exercises.**
1. ★ Give the shortest path and cost.
2. ★★ Why is initial goal cost five not final?
3. ★★ What does $h=0$ recover?
4. ★★★ Show consistency implies admissibility along a path to the goal.

<details><summary>Solutions</summary>

1. s,a,t, with cost three.
2. Discovery records one route, not exclusion of cheaper routes through unsettled vertices.
3. Dijkstra: priority is accumulated cost.
4. Sum $h(v_i)-h(v_{i+1})\le w(v_i,v_{i+1})$ along any goal path. The left telescopes to $h(start)$ because $h(goal)=0$. Thus $h(start)$ is at most every goal-path cost, including the optimum.

</details>

Connectivity alone needs less information than distance.

<a id="item-union"></a>
### 23. Union–find and a boundary with max-flow

**Definition.** Disjoint-set union represents a partition using `find(x)` for a representative and `union(a,b)` to merge components; balancing and path compression accelerate operations. The code uses path halving, a one-pass compression variant that points each visited node at its grandparent; the amortized bound stated below holds for it too (Tarjan and van Leeuwen, 1984).

**Why it exists / intuition.** Undirected edge insertion only merges connectivity components. Maintain the partition instead of rerunning search; representatives are internal identifiers.

```text
{0} {1} {2} {3}
{0,1} {2,3}
{0,1,2,3}
```

**Worked example, by hand.** Union zero with one, then two with three. Both operations join distinct components. Union one with two joins the two pairs, producing one component of size four. Union zero with three finds the same representative and reports no new merge.

Theorem: replacing a node's parent by an ancestor preserves the represented partition. Its old and new parent chains terminate at the same root; no node acquires a path to another root. Union of two roots then merges exactly their two components. The stronger amortized $O(\alpha(n))$ operation bound requires both balancing and compression; the bound is stated [from docs: Princeton union–find reference](https://algs4.cs.princeton.edu/15uf/). The inverse-Ackermann function $\alpha$ grows extremely slowly, but that does not make every individual operation literally constant.

Max-flow solves a different graph problem: maximize source-to-sink flow subject to edge capacities and conservation at intermediate vertices. Residual reverse edges let an augmenting-path algorithm undo earlier routing choices. The max-flow/min-cut theorem equates maximum feasible flow to minimum separating-cut capacity; a full proof and algorithms are [from docs: Princeton max-flow reference](https://algs4.cs.princeton.edu/64maxflow/). Union–find alone cannot enforce capacities or conservation.

**In Python.**
Run `--item union`.

```python
u = UnionFind(4)
print(u.union(0, 1), u.union(2, 3), u.union(1, 2), u.union(0, 3))
print([u.find(i) for i in range(4)])
```

**[run here]**

```text
True True True False
[0, 0, 0, 0]
```

**Common mistakes.**
- Treating near-duplicate connectivity as transitive proof of semantic identity.
- Expecting ordinary union–find to handle arbitrary edge deletion.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): grouping candidate duplicate edges.

**Exercises.**
1. ★ How many successful merges occur above?
2. ★★ How does union by size constrain depth without compression?
3. ★★ Why does a failed union detect a cycle when inserting an undirected edge?
4. ★★★ Prove the depth bound for union by size alone.

<details><summary>Solutions</summary>

1. Three; the fourth endpoints already share a component.
2. A root is attached only to a component at least as large.
3. The endpoints already have a path; adding their edge closes a cycle under the specified graph convention.
4. Each depth increase at least doubles the element’s containing component. Starting from size one, at most $\lfloor\log_2n\rfloor$ doublings fit within $n$ elements. Compression only shortens paths.

</details>

Ranking retains a weighted transition process.

<a id="item-pagerank"></a>
### 24. PageRank as a convergent power iteration

**Definition.** For nonnegative column-stochastic $P$, probability vector $v$ and $0\le\alpha<1$, PageRank satisfies $p=\alpha Pp+(1-\alpha)v$.

**Why it exists / intuition.** A walker follows links or restarts. Teleportation resolves trapping and periodicity; dangling nodes need an outgoing-distribution policy.

```text
current rank -> distribute through outgoing links -> mix with restart mass
```

**Worked example, by hand.** For $P=[[0,.5],[1,.5]]$, start [.5,.5], damping .8 and uniform restart. Multiplication gives [.25,.75]; mixing gives [.3,.7]. Multiplying again gives [.35,.65], then mixing [.38,.62]. These are iterates, not a convergence declaration.

Theorem: PageRank has a unique fixed point and converges. Triangle inequality and column sums give $\|Pz\|_1\le\|z\|_1$, so differences contract by $\alpha<1$. The convergent series $(1-\alpha)\sum_{t\ge0}\alpha^tP^tv$ constructs a probability fixed point. Contraction proves uniqueness and convergence from any initial probability vector. Sparse iteration costs $O(V+E)$ rather than dense $O(V^2)$.

**In Python.**
Run `--item pagerank`.

```python
P = np.array([[0., .5], [1., .5]])
print(np.round(pagerank(P, steps=1), 4).tolist())
print(np.round(pagerank(P, steps=2), 4).tolist())
```

**[run here]**

```text
[0.3, 0.7]
[0.38, 0.62]
```

**Common mistakes.**
- Mixing row-stochastic and column-stochastic conventions.
- Calling a fixed iteration budget a residual-based stopping criterion.

**Where you will use this.** [Chapter 35 §35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library): graph-based ranking is a complementary retrieval idea, not a substitute for evaluating relevance.

**Exercises.**
1. ★ Check the first updated vector sums to one.
2. ★★ What happens when $\alpha=0$?
3. ★★ Why does $\alpha=1$ remove the contraction guarantee?
4. ★★★ Derive a fixed-point error bound from update residual $r=\|F(p)-p\|_1$.

<details><summary>Solutions</summary>

1. $.3+.7=1$.
2. Every update returns the restart distribution $v$.
3. The factor becomes one, allowing periodic motion or multiple stationary distributions.
4. For fixed point $p_*$, triangle inequality gives $\|p-p_*\|_1\le r+\|F(p)-F(p_*)\|_1\le r+\alpha\|p-p_*\|_1$. Subtract the last term and divide by $1-\alpha$ to obtain $r/(1-\alpha)$.

</details>

Text algorithms reuse earlier comparisons.

<a id="chapter-f"></a>
## Chapter F: Index, select and represent

> **Mental model.** Avoiding work requires information: known string borders, sorted suffixes, partition counts or packed bit fields. State which information the preprocessing retained and what it costs to maintain.

<a id="item-strings"></a>
### 25. KMP and Rabin–Karp

**Definition.** KMP uses prefix function $\pi[i]$, the longest proper prefix also suffixing the pattern through $i$. Rabin–Karp rolls substring hashes and verifies candidate matches.

**Why it exists / intuition.** KMP reuses exact overlap information after failure. Rabin–Karp reuses a fingerprint, requiring collision checks for exactness.

```text
text:    a b a b a b
pattern: a b a b
             a b a b   overlap is already known
```

**Worked example, by hand.** Pattern abab has prefix values [0,0,1,2]. At its last position, ab is both a proper prefix and suffix. After a match at text position zero, retaining matched length two permits another match at position two without restarting from scratch. The output is [0,2]. For rolling hashes, write $H_i=\sum_{j=0}^{m-1}\mathrm{ord}(s_{i+j})b^{m-1-j}\pmod q$. Remove the outgoing contribution, multiply by $b$, and add the incoming character: $H_{i+1}=((H_i-\mathrm{ord}(s_i)b^{m-1})b+\mathrm{ord}(s_{i+m}))\bmod q$. Even the deliberately tiny modulus in the check remains correct because candidate matches are verified.

Theorem: KMP reports every occurrence in $O(n+m)$ character comparisons. On mismatch, only borders of the already matched prefix can remain viable, and the prefix chain enumerates them in decreasing length. No viable start is skipped. The matched length increases at most once per processed character; each fallback decreases it, bounding total fallback work linearly. Rabin–Karp's rolling updates are constant arithmetic work per window, but collision verification and outputting many long matches can produce $O(nm)$ character work.

**In Python.**
Run `--item strings`.

```python
print(prefix_function('abab'))
print(kmp('ababab', 'abab'))
print(rabin_karp('ababab', 'abab', modulus=2))
```

**[run here]**

```text
[0, 0, 1, 2]
[0, 2]
[0, 2]
```

**Common mistakes.**
- Accepting equal hashes without comparing strings when exactness is required.
- Losing overlapping matches by resetting KMP to zero after every hit.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): exact markers and text filters before training. Transformer attention does not implement exact string matching.

**Exercises.**
1. ★ Give the final prefix-function entry.
2. ★★ Why retain matched length two after abab?
3. ★★ What should empty-pattern matching return under our convention?
4. ★★★ Derive the rolling-hash update.

<details><summary>Solutions</summary>

1. Two, the border ab.
2. The final ab already matches the next candidate’s first two symbols.
3. Every boundary: zero through text length.
4. Subtract the outgoing character times $b^{m-1}$. Multiply the remaining polynomial by $b$ to shift its powers, then add the incoming character at power zero. Modular reduction preserves these operations.

</details>

Many queries can justify preprocessing the corpus.

<a id="item-suffix"></a>
### 26. Suffix arrays as a reusable text index

**Definition.** A length-$n$ string’s suffix array is the permutation of indices $0,\ldots,n-1$ ordering suffixes $s[i:]$ lexicographically.

**Why it exists / intuition.** Preprocess the corpus once for repeated queries. Suffixes beginning with a pattern occupy one interval in sorted order.

```text
banana suffix order:
a < ana < anana < banana < na < nana
5    3      1       0      4     2
```

**Worked example, by hand.** For banana, a-prefixed suffixes precede b and n. Prefix order gives a<ana<anana and na<nana, hence indices [5,3,1,0,4,2]. Pattern ana matches adjacent suffix-array entries at original starts three and one.

Theorem: suffixes beginning with a pattern form an interval. A suffix first differing earlier by a smaller or larger character falls outside the endpoints; a shorter proper prefix precedes them. Thus binary boundary searches suffice. Our slicing implementation stores $O(n^2)$ characters and has conservative $O(n^2\log n)$ comparison work. Prefix doubling sorts pairs of growing substring ranks: $O(n\log^2n)$ with comparison sorting, $O(n\log n)$ with appropriate integer sorting—not the slicing code's bounds.

**In Python.**
Run `--item suffix`.

```python
s = 'banana'
sa = suffix_array(s)
print(sa)
print([s[i:] for i in sa])
```

**[run here]**

```text
[5, 3, 1, 0, 4, 2]
['a', 'ana', 'anana', 'banana', 'na', 'nana']
```

**Common mistakes.**
- Reporting sorted suffix strings as the compact suffix-array representation.
- Confusing lexicographic output order with ascending occurrence positions.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii): repeated-substring analysis and corpus inspection.

**Exercises.**
1. ★ Which suffix begins at position four?
2. ★★ Where does ana occur in banana?
3. ★★ Why are Python suffix slices expensive?
4. ★★★ Prove every repeated substring is a common prefix of two suffixes.

<details><summary>Solutions</summary>

1. na.
2. Positions one and three; sort positions when text order is required.
3. Slices copy characters whose total length is quadratic. Integer-index output does not eliminate materialized sort-key strings.
4. A substring’s occurrence at index $i$ means suffix $s[i:]$ starts with it. Two occurrences therefore provide two suffixes sharing that prefix. Conversely such a shared prefix occurs at both starts, including overlapping starts.

</details>

BPE makes changing-index costs visible.

<a id="item-bpe"></a>
### 27. BPE merge-loop complexity

**Definition.** A BPE training round counts adjacent pairs, chooses a most frequent pair with a fixed tie rule, and replaces its nonoverlapping occurrences.

**Why it exists / intuition.** Each merge changes the next counts. Counting and sorting pairs only once does not implement iterative BPE training.

```text
[a b a b] -> choose (a,b) -> [ab ab] -> choose (ab,ab) -> [abab]
```

**Worked example, by hand.** In abab, pairs ab,ba,ab give ab count two. Replacing both yields [ab,ab]; its sole pair then yields [abab]. Pair visits total $3+1=4$. In aaa, two counted aa positions overlap: left-to-right replacement yields [aa,a]. Ties choose the lexicographically least pair.

For $M$ rounds and $N$ initial symbols, rescanning costs at most $O(MN)$ pair visits because length never grows. That model assumes constant-cost token IDs and dictionary operations. Here concatenated Python strings add character costs. Incremental occurrence lists and heaps can reduce rescanning, but stale counts and tie/overlap rules must remain correct. The benchmark records both visits and time.

**In Python.**
Run `--item bpe`.

```python
tokens, merges, scans = bpe(list('abab'), 2)
print(tokens, merges, scans)
print(bpe(list('aaa'), 1))
```

**[run here]**

```text
['abab'] [('a', 'b'), ('ab', 'ab')] 4
(['aa', 'a'], [('a', 'a')], 2)
```

**Common mistakes.**
- Equating overlapping pair count with the number of replacements.
- Claiming $O(MN)$ bounds every byte operation in string-based code.

**Where you will use this.** [Chapter 14 §§14.2–14.3](14_tokenization_from_scratch.md#142-the-bpe-training-algorithm-step-by-step); Transformer §5.1 specifies BPE preprocessing, without a training-complexity equation.

**Exercises.**
1. ★ Count pair visits in the worked example.
2. ★★ Explain the result for aaa.
3. ★★ What should a benchmark vary independently?
4. ★★★ Prove the pair-visit upper bound.

<details><summary>Solutions</summary>

1. Three plus one equals four.
2. The first merge consumes two symbols, leaving one; overlapping occurrences cannot reuse the middle symbol.
3. Vary initial length and merge count separately while fixing generator, alphabet and timing policy; include different repetition patterns.
4. Round $r$ visits at most $N_r-1$ adjacent positions. Merges never increase length, so $N_r\le N$. Summing at most $M$ rounds gives $M\max(N-1,0)$ as an upper bound, not a universal matching lower bound.

</details>

Selection need not fully sort.

<a id="item-select"></a>
### 28. Order statistics, quickselect and nucleus sampling

**Definition.** The zero-based rank-$k$ order statistic is sorted position $k$. Quickselect partitions toward that rank. Nucleus sampling retains the shortest descending-probability prefix reaching mass $p$.

**Why it exists / intuition.** A rank may be selected without a full sort. A probability-mass boundary is related, but cannot be determined from a rank alone.

```text
[4 1 3 2] -> partition -> only recurse toward rank 2
[.5 .3 .2], p=.7 -> cumulative [.5 .8 1.] -> keep first two
```

**Worked example, by hand.** Rank two of [4,1,3,2] is three. Partitioning around three gives lower [1,2], equal [3], upper [4]; lower size two places the rank in the equal group. For [.5,.3,.2] at threshold .7, cumulative .5 fails and .8 succeeds: retain [0,1], renormalizing by .8. Threshold .5 keeps only zero.

Theorem: random-pivot quickselect has expected linear work. At least half the pivot ranks lie in the middle half, shrinking either surviving side to roughly three quarters. Expected waiting for such progress is at most two partitions; summing geometric work gives $O(n)$. Worst case is quadratic. Median-of-medians guarantees $T(n)\le T(n/5)+T(7n/10+O(1))+O(n)=O(n)$; proof [from docs: MIT selection](https://live.ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/7c15f31b5a1aa1991313d1b4544cc137_MIT6_046JS15_Recitation1.pdf).

**In Python.**
Run `--item select`.

```python
print(quickselect([4, 1, 3, 2], 2))
print(top_p([.5, .3, .2], .7))
print(top_p([.5, .3, .2], .5))
```

**[run here]**

```text
3
[0, 1]
[0]
```

**Common mistakes.**
- Forgetting duplicates require an equal partition.
- Removing the probability that crosses the top-$p$ threshold.

**Where you will use this.** [Chapter 19 §Step 7](19_build_a_modern_gpt.md#step-7-sampling-and-generate) and [Chapter 16 §16.9](16_probability_and_information_theory.md#169-sampling-is-an-operation-on-a-distribution). The original Transformer paper uses beam decoding in §6.1, not nucleus sampling.

**Exercises.**
1. ★ Give rank two in the example.
2. ★★ Why renormalize the retained probabilities?
3. ★★ What happens on an all-equal quickselect input?
4. ★★★ Explain why partitioning preserves the desired rank.

<details><summary>Solutions</summary>

1. Three.
2. Retained mass is .8; divide by it to obtain probabilities summing to one.
3. Every rank lies in the equal partition, so one partition suffices.
4. All lower values precede equal values, which precede upper values. Lower-region ranks stay unchanged; equal-region ranks return the pivot; upper-region ranks subtract both earlier region sizes. These disjoint cases cover every valid rank.

</details>

Packing concerns representation rather than logical selection.

<a id="item-bits"></a>
### 29. Masks, population count and int4 packing

**Definition.** A mask encodes a subset of bit positions; popcount counts members. Signed int4 packing stores $[-8,7]$ values as two’s-complement four-bit nibbles, two per byte.

**Why it exists / intuition.** Storage and value are different contracts. A decoder needs signedness, field order and quantization metadata; packing alone does not define quantization.

```text
byte: [high nibble][low nibble]
       second value first value
-1 -> 1111; 7 -> 0111; packed byte -> 01111111
```

**Worked example, by hand.** Minus one's low nibble is 15; seven shifted four places is 112. OR gives byte 127. Minus eight paired with zero gives byte eight. Unpack using mask 15 and a four-bit shift; subtract sixteen from nibbles at least eight, recovering [-1,7,-8,0]. Masks 1010 and 1100 intersect as 1000, unite as 1110; 1010 has two set bits.

Theorem: the signed-nibble round trip is exact. Nonnegative values below eight remain unchanged. Negative values map to $16+x\in[8,15]$, then subtracting sixteen restores $x$. Disjoint four-bit fields cannot interfere. This proves representation correctness, not real-weight quantization accuracy.

**In Python.**
Run `--item bits`.

```python
packed = pack_int4([-1, 7, -8, 0])
print(packed, unpack_int4(packed))
print((0b1010 & 0b1100), (0b1010 | 0b1100), (0b1010).bit_count())
```

**[run here]**

```text
[127, 8] [-1, 7, -8, 0]
8 14 2
```

**Common mistakes.**
- Treating Python's unlimited-width negative integers as unsigned fixed-width bytes.
- Forgetting which nibble holds the first value.
- Advertising a storage reduction as a measured inference speedup.

**Where you will use this.** [Chapter 41 §41.2](41_quantization_and_deployment.md#412-uniform-quantization-from-scratch). Transformer Eq. 2 defines weight matrices mathematically; it does not prescribe their packed representation.

**Exercises.**
1. ★ Decode byte 127 using the specified order.
2. ★★ Why reject an odd number of input values in this interface?
3. ★★ What metadata is needed for affine quantization?
4. ★★★ Prove $x\mathbin{\&}(x-1)$ clears exactly the lowest set bit for positive integers.

<details><summary>Solutions</summary>

1. Low nibble 15 decodes as minus one; high nibble seven as seven.
2. A partial byte requires logical-length and padding conventions. This interface rejects ambiguity.
3. Scale, zero point, group layout, signedness, nibble order and tensor shape.
4. Subtracting one clears the lowest one and changes all lower zeros to ones, leaving higher bits unchanged. AND with the original preserves higher bits and clears that lowest one and every lower position.

</details>

Coordination can invalidate otherwise correct operations.

<a id="chapter-g"></a>
## Chapter G: Coordinate shared state

> **Mental model.** A systems algorithm includes the order in which operations become visible. Define ownership, time and capacity before discussing speed. One fast container operation does not make a multi-operation transaction correct.

<a id="item-concurrency"></a>
### 30. Threads, processes, async and data-loader workers

**Definition.** Concurrency overlaps task progress; parallelism executes simultaneously. Threads share process memory, processes separate address spaces, and async tasks cooperate at suspension points such as `await`.

**Why it exists / intuition.** Workers can hide waiting but add overhead. A race makes correctness depend on uncontrolled access order.

```text
thread A: read 0 ---- wait ---- write 1
thread B: read 0 ---- wait ---- write 1
two requested increments, one final increment
```

**Worked example, by hand.** Both threads read the initial zero. A barrier forces both reads to finish before either write. Each computes zero plus one and writes one, so the final value is one. A lock around the entire read-modify-write makes one thread finish before the other reads, producing two. The barrier is only a demonstration of a legal bad interleaving; the lock version must not wait on that barrier while holding the lock.

On ordinary GIL-enabled CPython, only one thread executes Python bytecode at a time; this does not make compound application transactions atomic. Native libraries may release the GIL, and optional free-threaded builds change the execution model [from docs: Python threading](https://docs.python.org/3/library/threading.html). Processes bypass the shared-interpreter bottleneck but serialize tasks and results. Async is useful for many waiting operations; a blocking CPU loop stalls its event loop. Our CPU DataLoader reads six integers in batches of two, with zero and two spawned workers, yielding the same batches. It demonstrates behavior, not a throughput claim. Worker startup, picklability and iterable-dataset sharding are documented [from docs: PyTorch data loading](https://docs.pytorch.org/docs/stable/data.html).

`loader_values` uses `range(6)` as its dataset and the picklable built-in `list` to collect each batch. The workers send ordinary Python values. This lets us inspect process scheduling separately from tensor storage sharing. A tensor-based loader also needs PyTorch's shared-memory and local communication facilities; a restricted environment can support Python batches while blocking tensor transfer. Matching these lists checks ordering and coverage. It does not test tensor transfer or prove a speedup.

The helper gives spawned workers a positive batch timeout. PyTorch raises `RuntimeError` if a batch does not arrive within that wait [from docs: DataLoader timeout](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader). A zero-worker loader runs in the main process and uses no worker timeout. If the spawned example fails, first check the zero-worker result, then read the worker error. Run this script in an environment that permits child processes and their communication. Do not interpret a timeout as a valid batch or silently replace two workers with zero. This timeout bounds each batch wait; it is not a deadline for the entire script or process startup.

The helper also shuts down its workers before returning or propagating a batch error. A saved exception includes a traceback, which can keep the loader iterator alive. Waiting for that iterator to be garbage collected can therefore leave workers running after a caught error. Explicit cleanup lets you retain the error for diagnosis without retaining live workers. A secondary shutdown failure is attached to the original error as a note, so you can see both problems.

**In Python.**
Run `--item concurrency`.

```python
print(race_demo(False), race_demo(True))
print(loader_values(workers=0))
print(loader_values(workers=2))
```

**[run here]**

```text
1 2
[[0, 1], [2, 3], [4, 5]]
[[0, 1], [2, 3], [4, 5]]
```

**Common mistakes.**
- Relying on the GIL instead of protecting a compound invariant.
- Launching spawned workers from an unguarded top-level script.
- Duplicating an iterable stream in every worker without sharding it.

**Where you will use this.** [Chapter 39 §39.6](39_data_engineering.md#396-loaders-document-boundaries-and-sequence-packing). The Transformer paper's §5.2 training hardware is not a Python-concurrency specification.

**Exercises.**
1. ★ Explain the lost update.
2. ★★ Why compare loader outputs before benchmarking workers?
3. ★★ Choose async or processes for pure Python CPU work and justify.
4. ★★★ Prove a lock preserves a counter increment under serialized, successful operations.

<details><summary>Solutions</summary>

1. Both writes use the same old value, losing one logically separate increment.
2. Throughput is meaningless if coverage or ordering violates the data contract.
3. Processes provide separate interpreters for parallel CPU work; async alone cannot parallelize a blocking Python loop.
4. Mutual exclusion orders successful critical sections. Inductively each reads the count after the previous section, increments once and publishes before release. After $n$ sections the increase is $n$, assuming every writer uses the lock.

</details>

A lock protects transitions; it does not choose cache policy.

<a id="item-lru"></a>
### 31. LRU caches and recency invariants

**Definition.** A capacity-$C$ least-recently-used cache refreshes recency on successful reads and updates, evicting the oldest entry when insertion exceeds capacity.

**Why it exists / intuition.** LRU predicts reuse from recent access. A scan larger than capacity can defeat that prediction.

```text
least recent -> most recent
put a, put b: [a b]
get a:       [b a]
put c:       [a c]  (evict b)
```

**Worked example, by hand.** Capacity two: insert a:1,b:2, giving [a,b]. Reading a returns one and changes order to [b,a]. Insert c:3, temporarily [b,a,c]; evict b, leaving [a,c]. Reading b misses. Updates refresh without adding a slot; capacity zero retains nothing.

Hash lookup plus a doubly linked recency list gives expected constant-time operations and $O(C)$ entries; OrderedDict implements this here. Theorem: tail-moving preserves increasing last-access order. Other entries keep their times and relative order; the accessed entry receives the latest time. Thus deleting the head evicts precisely the least recently used entry, without asserting good hit rate on every workload.

**In Python.**
Run `--item lru`.

```python
c = LRU(2)
c.put('a', 1); c.put('b', 2)
print(c.get('a'))
c.put('c', 3)
print(list(c.data), c.get('b'))
```

**[run here]**

```text
1
['a', 'c'] None
```

**Common mistakes.**
- Forgetting that a successful read changes recency.
- Calling a compound get/compute/put sequence thread-safe because individual container methods happen to be safe.

**Where you will use this.** [Chapter 35 §35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library): caching retrieved documents or embeddings. KV-cache eviction has separate positional and model semantics; it is not automatically ordinary LRU.

**Exercises.**
1. ★ Which key is evicted above?
2. ★★ Why is a plain list inefficient for arbitrary-key recency updates?
3. ★★ Give a workload that defeats a small LRU cache.
4. ★★★ Prove the capacity invariant after put.

<details><summary>Solutions</summary>

1. b; reading a refreshed it.
2. Finding or shifting an interior list entry is linear without separate direct-node access.
3. Repeated scans of more distinct keys than capacity can evict every key before its next request.
4. An update adds no entry; a new key increases size by one from at most $C$. If size becomes $C+1$, deleting one head restores $C$. For zero capacity the new entry is immediately removed.

</details>

Rate limits constrain work over time.

<a id="item-limiter"></a>
### 32. Rate limiting with a token bucket

**Definition.** A token bucket refills balance $b$ to $\min(B,b+r\Delta t)$ after elapsed $\Delta t\ge0$, admitting positive cost $c$ only if $b\ge c$, then debiting it.

**Why it exists / intuition.** Capacity $B$ permits bursts; rate $r$ controls sustained admission. Checking and debiting must be one transaction.

```text
clock elapsed -> refill up to capacity -> enough tokens?
                                        yes: debit and admit
                                        no: reject without debit
```

**Worked example, by hand.** Capacity two, refill one per second: two requests at zero consume the balance; a third fails. At .5 the balance is .5, so another fails. At one, the additional .5 gives one; admission leaves zero. Updating the timestamp on rejection prevents recounting refill time.

Theorem: accepted cost over duration $t$ is at most $B+rt$. Initial stock is at most $B$, new supply at most $rt$, and admission spends available stock; clipping only discards supply. This is not a strict sliding-window count limit. Use monotonic elapsed time and atomic shared-bucket updates.

**In Python.**
Run `--item limiter`.

```python
b = TokenBucket(2, 1)
print([b.allow(t) for t in [0, 0, 0, .5, 1]])
print(b.tokens)
```

**[run here]**

```text
[True, True, False, False, True]
0.0
```

**Common mistakes.**
- Using wall-clock jumps as elapsed time without a policy.
- Refilling without clipping to capacity.
- Giving every worker its own full bucket while claiming one global rate limit.

**Where you will use this.** [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer): controlling tool requests and retry traffic.

**Exercises.**
1. ★ Which requests above succeed?
2. ★★ What does zero refill rate mean?
3. ★★ Why are retries relevant to limiting?
4. ★★★ Derive the maximum wait for an affordable request when $r>0$.

<details><summary>Solutions</summary>

1. The first two requests at zero and the request at one.
2. The initial budget is never replenished.
3. Retries can still consume upstream work, so the policy must specify whether each attempt is charged.
4. For $c\le B$ and $b<c$, wait $(c-b)/r$ with no competing requests; for $b\ge c$, wait zero. If $c>B$, clipping prevents admission regardless of elapsed time.

</details>

Stable ownership addresses changing membership.

<a id="item-hashing"></a>
### 33. Consistent hashing and changing ownership

**Definition.** Ring-based consistent hashing assigns each key to its first clockwise server in a fixed cyclic coordinate space, limiting ownership changes to adjacent intervals.

**Why it exists / intuition.** Modulo server count reshuffles many keys when membership changes. A persistent ring reduces movement, without guaranteeing load balance or availability.

```text
clockwise positions: A at 2, C newly at 5, B at 7, then wrap
new C receives only keys in (2,5]
```

**Worked example, by hand.** With A at two and B at seven, key one chooses A, four chooses B, eight wraps to A. Add C at five: only key four changes, now choosing C. Code accepts already-hashed coordinates; deployment needs stable hashes, collision rules and often virtual positions.

Theorem: inserting $c$ between predecessor $p$ and successor $s$ changes only keys in clockwise $(p,c]$. They previously encountered $s$ first and now encounter $c$; every other key's first server stays unchanged. This proves movement locality, not balance. Random exchangeable positions give symmetric expected shares, but realized intervals and request popularity vary. Original: [from docs: Karger et al.](https://people.csail.mit.edu/karger/Papers/web.pdf).

**In Python.**
Run `--item hashing`.

```python
ring = [(2, 'A'), (7, 'B')]
print([ring_owner(ring, k) for k in [1, 4, 8]])
print([ring_owner(ring+[(5, 'C')], k) for k in [1, 4, 8]])
```

**[run here]**

```text
['A', 'B', 'A']
['A', 'C', 'A']
```

**Common mistakes.**
- Using process-randomized Python `hash()` for persistent cross-process ownership.
- Assuming evenly spaced key counts imply evenly distributed request load.

**Where you will use this.** [Chapter 39 §39.6](39_data_engineering.md#396-loaders-document-boundaries-and-sequence-packing): stable shard ownership is a related systems concern. A distributed sampler still needs explicit epoch and coverage semantics.

**Exercises.**
1. ★ Which illustrated key moves?
2. ★★ What is the wraparound rule?
3. ★★ How can virtual nodes improve balance?
4. ★★★ Prove the corresponding locality statement for removing one position.

<details><summary>Solutions</summary>

1. Four moves from B to C.
2. When no position is at least the key coordinate, choose the smallest ring position.
3. Multiple independently distributed positions average interval variation and support weighted ownership; hot-key skew remains.
4. Only keys whose first clockwise owner was removed need reassignment. They occupy its predecessor-to-position interval, excluding the predecessor and including the removed position. Their new owner is the successor; every other key encounters its previous owner first.

</details>

The final group practises choosing among these techniques.

<a id="chapter-h"></a>
## Chapter H: Practise explanation and transfer

> **Mental model.** A solution is ready when another person can inspect its contract, invariant, implementation and evidence. Reconstruct it without the answer, then change a constraint to find its boundary.

<a id="item-interview"></a>
### 34. A six-step interview protocol

**Definition.** A problem-solving protocol makes specification, baseline, analysis, design, implementation and validation explicit so others can inspect the algorithm under time constraints.

**Why it exists / intuition.** Thinking aloud should expose assumptions and decisions. The listener needs the claimed contract and evidence, not a narration of keystrokes.

```text
contract -> simple correct baseline -> complexity target
         -> invariant/state -> implementation -> adversarial tests
```

**Worked example, by hand.** Two-sum requires distinct indices and a no-answer convention. On [3,3], target six, store first three at index zero; the second finds it and returns (0,1). On [1,2,4], target eight, the last four has no earlier complement, so return None rather than pairing it with itself.

Protocol: (1) specify inputs/outputs; (2) give a correct baseline; (3) state complexity and desired improvement; (4) propose an invariant or recurrence; (5) implement it; (6) test ordinary, boundary and adversarial cases. Here the map contains only earlier indices, giving expected $O(n)$ time and $O(n)$ space. Quadratic pair enumeration supplies a tiny oracle.

**In Python.**
Run `--item interview`.

```python
print(two_sum([3, 3], 6))
print(two_sum([1, 2, 4], 8))
print(two_sum([], 0))
```

**[run here]**

```text
(0, 1)
None
None
```

**Common mistakes.**
- Coding before deciding whether duplicate values may represent different indices.
- Saying only “linear” without identifying expected hashing assumptions or memory.
- Claiming a test suite proves universal correctness.

**Where you will use this.** [Chapter 53 §53.5](53_path_to_a_research_lab.md#535-interviews-rehearse-reasoning-under-constraints).

**Exercises.**
1. ★ State the no-answer result used here.
2. ★★ Give a test that catches self-pairing.
3. ★★ Explain the invariant aloud in one sentence.
4. ★★★ Prove the one-pass two-sum algorithm cannot miss an existing pair.

<details><summary>Solutions</summary>

1. `None`.
2. A single four with target eight must fail; two fours permit distinct indices.
3. Before index $j$, stored indices are strictly smaller than $j$.
4. For any valid pair $i<j$, processing $j$ finds an earlier index holding $target-a_j$, unless a solution already returned. Replacing the stored index of an equal value merely chooses another valid earlier occurrence.

</details>

The protocol now becomes an executable drill sequence.

<a id="item-drills"></a>
### 35. Forty medium/hard drills with executable solutions

**Definition.** A drill specifies an implementation contract, examples, complexity target and reference solution, testing retrieval and transfer rather than recognition.

**Why it exists / intuition.** A blank-file attempt reveals whether you can reconstruct a state or invariant without seeing the answer. Difficulty labels here are editorial.

```text
attempt from prompt -> save failure case -> compare invariant -> repair
                    -> revisit later without looking at the answer
```

**Worked example, by hand.** For [3,3], target six, the sole pair (0,1) works. For [1,2,4], target eight, candidate sums three, five and six all fail. Four entries have $4·3/2=6$ unordered pairs, useful for a tiny exhaustive oracle.

The [forty-drill catalog](../code/cs/drills2/README.md) provides individual contracts and analyses; [solutions.py](../code/cs/drills2/solutions.py) and [tests](../code/cs/drills2/test_drills2.py) contain executable answers. Attempt each from its prompt before reading the answer. Passing tests begins review: defend correctness, then generate a case attacking the most fragile assumption. Keep failed attempts as evidence rather than replacing them with memorized solutions.

**In Python.**
Run `--item drills`.

```python
cases = [([3, 3], 6), ([1, 2, 4], 8)]
print([two_sum(a, t) for a, t in cases])
print(len(list(itertools.combinations(range(4), 2))))
```

**[run here]**

```text
[(0, 1), None]
6
```

**Common mistakes.**
- Memorizing code layout rather than reconstructing its invariant.
- Timing only successful attempts and hiding failed approaches from the log.

**Where you will use this.** [Chapter 53 §53.5](53_path_to_a_research_lab.md#535-interviews-rehearse-reasoning-under-constraints)

**Exercises.**
1. ★ State what evidence to save from a failed attempt.
2. ★★ Explain why a slow oracle is still valuable.
3. ★★ Adapt prerequisite lesson 020, exercise 8: distinguish a timing observation from a complexity claim.
4. ★★★ Prove the unordered-pair count used above.

<details><summary>Solutions</summary>

1. Save the input, actual and expected results, broken invariant and repair.
2. A slow algorithm can independently check many tiny cases without sharing optimized-code assumptions.
3. A timing describes one machine/input/run; complexity needs resource bounds over growing inputs. Adapted from [lesson 020, exercise 8](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md#exercises).
4. There are $n(n-1)$ ordered distinct-index pairs. Each unordered pair appears twice, giving $n(n-1)/2$; for four positions this is six.

</details>

Spaced reconstruction tests retention.

<a id="item-schedule"></a>
### 36. A six-week practice schedule with research evidence

**Definition.** Spaced practice revisits a skill after a delay; retrieval requires reconstructing the contract, design and proof with the solution hidden.

**Why it exists / intuition.** Plan observable abilities, not pages read. Pair coding with explanation and measurement to connect interview practice with research work.

```text
new problem -> next-day reconstruction -> later mixed review
     log mistakes -----------------------> choose next review
```

**Worked example, by hand.** Allocate [6,6,6,6,8,8] new drills across six weeks. Cumulative targets are 6,12,18,24,32,40; reviews are additional sessions. These are planning quantities, not measured learner outcomes. If work slips, move the date rather than declaring incomplete understanding finished.

The [schedule](../code/cs/schedule.md) maps exact IDs to weeks and Chapter 53's evidence criteria. Completion requires a fresh solution, correctness argument, tests, complexity and limitation. Then change a constraint: negative values break our subset-sum pruning, while larger FFT operands change timing without changing correctness. No theorem guarantees employment from this schedule. Use the log to choose derivation practice when proofs fail and tiny-oracle practice when tests fail.

**In Python.**
Run `--item schedule`.

```python
sessions = np.array([6, 6, 6, 6, 8, 8])
print(sessions.cumsum().tolist())
print(int(sessions.sum()))
```

**[run here]**

```text
[6, 12, 18, 24, 32, 40]
40
```

**Common mistakes.**
- Treating reading the solution as an independent solve.
- Reporting a calendar target as evidence of demonstrated ability.

**Where you will use this.** [Chapter 53 §§53.3–53.5](53_path_to_a_research_lab.md#533-hiring-signals-mapped-to-this-tutorial).

**Exercises.**
1. ★ How many distinct drills are planned?
2. ★★ What separates a review from rereading?
3. ★★ Write a fallback rule for an unfinished week.
4. ★★★ Design a falsifiable test of improved transfer rather than memorization.

<details><summary>Solutions</summary>

1. Forty, summing the weekly counts.
2. Reconstruct without the answer, then compare invariants and tests; recognition alone is insufficient.
3. Carry unfinished drills forward, preserve older-failure reviews and move the completion date.
4. Predefine unseen constraint-changing variants and a contract/design/proof/test rubric. Compare before/after attempts under identical time and assistance rules. Improved held-out scores support transfer within that family, not universal competence.

</details>

<a id="experiment"></a>
## Experiment and researcher practice

The measurements below answer a first, coarse question. **Hypothesis.** Equal-length float64 FFT convolution eventually beats direct convolution on this workstation while meeting a declared tolerance. The convolution theorem specifies exact arithmetic, not a machine crossover.

**Design.** Vary operand length; use identical seeded arrays for NumPy direct convolution and the zero-padded FFT. Check complete outputs before timing with absolute and relative tolerances `1e-10`. Warm once, retain seven call timings and report medians without dropping outliers. Include function allocations and setup. This shared-host CPU experiment excludes data loading and transfers.

```bash
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/cs2-mpl .venv/bin/python code/cs/cs2.py --benchmark --out work/day0/cs2
```

The command also measures BPE length and merge-budget combinations with five repetitions. `bench.json` preserves metadata, raw samples, errors and pair counts; save the console output yourself if you want it (the author's is `runs/cs/cs2/benchmark.txt`). `--out` puts `bench.json` and the plot `cs2_crossover.png` in your own directory, so the author's `runs/cs/cs2/` record and the chapter figure stay untouched. A rerun into the same `--out` replaces your files: use a new directory to keep an earlier record. Without `--out` the script overwrites the author's `runs/cs/cs2/bench.json` and the chapter figure `tutorial/figures/cs/cs2_crossover.png`, so always pass `--out`.

**[run here]** Authoring-run medians; microseconds, not milliseconds:

| Operand length | Direct µs | FFT µs | Maximum absolute difference |
|---:|---:|---:|---:|
| 16 | 0.850 | 7.150 | 1.78e-15 |
| 64 | 1.420 | 7.610 | 7.11e-15 |
| 256 | 5.340 | 10.440 | 1.42e-14 |
| 1024 | 49.060 | 21.360 | 3.64e-14 |
| 4096 | 887.911 | 72.549 | 1.28e-13 |
| 8192 | 3950.671 | 139.758 | 2.04e-13 |

| BPE initial symbols | Merge rounds | Pair visits | Median µs |
|---:|---:|---:|---:|
| 256 | 4 | 965 | 107.509 |
| 256 | 16 | 3310 | 403.126 |
| 1024 | 4 | 3948 | 428.616 |
| 1024 | 16 | 14048 | 1644.204 |
| 4096 | 4 | 15900 | 1681.514 |
| 4096 | 16 | 57160 | 6360.578 |

![Two log-scale CPU timing plots: direct versus FFT convolution, and naive BPE at two merge budgets](figures/cs/cs2_crossover.png)

**Analysis.** Direct convolution wins at 256; FFT wins at 1024. This brackets the first observed crossover, without locating a unique threshold. Maximum observed absolute difference is approximately `2.04e-13`, below tolerance on these inputs. BPE visits rise with length and merge budget; sequence shrinkage keeps them below the simple rounds-times-length bound.

As evidence, the table answers the coarse question (FFT eventually wins, within tolerance) and rules out "direct is always faster on this host". It cannot say where inside the bracket the crossover lies, or whether it would exist at all with a short kernel. The 🔬 block below asks both questions, as predictions.

### 🔬 Do: an experiment, end to end

**Research move: refine a bracket with repeats, judge a crossover by overlapping ranges rather than by one median, and test a prediction from the operation count with a controlled change of kernel length.** The 🧠 prediction asked for the first tested length where FFT wins; the coarse table answers it only as "between 256 and 1024".

**Question.** (A) Where inside 256–1024 does FFT first win for equal-length operands, and is that win larger than the timing noise? (B) Direct convolution of length $n$ with a length-$k$ kernel costs about $nk$ multiply-adds. FFT costs about $N\log N$ with $N$ the padded power of two, whatever $k$ is. For $k=16$, does FFT win anywhere up to $n=65536$?

**Prediction: write these in `work/day0/cs2/log.md` before running.**

1. The first tested equal length at which FFT's median is faster, from 256, 320, 384, 448, 512, 640, 768, 896 and 1024: ____. It will be the same for seeds 0, 1 and 2: yes / no.
2. At that first winning length, the seven-sample timing ranges of the two methods will overlap / not overlap ____. (Look at how `fft_convolve` pads: which of the tested lengths share a padded size?)
3. With a 16-tap kernel, FFT wins at some tested $n\le65536$: yes / no. If yes, at which $n$?

**Design.** Arm A varies the equal operand length on a finer grid. Arm B fixes $k=16$ and varies $n\in\{1024,4096,16384,65536\}$. Every pair is checked against `np.convolve` within `1e-10` before timing. Both methods get one untimed call and seven timed calls, with no outlier removal. Seeds 0, 1 and 2 draw fresh operands. Metrics: the median time per method, the first winning length, and whether the min–max timing ranges overlap at 448, 512 and 640. Variance sources: the seven samples, the three seeds, and a second invocation of the command (rerun it and compare).

**[run here]** (well under a second of timing on a laptop CPU; writes into `work/day0/cs2/refine/`, separate from the `bench.json` of the first command):

```bash
mkdir -p work/day0/cs2/refine
OMP_NUM_THREADS=4 PYTHONPATH=code/cs .venv/bin/python - <<'PY' | tee work/day0/cs2/refine/crossover.txt
import json, platform, time
import numpy as np
from cs2 import fft_convolve                       # the chapter's zero-padded FFT convolution

def samples_us(fn, k=7):                          # one untimed call, then seven timed calls
    fn(); out = []
    for _ in range(k):
        t = time.perf_counter_ns(); fn(); out.append((time.perf_counter_ns() - t) / 1000)
    return out

rows = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    for arm, lengths, klen in (('equal', (256, 320, 384, 448, 512, 640, 768, 896, 1024), None),
                               ('kernel16', (1024, 4096, 16384, 65536), 16)):
        for n in lengths:
            a = rng.normal(size=n); b = rng.normal(size=klen or n)
            np.testing.assert_allclose(fft_convolve(a, b), np.convolve(a, b), atol=1e-10, rtol=1e-10)
            d, f = samples_us(lambda: np.convolve(a, b)), samples_us(lambda: fft_convolve(a, b))
            rows.append(dict(arm=arm, seed=seed, n=n, direct_us=d, fft_us=f))
for arm in ('equal', 'kernel16'):
    for seed in (0, 1, 2):
        rs = [r for r in rows if r['arm'] == arm and r['seed'] == seed]
        first = next((r['n'] for r in rs if np.median(r['fft_us']) < np.median(r['direct_us'])), None)
        cells = '  '.join(f"{r['n']}:{np.median(r['direct_us']):.1f}/{np.median(r['fft_us']):.1f}" for r in rs)
        print(f"{arm:8s} seed {seed}  first FFT win: {first}   n:direct/fft median us  {cells}")
for n in (448, 512, 640):                          # how decisive is the crossover? overlap of the timing ranges
    rs = [r for r in rows if r['arm'] == 'equal' and r['n'] == n]
    d = [x for r in rs for x in r['direct_us']]; f = [x for r in rs for x in r['fft_us']]
    print(f"n={n}: direct range {min(d):.1f}-{max(d):.1f} us, fft range {min(f):.1f}-{max(f):.1f} us, overlap: {'yes' if max(min(d), min(f)) <= min(max(d), max(f)) else 'no'}")
json.dump({'python': platform.python_version(), 'numpy': np.__version__, 'rows': rows},
          open('work/day0/cs2/refine/crossover.json', 'w'), indent=1)
PY
```

**What would change your mind.** If the first winning length differs between seeds or invocations, the crossover is not a property of the algorithms on this host. It is inside the noise, and you should report a *tie zone*, not a threshold. If the ranges overlap at the first winning length, the median win is not decisive there either. If FFT wins anywhere in Arm B, then $nk$ versus $N\log N$ with these constants is the wrong model for short kernels, and you need to explain which constant you underestimated. A correctness failure in either arm comes first: investigate padding and dtype before speed.

**What this does not show.** This is float64 NumPy on one shared CPU. The FFT setup cost is paid on every call here, whereas a fixed kernel reused many times (as in an S4-style layer) would amortize its transform. No GPU evidence was collected: launch overhead and batched kernels change both curves.

<details><summary>Author's reference runs [run here], x86_64 laptop CPU. Open them after scoring your prediction.</summary>

```text
equal    seed 0  first FFT win: 512   n:direct/fft median us  256:5.7/10.7  320:8.0/13.8  384:10.2/13.8  448:13.0/13.7  512:16.1/13.9  640:23.5/21.3  768:32.3/21.4  896:43.1/21.4  1024:54.5/21.4
equal    seed 1  first FFT win: 512   n:direct/fft median us  256:5.6/10.5  320:7.6/13.8  384:10.2/13.7  448:13.0/13.8  512:16.1/13.8  640:23.8/21.5  768:32.6/21.4  896:42.8/21.6  1024:109.5/21.1
equal    seed 2  first FFT win: 512   n:direct/fft median us  256:5.5/10.4  320:7.5/13.5  384:10.0/13.5  448:12.8/13.5  512:15.9/13.4  640:23.6/21.1  768:32.4/21.1  896:42.4/21.1  1024:54.1/21.2
kernel16 seed 0  first FFT win: None   n:direct/fft median us  1024:4.5/21.2  4096:15.4/71.6  16384:59.4/440.6  65536:236.3/2070.8
kernel16 seed 1  first FFT win: None   n:direct/fft median us  1024:4.4/21.0  4096:15.2/69.8  16384:58.9/289.7  65536:233.4/2069.7
kernel16 seed 2  first FFT win: None   n:direct/fft median us  1024:4.4/21.0  4096:15.0/70.6  16384:59.0/297.2  65536:234.7/2117.8
n=448: direct range 12.8-13.2 us, fft range 13.4-14.1 us, overlap: no
n=512: direct range 15.9-16.4 us, fft range 13.3-14.2 us, overlap: no
n=640: direct range 23.4-23.9 us, fft range 21.0-21.9 us, overlap: no
```

A second invocation also found 512 for every seed, but its ranges *overlapped* at 448 and 512, and one direct median at 1024 (seed 1 above, 109.5 µs) is an outlier of the kind a single run hides. FFT time is a staircase: 320–512 all pad to the same transform size, and 640–1024 to the next one. Direct time rises smoothly, so the crossover lands where the smooth curve meets a step. With 16 taps, direct convolution stayed roughly 4.5–9× faster up to 65536.

</details>

**Your table.** Record length, method, raw-file path, median, minimum, maximum, error and prediction outcome, with revision and machine metadata, for both invocations.

### 🛠 Build: the artefact

Keep `bench.json` and the plot from the first command, `refine/crossover.json` and `.txt` from the second, and a short `crossover.md` in `work/day0/cs2/`. The note is your crossover explanation: the tie zone, the staircase, the short-kernel result and the scope. Compare with the author's `runs/cs/cs2/` record without copying it. Chapter 50 can later package the reviewed artefact; this task does not publish it.

**Done when** this prints PASS (it fails on a fresh clone; it needs both runs, your scored log and your note):

```bash
test -s work/day0/cs2/bench.json && test -s work/day0/cs2/refine/crossover.json && test -s work/day0/cs2/crossover.md && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/cs2/log.md && echo "cs2 done-when: PASS"
```

### 🗣 Speak: explain it out loud

Explain in two minutes: claim → FFT mechanism → matched measurements → hardware-dependent limitation. On the whiteboard derive padding aliasing, then explain why input-dependent Mamba transitions need a different argument.

Write a 150-word abstract about your measured result. Use your own refinement run as the evidence, including the tie zone if you found one and the 16-tap result. Include equal float64 inputs, seven repeated timings, the 256-to-1024 crossover bracket and maximum observed error `2.04e-13`. State allocation policy and shared-host noise; finish with the next experiment rather than a claim about every SSM.

Why avoid a Python-loop baseline? *It confounds algorithm and interpreter overhead.* Why change kernel length? *Direct work depends on both operand lengths.* Is the GPU crossover identical? *No GPU evidence was collected; kernels, launch and transfer policy need a separate experiment.*

### 📓 Act: the researcher's log

Following [MENTOR.md](../MENTOR.md), keep the entry at `work/day0/cs2/log.md` in the [research log format](../code/research/research_log_template.md): date (with timezone), question, prediction, setup, result (both invocations), surprise, prediction score, next. **Score each prediction**: the 🧠 one (first winning tested length and acceptable error) against the coarse table, and the three above against your refinement. Use *hit*, *near* (right bracket or direction, wrong exact length) or *miss*, with the criterion. Identify what would change your implementation choice for a real layer.

Open questions this leaves:

- How does fixed-kernel reuse change the FFT setup cost, and where does the crossover move when the kernel's transform is computed once? See [Chapter 25 §25.8](25_efficient_attention_and_ssms.md#258-state-space-models-i-from-a-differential-equation-to-a-convolution).
- How does reduced precision change both the error column and the crossover? See [Chapter 40 §40.2](40_numerics_and_mixed_precision.md#402-rounding-and-error-where-the-information-disappears).
- What incremental count structure preserves BPE's exact tie rule while removing the full pair rescans measured above? See [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer).

**Submit for critique.** Render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md) attached:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/cs2/log.md ABSTRACT=work/day0/cs2/abstract.md RESULTS=work/day0/cs2/refine/crossover.txt RAW=work/day0/cs2/refine/crossover.json > work/day0/cs2/critique_prompt.txt
```

Record the critique and a three-line response: accepted correction, disagreement supported by evidence, and next action. A mentor's confidence is not an additional measurement.

<a id="sources"></a>
## Prerequisite provenance and further reading

These lessons were read as prerequisite depth; the explanations above are newly written. Most exercises are original to this part. The explicitly adapted lesson exercise retains its provenance rather than presenting it as newly invented.

| Prerequisite source | What this part carries forward |
|---|---|
| [010 §Proofs and counterexamples](../prereq/lessons/02_algebra/010_proofs_and_counterexamples.md) | Induction, counterexample discipline, keeping hypotheses with a claim; used in greedy and recurrence proofs. |
| [015 §Sequences, sums and recurrences](../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md) | Recurrence state, geometric decay and fixed points; applied to DP, power iteration and PageRank. |
| [020 §Graphs and growth](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) | Operation counts versus measured time; exercise 8 adapted in item 35, exercise 3. |
| [032 §Control flow and invariants](../prereq/lessons/04_python/032_control_flow_and_invariants.md) | Initialization, preservation and termination; applied to binary exponentiation and cache state. |
| [063 §Floating-point rounding and error](../prereq/lessons/07_scientific_python/063_floating_point_rounding_and_error.md) | Represented inputs, rounding order and error accounting; applied to compensated summation. |
| [076 §Power, inverse and Rayleigh quotient iteration](../prereq/lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) | Strict dominance, missing components, phase-free convergence and residual limits; narrowed here to symmetric power iteration. |

For deeper algorithm proofs, use *Introduction to Algorithms* (Cormen, Leiserson, Rivest and Stein), or [Jeff Erickson's open Algorithms textbook](https://jeffe.cs.illinois.edu/teaching/algorithms/). Where no paper equation is named, the connection is supporting infrastructure rather than an algorithm in the Transformer paper.

Next: [Python primer →](00_primer_python.md)
