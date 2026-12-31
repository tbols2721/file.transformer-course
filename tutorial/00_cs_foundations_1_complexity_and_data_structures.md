# Algorithms & Data Structures, Part 1: Complexity and data structures

> **Level:** 101–201. Assumes basic Python expressions, loops, functions, and finite sums; no prior algorithms course.
> **Goal:** Choose, justify, implement, and measure data structures for reliable research code, then explain their costs in an engineering interview.
> **Code:** [cs1.py](../code/cs/cs1.py), [CPU tests](../code/cs/test_cs1.py), and [forty drills](../code/cs/drills/README.md). · notebook: [notebooks/nb00k_cs1_complexity.ipynb](../notebooks/nb00k_cs1_complexity.ipynb)
> **Time:** A multi-session textbook part. Work through one chapter group at a time, then revisit its drills from a blank file; progress is determined by the checks, not reading speed.

Read [Python primer §2](00_primer_python.md#2-the-20-things-you-will-use-every-day) for syntax and [C primer §2](00_primer_c.md#2-the-20-things-you-will-use-every-day) for pointers and lifetimes. This text teaches the algorithmic reasoning rather than duplicating those references. The prerequisite lessons provide deeper practice: [020, graphs and growth](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md), [031, values](../prereq/lessons/04_python/031_values_names_and_types.md), [032, invariants](../prereq/lessons/04_python/032_control_flow_and_invariants.md), [033, collections](../prereq/lessons/04_python/033_collections_mutation_and_copying.md), [034, contracts](../prereq/lessons/04_python/034_functions_scope_and_contracts.md), [035, testing](../prereq/lessons/04_python/035_errors_modules_and_testing.md), [036, data validation](../prereq/lessons/04_python/036_files_and_data_validation.md), and [059, iterators and batching](../prereq/lessons/07_scientific_python/059_iterators_generators_and_batching.md). Adapted exercises explicitly name their source; the other exercises and implementation drills are original.

Shared imports and helpers come from `cs1.py`; run an item with `OMP_NUM_THREADS=4 .venv/bin/python code/cs/cs1.py --item NAME`. Each displayed snippet is the exact executable body.

Cost theorems are conditional on their stated models, with proofs here or in the cited standard reference. **[from docs]** marks implementation references. Paper connections identify actual equations when applicable; host containers need not have counterparts in the paper.

### 🧠 Think: the question behind this chapter

The [Attention Is All You Need explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md) asks how sequence models can expose more parallel work. This part asks an earlier engineering question: which operations should the host program perform at all? Before measuring, predict whether a dictionary miss stays approximately flat while a list miss grows with collection size. Also predict whether building the dictionary pays off for only one query. Prediction: ____ (write it in your log before continuing). A contrary result should send you back to the workload definition, timer, and assumptions before it sends you to a universal conclusion.

## Table of contents

- [1. An algorithm answers a contract](#algorithm)
- [2. The RAM model and operation counts](#ram)
- [3. Correctness through loop invariants](#invariant)
- [4. O, Ω, and Θ with their quantifiers](#asymptotic)
- [5. Growth tables meet a stopwatch](#growth)
- [6. Recurrences and the master theorem](#recurrence)
- [7. Arrays: addresses instead of searches](#array)
- [8. Dynamic arrays and amortized append](#dynamic)
- [9. Linked lists: constant-time edits at a known node](#linked)
- [10. Stacks and the call stack](#stack)
- [11. Queues and bounded buffering](#queue)
- [12. Hash functions, collisions, and load factor](#hash)
- [13. Python dict and set: semantics versus internals](#dict)
- [14. Strings: immutable values and construction cost](#string)
- [15. Substring search and the failure-function idea](#search)
- [16. Binary search trees and height](#bst)
- [17. Balanced trees in one invariant](#balanced)
- [18. Tree traversals: where the visit happens](#traversal)
- [19. Heaps, priority queues, and top-k](#heap)
- [20. Graphs: representation is an algorithmic choice](#graph)
- [21. Breadth-first search: distance in edges](#bfs)
- [22. Depth-first search: finish one branch](#dfs)
- [23. Topological sorting and the autograd graph](#topo)
- [24. Dijkstra: shortest paths with nonnegative weights](#dijkstra)
- [25. Connected components and the meaning of a graph](#components)
- [26. Tries and vocabulary prefixes](#trie)
- [27. Comparison sorting and its lower bound](#sorting)
- [28. Counting and radix sorting](#radix)
- [29. Stable sorting and NumPy argsort](#stability)
- [30. Binary search: boundaries and monotone decisions](#binary)
- [31. Two pointers and sliding windows](#window)
- [32. Strides, views, copies, and cache traffic](#layout)
- [33. Python performance: count work below the syntax](#performance)
- [Measured tables and the research loop](#measurements)
- [The forty-drill ladder](#drills)
- [References and completion gate](#references)

## Chapter I. Specify, prove, and count

> **Mental model.** A program is a sequence of state transitions. Correctness is a statement about every allowed transition; complexity is a count under an explicit model; timing is evidence from one environment.

<a id="algorithm"></a>
### 1. An algorithm answers a contract

**Definition.** An algorithm is a finite description of effective steps that, for every input in its stated domain, terminates with an output satisfying a stated relation to that input.

**Why it exists / intuition.** A recipe needs inputs, outputs, and a stopping rule. Ask three questions: correct for which inputs, how long as input grows, and how much additional memory? A program can answer the wrong question quickly. Termination is part of total correctness, not an optional afterthought.

```text
input [3,1,4] -> state total=0 -> +3 -> +1 -> +4 -> output 8
```

**Worked example, by hand.** Initialize zero. Read three: total becomes three. Read one: total becomes four. Read four: total becomes eight. There are three additions and one accumulator. Empty input returns zero. The snippet prints the sum and input length.

**In Python.** `--item algorithm`:

```python
a = [3, 1, 4]
total = 0
for x in a:
    total += x
print(total, len(a))
```

**[run here]**

```text
8 3
```

**Common mistakes.**

- Do not confuse a function signature with a complete contract.
- A successful example does not establish termination for all valid inputs.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) uses algorithms to form batches; the paper §5.1 describes training data, not a general batching algorithm.

**Exercises.**

1. ★ State the output for an empty sequence.
2. ★ What changes if total starts at one?
3. ★★ Must the input fit in a list?
4. ★★★ Prove the sum algorithm correct.

<details><summary>Solutions</summary>

1. Zero. The loop executes no additions and leaves the initialized identity unchanged.
2. Every output gains one, including the empty result. Initialization violates the sum contract before the loop starts.
3. No. A finite iterator suffices because each item is consumed once. Termination additionally requires each next-item request to terminate.
4. **Theorem and proof.** After k iterations total is the sum of the first k entries. This holds for the empty prefix. Adding the next entry preserves it. After n iterations the prefix is the entire input; a finite for loop terminates after n successful requests and exhaustion.

</details>

A correct contract gives us something to compute. We now need a unit in which to count the work.

<a id="ram"></a>
### 2. The RAM model and operation counts

**Definition.** The word-RAM model stores words of w bits in addressable memory and assigns constant cost to designated word operations; time is their count and auxiliary space is the number of additional words used.

**Why it exists / intuition.** RAM means random-access machine, not uniformly fast physical memory. A word must hold an address, usually requiring at least log₂ n bits. Arbitrarily long Python integers need multiple words. Count a named primitive before discussing hardware effects; a function call does not make its internal work constant.

```text
address: 0  1  2
value:   3  1  4
read a[i]: one abstract access, potentially many physical events
```

**Worked example, by hand.** Count one addition for each of three values: three additions produce eight. Three eight-byte words occupy twenty-four payload bytes in the model, not in a Python object-size report. One auxiliary accumulator suffices while its value fits a word.

**In Python.** `--item ram`:

```python
a = [3, 1, 4]
adds = 0
for x in a:
    adds += 1
print(adds, sum(a), 8 * len(a))
```

**[run here]**

```text
3 8 24
```

**Common mistakes.**

- Do not count a sort call as one primitive operation.
- Do not transfer fixed-width arithmetic costs to unbounded integers.

**Where you will use this.** [Chapter 31 §31.2](31_cuda_for_pytorch_users.md#312-the-memory-hierarchy) refines the abstract model with caches and memory movement; paper Table 1 counts layer operations under its own dimensions.

**Exercises.**

1. ★ Name a resource besides time.
2. ★ Does doubling input double indexing cost?
3. ★★ Why can an integer addition grow costly?
4. ★★★ Derive a pair-loop count.

<details><summary>Solutions</summary>

1. Peak auxiliary space, measured in words or bytes with an explicit representation. Output space can be reported separately.
2. In the RAM model an individual valid index access remains constant time. A full traversal doubles its access count.
3. Its bit length can exceed one machine word. Carry propagation and allocation then operate over multiple words, so unit-cost reasoning no longer applies.
4. **Theorem and proof.** For each i from zero to n−1, visiting j>i performs n−1−i visits. Summing gives n(n−1)/2 by pairing the increasing and decreasing sums; this is quadratic work despite only two loop statements.

</details>

Counting a wrong computation is premature. First certify what each partial state means.

<a id="invariant"></a>
### 3. Correctness through loop invariants

**Definition.** A loop invariant is a proposition about the program state that holds before the first iteration and is preserved by each iteration; together with the exit condition it establishes a postcondition.

**Why it exists / intuition.** An invariant certifies the processed prefix, not merely the final answer. Termination needs a separate argument, such as a nonnegative integer quantity decreasing each iteration. Together these tools let you identify the first broken step instead of staring at a wrong final tensor.

```text
processed prefix | unread suffix
certificate: total = sum(prefix)
```

**Worked example, by hand.** For three, minus one, four, prefix totals are zero, three, two, six. At the second step, two equals three plus minus one; adding four extends the certified prefix and yields six. The code records every prefix state.

**In Python.** `--item invariant`:

```python
a = [3, -1, 4]
prefix = [0]
for x in a:
    prefix.append(prefix[-1] + x)
print(prefix)
```

**[run here]**

```text
[0, 3, 2, 6]
```

**Common mistakes.**

- An invariant need not say that the final answer is already known.
- Preservation without initialization proves nothing about this execution.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) needs “each record once” invariants; the paper gives no separate invariant equation.

**Exercises.**

1. ★ Which initial total certifies an empty prefix?
2. ★★ Give an invariant for counting positive entries.
3. ★★ Why is a decreasing real value insufficient for termination?
4. ★★★ Prove a bounded for-loop sum terminates and is correct.

<details><summary>Solutions</summary>

1. Zero, because the sum of no terms is zero.
2. After k inputs, count equals the number of strictly positive values in that prefix. Increment exactly when the next value is positive. This exercise adapts prerequisite lesson 032, exercise 4.
3. Positive values may decrease forever without reaching zero, as repeated halving illustrates. A well-founded discrete measure supplies the missing argument.
4. **Theorem and proof.** The invariant proves partial correctness by initialization and preservation. The count of unread entries starts at finite n and decreases by one on each iteration. At zero, execution exits and the invariant supplies the full sum. Together these prove total correctness.

</details>

An exact count is useful for one loop. Bounds let us compare whole families of inputs.

<a id="asymptotic"></a>
### 4. O, Ω, and Θ with their quantifiers

**Definition.** For eventually nonnegative T and positive g, T=O(g) means ∃C>0, n₀ such that ∀n≥n₀, T(n)≤Cg(n); Ω reverses the inequality using a positive constant, and Θ means both.

**Why it exists / intuition.** Big O is an eventual upper bound, not a synonym for worst case. Choose the input case before bounding its cost function. Constants cannot depend on n. A linear scan is also O(n²), but that loose bound does not characterize its growth tightly.

```text
eventually: c g(n) <= T(n) <= C g(n)
             lower      actual      upper
```

**Worked example, by hand.** For n≥1, T(n)=5n+9≤5n+9n=14n, and T(n)≥5n. Thus c=5,C=14,n₀=1 prove Θ(n). At n=1,…,5 the counts are fourteen, nineteen, twenty-four, twenty-nine, thirty-four. The algebra proves the universal claim; the code checks these instances.

**In Python.** `--item asymptotic`:

```python
n = np.arange(1, 6)  # (5,)
t = 5*n + 9  # (5,)
print(t.tolist())
print(bool(np.all(5*n <= t) and np.all(t <= 14*n)))
```

**[run here]**

```text
[14, 19, 24, 29, 34]
True
```

**Common mistakes.**

- O is not an exact equality of counts.
- A handful of measured sizes cannot verify universal quantifiers.

**Where you will use this.** [Chapter 25 §25.1](25_efficient_attention_and_ssms.md#251-the-wall-measured) compares growth; paper Table 1 distinguishes sequence length from representation dimension.

**Exercises.**

1. ★ Is 5n+9 also O(n²)?
2. ★★ Prove n² is not O(n).
3. ★★ Distinguish expected and amortized time.
4. ★★★ Prove n(n−1)/2=Θ(n²).

<details><summary>Solutions</summary>

1. Yes for n≥1, because n≤n² and the established upper bound is at most 14n². That bound is loose.
2. Suppose constants C,n₀ worked. For positive n the inequality requires n≤C. Choose an integer larger than both C and n₀ to contradict it.
3. Expected time averages over a specified probability model. Amortized time bounds a whole operation sequence even if individual operations are expensive; it need not involve randomness.
4. **Theorem and proof.** For n≥2, n−1≥n/2, giving n²/4≤n(n−1)/2≤n²/2. Constants one quarter and one half suffice. Adapted from lesson 020’s checkpoint; the hypotheses exclude the misleading zero count at n=1.

</details>

The quantifiers now have meaning. A stopwatch answers a different, complementary question.

<a id="growth"></a>
### 5. Growth tables meet a stopwatch

**Definition.** A timing experiment estimates elapsed cost for a specified implementation, workload, and environment; it is an observation of T at chosen inputs, not an asymptotic proof.

**Why it exists / intuition.** Operation counts and elapsed times answer different questions. A vectorized quadratic operation can beat an interpreted linear one over a finite range because constants differ. We measure cheap workloads through ten million entries; the quadratic column remains a computed count, not an impractical Python run.

```text
n grows -> log n moves slowly -> n follows n -> n² squares the change
```

**Worked example, by hand.** At n=1000, log₂ n≈9.97 and n²=1000000. At n=10000000, log₂ n≈23.25 and n²=100000000000000. The later timing table measures every requested size. Its reverse-input sort benefits from Python’s adaptive algorithm and does not represent worst-case sorting.

**In Python.** `--item growth`:

```python
n = np.array([10**k for k in range(3, 8)], dtype=np.int64)  # (5,)
for v in n:
    print(int(v), round(math.log2(int(v)), 2), int(v*v))
```

**[run here]**

```text
1000 9.97 1000000
10000 13.29 100000000
100000 16.61 10000000000
1000000 19.93 1000000000000
10000000 23.25 100000000000000
```

**Common mistakes.**

- Do not label a formula value as measured elapsed time.
- A repeated identical query is a warm-cache workload, not a production trace.

**Where you will use this.** [Chapter 32 §32.1](32_profiling_and_optimization.md#321-three-regimes-one-method) introduces measurement for optimization; paper Table 1 is an operation-count comparison.

**Exercises.**

1. ★ Why not time n² pairs at the largest size?
2. ★★ What does an unexpectedly flat scan curve suggest?
3. ★★ Why include dictionary construction separately?
4. ★★★ Derive the index break-even condition.

<details><summary>Solutions</summary>

1. The count itself shows an impractical workload. A bounded experiment can state the formula and measure smaller instances without pretending the large run occurred.
2. Check timer resolution, repeated setup, whether the input truly changes, and whether the code actually consumes it. Also consider overhead dominating small sizes.
3. Building an index may dominate a one-query workload. Repeated query savings must repay that upfront work before the index is worthwhile.
4. **Theorem and proof.** If building costs B, a scan costs L per query, and indexed lookup costs H, total indexed cost is B+qH versus qL. When L>H, indexing wins for q>B/(L−H). If L≤H, this model predicts no positive break-even query count.

</details>

Loops expose repetition directly. Recursive calls hide it behind smaller instances.

<a id="recurrence"></a>
### 6. Recurrences and the master theorem

**Definition.** A recurrence defines a cost in terms of smaller input costs; merge sort on powers of two satisfies T(n)=2T(n/2)+Θ(n) with T(1)=Θ(1).

**Why it exists / intuition.** Recursive calls are deferred work. Count across an entire call-tree level, not only one path: merge sort handles n elements per level for log₂ n levels. The master theorem formalizes this accounting for approximately equal subproblems; recursion alone does not satisfy its hypotheses.

```text
8
4 + 4
2 + 2 + 2 + 2
1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
```

**Worked example, by hand.** At n=8, three merge levels each place eight elements: eight plus eight plus eight equals twenty-four. For [4,1,3,2], split into pairs, then singletons; merge to [1,4] and [2,3]; emit one, two, three, then remaining four. Slicing adds copies without changing the Θ(n log n) bound.

**In Python.** `--item recurrence`:

```python
levels = [8, 8, 8]
print(sum(levels), len(levels))
print(merge_sort([4, 1, 3, 2]))
```

**[run here]**

```text
24 3
[1, 2, 3, 4]
```

**Common mistakes.**

- The master theorem does not cover T(n)=T(n−1)+n.
- Counting recursion depth alone omits work across sibling calls.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) needs efficient ordering before length batching; no equation in the Transformer paper states the master theorem.

**Exercises.**

1. ★ Solve T(n)=T(n/2)+1 on powers of two.
2. ★★ Derive the peak merge-sort auxiliary storage.
3. ★★★ State the standard three-case master theorem.
4. ★★★ Prove the merge-sort bound without that theorem.

<details><summary>Solutions</summary>

1. There is one unit per halving and a constant leaf cost, hence Θ(log n).
2. A merge needs linear output storage. Along one active recursive path, input slices sum to n+n/2+n/4+…<2n; completed sibling results add only another constant multiple. Peak storage is O(n), with O(log n) frames.
3. Let T(n)=aT(n/b)+f(n), a≥1, b>1, p=log_b a. If f=O(n^(p−ε)) for ε>0, T=Θ(n^p). If f=Θ(n^p), T=Θ(n^p log n). If f=Ω(n^(p+ε)) and af(n/b)≤cf(n) eventually for some c<1, T=Θ(f). These are the basic cases; logarithmic boundary variants require extended statements. Theorem cited: CLRS, Introduction to Algorithms, chapter “Divide-and-Conquer.”
4. **Theorem and proof.** At depth j there are 2^j subproblems of size n/2^j. Linear merging therefore costs Θ(n) per level. There are log₂ n such levels and n constant-cost leaves. Summing yields Θ(n log n). Rounding arbitrary sizes changes only constants.

</details>

## Chapter II. Sequences, containers, and text

> **Mental model.** A data structure is a promise about operations paid for by a representation. Draw the stored values, references, and spare capacity before attaching a complexity label.

<a id="array"></a>
### 7. Arrays: addresses instead of searches

**Definition.** An array is an indexed sequence stored in equal-sized slots, where slot i begins at base address b+is for slot size s.

**Why it exists / intuition.** Indexing computes an address instead of searching preceding values. Packed arrays store payloads, whereas Python lists store references to potentially scattered objects. Both support constant-time RAM indexing; their locality differs. This distinction matters when host-side records become numerical tensors.

```text
int32 payload: [3][1][4]
byte offsets:   0  4  8
Python list: [ref][ref][ref] -> separate objects
```

**Worked example, by hand.** Three int32 entries use twelve payload bytes. Index two returns four at byte offset two times four, or eight; offsets are zero, four, eight. In C, `int32_t a[3]={3,1,4};` has this layout, and `a[i]` means `*(a+i)` with element-scaled pointer arithmetic.

**In Python.** `--item array`:

```python
x = np.array([3, 1, 4], dtype=np.int32)  # (3,)
print(x[2].item(), x.itemsize, x.nbytes)
print([i*x.itemsize for i in range(len(x))])
```

**[run here]**

```text
4 4 12
[0, 4, 8]
```

**Common mistakes.**

- A Python list’s neighboring references do not imply neighboring object payloads.
- Insertion into the middle shifts later slots even though indexing is constant time.

**Where you will use this.** [Chapter 31 §31.2](31_cuda_for_pytorch_users.md#312-the-memory-hierarchy) explains why nearby payloads help memory access; paper Eq. 1 operates on densely represented Q, K, and V.

**Exercises.**

1. ★ How do you find slot i?
2. ★★ Why is middle insertion linear?
3. ★★ What does a shallow list copy duplicate?
4. ★★★ Prove constant-time RAM indexing.

<details><summary>Solutions</summary>

1. Add i times slot size to the base address. This is valid only for an index within the array’s contract.
2. It must open a slot while preserving order, shifting a suffix whose length can be proportional to n. Finding the index is not the expensive part.
3. It duplicates the reference sequence, not the referenced objects. Mutating a shared nested object remains visible through both lists; this adapts lesson 033’s ownership exercises.
4. **Theorem and proof.** The address expression uses one word multiplication and one addition, then one addressed load, assuming addresses and the product fit machine words. This fixed primitive count is independent of n. The conclusion is conditional on that model, not a hardware latency theorem.

</details>

Direct indexing is convenient, but a pipeline rarely knows its final length in advance.

<a id="dynamic"></a>
### 8. Dynamic arrays and amortized append

**Definition.** A dynamic array maintains size n and capacity c≥n, allocating a larger contiguous slot region when an append would exceed c; amortized cost is total sequence cost divided by operation count.

**Why it exists / intuition.** Most appends fill a spare slot; occasional appends copy everything. A geometric growth policy makes enough cheap operations occur between copies to bound the total. CPython uses its own over-allocation policy, not literal doubling. We measure its observed size jumps separately from the model.

```text
size 0 -> capacity 1 -> 2 -> 4 -> 8
copied entries at growth: 0, 1, 2, 4
```

**Worked example, by hand.** Eight appends write eight new entries. Resizes copy zero, one, two, then four existing entries: seven copies, fifteen total writes. Append five grows capacity to eight; appends six through eight need no resize. The trace reports size, capacity, and cumulative copies.

**In Python.** `--item dynamic`:

```python
trace = doubling(8)
print(trace)
print(8 + trace[-1][2])
```

**[run here]**

```text
[(1, 1, 0), (2, 2, 1), (3, 4, 3), (4, 4, 3), (5, 8, 7), (6, 8, 7), (7, 8, 7), (8, 8, 7)]
15
```

**Common mistakes.**

- Amortized O(1) does not guarantee low worst-case latency.
- Growing by one slot each time destroys the geometric-series argument.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) builds batches with append; the Transformer paper does not specify a host container policy.

**Exercises.**

1. ★ Which append first fills capacity eight?
2. ★★ Derive the cost of capacity increasing by one.
3. ★★ Why can shrinking immediately be bad?
4. ★★★ Prove doubling append is amortized O(1).

<details><summary>Solutions</summary>

1. The eighth. The fifth allocates it, leaving three spare slots after writing its own entry.
2. The copies sum 0+1+…+(n−1)=n(n−1)/2. Adding n new writes leaves Θ(n²) total cost.
3. An append and deletion near a boundary can repeatedly grow and shrink, moving many elements each time. Use separated grow/shrink thresholds so enough operations pay for movement.
4. **Theorem and proof.** Before n appends, copied capacities are powers of two up to the last capacity below n. Their sum is less than 2n. Add n new writes to obtain fewer than 3n slot writes. This deterministic bound applies to every prefix, so average modeled cost is below three, independent of n.

</details>

Reserved capacity is one answer to change. Explicit links provide another, with a different bill.

<a id="linked"></a>
### 9. Linked lists: constant-time edits at a known node

**Definition.** A singly linked list consists of nodes storing a value and a reference to the next node, with a distinguished head and a null reference marking the end.

**Why it exists / intuition.** Links trade direct indexing and locality for edits at known nodes. Finding an arbitrary node is still linear. Linked structures suit stable identity and indexed local edits; an LRU cache combines a hash index with doubly linked order. For numerical traversal, arrays are usually the better starting point.

```text
before: A(3) -> B(4) -> null
after:  A(3) -> X(1) -> B(4) -> null
```

**Worked example, by hand.** Insert X after A by setting X.next to A’s old successor B, then A.next to X. The suffix remains reachable through X. Reversing these assignments without saving B can lose it. The dictionary representation simulates links transparently rather than claiming a physical pointer layout.

**In Python.** `--item linked`:

```python
nodes = {"A": [3, "B"], "B": [4, None]}
nodes["X"] = [1, nodes["A"][1]]
nodes["A"][1] = "X"
print(nodes)
```

**[run here]**

```text
{'A': [3, 'X'], 'B': [4, None], 'X': [1, 'B']}
```

**Common mistakes.**

- O(1) deletion requires the right node information; searching for it can be O(n).
- Losing the old next reference can disconnect the entire suffix.

**Where you will use this.** [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer) can motivate local edits to token sequences; efficient BPE still needs a rank/index policy beyond list links.

**Exercises.**

1. ★ What is the head after this insertion?
2. ★★ Why store previous links too?
3. ★★ When would you choose a linked structure?
4. ★★★ Prove the splice preserves reachability.

<details><summary>Solutions</summary>

1. A remains the head; only its successor changes.
2. Given a node in a doubly linked list, its predecessor is immediately available for removal. The cost is an extra reference and more update obligations.
3. When edits at already indexed nodes dominate, identity must remain stable, and pointer/memory costs are acceptable. Benchmark against an array for the actual workload.
4. **Theorem and proof.** Before the splice the suffix is reached through A.next=B. X.next is set to that same B before A.next changes. Afterwards every former suffix node remains reachable along A→X→B and its unchanged links, while X is newly included exactly once provided X was a fresh node.

</details>

We can now separate physical storage from the order in which operations are allowed.

<a id="stack"></a>
### 10. Stacks and the call stack

**Definition.** A stack is a last-in, first-out abstract data type supporting push onto and pop from its top; recursive evaluation maintains pending call state with stack-like discipline.

**Why it exists / intuition.** Each unfinished recursive call retains local state and a return position. The most recent call completes first. Python list append/end-pop provides an explicit stack with the same discipline. Query the interpreter recursion limit; increasing it does not replace a depth-safe traversal design.

```text
push 3, push 1, push 4
top -> 4 -> 1 -> 3
pop order: 4, 1, 3
```

**Worked example, by hand.** Push three, one, four. Pops return four leaving [3,1], then one leaving [3], then three leaving empty. Another pop would raise IndexError. Similarly, walking a chain recursively retains one unfinished call per depth, requiring linear auxiliary state.

**In Python.** `--item stack`:

```python
s = []
s.extend([3, 1, 4])
print(s.pop(), s.pop(), s.pop())
```

**[run here]**

```text
4 1 3
```

**Common mistakes.**

- Popping index zero is queue behavior and shifts a list suffix.
- Recursion depth and total recursive work are different quantities.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) uses reverse dependency order; paper Eq. 1’s gradient evaluation depends on an execution graph, not on a stack equation.

**Exercises.**

1. ★ Which value emerges first?
2. ★★ Why can balanced recursion be safe where chain recursion fails?
3. ★★ How can iteration simulate recursion?
4. ★★★ Prove a stack reverses a finite push sequence.

<details><summary>Solutions</summary>

1. Four, the last value pushed. A stack reverses the order of these pushes.
2. A balanced tree has logarithmic height, while a chain has linear height. Active calls follow height, not the total number of nodes.
3. Store explicit frames containing the node and next action. A stack of nodes alone suffices for some preorder walks but not every postorder computation.
4. **Theorem and proof.** After k pushes, the top is the kth element and the entries below preserve earlier push order. A pop removes that last element and restores the state after k−1 pushes. Induction over the number of pops yields the input sequence in reverse.

</details>

Some pending tasks belong last-in-first-out. Others must preserve arrival order.

<a id="queue"></a>
### 11. Queues and bounded buffering

**Definition.** A queue is a first-in, first-out abstract data type supporting insertion at the back and removal from the front.

**Why it exists / intuition.** Serve the oldest pending request first. Python deque supplies efficient endpoint operations [from docs](https://docs.python.org/3/library/collections.html#collections.deque). Its block-based storage avoids shifting a whole suffix. Queue growth still needs a policy: producers can outpace consumers, and bounded queues must block, reject, or discard deliberately.

```text
front [3,1,4] back
remove 3; append 2 -> front [1,4,2] back
```

**Worked example, by hand.** From [3,1,4], remove three and append two, obtaining [1,4,2]. A list pop(0) gives the same values but shifts the remaining references. Repeating that shift while draining a long list can require quadratic total movement.

**In Python.** `--item queue`:

```python
q = deque([3, 1, 4])
print(q.popleft())
q.append(2)
print(list(q))
```

**[run here]**

```text
3
[1, 4, 2]
```

**Common mistakes.**

- A bounded deque can silently discard an old entry when full; choose that policy deliberately.
- Thread-safe endpoint methods do not make an arbitrary multi-step protocol atomic.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) separates production from batch consumption; the paper gives no producer/consumer scheduling equation.

**Exercises.**

1. ★ What is the next removed value?
2. ★★ Derive list-front draining cost.
3. ★★ Does a generator prevent an unbounded consumer queue?
4. ★★★ Prove FIFO order.

<details><summary>Solutions</summary>

1. One, because it has waited longer than four and two.
2. The shifts are n−1,n−2,…,0, totaling n(n−1)/2. A deque avoids moving the whole suffix on each removal.
3. No. Laziness limits work only if the consumer requests and retains a bounded prefix. Appending all yielded items defeats that bound.
4. **Theorem and proof.** Maintain the invariant that queue contents are exactly the enqueued but unremoved values in enqueue order. Appending extends this order; front removal deletes its oldest element. Initialization is empty, so induction proves the contract for every valid operation sequence.

</details>

Sequences preserve position. The next structure instead organizes work around a key.

<a id="hash"></a>
### 12. Hash functions, collisions, and load factor

**Definition.** A hash table maps keys to buckets using a hash function h; with n stored keys and m buckets its load factor is α=n/m, and collisions occur when distinct keys map to the same bucket.

**Why it exists / intuition.** A hash is an address hint, not proof of equality. Separate chaining stores colliding entries together. Under uniform bucket assignment and constant-cost hashing/equality, an unsuccessful search examines expected α entries. Bounded α supports expected constant lookup; resizing requires a separate amortized argument. Neither is a worst-case guarantee.

```text
h(k)=k mod 4
0: []
1: [1,5,9]
2: []
3: []
```

**Worked example, by hand.** One, five, and nine each have remainder one modulo four, so all occupy bucket one. The load factor is three divided by four, or 0.75. An absent thirteen hashes there too and requires checking all three entries under chaining.

**In Python.** `--item hash`:

```python
keys = [1, 5, 9]
buckets = [[] for _ in range(4)]
for x in keys:
    buckets[x % 4].append(x)
print(buckets, len(keys)/len(buckets))
```

**[run here]**

```text
[[], [1, 5, 9], [], []] 0.75
```

The question this fixture answers is whether distinct keys can share a bucket. The printed bucket list, with three keys in bucket one, answers yes and rules out reading a hash as an identity. It measures nothing about speed. Whether expected constant-time lookup survives on a real interpreter is answered later by the measured dictionary table, and whether building the index pays is the prediction you test in the [🔬 Do block](#measurements).

**Common mistakes.**

- Never assume unequal keys have unequal hashes.
- Mutable equality-relevant state makes a key unsafe for hashing.

**Where you will use this.** [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer) counts token pairs by dictionary key; paper §5.1 uses BPE but does not analyze its hash table.

**Exercises.**

1. ★ What is the collision rule in the example?
2. ★★ Why must equal keys have equal hashes?
3. ★★★ Derive expected chain length.
4. ★★★ Derive expected amortized insertion time.

<details><summary>Solutions</summary>

1. Equal remainders modulo four put keys in the same bucket, even though their original values differ.
2. Lookup follows the hash-selected search path. If equal keys selected different paths, insertion and retrieval could treat one logical key as separate entries.
3. **Theorem and proof.** For a fixed absent query bucket, define an indicator for each stored key landing there. Each has expectation 1/m under the uniform assumption. Linearity of expectation gives n/m=α; independence among those indicators is unnecessary for this mean.
4. **Theorem and proof.** Bound α by geometrically growing the bucket array. Rehashing capacities over n insertions costs O(n) total by a geometric sum. Under the stated hashing assumptions, ordinary insertion work also totals expected O(n). Dividing gives expected amortized O(1), while a single resize or adversarial collision chain can remain linear.

</details>

The abstract hash-table argument is useful only if we distinguish it from a particular runtime.

<a id="dict"></a>
### 13. Python dict and set: semantics versus internals

**Definition.** A Python dict maps hashable keys to values and preserves insertion order; a set stores distinct hashable elements without a specified iteration order.

**Why it exists / intuition.** CPython dict uses open addressing: collisions probe alternative slots. Its index structure and entries have distinct roles; deletion and resizing require bookkeeping. Sets also probe but use a separate implementation. Public semantics define correctness; version-specific source explains layout [from docs](https://github.com/python/cpython/blob/main/Objects/dictobject.c).

```text
key -> hash -> probe slots -> compare candidate keys -> value
iteration order is a separate semantic promise
```

**Worked example, by hand.** Insert a then b; update a to three; delete b and reinsert it with four. Iteration gives a then b. Updating preserves position; reinserting moves to the end. The set of [2,1,2] contains one and two, sorted only for reproducible display.

**In Python.** `--item dict`:

```python
d = dict(a=1, b=2)
d["a"] = 3
del d["b"]
d["b"] = 4
print(list(d.items()), sorted(set([2, 1, 2])))
```

**[run here]**

```text
[('a', 3), ('b', 4)] [1, 2]
```

**Common mistakes.**

- Dictionary insertion order is not key-sorted order.
- sys.getsizeof excludes most referenced keys and values.

**Where you will use this.** [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer) needs reproducible tie policies for pair counts; the paper specifies neither Python dict layout nor hash randomization.

**Exercises.**

1. ★ Does changing a value move its key?
2. ★★ Can a tuple containing a list be a key?
3. ★★ How should a test compare sets?
4. ★★★ Explain why collisions cannot justify dropping equality checks.

<details><summary>Solutions</summary>

1. No. Updating an existing key preserves its insertion position.
2. No. Its list member is unhashable, so the tuple cannot supply the needed stable hash. Tuple syntax alone does not guarantee hashability.
3. Compare membership directly through set equality, or sort only for presentation when elements are orderable. Do not assert an undocumented iteration order.
4. Hash functions map a larger key space into a finite hash space, so distinct keys can share a hash. Equality resolves which logical key an entry represents. Treating a matching hash as equality would merge distinct keys and violate the mapping contract; this follows even for a well-distributed hash.

</details>

Text combines sequence semantics with its own representation and ownership constraints.

<a id="string"></a>
### 14. Strings: immutable values and construction cost

**Definition.** A Python string is an immutable sequence of Unicode code points; building a different string creates a distinct value, although an implementation may optimize some allocations.

**Why it exists / intuition.** Code points, displayed characters, and encoded bytes are different units. Repeated immutable prefix construction can copy old text repeatedly; join builds from fragments. Some CPython concatenations receive ownership-dependent optimizations, so do not claim every += execution is quadratic. Stream output when the complete value need not be retained.

```text
fragments: [at] [ten] [tion]
join:      [attention]
prefix lengths: 2 -> 5 -> 9
```

**Worked example, by hand.** The fragments at, ten, tion have lengths two, three, four. Their prefixes have lengths two, five, nine and join into attention. Naive immutable concatenation copies these growing prefixes; a pre-sized join copies each fragment into its final position.

**In Python.** `--item string`:

```python
parts = ["at", "ten", "tion"]
print("".join(parts))
print([len("".join(parts[:i])) for i in range(1, 4)])
```

**[run here]**

```text
attention
[2, 5, 9]
```

**Common mistakes.**

- Do not use character offsets as byte offsets after UTF-8 encoding.
- Joining an infinite generator cannot produce a finite complete string.

**Where you will use this.** [Chapter 14 §14.5](14_tokenization_from_scratch.md#145-byte-level-bpe-gpt-2-and-after) connects bytes to tokens; paper §5.1 describes its subword vocabulary.

**Exercises.**

1. ★ What is the final text?
2. ★★ What changes with a space separator?
3. ★★ Why can slicing a large string inside a loop matter?
4. ★★★ Derive the naive concatenation cost for equal fragments.

<details><summary>Solutions</summary>

1. The fragments join in order to form attention, with no separator inserted.
2. A separator is inserted between adjacent fragments, not before the first or after the last. Those inserted characters contribute to output length.
3. Slices generally create substring values and copy their contents in CPython. Repeating long slices can add substantial work even when the loop’s visible body is short.
4. **Theorem and proof.** For n fragments each of length c, prefix j has length jc. Copying each prefix costs c times the sum from one to n, namely cn(n+1)/2. Thus work is Θ(cn²) under that copying model, versus Θ(cn) payload copying for a pre-sized construction.

</details>

Constructing text is only half the problem; finding structure inside it requires its own invariant.

<a id="search"></a>
### 15. Substring search and the failure-function idea

**Definition.** Substring search returns an index i with text[i:i+m]=pattern of length m, or an absence marker; KMP uses matched-prefix information to avoid rechecking text positions after a mismatch.

**Why it exists / intuition.** Naive search can recompare repeated prefixes. KMP records the longest proper prefix that is also a suffix of matched text, retaining that certificate after a mismatch. This replaces redundant comparisons with state. Python find has its own optimized machinery; the teaching implementation exposes the invariant.

```text
ababac
abac    mismatch after aba
  abac  reuse the overlapping a, then finish
```

**Worked example, by hand.** For abac, prefix lengths are [0,0,1,0]. Scan aba; text b mismatches expected c. Fall back from matched length three to one, retaining a. Then b,a,c complete the match at index five. Start index is five minus four plus one, or two.

**In Python.** `--item search`:

```python
text, pattern = "ababac", "abac"
print(kmp(text, pattern))
print(text[2:6], text.find(pattern))
```

**[run here]**

```text
2
abac 2
```

**Common mistakes.**

- After a mismatch, falling back changes matched length, not the text cursor.
- Define empty-pattern behavior before testing boundaries.

**Where you will use this.** [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer) treats tokenization as structured string processing; no KMP equation appears in the Transformer paper.

**Exercises.**

1. ★ Where is abac in ababac?
2. ★★ What does an empty pattern return here?
3. ★★ Why can naive search be quadratic?
4. ★★★ Prove the scan phase is linear.

<details><summary>Solutions</summary>

1. At zero-based index two, spanning the final four code points.
2. Zero. It matches the empty prefix before any character is consumed; the function handles this before indexing the pattern.
3. A long repeated-character pattern that fails near its end can require nearly m comparisons at nearly every text position, giving Θ(nm) in that family when m≤n/2: (n−m+1)m≥nm/2 comparisons.
4. **Theorem and proof.** Each forward text step increases matched length by at most one. Each failure-loop iteration strictly decreases it. Across the scan, total decreases cannot exceed total increases plus the initial value, which is zero. Thus there are O(n) forward and fallback steps. The same potential argument bounds prefix-table construction by O(m), giving O(n+m) total.

</details>

## Chapter III. Trees, priorities, and graph structure

> **Mental model.** Structure rules out work. An ordering invariant discards candidates; a frontier chooses unfinished work; a dependency edge constrains when work may run.

<a id="bst"></a>
### 16. Binary search trees and height

**Definition.** A binary search tree stores keys so every key in a node’s left subtree is smaller and every key in its right subtree is larger, under a stated policy for duplicates.

**Why it exists / intuition.** A comparison discards one subtree. Unlike sorted arrays, trees can update without shifting a suffix. Speed depends on height, the largest root-to-leaf edge count: sorted insertion into an unbalanced tree produces a chain. “It is a tree” is not a logarithmic-time guarantee.

```text
    3
   / \
  1   4
   \
    2
```

**Worked example, by hand.** Seeking two, compare with three and descend left; compare with one and descend right; compare with two and stop. The path [3,1,2] discards impossible subtrees at every comparison. A missing key would finish at a null child.

**In Python.** `--item bst`:

```python
tree = (3, (1, None, (2, None, None)), (4, None, None))
node, path = tree, []
while node:
    key, left, right = node; path.append(key)
    if key == 2: break
    node = left if 2 < key else right
print(path)
```

**[run here]**

```text
[3, 1, 2]
```

**Common mistakes.**

- A locally ordered parent/child pair does not establish the global subtree property.
- Do not claim O(log n) without controlling height.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) can use ordered indexes for ranges; the paper does not require a BST implementation.

**Exercises.**

1. ★ Why move left from three when seeking two?
2. ★★ Give a worst-case insertion order.
3. ★★ What duplicate policy could you choose?
4. ★★★ Prove search costs O(h+1).

<details><summary>Solutions</summary>

1. Every right-subtree key exceeds three and cannot equal two, so only the left subtree remains possible.
2. Strictly increasing keys make ordinary unbalanced insertion repeatedly follow right children, producing a chain.
3. Store a count at each distinct-key node, or use a secondary unique tie key. State the policy so search and deletion agree.
4. **Theorem and proof.** Every unsuccessful comparison descends one edge and excludes one subtree using the global ordering invariant. A root-to-null path crosses at most h+1 stored nodes. Constant work per node gives the bound, and a chain makes it Θ(n) in the worst shape.

</details>

The search rule was correct for every shape. Its speed now requires a shape invariant.

<a id="balanced"></a>
### 17. Balanced trees in one invariant

**Definition.** An AVL tree is a binary search tree in which the heights of the two child subtrees differ by at most one at every node; rotations restore this condition while preserving key order.

**Why it exists / intuition.** Balance constrains heights, not exact subtree sizes. AVL and red-black trees enforce different invariants to prevent unsupported long branches. Python dict is neither: it is a hash table. Rotations must preserve key order and update metadata. Prefer a tested ordered-tree implementation for production updates.

```text
    b          a
   / \   ->   / \
  a   C      A   b
 / \            / \
A   B          B   C
right rotation: inorder remains A,a,B,b,C
```

**Worked example, by hand.** With leaf height zero, minimum AVL node counts satisfy N(0)=1,N(1)=2 and N(h)=1+N(h−1)+N(h−2). Successive values are one, two, four, seven, twelve, twenty. Exponential minimum growth prevents height from growing linearly with node count.

**In Python.** `--item balanced`:

```python
height_nodes = [1, 2]
for _ in range(4):
    height_nodes.append(1 + height_nodes[-1] + height_nodes[-2])
print(height_nodes)
```

**[run here]**

```text
[1, 2, 4, 7, 12, 20]
```

**Common mistakes.**

- Balance must hold recursively at every node, not just the root.
- A rotation must update stored heights or other augmented metadata.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) can benefit from range indexes; balanced-tree analysis is background, not a claim from a paper equation.

**Exercises.**

1. ★ Why can two child sizes differ substantially?
2. ★★ What does a rotation preserve?
3. ★★★ Prove logarithmic AVL height.
4. ★★★ Why does the drawn rotation preserve ordering?

<details><summary>Solutions</summary>

1. The constraint controls height difference rather than exact node count. Different shapes with the same height can have different sizes.
2. It preserves inorder key sequence by moving whole ordered subtrees around neighboring keys. Node parent relations change but their sorted order does not.
3. **Theorem and proof.** The minimum-node recurrence implies N(h)≥2N(h−2) for h≥2 because N(h−1)≥N(h−2). Repeating gives an exponential lower bound proportional to 2^(h/2). Taking logarithms of n≥N(h) yields h=O(log n).
4. Before rotation, A<a<B<b<C in inorder, where each symbol A,B,C denotes an entire key interval. Afterwards A is still left of a; B is right of a and left of b; C is right of b. The inorder sequence is identical, hence the BST property remains true.

</details>

An ordered tree supports lookup, but many computations must visit every node in a deliberate order.

<a id="traversal"></a>
### 18. Tree traversals: where the visit happens

**Definition.** A depth-first binary-tree traversal is preorder if it visits a node before its children, inorder if it visits between left and right children, and postorder if it visits after both children.

**Why it exists / intuition.** Visit timing follows the task: parents first for some serialization, children first for subtree aggregates. Recursion and explicit frames can express the same schedule. A graph additionally needs a visited policy because successors may be shared. Tree structure alone does not prevent a careless representation from containing cycles.

```text
tree: root 2, left 1, right 3
preorder:  root, left, right
inorder:   left, root, right
postorder: left, right, root
```

**Worked example, by hand.** For root two with leaves one and three, inorder visits left one, root two, right three. Preorder is [2,1,3]; postorder is [1,3,2]. The generator yields incrementally but retains active recursive frames; collecting its output also retains the resulting list.

**In Python.** `--item traversal`:

```python
tree = (2, (1, None, None), (3, None, None))
def inorder(t):
    if t:
        yield from inorder(t[1]); yield t[0]; yield from inorder(t[2])
print(list(inorder(tree)))
```

**[run here]**

```text
[1, 2, 3]
```

**Common mistakes.**

- Replacing recursion with a stack must preserve the intended visit order.
- A generator is not automatically constant-space if it recursively retains frames.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) needs children’s contributions before finalizing upstream gradients; that dependency reasoning complements paper Eq. 1.

**Exercises.**

1. ★ Which traversal outputs root last?
2. ★★ How does iterative inorder work?
3. ★★ What are time and auxiliary space?
4. ★★★ Prove BST inorder is sorted.

<details><summary>Solutions</summary>

1. Postorder, because both child traversals complete before the root visit.
2. Push nodes while descending left. Pop and visit the next node, then repeat from its right child. The stack records ancestors whose right subtrees remain unfinished.
3. Every node is visited once, giving Θ(n) time. Recursive or standard iterative traversal retains O(h) active state, excluding a collected output list.
4. **Theorem and proof.** Induct on subtree size. By induction the left and right inorder sequences are sorted. The BST invariant puts every left key below the root and every right key above it. Concatenating left sequence, root, and right sequence therefore preserves sorted order; the empty tree starts the induction.

</details>

Sometimes maintaining full search order is unnecessary. We only need the next best candidate.

<a id="heap"></a>
### 19. Heaps, priority queues, and top-k

**Definition.** A binary min-heap is a complete binary tree stored in an array with each parent key no greater than its children; a priority queue removes an item of minimum priority rather than earliest arrival.

**Why it exists / intuition.** A heap exposes the next extreme without fully sorting everything. Children occupy indices 2i+1 and 2i+2. Retain the largest k values in a min-heap whose root is the easiest retained candidate to evict. GPU top-k kernels solve a related problem with different implementations.

```text
heap [1,2,3,4]
      1
     / \
    2   3
   /
  4
```

**Worked example, by hand.** Heapify [4,1,3,2] to [1,2,3,4] here; repeated minimum removal returns one, two, three, four. A heap need not look sorted. Retaining k candidates costs O(n log k), with O(k log k) final ordering when sorted output is required; compare measured constants with full sorting.

**In Python.** `--item heap`:

```python
h = [4, 1, 3, 2]
heapq.heapify(h)
print(h)
print([heapq.heappop(h) for _ in range(4)])
```

**[run here]**

```text
[1, 2, 3, 4]
[1, 2, 3, 4]
```

**Common mistakes.**

- heap[1] is not necessarily the second-smallest item.
- Tuple priorities need a tie counter if payloads are not comparable.

**Where you will use this.** [Chapter 10 §10.8](10_training_and_inference.md#108-inference-turning-probabilities-into-text) covers beam and sampling; paper §6.1 describes beam decoding, not heapq.

**Exercises.**

1. ★ What can you conclude about heap[0]?
2. ★★ Why may sorting beat a heap for large k?
3. ★★★ Prove push/pop costs O(log n).
4. ★★★ Derive linear-time heap construction.

<details><summary>Solutions</summary>

1. It is a global minimum: every descendant is at least its parent, so following a root path establishes the root’s bound.
2. Both approach n log n work, but Python’s sort has efficient native loops and favorable constants. The measured crossover is workload dependent.
3. **Theorem and proof.** A complete binary tree has logarithmic height because each full level doubles capacity. Push repairs upward along one path; pop repairs downward along one path. Each level needs constant comparisons and exchanges.
4. **Theorem and proof.** Bottom-up repair at a node costs at most its height. At most n/2^(h+1) nodes have height h, up to rounding. Summing n times h/2^(h+1) over h gives O(n), since this weighted geometric series converges. This is smaller than independently inserting all entries.

</details>

Trees give each nonroot node one parent. Real dependencies and relationships can share successors.

<a id="graph"></a>
### 20. Graphs: representation is an algorithmic choice

**Definition.** A finite graph G=(V,E) consists of vertices V and edges E; an adjacency list stores neighbors per vertex, while an adjacency matrix reserves an entry for each ordered vertex pair.

**Why it exists / intuition.** Choose edge meaning and direction before storage. Lists store existing neighbors efficiently for sparse traversal; matrices trade quadratic space for direct pair access and dense numerical operations. Include isolated vertices explicitly. A graph drawing hides these representation costs and cannot tell you which one to choose.

```text
0 -- 1 -- 2    3
lists: 0:[1], 1:[0,2], 2:[1], 3:[]
```

**Worked example, by hand.** Degrees are [1,2,1,0], summing to four incidences and therefore two undirected edges. Four vertices require sixteen matrix entries. Conventional lists use Θ(V+E) slots versus Θ(V²) for a matrix; Python object overhead is an additional representation cost.

**In Python.** `--item graph`:

```python
g = {0: [1], 1: [0, 2], 2: [1], 3: []}
print([len(g[u]) for u in g])
print(sum(map(len, g.values()))//2, len(g)**2)
```

**[run here]**

```text
[1, 2, 1, 0]
2 16
```

**Common mistakes.**

- Do not confuse a coordinate plot of a function with a graph of relationships.
- Counting undirected adjacency entries counts each edge twice.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) uses directed dependencies; paper Eq. 1 induces operations and values that can be represented as a graph.

**Exercises.**

1. ★ Is vertex three present despite having no neighbors?
2. ★★ When is a matrix reasonable?
3. ★★★ Prove the undirected degree-sum identity.
4. ★★★ Count a complete simple graph’s edges.

<details><summary>Solutions</summary>

1. Yes. The vertex set contains it explicitly. An empty adjacency list records isolation rather than absence.
2. For dense graphs, frequent pair membership queries, or numerical kernels that already process dense adjacency. The quadratic reservation should be justified by the workload.
3. **Theorem and proof.** Each ordinary undirected edge contributes one incidence at each endpoint. Counting incidences by vertices gives the degree sum; counting by edges gives twice the edge count. Loops require a declared degree convention.
4. Each of n vertices pairs with n−1 others, counting each unordered pair twice. Divide n(n−1) by two. For directed edges with no self-loops, ordering matters and no division is made. Adapted from lesson 020, exercise 2.

</details>

Once the representation is fixed, a frontier policy determines which reachable vertex comes next.

<a id="bfs"></a>
### 21. Breadth-first search: distance in edges

**Definition.** Breadth-first search explores reachable vertices in nondecreasing unweighted path length from a source, using a FIFO queue and marking vertices when enqueued.

**Why it exists / intuition.** A FIFO frontier finishes one distance layer before the next. Mark on enqueue so a shared neighbor enters only once. This yields shortest paths in edge count; unequal edge costs invalidate that interpretation even when the drawing makes one route look shorter.

```text
0 -> 1 -> 3
 \-> 2 -> 3
layers: {0}, {1,2}, {3}
```

**Worked example, by hand.** Queue [0]. Remove zero and discover one and two at distance one. Remove one and discover three at distance two. Remove two; three is already seen. Remove three and finish. Distances are [0,1,1,2]; the companion DFS output uses a different ordering.

**In Python.** `--item bfs`:

```python
g = {0: [1, 2], 1: [3], 2: [3], 3: []}
print(bfs(g, 0))
print(dfs(g, 0))
```

**[run here]**

```text
{0: 0, 1: 1, 2: 1, 3: 2}
[0, 1, 3, 2]
```

**Common mistakes.**

- Marking only on removal can enqueue the same vertex many times.
- BFS edge-count distance is not a weighted shortest-path guarantee.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) benefits from graph reachability reasoning; this is background to computation graphs, not a theorem stated by the Transformer paper.

**Exercises.**

1. ★ What is three’s distance?
2. ★★ How do you reconstruct a shortest path?
3. ★★ What is the traversal cost?
4. ★★★ Prove first discovery gives shortest distance.

<details><summary>Solutions</summary>

1. Two edges: either path through one or through two attains it.
2. Record parent[v]=u when v is first discovered from u. Follow parents backward from the destination and reverse that sequence; unreachable vertices have no such certificate.
3. With adjacency lists, each reached vertex is enqueued once and each outgoing edge is scanned once. Cost is O(V+E) including initialization; auxiliary queue and visited state are O(V).
4. **Theorem and proof.** Induct on queue layers. The source has distance zero. While processing layer d, every newly discovered neighbor has a path of length d+1. A shorter path would have a predecessor in an earlier layer, which would already have discovered that neighbor. Thus the assigned distance is minimal.

</details>

Breadth-first order certifies distances. A stack chooses a different, useful exploration order.

<a id="dfs"></a>
### 22. Depth-first search: finish one branch

**Definition.** Depth-first search follows a newly discovered neighbor before continuing sibling choices; an explicit LIFO worklist or recursive frames implements this exploration.

**Why it exists / intuition.** A stack finishes branches before siblings. Reverse neighbors before pushing to follow written adjacency order. Our mark-on-pop version can hold duplicate pending entries, so its worklist can use O(E) space. A frame-based traversal marking discovery can retain O(V) state and reproduce recursive entry/exit events.

```text
0 -> 1 -> 3
 \-> 2 -> 3
branch order: 0,1,3,2
```

**Worked example, by hand.** Pop zero, push two then one. Pop one, push three. Pop three and finish its branch. Pop two, push three again; skip the already visited pop. Output [0,1,3,2] contains four distinct vertices despite a duplicate worklist entry.

**In Python.** `--item dfs`:

```python
g = {0: [1, 2], 1: [3], 2: [3], 3: []}
print(dfs(g, 0))
print(len(set(dfs(g, 0))))
```

**[run here]**

```text
[0, 1, 3, 2]
4
```

**Common mistakes.**

- A visited neighbor does not by itself prove a directed cycle.
- Do not claim O(V) pending storage for a push-all, mark-on-pop implementation without further reasoning.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) needs dependency discovery before scheduling backward operations; no DFS equation appears in the paper.

**Exercises.**

1. ★ Is this DFS order a shortest-path ordering?
2. ★★ How do directed cycle colors work?
3. ★★ Why reverse neighbors before pushing?
4. ★★★ Prove reachability completeness.

<details><summary>Solutions</summary>

1. No. Vertex three appears before two despite being farther from zero in edge count.
2. White means unseen, gray means active in the current recursion path, black means completed. An edge to gray certifies a directed cycle; an edge to black need not.
3. A stack reverses push order. Reversing the adjacency list before pushing makes the first listed neighbor the next one processed.
4. **Theorem and proof.** Every pushed vertex has a path from the source, by induction on the edge that pushed it. If a reachable vertex were never visited, take the first unvisited vertex on a source path. Its visited predecessor scans the connecting edge and pushes it, contradicting eventual exhaustion without its visit.

</details>

Reaching every vertex is not enough when one computation must precede another.

<a id="topo"></a>
### 23. Topological sorting and the autograd graph

**Definition.** A topological order of a directed graph lists every vertex so each edge u→v places u before v; such an order exists exactly when the finite graph has no directed cycle.

**Why it exists / intuition.** Kahn’s algorithm counts unfinished incoming dependencies and emits ready vertices. Reverse-mode differentiation reverses a valid forward order while accumulating every downstream contribution. Scheduling and derivative formulas are separate responsibilities: Chapter 15 supplies the derivatives. A shared value must not be finalized after only one consumer contributes.

```text
x -> a -> loss
 \-> b -> loss
forward: x,a,b,loss; backward scheduling reverses it
```

**Worked example, by hand.** Indegrees start x:0,a:1,b:1,loss:2. Emit x: a and b become ready. Emit a: loss waits on b. Emit b: loss becomes ready. Emit loss. Reverse [x,a,b,loss] for backward scheduling. A cycle must be rejected, not returned as a partial success.

**In Python.** `--item topo`:

```python
g = {"x": ["a", "b"], "a": ["loss"], "b": ["loss"], "loss": []}
order = topo(g)
print(order, list(reversed(order)))
```

**[run here]**

```text
['x', 'a', 'b', 'loss'] ['loss', 'b', 'a', 'x']
```

**Common mistakes.**

- Reversing an arbitrary DFS visit list need not be a topological order.
- Shared upstream values need sums of gradients, not the last contribution only.

**Where you will use this.** [Chapter 15 §15.13](15_backprop_by_hand.md#1513-what-you-learned-that-autograd-hides) develops actual reverse-mode derivatives for paper Eq. 1; topological order supplies an execution discipline.

**Exercises.**

1. ★ Can b precede a?
2. ★★ What happens if loss points back to x?
3. ★★★ Prove a finite DAG has a zero-indegree vertex.
4. ★★★ Prove Kahn’s algorithm correct.

<details><summary>Solutions</summary>

1. Yes. Neither depends on the other, so both valid orders respect all directed edges.
2. Every vertex participates in a directed dependency cycle. No complete topological order exists, and the implementation rejects the graph.
3. **Theorem and proof.** If every vertex had a predecessor, repeatedly follow incoming edges backward. Finiteness forces a repeated vertex, creating a directed cycle. This contradicts acyclicity.
4. **Theorem and proof.** Choose a zero-indegree vertex, whose placement violates no remaining edge. Removing it cannot create a cycle. Apply the preceding existence argument repeatedly to emit all vertices of a DAG. Conversely, any directed cycle would require one of its vertices to precede itself in a topological order, impossible. Adapted from lesson 020’s dependency exercise.

</details>

An ordinary queue counts edges equally. Weighted routes require choosing by accumulated cost.

<a id="dijkstra"></a>
### 24. Dijkstra: shortest paths with nonnegative weights

**Definition.** For a weighted directed graph with nonnegative edge weights, Dijkstra’s algorithm repeatedly finalizes the smallest tentative source distance and relaxes outgoing edges, where relaxing u→v replaces d(v) by min(d(v),d(u)+w(u,v)).

**Why it exists / intuition.** Unequal edge costs require a priority frontier. A minimum tentative distance is safe only when remaining edges cannot reduce accumulated cost. Our heap inserts improved candidates and skips stale pops. Its vertex labels must be comparable; a tie counter supports arbitrary payloads in a production implementation.

```text
0 --4--> 1
 \--1--> 2 --2--> 1
3 is unreachable
```

**Worked example, by hand.** Pop source zero: propose four for vertex one and one for vertex two. Pop two: one plus two gives three for vertex one, improving four. Pop one at three; skip its later stale four. Unreachable vertex three stays infinity. Negative weights are rejected.

**In Python.** `--item dijkstra`:

```python
g = {0: [(1, 4), (2, 1)], 1: [], 2: [(1, 2)], 3: []}
d = dijkstra(g, 0)
print(d)
```

**[run here]**

```text
{0: 0, 1: 3, 2: 1, 3: inf}
```

**Common mistakes.**

- Negative edges invalidate the finalization proof even without a negative cycle.
- Heap duplicates must be recognized as stale or work can grow unnecessarily.

**Where you will use this.** [Chapter 14 §14.6](14_tokenization_from_scratch.md#146-wordpiece-and-unigram-sentencepiece) has weighted segmentation paths; DAG dynamic programming can exploit that special structure instead of Dijkstra. No matching Transformer equation.

**Exercises.**

1. ★ Why does the direct edge lose?
2. ★★ What does infinity mean here?
3. ★★ State a safe complexity bound for this implementation.
4. ★★★ Prove the greedy finalization step.

<details><summary>Solutions</summary>

1. Its cost is four, while the two-edge route costs one plus two, or three. Fewest edges and least total weight differ.
2. No source path was found. It is a sentinel for unreachable distance, not an edge weight or a numerical overflow measurement.
3. Each successful relaxation inserts an entry, at most O(E). Heap operations cost O(log(E+2)), giving O((V+E)log(E+2)) time and O(V+E) auxiliary storage. Simpler textbook V-based bounds assume graph/model details or decrease-key support.
4. **Theorem and proof.** Suppose a smaller path reached the popped vertex through an unfinalized region. Take its first unfinalized vertex; its predecessor was finalized and would have relaxed that prefix distance. Nonnegative remaining edges make that prefix no greater than the alleged shorter total, contradicting the popped minimum. Induction starts with source distance zero.

</details>

A single-source traversal sees only what that source can reach. Restarting reveals the partition.

<a id="components"></a>
### 25. Connected components and the meaning of a graph

**Definition.** A connected component of an undirected graph is a maximal vertex subset whose members are mutually reachable by paths.

**Why it exists / intuition.** Restart reachability from every unassigned vertex. Each undirected traversal finds one maximal connected set. Direction changes the definition: weak connectivity ignores arrows, while strong connectivity requires paths both ways. The provided function assumes undirected adjacency; it is not a strongly connected components algorithm.

```text
component A: 0--1
component B: 2--3
component C: 4
```

**Worked example, by hand.** From zero reach one: [0,1]. Skip assigned one. From two reach three: [2,3]. Skip assigned three. From four reach only itself: [4]. These three groups partition the vertices; omitting isolates from the input would lose the last group.

**In Python.** `--item components`:

```python
g = {0: [1], 1: [0], 2: [3], 3: [2], 4: []}
print(components(g))
print(len(components(g)))
```

**[run here]**

```text
[[0, 1], [2, 3], [4]]
3
```

**Common mistakes.**

- Ordinary components are not strongly connected components.
- A maximal connected set is not necessarily the largest component.

**Where you will use this.** [Chapter 39 §39.4](39_data_engineering.md#394-cleaning-exact-deduplication-near-deduplication-and-pii) motivates data provenance; components can group linked duplicates before splitting datasets, a pipeline application outside the original paper.

**Exercises.**

1. ★ Does an isolated vertex count?
2. ★★ Why group duplicate-linked records before splitting?
3. ★★ What storage does the result require?
4. ★★★ Prove components partition V.

<details><summary>Solutions</summary>

1. Yes. A length-zero path reaches itself, so its singleton set is connected and maximal.
2. If related records must stay together, splitting an entire component prevents a chain of duplicate relationships from crossing train/evaluation boundaries. The edge definition still needs scientific justification.
3. Every vertex appears once across component lists, so output storage is Θ(V). The traversal and seen state add their own auxiliary costs.
4. **Theorem and proof.** Reachability in an undirected graph is reflexive through empty paths, symmetric by reversing paths, and transitive by concatenating walks and removing cycles. It is therefore an equivalence relation. Its equivalence classes are disjoint, cover V, and are precisely maximal connected sets.

</details>

One more tree organization is useful when the relationships are shared string prefixes.

<a id="trie"></a>
### 26. Tries and vocabulary prefixes

**Definition.** A trie stores strings along root-to-node symbol paths, with terminal markers distinguishing complete keys from proper prefixes; lookup takes one transition per consumed symbol.

**Why it exists / intuition.** A trie answers prefix questions without hashing every candidate prefix separately. Terminal markers distinguish stored keys from paths that merely exist. BPE is not generally greedy longest-prefix matching: learned merge ranks matter. A lookup structure is appropriate only when it preserves the tokenizer’s actual contract.

```text
root -> a* -> t*
           \-> s*
* marks a complete vocabulary entry
```

**Worked example, by hand.** Insert a, at, as along shared edge a, marking all three endpoints. For atom, a is first best; t extends best to at; no o transition exists, so return at. For to, the root lacks t, so return None.

**In Python.** `--item trie`:

```python
root = trie(["a", "at", "as"])
print(longest_prefix(root, "atom"))
print(longest_prefix(root, "to"))
```

**[run here]**

```text
at
None
```

**Common mistakes.**

- Do not confuse an existing prefix with a stored complete key.
- A Unicode-character trie and a byte trie consume different alphabets.

**Where you will use this.** [Chapter 14 §14.4](14_tokenization_from_scratch.md#144-encoding-at-inference-merges-in-learned-order) explains ranked merges; paper §5.1’s BPE reference does not license replacing that rule.

**Exercises.**

1. ★ Why is a also a valid match?
2. ★★ What is the lookup complexity?
3. ★★ Why use None for the terminal marker here?
4. ★★★ Prove longest-prefix correctness.

<details><summary>Solutions</summary>

1. Its endpoint has a terminal marker. It remains a candidate even though longer keys extend it.
2. O(m) transitions for a query of length m when each transition lookup is expected constant time. Dictionary-backed child maps inherit hashing assumptions; fixed-alphabet arrays have different memory costs.
3. String iteration yields string symbols, so None cannot collide with a character edge. A more general alphabet would need a distinct sentinel outside its symbol domain.
4. **Theorem and proof.** After consuming each prefix, best records the deepest terminal encountered on that unique path. Any matching stored prefix must end at one of those terminals. At mismatch no longer matching path can exist; at text exhaustion no longer prefix is possible. Therefore the deepest recorded terminal is exactly the longest stored prefix.

</details>

## Chapter IV. Ordering, windows, and physical memory

> **Mental model.** Algorithms select which operations occur. Layout and execution determine how those operations reach hardware. Preserve both the mathematical contract and the ownership contract while optimizing.

<a id="sorting"></a>
### 27. Comparison sorting and its lower bound

**Definition.** A comparison sort orders records using comparisons between keys; for n distinct keys any deterministic binary-comparison sorting algorithm has worst-case decision-tree depth Ω(n log n).

**Why it exists / intuition.** Each comparison reveals limited ordering information. A correct algorithm must distinguish enough input permutations to sort them all. Merge sort meets the resulting bound; heapsort reduces auxiliary array storage; quicksort needs a worst-case policy. Python’s adaptive stable sort is the practical baseline, not a universal performance winner.

```text
comparison?
 /       \
less    greater
leaves must distinguish n! possible input orders
```

**Worked example, by hand.** Four distinct keys have twenty-four permutations. Depth four allows at most sixteen binary decision leaves, insufficient; depth five allows thirty-two. Thus some input needs at least five comparisons. Merge sort returns [1,2,3,4] on the example, without claiming that every input attains the lower bound.

**In Python.** `--item sorting`:

```python
a = [4, 1, 3, 2]
print(merge_sort(a))
print(math.factorial(len(a)), math.ceil(math.log2(math.factorial(len(a)))))
```

**[run here]**

```text
[1, 2, 3, 4]
24 5
```

**Common mistakes.**

- Counting/radix sorting uses more than pairwise comparisons, so the lower bound does not apply unchanged.
- Average quicksort behavior does not eliminate its worst case.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) uses ordering to reduce padding; paper §5.1’s batching policy is a systems motivation rather than a sorting theorem.

**Exercises.**

1. ★ Why are distinct keys assumed?
2. ★★ Why can an already sorted input be cheap?
3. ★★★ Prove Ω(n log n) without Stirling’s formula.
4. ★★★ Explain merge sort’s optimality boundary.

<details><summary>Solutions</summary>

1. They give n! distinguishable orders without equality ambiguities. A lower bound on this valid subdomain already lower-bounds the general sorting problem.
2. An adaptive algorithm can detect a run or special case. A worst-case lower bound guarantees a hard input, not uniform cost over all inputs.
3. **Theorem and proof.** A depth-d binary tree has at most 2^d leaves, so d≥log₂(n!). For n≥2, the largest floor(n/2) factors in n! are each at least n/2. Therefore log₂(n!)≥floor(n/2)log₂(n/2)=Ω(n log n).
4. Its Θ(n log n) worst-case comparison work matches this lower bound to a constant factor in the comparison model. This does not prove best wall time, smallest memory, or optimality when bounded integer keys permit noncomparison operations.

</details>

The comparison lower bound includes its own escape clause: use information beyond comparisons.

<a id="radix"></a>
### 28. Counting and radix sorting

**Definition.** Counting sort orders integer keys from a bounded range of size K in O(n+K) time; least-significant-digit radix sort uses stable digit passes to order fixed-base integer representations.

**Why it exists / intuition.** A small key domain permits direct addressing instead of comparisons. Count keys and emit them in order. Stable digit passes extend this idea to larger integers, retaining earlier digit ordering within ties. Digit count and base remain part of the complexity; unbounded keys do not become constant-size.

```text
keys [2,1,2,0] -> counts [1,1,2] -> [0,1,2,2]
radix: units first, tens second; preserve order within each bucket
```

**Worked example, by hand.** Counting [2,1,2,0] gives [1,1,2] and output [0,1,2,2]. For [21,13,12,21], the stable units pass gives [21,21,12,13]. The tens pass groups [12,13] before [21,21], yielding [12,13,21,21]. Stable ties preserve lower-digit order.

**In Python.** `--item radix`:

```python
a = [21, 13, 12, 21]
print(counting_sort([2, 1, 2, 0], 3))
print(radix(a))
```

**[run here]**

```text
[0, 1, 2, 2]
[12, 13, 21, 21]
```

**Common mistakes.**

- A huge mostly empty key range can make counting sort wasteful.
- An unstable digit pass can destroy the ordering built by earlier passes.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) can use bounded length or token-ID buckets; these are pipeline choices not specified by a Transformer equation.

**Exercises.**

1. ★ What are the counts for the small example?
2. ★★ How do negative keys change the contract?
3. ★★ Derive radix work for d digits and base b.
4. ★★★ Prove LSD radix sorting correct.

<details><summary>Solutions</summary>

1. Key zero occurs once, key one once, key two twice. Reading those frequencies in key order reconstructs the sorted multiset.
2. A bounded interval can be shifted by its minimum before counting. Radix needs an explicit signed-key policy; the supplied function rejects negatives.
3. Each stable pass scans n records and b buckets, costing O(n+b). Repeating d passes gives O(d(n+b)) time and typical O(n+b) auxiliary storage.
4. **Theorem and proof.** After j stable passes, records are sorted by their j lowest digits. The next pass groups by digit j+1 while preserving prior order within equal groups. Those groups are in higher-digit order and internally lower-digit order, proving the induction. After all digits, full numeric order follows.

</details>

Correct key order still leaves a choice about ties. That choice can affect reproducibility.

<a id="stability"></a>
### 29. Stable sorting and NumPy argsort

**Definition.** A stable sort preserves input order among records with equal sort keys; argsort returns a permutation of indices whose application places an array in key order.

**Why it exists / intuition.** Stability makes tie handling reproducible and supports staged lexicographic sorting. Argsort separates the permutation from moving aligned data fields. Apply it consistently to features, labels, and IDs. Sorting lengths correctly while scrambling their associated records still corrupts the dataset. Python sorted is stable [from docs](https://docs.python.org/3/howto/sorting.html).

```text
[(2,a),(1,b),(2,c)] -> [(1,b),(2,a),(2,c)]
indices:                 1      0      2
```

**Worked example, by hand.** Sorting [(2,a),(1,b),(2,c)] by the first field puts b first and preserves a before c. Stable argsort of [2,1,2] yields indices [1,0,2]. Apply that permutation to every aligned field; specifying stability makes the tie policy explicit.

**In Python.** `--item stability`:

```python
records = [(2, "a"), (1, "b"), (2, "c")]
print(sorted(records, key=lambda r: r[0]))
x = np.array([2, 1, 2])  # (3,)
print(np.argsort(x, kind="stable").tolist())
```

**[run here]**

```text
[(1, 'b'), (2, 'a'), (2, 'c')]
[1, 0, 2]
```

**Common mistakes.**

- Sorting labels independently from features destroys pairing.
- A tuple default comparison may use secondary fields when you intended a single key.

**Where you will use this.** [Chapter 10 §10.7](10_training_and_inference.md#107-batching) requires aligned batch records; the paper does not prescribe host-side tie ordering.

**Exercises.**

1. ★ Which equal-key record stays first?
2. ★★ How do two stable passes implement a two-key sort?
3. ★★ How do you invert an argsort permutation p?
4. ★★★ Prove staged stable sorting works.

<details><summary>Solutions</summary>

1. Record a stays before c because a preceded c in the input.
2. Sort by the secondary key first, then stably by the primary key. Primary groups form in order, retaining secondary order within equal-primary groups.
3. Create inverse positions so inverse[p[i]]=i. Then applying the inverse to the sorted aligned sequence restores the original order.
4. **Theorem and proof.** After the secondary pass, every subsequence selected by a common primary key is in secondary order. The stable primary pass gathers each such subsequence without changing that order. Different groups follow primary order, so the final sequence is lexicographically sorted.

</details>

Once an ordering is available, use it to eliminate regions instead of scanning them.

<a id="binary"></a>
### 30. Binary search: boundaries and monotone decisions

**Definition.** Lower-bound binary search returns the first index i with a[i]≥target in a nondecreasing array, or n if no such index exists, by maintaining a half-open candidate interval [lo,hi).

**Why it exists / intuition.** Treat search as finding a boundary: everything below lo is too small, everything from hi onward is large enough. The same invariant handles monotone Boolean decisions. Maximum batch-size search requires genuinely monotone feasibility under fixed model, sequence length, precision, allocator state, and competing activity.

```text
[ too small | unresolved [lo,hi) | large enough ]
mid < target -> lo=mid+1; otherwise hi=mid
```

**Worked example, by hand.** For [2,4,4,7] and target four: (lo,hi) starts (0,4); mid two gives hi=2; mid one gives hi=1; mid zero gives lo=1. Return one. Target eight returns end index four. Bounds [8,16,32] put lengths [7,8,9,33] at insertion positions [0,0,1,3].

**In Python.** `--item binary`:

```python
a = [2, 4, 4, 7]
print(lower_bound(a, 4), lower_bound(a, 8))
print([lower_bound([8, 16, 32], x) for x in [7, 8, 9, 33]])
```

**[run here]**

```text
1 4
[0, 0, 1, 3]
```

**Common mistakes.**

- An arbitrary success/failure experiment is not necessarily a monotone predicate.
- Returning any equal duplicate does not implement lower_bound.

**Where you will use this.** [Chapter 36 §36.6](36_experiments_one_gpu_to_many.md#366-use-one-gpu-well-before-asking-for-many) discusses batch feasibility; [Chapter 32 §32.9](32_profiling_and_optimization.md#329-the-fixes-measured-on-the-10m-model) measures optimization. This search is our method, not a paper equation.

**Exercises.**

1. ★ Why is hi initialized to n rather than n−1?
2. ★★ How do you find the maximum true prefix?
3. ★★ Why might batch-fit observations violate the model?
4. ★★★ Prove lower_bound correct and logarithmic.

<details><summary>Solutions</summary>

1. The answer can be the end position n. A half-open interval represents that boundary cleanly and handles empty arrays.
2. Search for the first false predicate value, then subtract one, with explicit sentinels for all-false and all-true domains. A monotone prefix is required.
3. Different sequence lengths, retained tensors, fragmentation, or concurrent activity can change feasibility between trials. Fix these controls and revalidate the chosen boundary.
4. **Theorem and proof.** Initially the outside regions are empty. If a[mid]<target, sortedness certifies every index through mid is too small; otherwise all indices from mid onward are large enough. Each update preserves certificates and strictly shortens the interval by roughly half. At lo=hi the boundary is unique, reached after O(log(n+1)) iterations.

</details>

A moving boundary can also exploit relationships between neighboring queries.

<a id="window"></a>
### 31. Two pointers and sliding windows

**Definition.** A two-pointer algorithm maintains a pair of positions whose movement rules discard impossible candidates; a sliding window maintains a contiguous interval and updates an aggregate as its boundaries move.

**Why it exists / intuition.** Monotone pointer movement can make nested-looking work linear. Justify every discarded candidate. Fixed windows subtract the outgoing value and add the incoming value; variable windows require additional monotonicity assumptions. Negative values can break sum-based shrinking rules. Attention windows restrict interactions, not necessarily the underlying dense allocation.

```text
pair search: [1,2,4,7], target 6
window sums: [1,2] -> [2,4] -> [4,7]
```

**Worked example, by hand.** For target six, endpoints one and seven sum eight, so move right leftward. One plus four is five, so advance left. Two plus four is six. Width-two sums start three, then three−one+four=six, then six−two+seven=eleven.

**In Python.** `--item window`:

```python
a = [1, 2, 4, 7]
print(pair_sum(a, 6))
print(windows(a, 2))
```

**[run here]**

```text
(1, 2)
[3, 6, 11]
```

**Common mistakes.**

- Two-sum pointer elimination assumes sorted input.
- A dense masked attention matrix still allocates dense storage unless the implementation exploits the window.

**Where you will use this.** [Chapter 25 §25.5](25_efficient_attention_and_ssms.md#255-sliding-window-and-sparse-attention) changes attention connectivity relative to paper Eq. 1.

**Exercises.**

1. ★ What leaves and enters at the first slide?
2. ★★ Why is fixed-width summation O(n)?
3. ★★ What can go wrong with negative values in variable windows?
4. ★★★ Prove sorted two-pointer elimination.

<details><summary>Solutions</summary>

1. One leaves and four enters, changing the sum from three to six.
2. The first window costs O(k) and each of the n−k slides performs constant work. Since k≤n, total is O(n).
3. Extending a window may decrease its sum and shrinking may increase it. A monotone expand/shrink rule justified for nonnegative inputs can discard valid answers.
4. **Theorem and proof.** If a[lo]+a[hi]<target, pairing a[lo] with any remaining value at most a[hi] is also too small, so lo is safely discarded. If the sum is too large, every remaining partner at least a[lo] with a[hi] is too large, so hi is safely discarded. The interval shrinks each step, giving O(n) work.

</details>

The operation count is now small. We must still ask where the touched bytes live.

<a id="layout"></a>
### 32. Strides, views, copies, and cache traffic

**Definition.** For an array with base pointer b and byte strides s₀,…,sᵣ₋₁, element index (i₀,…,iᵣ₋₁) is addressed at b+Σiⱼsⱼ; a view changes indexing metadata while sharing storage.

**Why it exists / intuition.** Row-major storage puts last-axis neighbors together. Transposing swaps metadata; a later contiguous consumer may pay for copying. PyTorch strides count elements and NumPy strides count bytes. Caches transfer blocks, so contiguous access can reuse fetched neighbors. Whether that helps a particular operation must still be measured.

```text
original 2x3: rows [0,1,2], [3,4,5]; strides (3,1)
transpose 3x2: rows [0,3], [1,4], [2,5]; strides (1,3)
```

**Worked example, by hand.** The original element strides are (3,1), transpose (1,3), contiguous transpose (2,1). Transpose shares the pointer; materialization does not. Analogous NumPy float64 original byte strides are (24,8). The benchmark uses equal numbers of native row/column reductions to reduce interpreter-count confounding.

**In Python.** `--item layout`:

```python
import torch
x = torch.arange(6).reshape(2, 3)  # (2,3)
y = x.T  # (3,2)
z = y.contiguous()  # (3,2)
print(x.stride(), y.stride(), z.stride())
print(x.data_ptr() == y.data_ptr(), y.data_ptr() == z.data_ptr())
```

**[run here]**

```text
(3, 1) (1, 3) (2, 1)
True False
```

**Common mistakes.**

- .contiguous() need not copy an already contiguous tensor.
- A cheap view can cause expensive later operations; time the whole consumer path.

**Where you will use this.** [Chapter 31 §31.2](31_cuda_for_pytorch_users.md#312-the-memory-hierarchy) and [Chapter 31 §31.3](31_cuda_for_pytorch_users.md#313-arithmetic-intensity-and-the-roofline) connect traffic to performance; paper Eq. 1 does not specify a storage layout.

**Exercises.**

1. ★ Does transpose change the stored values immediately?
2. ★★ Why does contiguous materialization need linear work here?
3. ★★ Give a C address expression for a flat row-major matrix.
4. ★★★ Derive transpose strides.

<details><summary>Solutions</summary>

1. No. This view reinterprets the same storage with swapped shape/stride metadata, as pointer equality confirms.
2. The new row-major order differs from the old storage order. Each output element must be written, imposing Ω(n) payload writes; a direct copy algorithm also uses O(n) work.
3. For r rows and c columns stored as a flat buffer, entry (i,j) is a[i*c+j]. Bounds and overflow must be checked under the C contract; no allocation length is carried by a raw pointer.
4. **Theorem and proof.** Original (i,j) uses address b+i*s₀+j*s₁. Transposed (j,i) must access that same location. Its first-index stride is therefore s₁ and second-index stride s₀. Swapping metadata satisfies every index without moving any payload, assuming ordinary dense-strided tensor semantics.

</details>

Storage layout explains part of execution cost. The language runtime supplies another part.

<a id="performance"></a>
### 33. Python performance: count work below the syntax

**Definition.** Interpreter overhead is execution work spent dispatching and managing high-level operations; vectorization moves repeated numerical work into native array kernels, while generators produce values lazily with retained execution state.

**Why it exists / intuition.** NumPy moves scalar repetition into native kernels, changing constants without necessarily changing growth class. __slots__ can eliminate an instance attribute dictionary, not its payloads. Generators retain suspended state and produce only when requested. Measure full consumption and count all retained owners; construction timing alone is misleading.

```text
Python: dispatch -> scalar -> dispatch -> scalar -> ...
NumPy:  dispatch -> native loop over packed payload
generator: paused frame -> next -> paused frame
```

**Worked example, by hand.** The generator squares zero through three. First next yields zero; consuming the remainder yields [1,4,9]; consuming again yields empty. The final line measures the recursion limit. Benchmarks compare equal square-sum results and shallow sizes; fixed-width NumPy overflow limits generalization.

**In Python.** `--item performance`:

```python
values = (x*x for x in range(4))
print(next(values), list(values), list(values))
print(sys.getrecursionlimit())
```

**[run here]**

```text
0 [1, 4, 9] []
1000
```

**Common mistakes.**

- Timing generator creation does not time its eventual work.
- A shallow size excludes referenced inputs and can grossly understate retained memory.

**Where you will use this.** [Chapter 32 §32.1](32_profiling_and_optimization.md#321-three-regimes-one-method) and [Chapter 36 §36.6](36_experiments_one_gpu_to_many.md#366-use-one-gpu-well-before-asking-for-many) turn measurements into experiment decisions; there is no Python-overhead equation in the paper.

**Exercises.**

1. ★ Why is the second list conversion empty?
2. ★★ Does __slots__ make class instances immutable?
3. ★★ What does the NumPy comparison hold constant?
4. ★★★ Prove bounded producer storage is not bounded total storage.

<details><summary>Solutions</summary>

1. It consumes the same already exhausted iterator. A new generator expression would create a fresh traversal.
2. No. Declared slot attributes can still be assigned unless the class adds another restriction. Slots constrain storage names rather than value mutation.
3. Input values and intended scalar result. It changes representation and execution mechanism together, so it does not isolate interpreter dispatch alone.
4. **Theorem and proof.** A generator can keep only the current item while a consumer appends every yielded item to a list. After n requests that list retains n references. Thus an O(1)-state producer can coexist with Θ(n) retained output; whole-pipeline memory must include both sides. Adapted from lesson 059, exercises 11–12.

</details>

<a id="measurements"></a>
## Measured tables and the research loop

The tables below are this part's measured evidence. The first question they answer is a hypothesis about growth. Under ordinary integer hashing, unsuccessful dictionary membership scales more slowly than unsuccessful list membership. The independent variable is collection length; the baseline is a list with identical integer keys; the dependent variable is elapsed time per miss. Keep the query absent, construction outside the query timer, and the interpreter and host fixed. Separately time construction so the comparison does not hide its price. Random seeds are fixed for randomized workloads; this membership sweep uses deterministic consecutive integers.

**[run here]** Commands from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cs/cs1.py --item all
OMP_NUM_THREADS=4 .venv/bin/python code/cs/cs1.py --bench --out work/day0/cs1/bench
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/cs/test_cs1.py code/cs/drills/test_cs1_drills.py
bash code/cs/drills/drill.sh test all
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

`--out` writes your `benchmarks.json` into your own directory; without it the script writes to `work/day0/cs1/`. The author's raw repetitions, timer choice, interpreter/platform identity, and workload sizes live in benchmarks.json (local/historical artifact omitted). Each workload receives an untimed warmup and three timed repetitions; reported values are medians. Cheap queries are batched within repetitions to reduce timer overhead. Loop dispatch remains included. These are CPU measurements on the x86 workstation, not Spark or GPU results. No training job or GPU operation is involved.

The following growth table measures actual workloads at every requested size. `sum(list)` visits every item in native interpreter code. Our lower-bound function performs logarithmic Python-level search. `sorted(reversed(list))` includes constructing the reversed iterator and output list, and benefits from a single descending run. It must not be presented as a random-input or worst-case n log n timing. A quadratic column is a count, never a claimed timed run.

| n | log₂ n [computed] | n² pair visits [computed] | scan ms | lower bound ms | reversed sort ms |
|---:|---:|---:|---:|---:|---:|
| 1000 | 9.97 | 1000000 | 0.003780 | 0.000431 | 0.003870 |
| 10000 | 13.29 | 100000000 | 0.033120 | 0.000588 | 0.034030 |
| 100000 | 16.61 | 10000000000 | 0.331477 | 0.000710 | 0.342756 |
| 1000000 | 19.93 | 1000000000000 | 3.296468 | 0.000834 | 4.635564 |
| 10000000 | 23.25 | 100000000000000 | 32.863518 | 0.000986 | 59.549786 |

All timings in the tables below are **[run here]**, in milliseconds per indicated operation. The dictionary table separates a single miss from building the whole index. A lookup table only answers whether indexing pays for your actual number and distribution of queries when that construction cost is included. Successful hits near the front of a list would be a different workload; variable-length string keys would add hashing/equality costs.

| n | list miss ms | dict miss ms | dict build ms |
|---:|---:|---:|---:|
| 1000 | 0.002653 | 0.000017 | 0.008860 |
| 10000 | 0.029059 | 0.000018 | 0.119869 |
| 100000 | 0.296231 | 0.000017 | 0.995540 |
| 1000000 | 3.023435 | 0.000017 | 14.962214 |

Read this table as the answer to the growth question. Over a thousandfold range of $n$, the list-miss column grows roughly in proportion to $n$, while the dictionary-miss column stays between 0.000017 and 0.000018 ms. That rules out "both scale alike" for absent integer keys on this host. It does not settle the 🧠 question of whether the index *pays*, because the build column grows with $n$ too. The 🔬 block below turns that into a prediction.

| n appends | complete append loop ms | copies under toy doubling model |
|---:|---:|---:|
| 1000 | 0.009860 | 1023 |
| 10000 | 0.090929 | 16383 |
| 100000 | 0.926031 | 131071 |

Actual Python-list shallow sizes at observed growth points (length, bytes), **[run here]**:

```text
[[1, 88], [5, 120], [9, 184], [17, 248], [25, 312], [33, 376], [41, 472], [53, 568], [65, 664], [77, 792], [93, 920]]
```

Size jumps show allocation granularity, not actual copying: realloc can grow in place. Append timing includes dispatch and integer construction. The toy count proves a policy bound; timing measures this implementation.

| n | k | heap nlargest ms | full sort + slice ms |
|---:|---:|---:|---:|
| 100000 | 10 | 1.007020 | 8.657604 |
| 100000 | 1000 | 1.919181 | 8.813123 |
| 100000 | 50000 | 22.493171 | 8.590625 |

Top-k uses identical seeded floats and checks equal results before timing. Large k can erase the heap advantage. These are host algorithms, not GPU kernel benchmarks.

| Layout workload | median ms |
|---|---:|
| row_blocks | 1.664264 |
| column_blocks | 45.789631 |
| copy_transpose | 53.241358 |
| transpose_view | 0.000037 |

The array shape is `[2048, 2048]` and payload size is `33554432` bytes. Row and column cases each invoke one native reduction per viewed row, with the same number of elements overall. The benchmark probes access locality; it does not establish a hardware bandwidth ceiling or fully isolate caches from reduction implementation. The view timer measures metadata creation, while the copy timer allocates and rearranges payloads.

| Python/runtime workload | measurement |
|---|---:|
| python_squares | 1.511365 ms |
| numpy_dot | 0.028870 ms |
| plain_bytes_shallow_plus_dict | 344 bytes |
| slots_bytes_shallow | 48 bytes |
| list_bytes_shallow | 800984 bytes |
| generator_bytes_shallow | 200 bytes |

Shallow sizes exclude referenced payloads; generator size excludes its retained input. They do not estimate process RSS. Square-sum timings exclude representation conversion, which your pipeline may need to pay separately.

### 🔬 Do: an experiment, end to end

**Research move:** a prediction from a cost model, with a declared tolerance, checked by direct measurement at three scales with repeats.

**Question.** For $q$ absent-key queries against $n$ keys, the list route costs about $q\,t_{\text{list miss}}(n)$ and the dictionary route $t_{\text{build}}(n)+q\,t_{\text{dict miss}}$. At what $q^*$ does the dictionary win, and does $q^*$ change with $n$?

**Hypothesis.** Build and list-miss times both grow linearly in $n$ and a dictionary miss is negligible, so $q^*\approx t_{\text{build}}/t_{\text{list miss}}$ is roughly *independent* of $n$.

**Prediction: write it in `work/day0/cs1/log.md` before running.**

1. From the dictionary table, compute $t_{\text{build}}/t_{\text{list miss}}$ at $n=10^4$, $10^5$ and $10^6$, and round up. Predicted break-even counts: ____, ____, ____.
2. Tolerance, declared now: the measured median break-even at each $n$ will be within a factor of ____ of your prediction (we use 2).
3. Size independence: the largest median break-even divided by the smallest, across the three $n$, will be below ____ (we use 2). If you expect it to grow with $n$, say why.

**Design.** Variables: $n\in\{10^4,10^5,10^6\}$ and $q$ from 1 to 24. Both routes answer the same distinct absent keys, and the dictionary timer includes construction, the cost the decision must repay. Metric: the smallest tried $q$ at which the dictionary route was faster. The variance source is seven searches per $n$ (report the median and the spread) plus a second invocation; an untimed warm-up precedes each $n$.

**[run here]** (a few seconds on a laptop CPU):

```bash
mkdir -p work/day0/cs1
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/cs1/break_even.txt
import json, platform, statistics, time
QS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24)          # query counts tried, in order

def list_route(keys, q):                          # q absent-key queries by scanning
    t = time.perf_counter()
    for i in range(q): (-1 - i) in keys
    return time.perf_counter() - t

def dict_route(keys, q):                          # build the index, then the same queries
    t = time.perf_counter()
    index = dict.fromkeys(keys)
    for i in range(q): (-1 - i) in index
    return time.perf_counter() - t

record = {'python': platform.python_version(), 'machine': platform.machine(), 'queries_tried': QS, 'n': {}}
for n in (10_000, 100_000, 1_000_000):
    keys = list(range(n)); list_route(keys, 1); dict_route(keys, 1)        # untimed warm-up
    per_repeat = []
    for _ in range(7):                            # seven independent searches for the break-even count
        per_repeat.append(next((q for q in QS if dict_route(keys, q) < list_route(keys, q)), None))
    found = [q for q in per_repeat if q is not None]
    record['n'][n] = per_repeat
    print(f"n={n:>9,}  break-even q in each repeat {per_repeat}  median {statistics.median(found) if found else 'none'}"
          f"  range {min(found) if found else '-'}-{max(found) if found else '-'}")
meds = [statistics.median([q for q in v if q]) for v in record['n'].values()]
print(f"largest / smallest median break-even across n: {max(meds) / min(meds):.2f}")
json.dump(record, open('work/day0/cs1/break_even.json', 'w'), indent=1)
PY
```

**What would change your mind.** A median outside your tolerance at any $n$ means the linear cost model misses a term there (allocation, caches); name one and design the measurement that isolates it. A ratio across $n$ above your threshold refutes size independence. Repeats disagreeing by more than one grid step mean the timer is too noisy: batch more queries before concluding.

**What this does not show.** Hits near the front of a list, string keys, the index's memory cost, and colliding hashes are all untested; each needs its own experiment.

<details><summary>Author's reference runs [run here], x86_64 laptop CPU. Open them after scoring your prediction.</summary>

```text
n=   10,000  break-even q in each repeat [4, 4, 4, 4, 4, 4, 4]  median 4  range 4-4
n=  100,000  break-even q in each repeat [4, 4, 4, 4, 4, 4, 4]  median 4  range 4-4
n=1,000,000  break-even q in each repeat [5, 5, 5, 5, 5, 5, 5]  median 5  range 5-5
largest / smallest median break-even across n: 1.25
```

A second invocation gave `[5, 5, 5, 5, 4, 4, 4]` at $n=10^4$. The table's cost model predicts about $4.1$, $3.4$ and $4.95$; every median is within one grid step, and a thousandfold change in $n$ moved the break-even by one query.

</details>

### 🛠 Build: the artefact

Keep your prediction, commands, `break_even.json`, `bench/benchmarks.json` and a `decision.md` in `work/day0/cs1/`. The note states, for a workload you name, how many queries the index must serve to pay. Compare with the author's `runs/cs/cs1/` record without copying it; keep superseded runs and explain changes.

**Done when** this prints PASS (it fails on a fresh clone; it needs your run, your scored log and your note):

```bash
test -s work/day0/cs1/break_even.json && test -s work/day0/cs1/decision.md && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/cs1/log.md && grep -Eq 'quer(y|ies)' work/day0/cs1/decision.md && echo "cs1 done-when: PASS"
```

A natural follow-up is a hostile constant-hash key experiment, bounded to small input sizes: it tests the assumption behind expected constant lookup.

### 🗣 Speak: explain it out loud

Explain claim → representation → evidence → limitation. Draw a scan and a hash lookup, then derive append amortization from memory. Then explain your own 🔬 result in two minutes: the break-even you predicted, the one you measured, and why it barely moves with $n$.

A model abstract: “We compared absent integer-key membership in lists and dictionaries on a CPU workstation across increasing collection sizes. Each workload used an untimed warmup and repeated timed trials, with construction recorded separately. List queries scanned the stored sequence, whereas dictionary queries used a hash index. The observed scaling supported choosing an index for repeated membership queries under this workload. Construction remained an additional cost, so the recommendation depends on how often the index is queried and whether it can be reused. These measurements do not establish worst-case dictionary complexity, total memory use, or performance for long string keys. The repeated absent key also favors a warm access pattern. A follow-up would vary hit position, query distribution, and key type while keeping the record set fixed, then report the query count needed to repay index construction.”

Why not always use a dictionary? *Its construction, memory, and unordered-key search semantics may not match the workload; ordered range queries need another plan.* What breaks the constant-time expectation? *Expensive hash/equality methods or concentrated collisions violate the simple model.* How would you test the conclusion? *Change query distributions separately from sizes and preserve raw repetitions instead of comparing one favorable time.*

### 📓 Act: the researcher's log

Keep the entry at `work/day0/cs1/log.md` in the [research log format](../code/research/research_log_template.md): date (with timezone), question, prediction, setup (from `break_even.json`), result (every repeat, both invocations), surprise, prediction score, next. Separate theorem from observation.

**Score each prediction** as *hit*, *near* or *miss*. That covers the 🧠 prediction (flat dictionary miss; whether one query pays) against the measured tables, and the three here against your run. *Near* means right direction but outside your declared tolerance; give the criterion in one line.

Open questions this leaves, each one your evidence can partly constrain:

- What happens to the break-even when every key has the same hash? Predict it from §12 before a bounded small-$n$ run; [Chapter 14 §14.3](14_tokenization_from_scratch.md#143-implementation-walk-through-bpetokenizer)'s tokenizer depends on such behaviour.
- How much of a training pipeline's time is host-side dispatch of this kind? See [Chapter 32 §32.1](32_profiling_and_optimization.md#321-three-regimes-one-method).
- When does memory traffic, not operation count, decide which structure wins? See [Chapter 31 §31.3](31_cuda_for_pytorch_users.md#313-arithmetic-intensity-and-the-roofline).

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md) attached:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/cs1/log.md ABSTRACT=work/day0/cs1/abstract.md RESULTS=work/day0/cs1/break_even.txt RAW=work/day0/cs1/break_even.json > work/day0/cs1/critique_prompt.txt
```

Save the critique and respond in three lines: agree, disagree with evidence, next step.

<a id="drills"></a>
## The forty-drill ladder

The [workbook](../code/cs/drills/README.md) supplies forty graded tasks, contracts, solutions, and tests. Use `show` before `solution`. To test your own implementation, export `solve` and pass its file path after the drill ID.

```bash
bash code/cs/drills/drill.sh list
bash code/cs/drills/drill.sh show 13
bash code/cs/drills/drill.sh test 13
bash code/cs/drills/drill.sh solution 13
bash code/cs/drills/drill.sh test all
```

For each drill, state the invariant and peak auxiliary memory before coding. The simple recursive inorder reference deliberately uses list concatenation; improve its stated quadratic worst case with an accumulator.

<a id="references"></a>
## References and completion gate

For library contracts, use [deque](https://docs.python.org/3/library/collections.html#collections.deque), [heapq](https://docs.python.org/3/library/heapq.html), [sorting stability](https://docs.python.org/3/howto/sorting.html), [NumPy strides](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html), [NumPy argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html), [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html), and [sys.getsizeof](https://docs.python.org/3/library/sys.html#sys.getsizeof). These are **[from docs]** references; the local outputs above separately verify our small examples. CLRS, *Introduction to Algorithms*, gives full treatments of amortized analysis, hashing, graph algorithms, and sorting lower bounds. Skiena’s *The Algorithm Design Manual* and Sedgewick and Wayne’s *Algorithms* supply alternative explanations and implementation practice.

You may proceed when you can derive append amortization without notes, defend the assumptions of expected hash lookup, trace both graph frontiers, reject a cyclic dependency graph, prove binary search’s boundary invariant, and explain a view versus a copy. Complete the drills from your own implementations and identify one test that could expose a plausible bug in each. Your report belongs beside the raw evidence, not in place of it.

Next: [Part 2 — Algorithms →](00_cs_foundations_2_algorithms.md)
