# CS1: forty implementation drills

These are original LeetCode-style tasks, not copied platform problems. Every drill has an explicit contract, executable cases, and a reference solution. Assume finite inputs and ordinary-size integers unless a task specifies otherwise. Tests use small inputs; complexity is assessed by the argument, not a stopwatch threshold.

Run from any directory: `bash /absolute/path/to/code/cs/drills/drill.sh list`. From the repository root:

```bash
bash code/cs/drills/drill.sh show 13
bash code/cs/drills/drill.sh test 13
bash code/cs/drills/drill.sh solution 13
bash code/cs/drills/drill.sh test all
```

For your own implementation, create a Python file exporting `solve(*args)` with the argument order in the cases, then run `bash code/cs/drills/drill.sh test 13 /absolute/path/to/answer.py`. The runner imports your file; use a file you wrote or reviewed. Reference tests passing is only the baseline; to practice, solve before revealing. A failing custom solution returns a nonzero exit status.

For each task: state the invariant, solve an empty/boundary case, implement, run tests, then justify time and peak space. Easy means one main invariant; medium combines invariants; hard requires a scheduling, frontier, or eviction argument. Revisit failed tasks after another topic, keeping your first mistaken assumption.

## 01. Count positive values — easy

Given an integer list a, count entries strictly above zero. Do not mutate a.

Example arguments: `[[3, -1, 0, 4]]`. Result: `2`.

<details><summary>Solution and cost</summary>

Maintain the count for the processed prefix. Zero contributes nothing.
O(n) time, O(1) auxiliary space.
Implementation: `cs1_solutions.py::d01`. Run `drill.sh solution 01` to print it and any shared algorithm it calls.

</details>

## 02. Prefix sums — easy

Return n+1 prefix sums including the empty prefix.

Example arguments: `[[3, -1, 4]]`. Result: `[0, 3, 2, 6]`.

<details><summary>Solution and cost</summary>

Start at zero and append the previous total plus the next value.
O(n) time and output space.
Implementation: `cs1_solutions.py::d02`. Run `drill.sh solution 02` to print it and any shared algorithm it calls.

</details>

## 03. Maximum with an empty policy — easy

Return the maximum integer, or None for an empty list.

Example arguments: `[[-5, -2]]`. Result: `-2`.

<details><summary>Solution and cost</summary>

None certifies no input yet; compare only after a value exists.
O(n) time, O(1) space.
Implementation: `cs1_solutions.py::d03`. Run `drill.sh solution 03` to print it and any shared algorithm it calls.

</details>

## 04. First occurrence — easy

Return the first index equal to x, or −1.

Example arguments: `[[2, 4, 4], 4]`. Result: `1`.

<details><summary>Solution and cost</summary>

Scan in order and return at the first equality.
O(n) time, O(1) space.
Implementation: `cs1_solutions.py::d04`. Run `drill.sh solution 04` to print it and any shared algorithm it calls.

</details>

## 05. Reverse a copy — easy

Return a reversed integer list while leaving the argument unchanged.

Example arguments: `[[1, 2, 3]]`. Result: `[3, 2, 1]`.

<details><summary>Solution and cost</summary>

Swap symmetric positions until the pointers meet.
O(n) time and output space.
Implementation: `cs1_solutions.py::d05`. Run `drill.sh solution 05` to print it and any shared algorithm it calls.

</details>

## 06. Deduplicate sorted input — easy

Given nondecreasing integers, retain one of each distinct value.

Example arguments: `[[1, 1, 2, 2, 3]]`. Result: `[1, 2, 3]`.

<details><summary>Solution and cost</summary>

Only the last emitted value can equal the next sorted value.
O(n) time, O(n) output.
Implementation: `cs1_solutions.py::d06`. Run `drill.sh solution 06` to print it and any shared algorithm it calls.

</details>

## 07. Rotate right — easy

Rotate a list right by a nonnegative integer shift; empty stays empty.

Example arguments: `[[1, 2, 3], 1]`. Result: `[3, 1, 2]`.

<details><summary>Solution and cost</summary>

Reduce shift modulo length and move the suffix in front.
O(n) time and space.
Implementation: `cs1_solutions.py::d07`. Run `drill.sh solution 07` to print it and any shared algorithm it calls.

</details>

## 08. Merge sorted streams — easy

Merge two nondecreasing integer lists, preserving multiplicity.

Example arguments: `[[1, 3], [2, 3]]`. Result: `[1, 2, 3, 3]`.

<details><summary>Solution and cost</summary>

Emit the smaller front; once one input is exhausted, append the other suffix.
O(n+m) time and output.
Implementation: `cs1_solutions.py::d08`. Run `drill.sh solution 08` to print it and any shared algorithm it calls.

</details>

## 09. Balanced delimiters — easy

Input contains only ()[]{}; return whether delimiters are balanced.

Example arguments: `["([])"]`. Result: `true`.

<details><summary>Solution and cost</summary>

Each closing symbol must match the most recent unmatched opener.
O(n) time and O(n) stack.
Implementation: `cs1_solutions.py::d09`. Run `drill.sh solution 09` to print it and any shared algorithm it calls.

</details>

## 10. Minimum stack — medium

Execute push(x), pop, min operations; all removals/queries are valid. Return pop/min outputs.

Example arguments: `[[["push", 3], ["push", 1], ["min"], ["pop"], ["min"]]]`. Result: `[1, 1, 3]`.

<details><summary>Solution and cost</summary>

Store each entry with the minimum of its stack prefix.
O(1) per operation, O(n) space.
Implementation: `cs1_solutions.py::d10`. Run `drill.sh solution 10` to print it and any shared algorithm it calls.

</details>

## 11. Queue using two stacks — medium

Execute put(x) and get; gets are valid. Return removed values.

Example arguments: `[[["put", 1], ["put", 2], ["get"], ["put", 3], ["get"], ["get"]]]`. Result: `[1, 2, 3]`.

<details><summary>Solution and cost</summary>

Reverse incoming into outgoing only when outgoing empties. Each value transfers once.
Amortized O(1) per operation, O(n) space.
Implementation: `cs1_solutions.py::d11`. Run `drill.sh solution 11` to print it and any shared algorithm it calls.

</details>

## 12. First unique value — easy

Return the first value occurring once, or None.

Example arguments: `[[2, 1, 2, 3]]`. Result: `1`.

<details><summary>Solution and cost</summary>

Count frequencies then scan original order; hash order is irrelevant.
Expected O(n) time and O(n) space.
Implementation: `cs1_solutions.py::d12`. Run `drill.sh solution 12` to print it and any shared algorithm it calls.

</details>

## 13. Two sum with indices — medium

Return [i,j] with i<j and matching sum, or None. Scan j increasingly and retain earliest index per value.

Example arguments: `[[3, 3], 6]`. Result: `[0, 1]`.

<details><summary>Solution and cost</summary>

Look for the complement before storing the current value, preventing index reuse.
Expected O(n) time, O(n) space.
Implementation: `cs1_solutions.py::d13`. Run `drill.sh solution 13` to print it and any shared algorithm it calls.

</details>

## 14. Group anagrams — medium

Lowercase ASCII words; preserve group first-appearance order and within-group input order.

Example arguments: `[["eat", "tea", "bat"]]`. Result: `[["eat", "tea"], ["bat"]]`.

<details><summary>Solution and cost</summary>

Use sorted characters as a canonical key.
O(total characters times log maximum word length), plus output.
Implementation: `cs1_solutions.py::d14`. Run `drill.sh solution 14` to print it and any shared algorithm it calls.

</details>

## 15. Multiset intersection — easy

Return common integer entries in first-input order, respecting both multiplicities.

Example arguments: `[[2, 1, 2, 2], [2, 2]]`. Result: `[2, 2]`.

<details><summary>Solution and cost</summary>

Spend one count from the second input for each accepted first-input entry.
Expected O(n+m) time and O(m) auxiliary space.
Implementation: `cs1_solutions.py::d15`. Run `drill.sh solution 15` to print it and any shared algorithm it calls.

</details>

## 16. Join fragments — easy

Return fragments concatenated without a separator.

Example arguments: `[["at", "ten", "tion"]]`. Result: `"attention"`.

<details><summary>Solution and cost</summary>

Compute one final string via join, preserving fragment order.
O(total text length + number of fragments).
Implementation: `cs1_solutions.py::d16`. Run `drill.sh solution 16` to print it and any shared algorithm it calls.

</details>

## 17. Substring search — medium

Return first substring index, −1 if absent; empty pattern returns zero. Implement KMP.

Example arguments: `["ababac", "abac"]`. Result: `2`.

<details><summary>Solution and cost</summary>

Prefix failure links preserve the matched suffix after mismatch.
O(n+m) time, O(m) space.
Implementation: `cs1_solutions.py::d17`. Run `drill.sh solution 17` to print it and any shared algorithm it calls.

</details>

## 18. Longest unique substring — medium

Return the longest contiguous substring length without repeated code points.

Example arguments: `["abba"]`. Result: `2`.

<details><summary>Solution and cost</summary>

Move left beyond the previous occurrence, never backward.
Expected O(n) time and O(alphabet encountered) space.
Implementation: `cs1_solutions.py::d18`. Run `drill.sh solution 18` to print it and any shared algorithm it calls.

</details>

## 19. Reverse linked list — medium

Nodes are [value,next_index] records; head is an index or None. Input chain is finite and acyclic. Mutate links; return [nodes,new_head].

Example arguments: `[[[1, 1], [2, null]], 0]`. Result: `[[[1, null], [2, 0]], 1]`.

<details><summary>Solution and cost</summary>

Save next before reversing its link, then advance.
O(n) time, O(1) auxiliary space excluding returned reference.
Implementation: `cs1_solutions.py::d19`. Run `drill.sh solution 19` to print it and any shared algorithm it calls.

</details>

## 20. Detect a linked cycle — medium

Given valid next indices or None and a head, return whether following links repeats.

Example arguments: `[[1, 2, 1], 0]`. Result: `true`.

<details><summary>Solution and cost</summary>

Fast advances twice, slow once; inside a cycle their offset changes modulo cycle length.
O(n) time and O(1) space.
Implementation: `cs1_solutions.py::d20`. Run `drill.sh solution 20` to print it and any shared algorithm it calls.

</details>

## 21. Tree inorder — easy

Tree is None or [integer,left,right]; return inorder keys.

Example arguments: `[[2, [1, null, null], [3, null, null]]]`. Result: `[1, 2, 3]`.

<details><summary>Solution and cost</summary>

Complete left subtree, emit root, then complete right.
O(n²) worst time for this simple concatenation solution; O(n) output. Improve with an accumulator for O(n) time.
Implementation: `cs1_solutions.py::d21`. Run `drill.sh solution 21` to print it and any shared algorithm it calls.

</details>

## 22. Validate a BST — medium

Return whether all keys obey strict BST order; duplicates invalid.

Example arguments: `[[2, [1, null, null], [3, null, null]]]`. Result: `true`.

<details><summary>Solution and cost</summary>

Pass ancestor lower/upper bounds; checking immediate children is insufficient.
O(n) time and O(h) call state.
Implementation: `cs1_solutions.py::d22`. Run `drill.sh solution 22` to print it and any shared algorithm it calls.

</details>

## 23. Tree depth without recursion — easy

Return node-depth of a tree: empty zero, root alone one.

Example arguments: `[[2, [1, null, null], null]]`. Result: `2`.

<details><summary>Solution and cost</summary>

Drain one BFS level at a time; increment depth per completed frontier.
O(n) time and O(width) space.
Implementation: `cs1_solutions.py::d23`. Run `drill.sh solution 23` to print it and any shared algorithm it calls.

</details>

## 24. Largest k — easy

For 0≤k≤n return the k largest integers in descending order with duplicates.

Example arguments: `[[4, 1, 3, 3], 2]`. Result: `[4, 3]`.

<details><summary>Solution and cost</summary>

Maintain a min-heap of retained candidates or use nlargest.
O(n log(k+1)) time, O(k) retained space.
Implementation: `cs1_solutions.py::d24`. Run `drill.sh solution 24` to print it and any shared algorithm it calls.

</details>

## 25. Merge k sorted lists — hard

Return one sorted list from sorted integer lists.

Example arguments: `[[[1, 4], [2, 3], []]]`. Result: `[1, 2, 3, 4]`.

<details><summary>Solution and cost</summary>

A heap tracks the next available head of each nonempty stream.
O(N log(k+1)) time, O(k) auxiliary space excluding output.
Implementation: `cs1_solutions.py::d25`. Run `drill.sh solution 25` to print it and any shared algorithm it calls.

</details>

## 26. Unweighted distances — medium

Adjacency lists include every vertex; source is valid. Return distances or −1 when unreachable.

Example arguments: `[[[1, 2], [3], [3], [], []], 0]`. Result: `[0, 1, 1, 2, -1]`.

<details><summary>Solution and cost</summary>

BFS first discovery fixes minimum edge distance.
O(V+E) time and O(V) auxiliary space.
Implementation: `cs1_solutions.py::d26`. Run `drill.sh solution 26` to print it and any shared algorithm it calls.

</details>

## 27. Deterministic DFS — medium

Return mark-on-pop DFS order, considering neighbors in listed order.

Example arguments: `[[[1, 2], [3], [3], []], 0]`. Result: `[0, 1, 3, 2]`.

<details><summary>Solution and cost</summary>

Push neighbors reversed so the first listed is popped next; skip visited pops.
O(V+E) time, up to O(V+E) space.
Implementation: `cs1_solutions.py::d27`. Run `drill.sh solution 27` to print it and any shared algorithm it calls.

</details>

## 28. Dependency ordering — hard

Input is a DAG indexed 0..V−1. Return Kahn order with initial zero-indegree vertices in index order and FIFO ready queue.

Example arguments: `[[[1, 2], [3], [3], []]]`. Result: `[0, 1, 2, 3]`.

<details><summary>Solution and cost</summary>

Decrement indegrees only when their predecessor is emitted.
O(V+E) time, O(V) auxiliary space.
Implementation: `cs1_solutions.py::d28`. Run `drill.sh solution 28` to print it and any shared algorithm it calls.

</details>

## 29. Weighted distances — hard

Adjacency entries are [neighbor,nonnegative integer weight]; return distances or None.

Example arguments: `[[[[1, 4], [2, 1]], [], [[1, 2]], []], 0]`. Result: `[0, 3, 1, null]`.

<details><summary>Solution and cost</summary>

Use a minimum-distance heap, relaxing edges and skipping stale entries.
O((V+E) log(E+2)) time, O(V+E) space.
Implementation: `cs1_solutions.py::d29`. Run `drill.sh solution 29` to print it and any shared algorithm it calls.

</details>

## 30. Connected components — medium

Input adjacency is undirected and includes isolates; sort members and order groups by their smallest vertex.

Example arguments: `[[[1], [0], [3], [2], []]]`. Result: `[[0, 1], [2, 3], [4]]`.

<details><summary>Solution and cost</summary>

Restart DFS only at an unassigned vertex.
O(V+E+V log V) including output member sorting.
Implementation: `cs1_solutions.py::d30`. Run `drill.sh solution 30` to print it and any shared algorithm it calls.

</details>

## 31. Longest vocabulary prefix — medium

Return longest vocabulary word prefix of text, or None; empty word is allowed.

Example arguments: `[["a", "at", "as"], "atom"]`. Result: `"at"`.

<details><summary>Solution and cost</summary>

Follow a trie and remember the latest terminal.
Expected O(total vocabulary length + text length).
Implementation: `cs1_solutions.py::d31`. Run `drill.sh solution 31` to print it and any shared algorithm it calls.

</details>

## 32. Merge sort — medium

Sort integer input into a new list. Implement divide-and-conquer merging.

Example arguments: `[[4, 1, 3, 2]]`. Result: `[1, 2, 3, 4]`.

<details><summary>Solution and cost</summary>

Sorted child outputs make the smallest remaining front safe to emit.
O(n log(n+1)) time, O(n) peak auxiliary space.
Implementation: `cs1_solutions.py::d32`. Run `drill.sh solution 32` to print it and any shared algorithm it calls.

</details>

## 33. Counting sort — easy

Integers satisfy 0≤x<K; K≥0. Return sorted values.

Example arguments: `[[2, 0, 2, 1], 3]`. Result: `[0, 1, 2, 2]`.

<details><summary>Solution and cost</summary>

Count direct-addressed keys then emit each count in increasing key order.
O(n+K) time and O(K) auxiliary space.
Implementation: `cs1_solutions.py::d33`. Run `drill.sh solution 33` to print it and any shared algorithm it calls.

</details>

## 34. Radix sort — medium

Sort nonnegative integers with stable base-ten passes.

Example arguments: `[[21, 13, 12, 21]]`. Result: `[12, 13, 21, 21]`.

<details><summary>Solution and cost</summary>

Lower-digit order survives when the next pass preserves ties.
O(d(n+10)) time and O(n+10) space.
Implementation: `cs1_solutions.py::d34`. Run `drill.sh solution 34` to print it and any shared algorithm it calls.

</details>

## 35. Stable record sort — easy

Records are [integer_key,payload]; order by key only and retain tie order.

Example arguments: `[[[2, "z"], [1, "b"], [2, "a"]]]`. Result: `[[1, "b"], [2, "z"], [2, "a"]]`.

<details><summary>Solution and cost</summary>

Use a key function so payload does not become an unintended tie breaker.
O(n log(n+1)) worst time, O(n) output.
Implementation: `cs1_solutions.py::d35`. Run `drill.sh solution 35` to print it and any shared algorithm it calls.

</details>

## 36. Lower bound — medium

Nondecreasing integer array; return first index with value≥target, else n.

Example arguments: `[[2, 4, 4, 7], 4]`. Result: `1`.

<details><summary>Solution and cost</summary>

Maintain too-small prefix and large-enough suffix certificates.
O(log(n+1)) time, O(1) auxiliary space.
Implementation: `cs1_solutions.py::d36`. Run `drill.sh solution 36` to print it and any shared algorithm it calls.

</details>

## 37. Count occurrences by boundaries — medium

Nondecreasing integers; count target occurrences without a full scan.

Example arguments: `[[1, 2, 2, 2, 3], 2]`. Result: `3`.

<details><summary>Solution and cost</summary>

Subtract lower bound from first position strictly greater than target.
O(log(n+1)) time, O(1) space.
Implementation: `cs1_solutions.py::d37`. Run `drill.sh solution 37` to print it and any shared algorithm it calls.

</details>

## 38. Fixed window sums — easy

Integers and 1≤k≤n; return all width-k sums.

Example arguments: `[[1, 2, 4, 7], 2]`. Result: `[3, 6, 11]`.

<details><summary>Solution and cost</summary>

Subtract the departing element and add the arriving element.
O(n) time, O(n−k+1) output.
Implementation: `cs1_solutions.py::d38`. Run `drill.sh solution 38` to print it and any shared algorithm it calls.

</details>

## 39. Sliding maximum — hard

Integers and 1≤k≤n; return each width-k maximum.

Example arguments: `[[1, 3, -1, -3, 5, 3, 6, 7], 3]`. Result: `[3, 3, 5, 5, 6, 7]`.

<details><summary>Solution and cost</summary>

Deque stores decreasing-value candidate indices; discard expired heads and dominated tails. Each index enters and leaves once.
O(n) time and O(k) auxiliary space.
Implementation: `cs1_solutions.py::d39`. Run `drill.sh solution 39` to print it and any shared algorithm it calls.

</details>

## 40. LRU cache — hard

Positive capacity; put(key,value) and get(key) with integer keys/values. Return get results or None. Access/update marks most recent; evict least recent.

Example arguments: `[2, [["put", 1, 10], ["put", 2, 20], ["get", 1], ["put", 3, 30], ["get", 2], ["get", 3]]]`. Result: `[10, null, 30]`.

<details><summary>Solution and cost</summary>

Combine hash lookup with linked order; OrderedDict supplies both in this reference solution.
Expected O(1) operations, O(capacity) retained entries.
Implementation: `cs1_solutions.py::d40`. Run `drill.sh solution 40` to print it and any shared algorithm it calls.

</details>
