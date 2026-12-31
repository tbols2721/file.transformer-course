# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prereq 020 workbench: graphs and growth of algorithms
#
# Companion to [lesson 020](../../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) and its step-by-step layer. The notebook follows the lesson's order: a graph and its degrees, complete graphs, reachability, trees, dependency orders, counting what loops do, halving, subsets, growth curves, O/Ω/Θ witnesses, best and worst cases, matrix against list, and the lesson's own program.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output shows. If your prediction was wrong, find the step where your reasoning and the output part ways before you move on.
#
# **What you can change.** Every value you can change is marked `# <- edit me`. Change it, predict again, rerun the cell.
#
# **Run time:** a few seconds. Standard library, NumPy and Matplotlib only. Nothing is written to disk.

# %% [markdown]
# ## Step 0: load the tools
#
# This cell imports what the notebook needs and loads the lesson's figure script, `code/prereq_steps/figures/f020.py`, so that the notebook can redraw the lesson's pictures with your numbers.
#
# **Say it aloud:** "import numpy as np" is "fetch the module numpy and call it np here".
#
# **Predict first:** the cell prints one line itself. How many drawing functions does the figure script define, if the lesson shows six pictures?

# %%
import importlib.util
import math
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
# %matplotlib inline

script = Path("../../code/prereq_steps/figures/f020.py")
spec = importlib.util.spec_from_file_location("f020", script)
f020 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f020)
print("figure functions:", [name for name in dir(f020) if name.startswith("fig_")])

# %% [markdown]
# **What to notice.** Six names, one per picture. Loading the script drew nothing; it only defined functions.

# %% [markdown]
# ## Step 1: a graph, its neighbours and its degrees
#
# The cell stores a simple undirected graph as a list of vertices and a list of edges, builds the neighbour table, and compares the degree sum with twice the number of edges.
#
# **Say it aloud:** "the sum over every vertex of its degree equals two times the number of edges."
#
# **Predict first:** for the chain A–B–C–D: the four degrees, their sum, and 2|E|. Then add the edge `("A", "D")` and predict all three again.

# %%
vertices = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("C", "D")]   # <- edit me: add ("A", "D")

neighbours = {v: [] for v in vertices}
for u, v in edges:
    neighbours[u].append(v)
    neighbours[v].append(u)

for v in vertices:
    print(v, "neighbours", neighbours[v], "degree", len(neighbours[v]))
degree_sum = sum(len(neighbours[v]) for v in vertices)
print("degree sum:", degree_sum, "| 2 * edges:", 2 * len(edges), "| equal:", degree_sum == 2 * len(edges))

fig = f020.fig_path_and_complete(plt, n_complete=4)   # <- edit me: the right panel, try 5 or 6
plt.show()

# %% [markdown]
# **What to notice.** Each edge causes two appends, one at each end, so the degree sum is always twice the number of edges. With the extra edge A–D the chain closes into a square: every degree is 2, the sum is 8, and there are 4 edges. The picture's left panel is the lesson's chain; the right panel is the complete graph on the number of vertices you chose.

# %% [markdown]
# ## Step 2: how many edges are possible?
#
# The cell lists every possible undirected edge and every possible directed edge on `n` vertices and compares the counts with the formulas.
#
# **Say it aloud:** "n choose two equals n times the quantity n minus one, all divided by two."
#
# **Predict first:** for `n = 4`: both counts. For `n = 5`? For `n = 1`?

# %%
n = 4   # <- edit me

names = [chr(ord("A") + i) for i in range(n)]
undirected = list(combinations(names, 2))
directed = list(permutations(names, 2))
print("undirected:", len(undirected), "| formula n(n-1)/2 =", n * (n - 1) // 2, "| C(n,2) =", math.comb(n, 2))
print("directed:  ", len(directed), "| formula n(n-1) =", n * (n - 1))
print("undirected edges:", ["".join(e) for e in undirected])

# %% [markdown]
# **What to notice.** The directed count is exactly twice the undirected count: every unordered pair gives two arrows. With one vertex there is no pair and both counts are 0.

# %% [markdown]
# ## Step 3: reachable and connected
#
# The cell grows the set of vertices reachable from `start`, one new vertex at a time, and prints each step.
#
# **Say it aloud:** "D is reachable from A: there is a path from A to D."
#
# **Predict first:** for the chain and `start = "A"`: the order in which vertices are reached. Then delete the edge `("B", "C")` and predict what is reached.

# %%
vertices = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("C", "D")]   # <- edit me: delete ("B", "C")
start = "A"                                    # <- edit me


def reachable(start, vertices, edges, show=False):
    table = {v: [] for v in vertices}
    for u, v in edges:
        table[u].append(v)
        table[v].append(u)
    reached = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for w in table[current]:
            if w not in reached:
                reached.add(w)
                frontier.append(w)
                if show:
                    print("from", current, "reach", w, "-> reached", sorted(reached))
    return reached


r = reachable(start, vertices, edges, show=True)
print("reached from", start, ":", sorted(r))
print("connected:", len(r) == len(vertices))

# %% [markdown]
# **What to notice.** A and D are not adjacent, and D is still reachable from A. Without the edge B–C the search stops after B: the graph has fallen into two pieces.

# %% [markdown]
# ## Step 4: tree or not
#
# The cell tests the two defining properties of a tree, connected and no cycle, for the graph you give, and prints the edge count next to them. The picture shows the lesson's three examples.
#
# **Say it aloud:** "a tree is a connected graph with no cycle; then it has n minus one edges."
#
# **Predict first:** for the triangle A, B, C with D isolated: number of edges, n − 1, connected?, cycle?, tree?

# %%
vertices = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("A", "C")]   # <- edit me: try the chain, or a star


def has_cycle(vertices, edges):
    vertices, edges = list(vertices), list(edges)
    while True:
        degree = {v: 0 for v in vertices}
        for u, v in edges:
            degree[u] += 1
            degree[v] += 1
        removable = [v for v in vertices if degree[v] <= 1]
        if not removable:
            return len(vertices) > 0
        x = removable[0]
        vertices.remove(x)
        edges = [e for e in edges if x not in e]


connected = len(reachable(vertices[0], vertices, edges)) == len(vertices)
cycle = has_cycle(vertices, edges)
print("edges:", len(edges), "| n - 1 =", len(vertices) - 1)
print("connected:", connected, "| has a cycle:", cycle, "| tree:", connected and not cycle)

fig = f020.fig_tree_or_not(plt)
plt.show()

# %% [markdown]
# **What to notice.** The triangle with an isolated vertex has n − 1 edges and is not a tree: it fails both properties. The edge count is a consequence of being a tree, not a test for it. A cycle survives deletion of vertices of degree at most one: its vertices keep two cycle neighbours. With no cycle, each nonempty component is a tree, so it has either an isolated vertex or a leaf to remove. This explains why the test removes everything exactly when no cycle exists.

# %% [markdown]
# ## Step 5: a topological order
#
# The cell runs the in-degree procedure on a dependency graph and prints the table of in-degrees before each choice. Then it tests every edge of the result.
#
# **Say it aloud:** "repeat: pick a vertex with no incoming edge among those that remain, output it, remove it."
#
# **Predict first:** for `data→loss`, `parameters→loss`, `loss→update` with ties broken alphabetically: the order. What happens if you add the edge `("update", "data")`?

# %%
vertices = ["data", "parameters", "loss", "update"]
edges = [("data", "loss"), ("parameters", "loss"), ("loss", "update")]   # <- edit me: add ("update", "data")


def topological_order(vertices, edges, show=False):
    indegree = {v: 0 for v in vertices}
    for u, v in edges:
        indegree[v] += 1
    remaining = sorted(vertices)
    order = []
    while remaining:
        ready = [v for v in remaining if indegree[v] == 0]
        if show:
            print("in-degrees", {v: indegree[v] for v in remaining}, "| ready", ready)
        if not ready:
            return order, remaining
        chosen = ready[0]
        order.append(chosen)
        remaining.remove(chosen)
        for u, v in edges:
            if u == chosen:
                indegree[v] -= 1
    return order, []


order, stuck = topological_order(vertices, edges, show=True)
print("order:", order)
if stuck:
    print("stuck: no vertex is ready among", stuck, "-> there is a directed cycle, no topological order exists")
else:
    position = {v: i for i, v in enumerate(order)}
    print("every edge points forward:", all(position[u] < position[v] for u, v in edges))

fig = f020.fig_dag_orders(plt)
plt.show()

# %% [markdown]
# **What to notice.** Each output lowers the in-degree of the vertices it points to. With the extra edge the procedure outputs `parameters` and then finds nothing ready: every remaining vertex waits for another one, a directed cycle. The function reports that instead of returning a short list as if it had succeeded. The picture is the lesson's graph and two of its orderings.

# %% [markdown]
# ## Step 6: all valid orders, by brute force
#
# The cell tries every permutation of the vertices of Step 5 and keeps those in which every edge points forward. It also asks the standard library's `graphlib` for an order.
#
# **Say it aloud:** "a topological order is a permutation in which, for every edge u to v, u comes before v."
#
# **Predict first:** how many permutations of 4 vertices are there, and how many of them are topological orders of the graph of Step 5?

# %%
def is_topological(order, edges):
    position = {v: i for i, v in enumerate(order)}
    return all(position[u] < position[v] for u, v in edges)


all_orders = list(permutations(vertices))
valid = [p for p in all_orders if is_topological(p, edges)]
print("permutations:", len(all_orders), "| valid:", len(valid))
for p in valid:
    print("  ", list(p))

predecessors = {v: [u for u, w in edges if w == v] for v in vertices}
try:
    library_order = list(TopologicalSorter(predecessors).static_order())
    print("graphlib returns a valid order:", is_topological(library_order, edges))
except CycleError as e:
    print("graphlib:", type(e).__name__, "-", e.args[0])

# %% [markdown]
# **What to notice.** Of the 24 permutations two are valid; they differ only in the order of the two independent vertices. With a directed cycle (edit Step 5, rerun both cells) no permutation passes and `graphlib` raises `CycleError`.

# %% [markdown]
# ## Step 7: counting what loops do
#
# The cell runs three loops with counters: one loop, all ordered pairs, and pairs with `j` after `i`.
#
# **Say it aloud:** "n visits; n squared ordered pairs; n times the quantity n minus one, all divided by two, unordered pairs."
#
# **Predict first:** the three counters for `n = 4`. For `n = 5`. For `n = 0`.

# %%
n = 4   # <- edit me

single = 0
ordered = 0
unordered = 0
for i in range(n):
    single += 1
    for j in range(n):
        ordered += 1
    for j in range(i + 1, n):
        unordered += 1

print("single loop:", single)
print("ordered pairs:", ordered, "| n**2 =", n**2)
print("unordered pairs:", unordered, "| n(n-1)/2 =", n * (n - 1) // 2)
print("check n + 2 * unordered =", n + 2 * unordered)

# %% [markdown]
# **What to notice.** The inner range `range(i + 1, n)` shrinks as `i` grows: n − 1, n − 2, ..., 0 passes. The last line is the relation n² = n + 2 · n(n−1)/2: the pairs with equal indices plus every unordered pair in both orders.

# %% [markdown]
# ## Step 8: halving until one remains
#
# Use a positive integer `n ≥ 1`. The cell halves `n` with integer division until 1 remains, records every value, and compares the number of halvings with the base-two logarithm.
#
# **Say it aloud:** "the floor of log base two of n: the number of integer halvings that take n down to one."
#
# **Predict first:** the trace and the count for `n = 16`; for `n = 10`; for `n = 1000`.

# %%
n = 16   # <- edit me

trace = [n]
m = n
while m > 1:
    m = m // 2
    trace.append(m)

print("trace:", trace)
print("halvings:", len(trace) - 1, "| log2(n) =", round(math.log2(n), 3), "| floor:", n.bit_length() - 1)

# %% [markdown]
# **What to notice.** For a power of two the count equals the logarithm exactly. Otherwise it is the logarithm rounded down. Doubling `n` adds one halving: a thousand needs 9, a million 19.

# %% [markdown]
# ## Step 9: all subsets and all memberships
#
# The cell lists every subset of `n` items and counts two different things: the subsets, and the members written when every subset is printed in full.
#
# **Say it aloud:** "two to the n subsets; n times two raised to the quantity n minus one memberships."
#
# **Predict first:** both counts for `n = 3`. Then for `n = 4`.

# %%
n = 3   # <- edit me (keep it at most about 15)

items = [chr(ord("a") + i) for i in range(n)]
subsets = [s for k in range(n + 1) for s in combinations(items, k)]
memberships = sum(len(s) for s in subsets)
print("subsets:", len(subsets), "| 2**n =", 2**n)
print("memberships:", memberships, "| n * 2**(n-1) =", n * 2 ** (n - 1) if n >= 1 else 0)
if n <= 4:
    print(["".join(s) for s in subsets])

# %% [markdown]
# **What to notice.** Two operations on the same task have two different counts; the second is n/2 times the first. "Always say which operation is counted."

# %% [markdown]
# ## Step 10: the growth curves
#
# The cell prints four counts and the unrounded logarithm as a comparison curve for a few sizes and redraws the lesson's picture up to `n_max`.
#
# **Say it aloud:** "log n, n, n squared, two to the n: each one eventually exceeds any fixed multiple of the one before."
#
# **Predict first:** at `n = 24`, roughly how large are n² and 2^n? On a logarithmic axis, which curve is a straight line?

# %%
n_max = 24   # <- edit me (try 12, or 40)

print("  n  log2(n)   n  n(n-1)/2   n**2          2**n")
for n in [1, 2, 4, 8, 16, n_max]:
    print(f"{n:3d} {math.log2(n):8.3f} {n:3d} {n * (n - 1) // 2:9d} {n * n:6d} {2**n:13d}")

fig = f020.fig_growth(plt, n_max=n_max)
plt.show()

# %% [markdown]
# **What to notice.** On the logarithmic axis 2^n is a straight line and everything else bends over beneath it. For n ≥ 2 the ratio n² / [n(n−1)/2] is 2n/(n−1), decreasing from 4 toward 2. Their vertical gap narrows toward a constant distance; both counts are Θ(n²). The log₂ n curve is an unrounded comparison curve; the exact integer-division halving count is its floor. For n = 10 these are approximately 3.322 and exactly 3. The log₂ n and unordered-pair curves start at n = 2 because they are zero at n = 1, which cannot appear on a logarithmic axis.

# %% [markdown]
# ## Step 11: test a witness for an upper bound
#
# The cell takes a count T(n) = a·n² + b·n + c and a proposed witness (C, n0) for "T(n) ≤ C·n^p for every n ≥ n0", and searches a range of n for failures. It also redraws the lesson's two-panel picture.
#
# **Say it aloud:** "there exist C and n nought such that for every n from n nought on, T of n is at most C times g of n."
#
# **Predict first:** with `a, b, c = 3, 2, 7`, `power = 2`, `C = 12`, `n0 = 1`: any failures? With `C = 4`, `n0 = 1`: which n fail? With `power = 1`, `C = 1000`: where is the first failure?

# %%
a, b, c = 3, 2, 7   # <- edit me: T(n) = a n^2 + b n + c
power = 2           # <- edit me: compare with n ** power
C = 12              # <- edit me
n0 = 1              # <- edit me
n_check = 5000      # the search range; a search is evidence, not a proof


def T(n):
    return a * n * n + b * n + c


failures = [n for n in range(n0, n_check + 1) if T(n) > C * n**power]
print("T(n) =", a, "n^2 +", b, "n +", c, "| claim: T(n) <=", C, "* n **", power, "for all n >=", n0)
print("failures found in", n0, "..", n_check, ":", len(failures), "| first few:", failures[:5])
for n in [n0, 10, 100, 1000]:
    print("n =", n, "| T(n) =", T(n), "| bound =", C * n**power, "| ratio T/n**power =", float(Fraction(T(n), n**power)))

fig = f020.fig_big_o(plt, n_max=10, slope=20)   # <- edit me: slope is the C of the right panel
plt.show()

# %% [markdown]
# **What to notice.** With C = 12 and n0 = 1 no failure is found, and the algebra in the lesson proves there is none. With C = 4 the search finds failures at n = 1, 2, 3 in the tested range. The lesson's algebra proves that (4, 4) is a witness for all n ≥ 4. With `power = 1` every C fails from n near C/3 on, because T(n) grows like 3n²; the ratio column keeps growing. A search that finds no failure is evidence; only the algebra covers every n.

# %% [markdown]
# ## Step 12: best, worst and average case
#
# The cell counts the comparisons a front-to-back search makes for each possible target in a list.
#
# **Say it aloud:** "worst-case comparisons are n; best-case comparisons are one; the average over equally likely positions is the quantity n plus one, divided by two."
#
# **Predict first:** for the list of 8 items: best, worst, average. For a list of 9?

# %%
items = [40, 10, 70, 20, 80, 30, 60, 50]   # <- edit me


def comparisons_to_find(items, target):
    count = 0
    for x in items:
        count += 1
        if x == target:
            return count
    return count


costs = [comparisons_to_find(items, t) for t in items]
n = len(items)
print("costs:", costs)
print("best:", min(costs), "| worst:", max(costs), "| absent target:", comparisons_to_find(items, object()))
print("average:", Fraction(sum(costs), n), "| (n + 1)/2 =", Fraction(n + 1, 2))

# %% [markdown]
# **What to notice.** One program, one n, three different counts. A sentence about "the cost" must say which case it means, and an average must say over which distribution of inputs.

# %% [markdown]
# ## Step 13: matrix against list
#
# The cell stores the same simple undirected graph as an adjacency matrix (NumPy) and as an adjacency list (a dictionary), counts the entries of each, and checks the matrix with the two tests the theory gives: symmetric, and total equal to 2m.
#
# **Say it aloud:** "n squared entries in the matrix; n plus two m entries in the lists."
#
# **Predict first:** for the chain: both counts. Then add vertex `"E"` with no edges and predict both again.

# %%
names = ["A", "B", "C", "D"]                   # <- edit me: add "E"
edges = [("A", "B"), ("B", "C"), ("C", "D")]   # <- edit me

index = {name: i for i, name in enumerate(names)}
n, m = len(names), len(edges)
A = np.zeros((n, n), dtype=int)
adjacency = {name: [] for name in names}
for u, v in edges:
    A[index[u], index[v]] = 1
    A[index[v], index[u]] = 1
    adjacency[u].append(v)
    adjacency[v].append(u)

print(A)
print("matrix entries:", A.size, "| ones:", int(A.sum()), "= 2m =", 2 * m, "| symmetric:", bool((A == A.T).all()))
print("degrees from row sums:", A.sum(axis=1).tolist())
print("adjacency list:", adjacency)
print("list entries:", n + sum(len(v) for v in adjacency.values()), "= n + 2m =", n + 2 * m)

fig = f020.fig_matrix_vs_list(plt, names=names, edges=edges)
plt.show()

# %% [markdown]
# **What to notice.** An isolated vertex adds a whole row and column of zeros to the matrix (2n + 1 new entries) and one empty row to the list. The matrix pays for every possible pair; the list pays for what exists.

# %% [markdown]
# ## Step 14: the lesson's program
#
# The cell is the program of the lesson's "Python calculation" section.
#
# **Say it aloud:** "for i in range n; for j in range i plus one to n."
#
# **Predict first:** the four printed lines for `n = 4`. Then for `n = 0` and `n = 1`.

# %%
n = 4   # <- edit me
ordered = 0
unordered = 0
for i in range(n):
    for j in range(n):
        ordered += 1
    for j in range(i + 1, n):
        unordered += 1
print(ordered)
print(unordered)
print(n * (n - 1) // 2)
print(2**n)

# %% [markdown]
# **What to notice.** For n = 4: 16, 6, 6, 16. The first 16 counts ordered index pairs and the last counts subsets; they agree at n = 4 by coincidence (try n = 5: 25 and 32). For n = 0 the loops do nothing and 2⁰ = 1: the empty set has one subset.

# %% [markdown]
# ## Step 15: a plot you can change, attention pairs
#
# The cell counts, for several sequence lengths, the (query, key) pairs allowed under full attention, a causal mask, and a causal window of width `w`, by building the true/false tables with NumPy. It plots the three counts on logarithmic axes and estimates each growth exponent from the last doubling.
#
# **Say it aloud:** "full: n squared. Causal: n times the quantity n plus one, all divided by two. Window: about n times w."
#
# **Predict first:** on axes that are logarithmic in both directions a count like c·n^p is a straight line of slope p. Which two lines approach slope 2 as n grows? Which one approaches slope 1 when w stays fixed?

# %%
w = 16                                   # <- edit me: window width
lengths = [16, 32, 64, 128, 256, 512]    # <- edit me


def pair_counts(n, w):
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    diff = i - j
    return n * n, int((diff >= 0).sum()), int(((diff >= 0) & (diff < w)).sum())


table = [pair_counts(n, w) for n in lengths]
print("    n      full    causal    window")
for n, (full, causal, window) in zip(lengths, table):
    print(f"{n:5d} {full:9d} {causal:9d} {window:9d}")
last, before = table[-1], table[-2]
print("estimated exponents from the last doubling:",
      [round(math.log2(last[k] / before[k]), 3) for k in range(3)])

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(lengths, [t[0] for t in table], "s-", color="#E69F00", label="full: n^2")
ax.plot(lengths, [t[1] for t in table], "^--", color="#009E73", label="causal: n(n+1)/2")
ax.plot(lengths, [t[2] for t in table], "o:", color="#0072B2", label=f"causal window, w = {w}")
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xlabel("n = sequence length (logarithmic scale)")
ax.set_ylabel("allowed (query, key) pairs (logarithmic scale)")
ax.set_title("Full and causal counts grow quadratically; a fixed window grows linearly")
ax.grid(True, which="major", alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The full count has slope 2. The causal count approaches slope 2: its fraction of the full table is 1/2 + 1/(2n), slightly more than half. Their ratio approaches 2, so the lines are not exactly parallel at finite n; both counts are Θ(n²). The window line approaches slope 1 as n grows with w fixed: Θ(n). This is one way to get linear pair growth; a fixed per-position bound is not necessary, as lesson problem 6 shows. Set `w` to 512 and the window line lies on the causal line: a window as wide as the sequence restricts nothing.

# %% [markdown]
# ## Try it 1
#
# A simple undirected graph on the vertices 1, 2, 3, 4 has degrees 2, 2, 2, 2. How many edges does it have? Find two different edge sets with these degrees, to show that the degrees alone do not fix the graph.

# %%
# Worked answer 1
vertices4 = [1, 2, 3, 4]
possible = list(combinations(vertices4, 2))
found = []
for edge_set in combinations(possible, 4):
    degree = {v: 0 for v in vertices4}
    for u, v in edge_set:
        degree[u] += 1
        degree[v] += 1
    if all(degree[v] == 2 for v in vertices4):
        found.append(edge_set)
print("edges needed: degree sum 8 / 2 =", 8 // 2)
print("edge sets with all degrees 2:", len(found))
for edge_set in found:
    print("  ", edge_set)

# %% [markdown]
# **Answer 1.** The degree sum is 8, so there are 4 edges. Three different labelled squares have these degrees: 1-2-3-4-1, 1-2-4-3-1 and 1-3-2-4-1. The degree list does not determine the edge set.

# %% [markdown]
# ## Try it 2
#
# Count the edges of the complete simple undirected graph on five vertices, and of the complete directed graph with one edge for every ordered pair of different vertices.

# %%
# Worked answer 2
five = "ABCDE"
print("undirected:", len(list(combinations(five, 2))), "= C(5,2) =", math.comb(5, 2))
print("directed:  ", len(list(permutations(five, 2))), "= 5 * 4 =", 5 * 4)

# %% [markdown]
# **Answer 2.** 10 and 20. An undirected edge is an unordered pair; a directed edge is an ordered pair, and each unordered pair gives two of them.

# %% [markdown]
# ## Try it 3
#
# For the edges A→B, A→C, B→D, C→D give every topological order. Then add D→A and say what happens and why.

# %%
# Worked answer 3
V3 = ["A", "B", "C", "D"]
E3 = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
print("valid orders:", [list(p) for p in permutations(V3) if is_topological(p, E3)])
E3_cycle = E3 + [("D", "A")]
print("with D -> A:", [list(p) for p in permutations(V3) if is_topological(p, E3_cycle)])
order3, stuck3 = topological_order(V3, E3_cycle)
print("procedure output:", order3, "| stuck with:", stuck3)

# %% [markdown]
# **Answer 3.** Two orders: A, B, C, D and A, C, B, D. With D→A there is the directed cycle A→B→D→A, so A would have to come before itself; no order exists, and the procedure finds no vertex of in-degree zero at the very start.

# %% [markdown]
# ## Try it 4
#
# Give explicit constants that prove 5n + 9 = O(n) for n ≥ 1, and a lower bound that proves Θ(n). Then show with numbers why n² = O(n) cannot hold with C = 50.

# %%
# Worked answer 4
print("5n + 9 <= 14n for n = 1..10000:", all(5 * n + 9 <= 14 * n for n in range(1, 10001)))
print("5n + 9 >= 5n  for n = 1..10000:", all(5 * n + 9 >= 5 * n for n in range(1, 10001)))
print("at n = 1:", 5 * 1 + 9, "<=", 14 * 1, "(equality)")
C4 = 50
n4 = C4 + 1
print("n*n <= 50*n at n = 51?", n4 * n4, "<=", C4 * n4, ":", n4 * n4 <= C4 * n4)

# %% [markdown]
# **Answer 4.** For n ≥ 1, 9 ≤ 9n, so 5n + 9 ≤ 14n: C = 14, n₀ = 1. And 5n + 9 ≥ 5n: c = 5. Together Θ(n). For n² ≤ 50n, divide by positive n: n ≤ 50, which fails at n = 51; for any positive C and any threshold n₀, choose an integer n above max(C, n₀, 1). Then n > C and n ≥ n₀, so n² > Cn. This works even if C is not an integer or n₀ is large. The two `True` lines are checks of the algebra over a range, not the proof.

# %% [markdown]
# ## Try it 5
#
# (a) A loop has an inner index that runs from 0 through i (inclusive) for each i = 0, ..., n − 1. How many visits? (b) Construct a graph with five vertices and four edges that is not a tree.

# %%
# Worked answer 5
for n5 in [0, 1, 4, 10]:
    visits = 0
    for i in range(n5):
        for j in range(i + 1):
            visits += 1
    print("n =", n5, "| visits", visits, "| n(n+1)/2 =", n5 * (n5 + 1) // 2)

V5 = ["A", "B", "C", "D", "E"]
E5 = [("A", "B"), ("B", "C"), ("A", "C"), ("D", "E")]
print("edges:", len(E5), "| n - 1 =", len(V5) - 1,
      "| connected:", len(reachable("A", V5, E5)) == len(V5), "| cycle:", has_cycle(V5, E5))

# %% [markdown]
# **Answer 5.** (a) Outer index i contributes i + 1 visits, so the total is 1 + 2 + ... + n = n(n+1)/2, and 0 for n = 0. (b) A triangle A, B, C plus the separate edge D–E: five vertices, four edges, disconnected and with a cycle. It has the edge count of a tree and neither of its properties.
