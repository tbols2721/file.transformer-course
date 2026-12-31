# 020 Graphs and growth of algorithms

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic or the proof by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output shown. The end of the lesson has a researcher's checklist, seven more problems with full solutions, a companion notebook and the sources.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 009–019. You need finite sets, sums, powers, logarithms, counting, and loop traces. Graph here means a network of relationships, distinct from the coordinate graph of a numerical function.

## Learning goals

Define vertices, edges, paths, and cycles. Distinguish directed and undirected graphs and count edges correctly. Explain dependency ordering. Count basic operations, define O, Ω, and Θ with their quantifiers, and separate asymptotic growth from measured runtime.

## A graph records relationships

A finite **graph** consists of a vertex set V and an edge collection E. A **vertex** or node represents an object. An **edge** represents a relationship between vertices. In a **simple undirected graph**, an edge is an unordered pair of distinct vertices; self-loops and duplicate edges are excluded. In a **directed graph**, an edge is an ordered pair indicating a direction. State whether loops and duplicate edges are allowed before counting.

For `V={A,B,C,D}` and undirected `E={{A,B},{B,C},{C,D}}`, there are four vertices and three edges. The **neighbors** of B are A and C. Its **degree**, number of incident edges, is two. The degrees are 1,2,2,1 and sum to six. Every undirected edge contributes once at each end, so:

```text
Σ_{v∈V} degree(v)=2|E|.
```

This is a counting proof. It holds for our simple undirected graphs. With loops one must define their degree contribution; with directed graphs distinguish incoming from outgoing degree instead.

A **complete** simple undirected graph connects every pair of distinct vertices, so it has `C(n,2)=n(n−1)/2` edges. A loop-free directed graph without parallel edges can contain at most n(n−1) directed edges because each first vertex has n−1 possible destinations. For n=4 these counts are six and twelve.

### Step by step: vertices, edges, degrees and the first counting proof

**A correction to the text above.** The edge-count paragraph uses n without defining it: n is the number of vertices, `n = |V|`. Its "parallel edges" means duplicate edges between the same endpoints. The degree paragraph uses "incident edges": these are edges touching the vertex. Thus AB and BC are the two edges incident to B.

This part slows down four ideas: (1) what a graph is and the two kinds used here, (2) neighbours and degree, (3) the proof that the degrees add up to twice the number of edges, (4) the largest possible number of edges.

#### Idea 1: a graph is two collections

**Say it aloud.** `G = (V, E)`: "G is the pair V, E" or "the graph G with vertex set V and edge collection E". `{A,B}`: "the edge between A and B" (curly brackets: an unordered pair, a set of two vertices). `(A,B)` or `A→B`: "the edge from A to B" (round brackets or an arrow: an ordered pair). Say "vertex" for one and "vertices" for several ("VUR-tih-seez"); "node" is a common synonym. Do NOT say "the graph of f" for this object: that phrase belongs to the picture of a function on coordinate axes (lesson 008), which is a different thing with the same word.

**How to think about it.**

1. *What kind of object?* A graph is a pair of collections: a finite set V of vertices and a collection E of edges. Each edge names two vertices. A drawing with circles and lines is one picture of a graph, not the graph itself. The same graph can be drawn in many ways.
2. *What is one edge?* In an **undirected** graph an edge is a set of two different vertices, `{A,B}`; `{A,B}` and `{B,A}` are the same edge. In a **directed** graph an edge is an ordered pair, `(A,B)`; `(A,B)` and `(B,A)` are two different edges. This is the "does order matter?" question of lesson 019.
3. *What is allowed?* **Simple** means: no edge from a vertex to itself (a **self-loop**) and no edge listed twice (a **duplicate** or parallel edge). The lesson's theorems are stated for simple graphs, so the answer to "are loops and duplicates allowed?" comes before any counting.
4. *What do the vertices and edges mean?* Whatever the application says: people and friendships, tasks and "must come before", tokens and "may attend to". The mathematics uses only which vertices are joined.
5. *What is the smallest example?* One vertex and no edge. Even smaller: no vertex at all, the empty graph, which most theorems exclude or treat as a boundary case.

**By hand, every step.** Read the lesson's graph `V = {A,B,C,D}`, `E = {{A,B},{B,C},{C,D}}`.

1. Count the vertices: A, B, C, D. `|V| = 4`. (Counting a set.)
2. Count the edges: `{A,B}`, `{B,C}`, `{C,D}`. `|E| = 3`. (Counting a set.)
3. Check "simple": no edge has the same vertex twice; no edge is listed twice. (Reading the list.)
4. Draw it: four circles labelled A to D, a line for each edge. The drawing is a chain A–B–C–D. (One possible picture.)
5. Check by a different route: the largest possible number of edges on 4 vertices is `C(4,2) = 6` (Idea 4), and the three pairs not used are `{A,C}`, `{A,D}`, `{B,D}`. `3 + 3 = 6`.

#### Idea 2: neighbours and degree

**Say it aloud.** `degree(v)`: "the degree of v". By meaning: "the number of edges that touch v", which in a simple graph is the number of neighbours of v. "B has degree two."

**How to think about it.**

1. *What kind of object?* Degree is a function from vertices to natural numbers.
2. *Vocabulary.* An edge is **incident** to a vertex when the vertex is one of its two ends. Two vertices are **adjacent**, or **neighbours**, when an edge joins them.
3. *Smallest cases.* A vertex with no edge has degree 0 and is called **isolated**. A vertex with one edge has degree 1; in a **tree** (a connected undirected graph with no cycles, studied in the next section) it is called a **leaf**.
4. *What would change it?* In a directed graph one number is not enough: the **in-degree** counts edges that arrive and the **out-degree** counts edges that leave.

**By hand, every step.** Degrees in the chain A–B–C–D.

1. A is an end of `{A,B}` only. `degree(A) = 1`.
2. B is an end of `{A,B}` and `{B,C}`. `degree(B) = 2`.
3. C is an end of `{B,C}` and `{C,D}`. `degree(C) = 2`.
4. D is an end of `{C,D}` only. `degree(D) = 1`.
5. Sum: `1 + 2 = 3`, `3 + 2 = 5`, `5 + 1 = 6`.
6. Compare: `2 × |E| = 2 × 3 = 6`. Equal. Idea 3 proves this is no accident.

**Picture.**

![Left: the chain A, B, C, D with three edges and the degrees 1, 2, 2, 1 written beside the vertices. Right: the complete graph on four vertices with six edges and every degree equal to 3.](../../figures/020_path_and_complete_graph.png)

Look first at the left graph and count the lines that touch each circle; compare with the grey label "degree" beside it. Circles are vertices and lines are edges; the position of a circle on the page carries no meaning. Then count line-ends instead of lines: each of the 3 lines has 2 ends, so there are 6 ends, and the degrees add to 6. On the right every pair of circles is joined: 6 lines, every degree 3, and the degrees add to `4 × 3 = 12 = 2 × 6`. Conclude that the degree sum is a count of line-ends.

#### Idea 3: the degree sum is twice the number of edges

**Say it aloud.** `Σ_{v∈V} degree(v) = 2|E|`: "the sum, over every vertex v in V, of the degree of v, equals two times the number of edges." By meaning: "adding up how many edges touch each vertex counts every edge twice, once at each end."

**How to think about it.**

1. *What kind of statement?* A theorem about every simple undirected graph, not a property of one example. It is sometimes called the handshake lemma: if people shake hands, the total of "hands shaken per person" is twice the number of handshakes.
2. *What proof method?* A **double count** (lesson 019): count one collection in two ways.
3. *What is the collection?* All pairs (v, e) where e is an edge and v is one of its ends. Call such a pair an **incidence**. In the picture an incidence is a line-end.
4. *What would break it?* A self-loop: an edge with only one distinct end. Then "each edge has two ends" needs a convention. The text says so and restricts the statement to simple graphs.
5. *What follows at once?* The degree sum is an even number. So no graph has degrees 1, 1, 1: their sum, 3, is odd.

The proof, restated slowly.

- **To show.** For every simple undirected graph with vertex set V and edge set E: `Σ_{v∈V} degree(v) = 2|E|`.
- **May be assumed.** Every edge is a set of exactly two different vertices (the definition of simple undirected). `degree(v)` is the number of edges that have v as an end.
- **Step 1.** Let I be the set of incidences: pairs (v, e) with e an edge and v an end of e.
- **Step 2, count I by vertices.** For a fixed vertex v the pairs (v, e) in I are one per edge that has v as an end. That number is `degree(v)` by definition. Different vertices give different pairs, so `|I| = Σ_{v∈V} degree(v)`. (Addition rule for disjoint groups.)
- **Step 3, count I by edges.** For a fixed edge e the pairs (v, e) in I are one per end of e. Every edge has exactly 2 ends. *Hypothesis used:* simple, so the two ends are different vertices and give two different pairs. So `|I| = 2 + 2 + ... + 2` with one term per edge, which is `2|E|`.
- **Step 4.** Both counts are counts of the same set I. So `Σ_{v∈V} degree(v) = 2|E|`.

**In Python, line by line.** Plain Python: sets, a dictionary and loops.

<!-- run:020-01 -->
```python
vertices = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("C", "D")]

neighbours = {v: [] for v in vertices}
for u, v in edges:
    neighbours[u].append(v)
    neighbours[v].append(u)

total = 0
for v in vertices:
    degree = len(neighbours[v])
    total = total + degree
    print(v, "neighbours", neighbours[v], "degree", degree, "running sum", total)

print("sum of degrees:", total)
print("2 * number of edges:", 2 * len(edges))

incidences = [(v, e) for e in edges for v in e]
print("incidences:", len(incidences))
print(incidences)
```
<!-- out:020-01 -->
```text
A neighbours ['B'] degree 1 running sum 1
B neighbours ['A', 'C'] degree 2 running sum 3
C neighbours ['B', 'D'] degree 2 running sum 5
D neighbours ['C'] degree 1 running sum 6
sum of degrees: 6
2 * number of edges: 6
incidences: 6
[('A', ('A', 'B')), ('B', ('A', 'B')), ('B', ('B', 'C')), ('C', ('B', 'C')), ('C', ('C', 'D')), ('D', ('C', 'D'))]
```

- `vertices` is a list of four texts. `edges` is a list of three **tuples**; a tuple is a fixed-length sequence written with round brackets. Each tuple holds the two ends of one edge. The graph is undirected, so the order inside a tuple carries no meaning here; one order had to be written.
- `neighbours = {v: [] for v in vertices}` builds a **dictionary** that maps every vertex to an empty list. Say: "neighbours is a dictionary from each vertex to an empty list."
- `for u, v in edges:` takes one edge at a time and binds its two ends to the names u and v.
- `neighbours[u].append(v)` adds v to the list of u, and the next line adds u to the list of v. One edge causes two appends. This is the proof in code: every edge contributes once at each end.
- `degree = len(neighbours[v])` is the number of neighbours. `total = total + degree` keeps a running sum, which holds 1, 3, 5, 6.
- `[(v, e) for e in edges for v in e]` lists the incidences: for each edge e, for each end v of e, the pair (v, e). There are 6, the same number as the degree sum.

**Common mistake.** Storing an undirected edge in both orders and then counting the list.

<!-- run:020-02 -->
```python
edges_typed_twice = [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B"), ("C", "D"), ("D", "C")]
print("len of the list:", len(edges_typed_twice))

as_sets = {frozenset(e) for e in edges_typed_twice}
print("distinct undirected edges:", len(as_sets))
print(sorted(sorted(e) for e in as_sets))
print("('A', 'B') == ('B', 'A'):", ("A", "B") == ("B", "A"))
print("frozenset equal:", frozenset(("A", "B")) == frozenset(("B", "A")))
```
<!-- out:020-02 -->
```text
len of the list: 6
distinct undirected edges: 3
[['A', 'B'], ['B', 'C'], ['C', 'D']]
('A', 'B') == ('B', 'A'): False
frozenset equal: True
```

The list has 6 entries and the graph has 3 edges. Python compares tuples position by position, so `("A", "B")` and `("B", "A")` are different objects to it, as the fourth line shows. A `frozenset` is a set that cannot be changed after it is built, which allows it to be an element of another set; two frozensets with the same members are equal whatever order they were written in. Notice the mistake with the theorem: the degree sum of this graph is 6, so the edge count must be 3. The repair is to decide once how an undirected edge is stored (one tuple per edge, or a frozenset) and to state it in a comment.

#### Idea 4: how many edges can there be?

**Say it aloud.** `C(n,2) = n(n−1)/2`: "n choose two equals n times the quantity n minus one, all divided by two." By meaning: "the number of unordered pairs of different vertices." `n(n−1)`: "n times the quantity n minus one", "the number of ordered pairs of different vertices."

**How to think about it.**

1. *What is being counted?* Let `n = |V|`, the number of vertices. In a simple undirected graph an edge is a 2-element subset of V. A **complete** graph has all of them. So its edge count is `C(n,2)` by lesson 019.
2. *And directed?* An edge is an ordered pair of different vertices: n choices for the start and, for each, n − 1 choices for the end. `n(n−1)`. It is exactly twice the undirected count, because every unordered pair gives two ordered pairs.
3. *Check with degrees.* In a complete graph every vertex is joined to the other n − 1, so every degree is n − 1 and the degree sum is `n(n−1)`. By Idea 3 the number of edges is half of that. The same formula, by an independent route.
4. *Boundary cases.* n = 0 and n = 1 give 0 edges: there is no pair. n = 2 gives 1.
5. *How does it grow?* Roughly like `n²/2`. Doubling the number of vertices multiplies the number of possible edges by about four. The second half of this lesson makes "roughly like" precise.

**By hand, every step.** n = 4.

1. Undirected: `C(4,2) = (4 × 3)/2`. (Lesson 019.)
2. `4 × 3 = 12`. (Multiplication fact.)
3. `12/2 = 6`. (Division fact.)
4. List them to check: AB, AC, AD, BC, BD, CD. Six.
5. Directed: `4 × 3 = 12`. (n choices of start, n − 1 of end.)
6. Check: `12 = 2 × 6`. Each unordered pair in step 4 gives two arrows.

**In Python, line by line.**

<!-- run:020-03 -->
```python
import math
from itertools import combinations, permutations

names = "ABCD"
undirected = list(combinations(names, 2))
directed = list(permutations(names, 2))
print("undirected:", len(undirected), ["".join(e) for e in undirected])
print("directed:  ", len(directed))

for n in range(7):
    listed = len(list(combinations(range(n), 2)))
    print("n =", n, "| listed", listed, "| n(n-1)/2 =", n * (n - 1) // 2, "| C(n,2) =", math.comb(n, 2),
          "| directed n(n-1) =", n * (n - 1))
```
<!-- out:020-03 -->
```text
undirected: 6 ['AB', 'AC', 'AD', 'BC', 'BD', 'CD']
directed:   12
n = 0 | listed 0 | n(n-1)/2 = 0 | C(n,2) = 0 | directed n(n-1) = 0
n = 1 | listed 0 | n(n-1)/2 = 0 | C(n,2) = 0 | directed n(n-1) = 0
n = 2 | listed 1 | n(n-1)/2 = 1 | C(n,2) = 1 | directed n(n-1) = 2
n = 3 | listed 3 | n(n-1)/2 = 3 | C(n,2) = 3 | directed n(n-1) = 6
n = 4 | listed 6 | n(n-1)/2 = 6 | C(n,2) = 6 | directed n(n-1) = 12
n = 5 | listed 10 | n(n-1)/2 = 10 | C(n,2) = 10 | directed n(n-1) = 20
n = 6 | listed 15 | n(n-1)/2 = 15 | C(n,2) = 15 | directed n(n-1) = 30
```

- `combinations(names, 2)` produces every unordered pair of different characters of `"ABCD"`: the edges of the complete graph. `permutations(names, 2)` produces every ordered pair of different characters: the edges of the complete directed graph.
- In the loop, `range(n)` stands for n vertices numbered 0 to n − 1. `n * (n - 1) // 2` is the formula with integer division `//`, which is exact here because one of n and n − 1 is even.
- The rows n = 0 and n = 1 show 0 edges. The column "listed" agrees with both formulas in every row.

**Why a researcher cares.** Full self-attention compares every token position with every position, itself included. It is a complete directed graph with self-loops: `n × n = n²` ordered pairs for one sequence and one attention head. A head is one learned way to score these pairs; several heads make separate score tables. A **query** is an ordered list of numbers describing what a position seeks. A **key** is an ordered list describing what a position offers. The code stores these lists in arrays named q and k. Each list has `d_k` numbers, read "d sub k". To score a pair, multiply matching entries, add the products, and divide by `sqrt(d_k)`.

In [code/transformer.py](../../../code/transformer.py), `scaled_dot_product_attention` (line 49) computes this with `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`. Here `@` computes all the sums of matching products, and `transpose(-2, -1)` swaps the last two axes of k to line up the pairs. The result has shape `(B, H, Tq, Tk)`: B is the number of sequences processed together, H the number of heads, Tq the number of query positions and Tk the number of key positions. Self-attention uses the same length-n sequence for both, so `Tq = Tk = n`. There are n² scores per sequence per head, or `B × H × n²` in the whole array. For B = 2, H = 4 and n = 3, that is 9 per table and `2 × 4 × 9 = 72` in all. If the total width across the heads is `d = H·d_k`, [Chapter 8](../../../tutorial/08_math_deep_dive.md) counts these score products as `n²d` multiply-adds per sequence. A multiply-add multiplies a pair of numbers and adds the product to a running sum. Whether a count is `n²` (ordered, with self-pairs), `n(n−1)` (ordered, no self-pairs) or `n(n−1)/2` (unordered) decides memory and time, and a paper that says "all pairs" without saying which leaves a factor of two open.

## Paths cycles and reachability

A **walk** follows a sequence of adjacent edges. A **path** here is a walk with no repeated vertices. In a directed graph, it must respect edge directions. A **cycle** returns to its start without repeating other vertices; in a simple undirected graph its length is at least three. A vertex is **reachable** from another if a directed or undirected path as appropriate connects them; allow a path of length zero from a vertex to itself.

An undirected graph is **connected** if every pair of vertices is joined by a path. The example A–B–C–D is connected but removing the edge B–C disconnects it. A **tree** is a connected undirected graph with no cycles. A finite tree with n≥1 vertices has n−1 edges. To see the induction, a tree with at least two vertices has a degree-one endpoint: an endpoint of a longest path cannot have a further neighbor without extending the path or forming a cycle. Remove that endpoint and its edge; the remaining graph is still a tree. Starting from one vertex and zero edges proves the count.

Having n−1 edges alone does not guarantee a tree. A triangle plus an isolated vertex has four vertices and three edges but is disconnected and contains a cycle. Keep the hypotheses when reusing a theorem.

### Step by step: walks, paths, cycles, trees, and an induction proof

**A correction to the text above.** "A sequence of adjacent edges" means consecutive steps: each edge starts where the previous edge ended. Naming edges that touch somewhere is not enough; state the visited vertices in order. For A–B–C the steps are from A to B, then from B to C.

This part slows down five ideas: (1) walk, path and cycle, (2) reachability and connectedness, (3) what a tree is, (4) the proof that a tree with n vertices has n − 1 edges, (5) why the converse fails.

#### Idea 1: walk, path, cycle

**Say it aloud.** "A, B, C, D is a path of length three from A to D." By meaning: "three edges in a row, each starting where the previous one ended, no vertex visited twice." Length counts *edges*, not vertices. Do NOT say "a path of length four" for A, B, C, D because it has four vertices.

**How to think about it.**

1. *What kind of object?* A sequence of vertices `v₀, v₁, ..., v_k` in which every consecutive pair is joined by an edge. Its **length** is k, the number of edges used.
2. *Three levels of strictness.* A **walk** may repeat anything. A **path**, in this lesson, repeats no vertex. A **cycle** starts and ends at the same vertex and repeats nothing else.
3. *Why "length at least three" for a cycle in a simple undirected graph?* Length 1 would be a self-loop, which is not allowed. Length 2 would go A–B–A along the same edge twice, or need two different edges between A and B, a duplicate; neither is allowed.
4. *Directed graphs.* A path must follow the arrows. A→B and C→B do not make a path from A to C.
5. *Smallest case.* The path of length zero: the single vertex `v₀`, no edge. The text allows it, so that every vertex is reachable from itself.
6. *A warning about words.* Authors differ: some say "simple path" for what this lesson calls a path, and use "path" for a walk. Check the definition in each text.

**By hand, every step.** In the chain A–B–C–D, classify four sequences.

1. `A, B, C, D`: consecutive pairs AB, BC, CD are all edges; no vertex repeats. A path of length 3.
2. `A, B, A, B, C`: consecutive pairs AB, BA, AB, BC are all edges; A and B repeat. A walk of length 4, not a path.
3. `A, C`: the pair AC is not an edge. Not a walk at all.
4. `B`: a single vertex. A path of length 0.
5. Is there a cycle? A cycle needs at least 3 different vertices, each joined to the next and the last joined back to the first. Try every triple: A,B,C needs edge CA, absent; A,B,D needs BD, absent; A,C,D needs AC, absent; B,C,D needs DB, absent. For all four vertices, A and D each have only one neighbour. Every vertex on a cycle needs two different neighbours on that cycle, so neither A nor D can belong to one. This rules out every cyclic order through all four. No cycle.

#### Idea 2: reachable and connected

**Say it aloud.** "D is reachable from A" means "there is a path from A to D". "The graph is connected" means "every vertex is reachable from every other vertex".

**How to think about it.**

1. *What kind of statements?* "Reachable" is about one pair of vertices and contains "there exists a path". "Connected" is about the whole graph and contains "for every pair". The quantifiers of lesson 009 are inside the words.
2. *Adjacent is not the same as reachable.* A and D are not adjacent in the chain, and D is reachable from A through B and C. Reachability is what remains when "joined by an edge" is allowed to repeat.
3. *How is reachability computed?* Start with the set {start}. Repeatedly add every neighbour of every vertex already in the set. Stop when a full pass adds nothing. The set is then everything reachable. It must stop, because the set only grows and V is finite.
4. *What does a disconnected graph look like?* It falls into pieces with no edge between them. Each piece is called a **connected component**.
5. *Directed graphs.* Reachability is then one-way: B may be reachable from A while A is not reachable from B.

**By hand, every step.** What is reachable from A in the chain, and what after the edge B–C is removed?

1. Start: reached = {A}.
2. Neighbours of A: B. Add B. reached = {A, B}.
3. Neighbours of B: A (already in), C. Add C. reached = {A, B, C}.
4. Neighbours of C: B (in), D. Add D. reached = {A, B, C, D}.
5. Neighbours of D: C (in). Nothing new. Stop.
6. All four vertices are reached from A. In this undirected graph paths can be read backwards. For any vertices u and v, go from u to A and then from A to v. This gives a walk, which may repeat vertices. If a vertex repeats, delete the part from its first occurrence through its next occurrence, keeping one copy of the vertex. The remaining steps still join up and the walk is shorter. Repeat until no vertex repeats: a path remains. For example, C–B–A–B–C–D reduces to C–D by removing the part between the two occurrences of C. Thus every pair has a path: the graph is connected.
7. Now remove edge B–C. Start again: reached = {A}. Neighbours of A: B. reached = {A, B}. Neighbours of B: A only. Nothing new. Stop.
8. C and D are not reached. The graph is disconnected, with components {A, B} and {C, D}.

**In Python, line by line.**

<!-- run:020-04 -->
```python
def neighbours_of(vertices, edges):
    table = {v: [] for v in vertices}
    for u, v in edges:
        table[u].append(v)
        table[v].append(u)
    return table

def reachable(start, vertices, edges):
    table = neighbours_of(vertices, edges)
    reached = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for w in table[current]:
            if w not in reached:
                reached.add(w)
                frontier.append(w)
                print("  from", current, "reach", w, "-> reached", sorted(reached))
    return reached

V = ["A", "B", "C", "D"]
chain = [("A", "B"), ("B", "C"), ("C", "D")]
print("chain:")
r = reachable("A", V, chain)
print("connected:", len(r) == len(V))

cut = [("A", "B"), ("C", "D")]
print("edge B-C removed:")
r = reachable("A", V, cut)
print("reached from A:", sorted(r), "| connected:", len(r) == len(V))
```
<!-- out:020-04 -->
```text
chain:
  from A reach B -> reached ['A', 'B']
  from B reach C -> reached ['A', 'B', 'C']
  from C reach D -> reached ['A', 'B', 'C', 'D']
connected: True
edge B-C removed:
  from A reach B -> reached ['A', 'B']
reached from A: ['A', 'B'] | connected: False
```

- `def neighbours_of(vertices, edges):` defines a function that builds the neighbour table of the previous part and gives it back with `return`.
- In `reachable`, `reached = {start}` is a Python set holding the one start vertex. `frontier = [start]` is a list of vertices whose neighbours have not been looked at yet.
- `while frontier:` repeats the indented lines as long as the list is not empty. An empty list counts as false.
- `current = frontier.pop()` removes the last entry of the list and binds it to `current`.
- `for w in table[current]:` looks at each neighbour w. `if w not in reached:` asks whether it is new. If so it is added to the set and appended to the frontier, so that its own neighbours are looked at later.
- The loop ends when the frontier is empty: every reached vertex has had its neighbours examined and nothing new turned up.
- `len(r) == len(V)` is the test for connectedness: everything is reached from A. For an undirected graph, reaching everything from one vertex is enough, because paths can be walked backwards, joined into a walk through A, and shortened to a path by deleting repeated-vertex loops, as in hand step 6.

#### Idea 3: a tree

**Say it aloud.** "A tree is a connected graph with no cycles." Both words are needed. By meaning: "between any two vertices there is a way through, and nowhere is there a way round."

**How to think about it.**

1. *What kind of object?* A tree is a graph with two properties. It is a kind of graph, not a new kind of thing.
2. *What do the two properties do?* "Connected" says there are enough edges to hold the graph together. "No cycle" says there are no spare edges. A tree has exactly enough.
3. *Smallest examples.* One vertex and no edge is a tree. Two vertices and one edge is a tree. The chain A–B–C–D is a tree.
4. *What is it NOT saying?* Nothing about a root, a top or a direction. The trees of computer science with a root and children are trees in this sense with one vertex marked.

**Picture.**

![Three small graphs on the vertices A to D. Left: a star with centre A, a tree. Middle: a triangle A, B, C drawn with dashed lines and an isolated vertex D. Right: the chain with its middle edge removed, two separate pieces.](../../figures/020_tree_or_not.png)

Look first at the middle graph. It has 4 vertices and 3 edges, the same numbers as the tree on the left, and it is not a tree for two reasons: the dashed red lines form a cycle A–B–C–A, and D has degree 0, so it cannot be reached. Then look at the right graph: it has no cycle and is still not a tree, because it is in two pieces. The grey labels give the degrees. Conclude that "tree" needs both properties checked, and that counting edges checks neither.

#### Idea 4: a tree with n vertices has n − 1 edges

**Say it aloud.** `|E| = n − 1`: "the number of edges equals n minus one." By meaning: "a tree has one edge fewer than it has vertices."

**How to think about it.**

1. *What kind of statement?* A theorem for every finite tree with n ≥ 1 vertices.
2. *What proof method?* **Induction** on n (lesson 010): prove it for n = 1, then prove that if it holds for trees with k vertices it holds for trees with k + 1.
3. *What is the key move?* Remove a leaf, a vertex of degree one, together with its one edge. What is left is a smaller tree, with one vertex fewer and one edge fewer. So the difference "vertices minus edges" does not change, and at the start it is `1 − 0 = 1`.
4. *What must be proved before the move is allowed?* Two things: that a leaf exists, and that removing it leaves a tree.

The proof, restated slowly.

- **To show.** Every tree with n ≥ 1 vertices has exactly n − 1 edges.
- **May be assumed.** The graph is finite, simple and undirected: no self-loops or duplicate edges. A tree is connected and has no cycle; a path repeats no vertex.
- **Lemma (a leaf exists).** A tree with at least two vertices has a vertex of degree one.
  1. Among all paths in the tree choose one of greatest length, `v₀, v₁, ..., v_k`. A longest path exists because the graph is finite, so there are finitely many paths.
  2. `k ≥ 1`. *Hypotheses used:* at least two vertices, and connected, so some two different vertices are joined by a path, which has length at least 1.
  3. Consider the endpoint `v₀`. It has the neighbour `v₁`. Suppose it had another neighbour w.
  4. If w is not on the path, then `w, v₀, v₁, ..., v_k` is a path of length k + 1. That contradicts "greatest length".
  5. If w is on the path, `w ≠ v₀` because there is no self-loop, and `w ≠ v₁` because w is another neighbour. So w is some `v_j` with j ≥ 2. Then `v₀, v₁, ..., v_j, v₀` is a cycle of length `j + 1 ≥ 3`. *Hypothesis used:* no cycle. Contradiction.
  6. So `v₀` has exactly one neighbour: its degree is one.
- **Base case, n = 1.** One vertex. An edge needs two different vertices, so there are 0 edges, and `0 = 1 − 1`.
- **Inductive step.** Let k ≥ 1 and assume every tree with k vertices has k − 1 edges (the induction hypothesis). Let T be a tree with k + 1 vertices.
  1. `k + 1 ≥ 2`, so by the lemma T has a leaf x, with one edge `{x, y}`.
  2. Remove x and that edge. Call the result T′. It has k vertices.
  3. T′ has no cycle: a cycle in T′ would be a cycle in T, which has none.
  4. T′ is connected: take two vertices a, b of T′. In T a path joins them. That path does not start or end at x, because its ends are a and b. It cannot pass through x either, because a vertex in the middle of a path has two different neighbours on the path and x has only one neighbour. So the path lies in T′.
  5. So T′ is a tree with k vertices. By the induction hypothesis it has k − 1 edges.
  6. T has one edge more: `(k − 1) + 1 = k` edges, and `k = (k + 1) − 1`. That is the claim for k + 1 vertices.
- **Conclusion.** By induction the claim holds for every n ≥ 1.

**By hand, every step.** Run the proof's move on the chain A–B–C–D and watch "vertices minus edges".

1. Start: 4 vertices, 3 edges. `4 − 3 = 1`.
2. Leaf A (degree 1, edge AB). Remove both: vertices B, C, D; edges BC, CD. `3 − 2 = 1`.
3. Leaf B (now degree 1, edge BC). Remove both: vertices C, D; edge CD. `2 − 1 = 1`.
4. Leaf C (edge CD). Remove both: vertex D; no edge. `1 − 0 = 1`.
5. One vertex and no edge: the base case. The difference was 1 at every stage, so at the start `|E| = |V| − 1 = 3`.
6. Check by a different route, the degree sum: degrees 1, 2, 2, 1 add to 6, and `6/2 = 3` edges.

#### Idea 5: the converse fails

**Say it aloud.** "If a graph is a tree, then it has n minus one edges" is the theorem. "If a graph has n minus one edges, then it is a tree" is the **converse**, and it is false.

**How to think about it.** A statement "if P then Q" and its converse "if Q then P" are different claims (lesson 009). To refute the converse, one **counterexample** is enough (lesson 010): a graph with n − 1 edges that is not a tree. The triangle plus an isolated vertex has 4 vertices and `3 = 4 − 1` edges; it contains a cycle and it is disconnected. The hypotheses "connected" and "no cycle" cannot be replaced by an edge count.

**In Python, line by line.** For a finite simple undirected graph, `has_cycle` repeatedly removes a vertex of degree at most one and its incident edge, if any. Two facts justify this test.

1. A cycle cannot lose its first vertex this way. While that cycle survives, each of its vertices still has its two distinct cycle neighbours and has degree at least two. Thus removing a vertex of degree zero or one preserves every cycle.
2. If no cycle exists, each nonempty connected component is a tree. A one-vertex component is isolated and removable. A component with at least two vertices has a leaf by the lemma above, so it too has a removable vertex. Deletion cannot create a cycle. Hence a nonempty acyclic remainder always permits another deletion, and finiteness ensures that all vertices are eventually removed.

Therefore something remains exactly when the original graph contains a cycle. In a nonempty final remainder every degree is at least two; a walk that never immediately retraces its previous edge must eventually repeat a vertex. At the first repeat, the part between the two occurrences is a cycle.

<!-- run:020-05 -->
```python
def degrees(vertices, edges):
    d = {v: 0 for v in vertices}
    for u, v in edges:
        d[u] += 1
        d[v] += 1
    return d

def has_cycle(vertices, edges):
    vertices, edges = list(vertices), list(edges)
    while True:
        d = degrees(vertices, edges)
        removable = [v for v in vertices if d[v] <= 1]
        if not removable:
            return len(vertices) > 0
        x = removable[0]
        vertices.remove(x)
        edges = [e for e in edges if x not in e]

def is_connected(vertices, edges):
    reached = {vertices[0]}
    changed = True
    while changed:
        changed = False
        for u, v in edges:
            if (u in reached) != (v in reached):
                reached.update([u, v])
                changed = True
    return len(reached) == len(vertices)

V = ["A", "B", "C", "D"]
examples = {
    "chain A-B-C-D": [("A", "B"), ("B", "C"), ("C", "D")],
    "star, centre A": [("A", "B"), ("A", "C"), ("A", "D")],
    "triangle + isolated D": [("A", "B"), ("B", "C"), ("A", "C")],
    "chain without B-C": [("A", "B"), ("C", "D")],
    "square A-B-C-D-A": [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")],
}
for name, E in examples.items():
    connected, cycle = is_connected(V, E), has_cycle(V, E)
    print(name, "| edges", len(E), "| n - 1 =", len(V) - 1, "| connected", connected, "| cycle", cycle,
          "| tree", connected and not cycle)
```
<!-- out:020-05 -->
```text
chain A-B-C-D | edges 3 | n - 1 = 3 | connected True | cycle False | tree True
star, centre A | edges 3 | n - 1 = 3 | connected True | cycle False | tree True
triangle + isolated D | edges 3 | n - 1 = 3 | connected False | cycle True | tree False
chain without B-C | edges 2 | n - 1 = 3 | connected False | cycle False | tree False
square A-B-C-D-A | edges 4 | n - 1 = 3 | connected True | cycle True | tree False
```

- `d[u] += 1` adds one to the value stored under u and stores the result: it is short for `d[u] = d[u] + 1`.
- In `has_cycle`, `list(vertices)` and `list(edges)` make copies, so that the removals do not change the caller's lists.
- `while True:` repeats until a `return` ends the function.
- `removable = [v for v in vertices if d[v] <= 1]` lists the vertices of degree 0 or 1 that remain.
- `if not removable: return len(vertices) > 0`: when nothing can be removed, the answer is "cycle" exactly if some vertex is left.
- `vertices.remove(x)` deletes x from the list. The next line keeps only the edges that do not have x as an end.
- In `is_connected`, `(u in reached) != (v in reached)` is true when exactly one end of the edge is reached. Then both ends are put into the set with `update`. The loop repeats until a full pass over the edges changes nothing. This is the method of Idea 2 written with edges in place of neighbour lists.
- The table: the chain and the star are trees with 3 edges. The triangle with an isolated vertex also has 3 edges and fails both tests. The chain without B–C has no cycle and is not connected. The square is connected and has a cycle.

**Common mistake.** Testing "is it a tree?" by counting edges. The third row of the output is the counterexample: `edges 3`, `n - 1 = 3`, and `tree False`. Notice the mistake by asking which hypotheses of the theorem have been checked; "it has n − 1 edges" is the theorem's conclusion, not its hypothesis. The repair is to test the two defining properties, as the snippet does.

**Why a researcher cares.** Path length in a graph is how the Transformer paper compares architectures. Its Table 1 lists, for each layer type, the "maximum path length" between two positions: constant for self-attention, where every position is joined to every other in one step, and growing with the sequence length for a recurrent layer, where information must walk along the chain of positions. The chain A–B–C–D of this lesson is the recurrent case: the path from A to D has length `n − 1 = 3`. [Chapter 25 of the main tutorial](../../../tutorial/25_efficient_attention_and_ssms.md) uses the same idea for windowed attention: "information travels at most $w-1$ positions per layer", so reaching a distant token needs several layers. A researcher who restricts attention to save cost must ask the reachability question: after L layers, which earlier positions can still influence this one?

## Directed acyclic graphs express dependencies

A **directed acyclic graph**, or DAG, has no directed cycle. If edge u→v means “u must be completed before v,” a **topological order** lists every vertex with each edge pointing forward in the list. In a finite DAG one can repeatedly choose a vertex with no incoming edge among the remaining vertices, output it, and remove it and its outgoing edges.

Why must such a vertex exist? Otherwise follow an incoming edge backward repeatedly. With finitely many vertices, some vertex must repeat, producing a directed cycle. Removing a vertex from a DAG cannot create a cycle, so this argument repeats until the graph is empty. A cycle therefore obstructs this dependency ordering. Multiple valid orders may exist when tasks are independent.

For `data→loss`, `parameters→loss`, `loss→update`, both `[data,parameters,loss,update]` and `[parameters,data,loss,update]` are valid. In a neural network, a computational graph records which intermediate values depend on earlier values. A single feedforward evaluation is typically described by a DAG. A repeated state update can be represented as separate time-indexed copies to make its dependency order explicit.

### Step by step: dependencies, and an order that respects them

This part slows down five ideas: (1) what a DAG is, (2) what a topological order is, (3) the proof that a finite DAG always has a vertex with no incoming edge, (4) the procedure that builds an order, (5) what a cycle does to it, and the computational graph of a neural network.

#### Idea 1: directed acyclic graph

**Say it aloud.** "DAG": say the letters as a word, "dag", or in full "directed acyclic graph". `u→v`: "u arrow v", "an edge from u to v", and with the meaning of this section "u must be completed before v" or "v depends on u". "Acyclic" is "ay-SIK-lik": without a cycle.

**How to think about it.**

1. *What kind of object?* A directed graph with one extra property: no directed cycle. A **directed cycle** is a walk of positive length that follows the arrows, returns to its start, and repeats no other vertex, such as `A→B→C→A`. The single vertex A is a length-zero path, not a cycle. `A→B→C→B→A`, if those arrows exist, is a closed walk but not a cycle: B repeats too.
2. *What do the arrows mean here?* Dependence. The tail of the arrow must be available before the head can be computed.
3. *What is it NOT saying?* "Acyclic" is about following arrows. A DAG may contain a cycle when directions are ignored: `data→loss` and `parameters→loss` and, say, `data→parameters` would form a triangle of lines, and no directed cycle.
4. *Smallest examples.* One vertex. Two vertices with one arrow. Two vertices with arrows both ways is the smallest directed cycle on two vertices and is not a DAG.
5. *In-degree.* The **in-degree** of v is the number of arrows that end at v: the number of things v is still waiting for. A vertex of in-degree zero waits for nothing. It is often called a **source**.

#### Idea 2: topological order

**Say it aloud.** "A topological order lists every vertex once, so that every edge points forward in the list." By meaning: "an order in which the tasks can be done one at a time without ever needing something that is not done yet."

**How to think about it.**

1. *What kind of object?* A sequence that contains each vertex exactly once: a permutation of V (lesson 019). Of the `n!` permutations, the topological orders are those that pass a test.
2. *What is the test?* For every edge `u→v`: the position of u in the list is smaller than the position of v. "For every edge" is a universal statement; one edge that points backwards refutes the order.
3. *Is the order unique?* Often not. Two adjacent vertices in a topological order can be swapped if neither depends on the other: only their relative order changes, so every other edge still points forward. Do not apply this to distant vertices. With the single edge `A→B`, `[A, B, C]` is valid. A and C are independent, but swapping them gives `[C, B, A]`, where A is after B: the required test is `2 < 1`, which is false.
4. *What is it NOT saying?* That vertices next to each other in the list are joined by an edge. The list is an order of work, not a path.

**By hand, every step.** The lesson's graph: `data→loss`, `parameters→loss`, `loss→update`. Test three lists.

1. List `[data, parameters, loss, update]`. Positions: data 0, parameters 1, loss 2, update 3.
2. Edge `data→loss`: `0 < 2`. Forward.
3. Edge `parameters→loss`: `1 < 2`. Forward.
4. Edge `loss→update`: `2 < 3`. Forward. All three edges pass: a topological order.
5. List `[parameters, data, loss, update]`. Positions: parameters 0, data 1, loss 2, update 3. Edges: `1 < 2`, `0 < 2`, `2 < 3`. All pass: a second topological order.
6. List `[data, loss, parameters, update]`. Positions: data 0, loss 1, parameters 2, update 3. Edge `parameters→loss`: is `2 < 1`? No. This list is not a topological order: it computes the loss before the parameters exist.
7. Check by a different route, counting: loss must come after both data and parameters, and update after loss. So loss is third and update is fourth, and only the first two places are free: `2! = 2` orders. Steps 1 and 5 found both.

**Picture.**

![Top: four boxes, data and parameters on the left with arrows into loss, and an arrow from loss to update, each box labelled with its number of incoming edges. Bottom left: the order parameters, data, loss, update with all arrows pointing right. Bottom right: the order data, loss, parameters, update with one dashed arrow pointing left.](../../figures/020_dag_orders.png)

Look first at the top panel: boxes are vertices, arrows are dependencies, and the grey text gives each in-degree: 0, 0, 2, 1. Then look at the two rows below, which place the same four boxes on a line. In the left row every arrow points right, so the order is valid. In the right row the arrow from parameters to loss is dashed, red and points left: loss is listed before something it depends on. Conclude that "topological order" means "all arrows point the same way along the line", and that one backward arrow is enough to reject an order.

#### Idea 3: a finite DAG has a vertex with no incoming edge

**Say it aloud.** "Every nonempty finite DAG has a vertex of in-degree zero." By meaning: "some task waits for nothing, so the work can start."

**How to think about it.**

1. *What kind of statement?* An existence claim ("there is a vertex...") about every nonempty finite DAG.
2. *What proof method?* **Contradiction** (lesson 010): assume no such vertex exists and derive a directed cycle, which a DAG cannot have.
3. *Where is "finite" used?* In the step "some vertex must repeat". An infinite chain `... → v₃ → v₂ → v₁` has no source and no cycle. The hypothesis cannot be dropped.
4. *What principle makes a repeat certain?* The **pigeonhole principle**: if more than n objects are placed into n boxes, some box holds at least two. Here the objects are the n + 1 vertices of a walk and the boxes are the n vertices of the graph.

The proof, restated slowly.

- **To show.** A DAG with n ≥ 1 vertices has a vertex with no incoming edge.
- **Assume the opposite.** Every vertex has at least one incoming edge.
- **Step 1.** Pick any vertex `v₀`. It has an incoming edge `v₁→v₀`. (By the assumption.)
- **Step 2.** `v₁` has an incoming edge `v₂→v₁`. Continue: `v₃→v₂`, and so on. The assumption allows this step to be repeated without end.
- **Step 3.** After n steps the list `v₀, v₁, ..., v_n` has n + 1 entries, and the graph has only n vertices. So two entries are the same vertex: `v_i = v_j` with `i < j`. *Hypothesis used:* finite (pigeonhole principle).
- **Step 4.** Read the edges between them in the direction of the arrows: `v_j → v_{j−1} → ... → v_i`. This starts and ends at the same vertex, since `v_j = v_i`. It is a closed directed walk, and a closed directed walk contains a directed cycle (cut it at the first vertex that repeats).
- **Step 5.** *Hypothesis used:* acyclic. A DAG has no directed cycle. Contradiction.
- **Conclusion.** The assumption is false: some vertex has no incoming edge.

#### Idea 4: the procedure

**Say it aloud.** "Repeat: pick a vertex with no incoming edge among those that remain, output it, remove it and its outgoing edges."

**How to think about it.**

1. *Why does it never get stuck on a DAG?* Removing a vertex cannot create a cycle, so what remains is again a DAG, and by Idea 3 it again has a vertex with no incoming edge, until nothing remains.
2. *Why is the output a topological order?* When a vertex is output, none of the remaining vertices points to it. So every edge into it came from a vertex output earlier.
3. *What is the state?* A table of current in-degrees. Removing u lowers the in-degree of each v with `u→v` by one.
4. *Where is the freedom?* When several vertices have in-degree zero, any may be chosen. Different choices give different valid orders.

**By hand, every step.** In-degree table for `data→loss`, `parameters→loss`, `loss→update`. Rule for ties: take the name that comes first in the alphabet.

1. Start. In-degrees: data 0, loss 2, parameters 0, update 1. Ready (in-degree 0): data, parameters.
2. Output data. Its outgoing edge is `data→loss`: loss goes from 2 to 1. Remaining: loss 1, parameters 0, update 1. Ready: parameters.
3. Output parameters. Its outgoing edge is `parameters→loss`: loss goes from 1 to 0. Remaining: loss 0, update 1. Ready: loss.
4. Output loss. Its outgoing edge is `loss→update`: update goes from 1 to 0. Remaining: update 0. Ready: update.
5. Output update. Nothing remains.
6. Result: `[data, parameters, loss, update]`.
7. Check: this is the first list tested in Idea 2, where all three edges pointed forward.

**In Python, line by line.**

<!-- run:020-06 -->
```python
def topological_order(vertices, edges):
    indegree = {v: 0 for v in vertices}
    for u, v in edges:
        indegree[v] += 1
    remaining = sorted(vertices)
    order = []
    while remaining:
        ready = [v for v in remaining if indegree[v] == 0]
        print("  in-degrees", {v: indegree[v] for v in remaining}, "| ready", ready)
        if not ready:
            raise ValueError("directed cycle among " + ", ".join(remaining))
        chosen = ready[0]
        order.append(chosen)
        remaining.remove(chosen)
        for u, v in edges:
            if u == chosen:
                indegree[v] -= 1
    return order

V = ["data", "parameters", "loss", "update"]
E = [("data", "loss"), ("parameters", "loss"), ("loss", "update")]
order = topological_order(V, E)
print("order:", order)

position = {v: i for i, v in enumerate(order)}
for u, v in E:
    print(u, "->", v, "| positions", position[u], "<", position[v], "|", position[u] < position[v])
```
<!-- out:020-06 -->
```text
  in-degrees {'data': 0, 'loss': 2, 'parameters': 0, 'update': 1} | ready ['data', 'parameters']
  in-degrees {'loss': 1, 'parameters': 0, 'update': 1} | ready ['parameters']
  in-degrees {'loss': 0, 'update': 1} | ready ['loss']
  in-degrees {'update': 0} | ready ['update']
order: ['data', 'parameters', 'loss', 'update']
data -> loss | positions 0 < 2 | True
parameters -> loss | positions 1 < 2 | True
loss -> update | positions 2 < 3 | True
```

- `indegree = {v: 0 for v in vertices}` starts every count at zero. The loop `for u, v in edges: indegree[v] += 1` adds one at the head v of each arrow.
- `remaining = sorted(vertices)` is the list of vertices not yet output, in alphabetical order, so that ties are broken the same way on every run.
- `while remaining:` runs until that list is empty.
- `ready = [v for v in remaining if indegree[v] == 0]` lists the vertices that wait for nothing.
- `if not ready: raise ValueError(...)` stops with an error if vertices remain and none is ready. By Idea 3 that can only happen when the remaining graph has a directed cycle.
- `chosen = ready[0]` takes the first ready vertex. `order.append(chosen)` writes it to the output, and `remaining.remove(chosen)` deletes it from the list.
- The inner loop lowers the in-degree of every vertex that the chosen one points to: `indegree[v] -= 1` is short for `indegree[v] = indegree[v] - 1`.
- `position = {v: i for i, v in enumerate(order)}` maps each vertex to its place in the list; `enumerate` produces pairs (place, vertex). The final loop tests every edge, the definition of Idea 2.

The standard library has this procedure. It also allows every valid order to be counted by brute force, as a check.

<!-- run:020-07 -->
```python
from graphlib import TopologicalSorter, CycleError
from itertools import permutations

V = ["data", "parameters", "loss", "update"]
E = [("data", "loss"), ("parameters", "loss"), ("loss", "update")]

def is_topological(order, edges):
    position = {v: i for i, v in enumerate(order)}
    return all(position[u] < position[v] for u, v in edges)

valid = [list(p) for p in permutations(V) if is_topological(p, E)]
print("permutations tested:", len(list(permutations(V))))
print("valid orders:", len(valid))
for order in valid:
    print(" ", order)

predecessors = {v: [u for u, w in E if w == v] for v in V}
print("predecessors:", predecessors)
library_order = list(TopologicalSorter(predecessors).static_order())
print("library order is valid:", is_topological(library_order, E))

E_cycle = E + [("update", "data")]
print("with update -> data, valid orders:", sum(is_topological(p, E_cycle) for p in permutations(V)))
try:
    list(TopologicalSorter({v: [u for u, w in E_cycle if w == v] for v in V}).static_order())
except CycleError as e:
    print(type(e).__name__, "-", e.args[0])
```
<!-- out:020-07 -->
```text
permutations tested: 24
valid orders: 2
  ['data', 'parameters', 'loss', 'update']
  ['parameters', 'data', 'loss', 'update']
predecessors: {'data': [], 'parameters': [], 'loss': ['data', 'parameters'], 'update': ['loss']}
library order is valid: True
with update -> data, valid orders: 0
CycleError - nodes are in a cycle
```

- `is_topological` is the definition as a test: `all(...)` is true only if every edge has its tail before its head.
- `permutations(V)` produces all `4! = 24` orders of the four vertices. The comprehension keeps those that pass the test. Two remain, the two orders of the text.
- `predecessors` maps each vertex to the list of vertices that point to it. That is the input format of `graphlib.TopologicalSorter`: for each node, the nodes that must come before it.
- `TopologicalSorter(predecessors).static_order()` produces the vertices in a topological order. Which of the valid orders it produces is not promised, so the snippet prints whether the order passes the test and not the order itself.
- `E_cycle = E + [("update", "data")]` adds the arrow `update→data`, which closes the directed cycle `data→loss→update→data`. Now none of the 24 permutations passes.
- The library raises `CycleError`. The snippet prints the name of the error and the first part of its message.

**Common mistake.** Writing the procedure without the check for a cycle, so that it returns a short list as if it had succeeded.

<!-- run:020-08 -->
```python
def careless_order(vertices, edges):
    indegree = {v: 0 for v in vertices}
    for u, v in edges:
        indegree[v] += 1
    remaining = sorted(vertices)
    order = []
    progress = True
    while progress:
        progress = False
        for v in remaining:
            if indegree[v] == 0:
                order.append(v)
                remaining.remove(v)
                for a, b in edges:
                    if a == v:
                        indegree[b] -= 1
                progress = True
                break
    return order

V = ["data", "parameters", "loss", "update"]
E_cycle = [("data", "loss"), ("parameters", "loss"), ("loss", "update"), ("update", "data")]
result = careless_order(V, E_cycle)
print("returned:", result)
print("vertices in the graph:", len(V), "| vertices in the result:", len(result))
print("complete:", len(result) == len(V))
```
<!-- out:020-08 -->
```text
returned: ['parameters']
vertices in the graph: 4 | vertices in the result: 1
complete: False
```

The function returns a list with one vertex and no error. A program that then runs "the tasks in this order" silently skips three of the four. Notice it by comparing the length of the result with the number of vertices; a topological order contains every vertex. The repair is the check of the first version: if vertices remain and none has in-degree zero, stop with an error stating that the remaining graph contains a directed cycle. The message lists all remaining vertices, which need not all lie on a cycle. For `A→B`, `B→A`, `B→C`, it says `directed cycle among A, B, C`; the cycle is `A→B→A`, while C has no outgoing edge and belongs to no cycle.

#### Idea 5: a cycle obstructs the order; the computational graph

**How to think about it.**

1. *Why can no order exist when there is a directed cycle?* Take the cycle `data→loss→update→data`. In a topological order data must come before loss, loss before update, and update before data. So data would come before itself. No list does that.
2. *So the two facts fit together.* A finite directed graph has a topological order exactly when it has no directed cycle. The procedure proves "no cycle implies an order exists"; the argument above proves "a cycle implies no order exists".
3. *The computational graph.* A neural network's forward pass computes intermediate values, each from earlier values. Make each value a vertex and draw `u→v` when v is computed from u. One evaluation gives a DAG, and the order in which the program computed the values is a topological order of it.
4. *What about a loop in time, such as a recurrent network or repeated training steps?* The text's answer: make a separate copy of each value for each time step, `state₀ → state₁ → state₂`. The value at step 2 depends on the value at step 1, a different vertex, so there is no cycle.

**Why a researcher cares.** Automatic differentiation computes how a final output changes when an earlier input changes. For one input this rate is a **derivative**; the collection of rates for several inputs is a **gradient**. The forward pass visits values in a topological order. The backward pass visits them in reverse order, passing rates back from each value to its inputs. A **consumer** of a value is an operation that uses it. Each consumer sends a **contribution**, a term to add to that value's accumulated rate. A wrong backward order can use an incomplete rate even in a chain. Shared values also require summing every consumer's contribution.

**By hand, every step.** Take `y = 2x`, then `z = 3y`, with x = 4. The dependency graph is `x→y→z`.

1. Forward: `y = 2 × 4 = 8`, then `z = 3 × 8 = 24`.
2. A change h in x changes y by 2h and z by `3 × 2h = 6h`. The output's rate with respect to x is therefore 6. No calculus rule is needed for this linear example.
3. Write `g_x`, `g_y`, `g_z` for the accumulated rates of z with respect to each value. Start `g_z = 1`: a unit change in z is a unit change in the output. Start `g_y = g_x = 0` because no contribution has arrived yet.
4. Correct order, z then y: z sends `3 × g_z = 3` to y; y then sends `2 × g_y = 6` to x. The result agrees with step 2.
5. Wrong order, y then z, starting fresh: y sends `2 × 0 = 0` to x; z then sends 3 to y. If each operation is processed only once, x is left at 0. Neither x nor y has more than one consumer.

**In Python, line by line.** Predict the two final rates before running. The two orders use the same local multipliers; only scheduling changes.

<!-- run:020-26 -->
```python
x = 4
y = 2 * x
z = 3 * y
print("forward x, y, z:", x, y, z)

def backward(order):
    g = {"x": 0, "y": 0, "z": 1}
    for node in order:
        if node == "z":
            g["y"] += 3 * g["z"]
        elif node == "y":
            g["x"] += 2 * g["y"]
        print("  after", node, g)
    return g["x"]

print("wrong order y, z:")
print("rate at x:", backward(["y", "z"]))
print("correct order z, y:")
print("rate at x:", backward(["z", "y"]))
print("direct change for a unit step in x:", 3 * (2 * (x + 1)) - z)
```
<!-- out:020-26 -->
```text
forward x, y, z: 4 8 24
wrong order y, z:
  after y {'x': 0, 'y': 0, 'z': 1}
  after z {'x': 0, 'y': 3, 'z': 1}
rate at x: 0
correct order z, y:
  after z {'x': 0, 'y': 3, 'z': 1}
  after y {'x': 6, 'y': 3, 'z': 1}
rate at x: 6
direct change for a unit step in x: 6
```

`x`, `y` and `z` hold the forward values. Each call to `backward` starts a fresh dictionary `g` of accumulated rates. The `for` loop follows the supplied order; `+=` adds the current operation's contribution to its input. The two calls show that using y before its contribution arrives loses the rate at x. The last line checks independently: increasing x from 4 to 5 increases z by 6.

[CS foundations 1](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md), item 23, states the additional rule for shared values: "A shared value must not be finalized after only one consumer contributes." Its `topo` function in [code/cs/cs1.py](../../../code/cs/cs1.py) (line 92) implements the in-degree procedure and raises `ValueError('directed cycle')` when the output is shorter than the graph. The ordering rule and the formulas for the contributions are separate responsibilities.

## Count operations before predicting elapsed time

Let n≥0 be the number of items. A loop visiting each once performs n visits. A nested loop visiting every ordered pair including equal indices performs n² pair visits. A loop visiting only distinct unordered pairs performs `n(n−1)/2`. These counts follow from the counting lesson, not from stopwatch measurements.

If an algorithm repeatedly halves a positive integer problem size until one remains, exact powers n=2^k require k halvings. Thus k=log₂ n. For arbitrary n, rounding conventions affect the exact count but retain logarithmic growth. This assumes each halving discards half of the relevant work; merely dividing a variable does not make an unrelated algorithm fast.

Generating every subset of n items visits 2^n subsets. If it also prints every member of every subset, output work can be larger; each item occurs in 2^(n−1) subsets for n≥1, giving `n2^(n−1)` total printed memberships. Always say which operation is counted.

### Step by step: counting what a loop does

This part slows down four ideas: (1) what "count operations" means, (2) one loop, all ordered pairs, all unordered pairs, (3) halving and the logarithm, (4) all subsets.

#### Idea 1: choose the operation, then count it

**Say it aloud.** "The loop performs n visits." "The nested loop performs n squared pair visits." Always name the thing counted: visits, comparisons, multiplications, entries stored. Do NOT say "the loop takes n" with no noun.

**How to think about it.**

1. *What kind of object is a count?* A function of the input size: to each natural number n it gives a natural number T(n), the number of times the chosen operation is carried out.
2. *What is n?* The **input size**: here, the number of items. It must be said what n measures (items, vertices, tokens, bits).
3. *Why count and not time?* A count depends only on the algorithm and the input. A time also depends on the machine, the language, and what else the computer is doing. The count can be derived on paper and is the same everywhere.
4. *What is it NOT saying?* Nothing about seconds. Two operations with the same count can differ in time by a large factor.
5. *Boundary.* n = 0 is allowed: a loop over no items performs zero visits.

#### Idea 2: n, n squared, and n(n − 1)/2

**Say it aloud.** `n²`: "n squared", the number of ordered pairs (i, j) with both indices from 0 to n − 1, equal indices included. `n(n−1)/2`: "n times the quantity n minus one, all divided by two", the number of unordered pairs of different items. `Σ_{i=0}^{n−1} (n−1−i)`: "the sum, for i from zero to n minus one, of n minus one minus i."

**How to think about it.**

1. *One loop.* The body runs once per item: n visits.
2. *A loop inside a loop, both over all n items.* For each of the n values of the outer index the inner body runs n times. Multiplication rule: `n × n = n²`. The pairs are ordered ((0,1) and (1,0) are both visited) and include equal indices ((0,0), (1,1), ...).
3. *An inner loop that starts after the outer index.* For outer index i the inner index runs over i + 1, ..., n − 1. That is `n − 1 − i` values, a number that depends on i. The branch counts are unequal, so they are added (lesson 019): `(n−1) + (n−2) + ... + 1 + 0`.
4. *Two routes to the same total.* By lesson 019 the pairs (i, j) with i < j are the 2-element subsets of the n indices: `C(n,2)`. By lesson 015 the sum `0 + 1 + ... + (n−1)` is `(n−1)n/2`. Both are `n(n−1)/2`.
5. *How are the three related?* `n² = n + 2 × n(n−1)/2`: the n pairs with equal indices, plus every unordered pair in both of its orders.

**By hand, every step.** n = 4.

1. One loop: 4 visits. (One per item.)
2. All ordered pairs: `4 × 4 = 16`. (Multiplication rule.)
3. Pairs with i < j, by rows. i = 0: j is 1, 2, 3: 3 pairs. i = 1: j is 2, 3: 2 pairs. i = 2: j is 3: 1 pair. i = 3: no j: 0 pairs.
4. Sum: `3 + 2 = 5`, `5 + 1 = 6`, `6 + 0 = 6`. (Addition rule for unequal branches.)
5. Formula: `4 × 3/2 = 12/2 = 6`. Equal.
6. Check the relation of point 5: `4 + 2 × 6 = 4 + 12 = 16 = 4²`.

**In Python, line by line.**

<!-- run:020-09 -->
```python
def counts(n):
    single = 0
    for i in range(n):
        single += 1
    ordered = 0
    for i in range(n):
        for j in range(n):
            ordered += 1
    unordered = 0
    for i in range(n):
        for j in range(i + 1, n):
            unordered += 1
    return single, ordered, unordered

print("  n  single  ordered  unordered  n(n-1)/2")
for n in [0, 1, 2, 3, 4, 8, 16]:
    single, ordered, unordered = counts(n)
    print(f"{n:3d} {single:7d} {ordered:8d} {unordered:10d} {n * (n - 1) // 2:9d}")

n = 4
for i in range(n):
    print("i =", i, "| inner j values", list(range(i + 1, n)), "| count", len(range(i + 1, n)))
```
<!-- out:020-09 -->
```text
  n  single  ordered  unordered  n(n-1)/2
  0       0        0          0         0
  1       1        1          0         0
  2       2        4          1         1
  3       3        9          3         3
  4       4       16          6         6
  8       8       64         28        28
 16      16      256        120       120
i = 0 | inner j values [1, 2, 3] | count 3
i = 1 | inner j values [2, 3] | count 2
i = 2 | inner j values [3] | count 1
i = 3 | inner j values [] | count 0
```

- `def counts(n):` defines a function that runs three small programs and counts how often each innermost line runs.
- `single += 1` adds one to the counter. It runs once per value of i, n times.
- In the second program the line `ordered += 1` sits inside two loops. For each i the inner loop runs through all n values of j.
- In the third, `range(i + 1, n)` starts at i + 1, so j is always larger than i. When i is n − 1 the range is empty and the body does not run.
- `return single, ordered, unordered` gives back the three counters as a tuple, and the line `single, ordered, unordered = counts(n)` unpacks them into three names.
- `f"{n:3d} ..."` is a formatted text: `{n:3d}` inserts the integer n padded to a width of 3 characters, so that the columns line up.
- The rows n = 0 and n = 1 show that there is no unordered pair with fewer than two items. Each time n doubles (4, 8, 16) the "ordered" column is multiplied by exactly 4 and the "single" column by 2.
- The last loop prints the inner ranges for n = 4: 3, 2, 1 and 0 values, as in the hand calculation.

**Common mistake.** Writing `range(i, n)` when "each distinct pair once" is meant.

<!-- run:020-10 -->
```python
n = 4
wrong = [(i, j) for i in range(n) for j in range(i, n)]
right = [(i, j) for i in range(n) for j in range(i + 1, n)]
print("range(i, n):    ", len(wrong), "pairs, including", [p for p in wrong if p[0] == p[1]])
print("range(i + 1, n):", len(right), "pairs")
print("formulas: n(n+1)/2 =", n * (n + 1) // 2, "and n(n-1)/2 =", n * (n - 1) // 2)
```
<!-- out:020-10 -->
```text
range(i, n):     10 pairs, including [(0, 0), (1, 1), (2, 2), (3, 3)]
range(i + 1, n): 6 pairs
formulas: n(n+1)/2 = 10 and n(n-1)/2 = 6
```

The wrong version visits 10 pairs for n = 4 and the right one 6. The 4 extra pairs compare an item with itself. In a program that looks for duplicates this reports every item as a duplicate of itself. Notice it by listing the pairs for a small n, or by checking the count against `n(n−1)/2`. Which range is correct depends on the task: the causal mask of a Transformer deliberately keeps the pairs with i = j, and its count is `n(n+1)/2`.

#### Idea 3: halving until one remains

**Say it aloud.** `k = log₂ n`: "k equals log base two of n." By meaning, for n a power of two: "the number of times n must be halved to reach one" or, the other way round, "the exponent k for which two to the k equals n" (lesson 014).

**How to think about it.**

1. *What kind of object?* The count of halvings is a natural number. `log₂ n` is a real number that is whole only when n is a power of two.
2. *Why a logarithm?* Halving k times divides by `2^k`. Reaching 1 from `n = 2^k` takes exactly k halvings, and `k = log₂ n` is the definition of the logarithm.
3. *What if n is not a power of two?* The halves are no longer whole, and a rounding rule must be chosen. With integer division (`n // 2`, rounding down) the count is the largest k with `2^k ≤ n`, written `⌊log₂ n⌋`, "the floor of log two of n": the logarithm rounded down to a whole number.
4. *How slowly does it grow?* Doubling n adds one halving. A thousand items need about 10, a million about 20, a billion about 30.
5. *What is it NOT saying?* That any program containing a division by two is fast. The count is small only when each halving really discards half of the remaining work.

**By hand, every step.** n = 16, then n = 10 with rounding down.

1. `16 // 2 = 8`. One halving.
2. `8 // 2 = 4`. Two.
3. `4 // 2 = 2`. Three.
4. `2 // 2 = 1`. Four. Stop: one remains.
5. `2⁴ = 16`, so `log₂ 16 = 4`. The count equals the logarithm.
6. Now n = 10. `10 // 2 = 5`. One halving.
7. `5 // 2 = 2`. Two. (5 divided by 2 is 2.5; integer division rounds down.)
8. `2 // 2 = 1`. Three. Stop.
9. Check: `2³ = 8 ≤ 10 < 16 = 2⁴`, so `log₂ 10` lies between 3 and 4 and its floor is 3. The count is 3.

**In Python, line by line.**

<!-- run:020-11 -->
```python
import math

def halvings(n):
    count = 0
    while n > 1:
        n = n // 2
        count += 1
    return count

for n in [1, 2, 3, 4, 8, 10, 16, 1000, 1024, 10**6, 10**9]:
    print("n =", n, "| halvings", halvings(n), "| log2(n) =", round(math.log2(n), 3),
          "| n.bit_length() - 1 =", n.bit_length() - 1)

n = 10
trace = [n]
while n > 1:
    n = n // 2
    trace.append(n)
print("trace for 10:", trace)
```
<!-- out:020-11 -->
```text
n = 1 | halvings 0 | log2(n) = 0.0 | n.bit_length() - 1 = 0
n = 2 | halvings 1 | log2(n) = 1.0 | n.bit_length() - 1 = 1
n = 3 | halvings 1 | log2(n) = 1.585 | n.bit_length() - 1 = 1
n = 4 | halvings 2 | log2(n) = 2.0 | n.bit_length() - 1 = 2
n = 8 | halvings 3 | log2(n) = 3.0 | n.bit_length() - 1 = 3
n = 10 | halvings 3 | log2(n) = 3.322 | n.bit_length() - 1 = 3
n = 16 | halvings 4 | log2(n) = 4.0 | n.bit_length() - 1 = 4
n = 1000 | halvings 9 | log2(n) = 9.966 | n.bit_length() - 1 = 9
n = 1024 | halvings 10 | log2(n) = 10.0 | n.bit_length() - 1 = 10
n = 1000000 | halvings 19 | log2(n) = 19.932 | n.bit_length() - 1 = 19
n = 1000000000 | halvings 29 | log2(n) = 29.897 | n.bit_length() - 1 = 29
trace for 10: [10, 5, 2, 1]
```

- `while n > 1:` repeats as long as more than one remains. For n = 1 the body never runs and the count is 0, which is `log₂ 1`.
- `n = n // 2` halves with rounding down and rebinds the name n. Inside the function this changes only the function's own n.
- `math.log2(n)` returns the base-two logarithm as a float. `round(..., 3)` rounds its value to three decimal places; printing the float can omit trailing zeros. For n = 2 the result prints as `1.0`; the format `f"{math.log2(2):.3f}"` would print `1.000`.
- For a positive integer `n ≥ 1`, `b = n.bit_length()` counts its binary digits. The smallest b-digit binary number is 1 followed by b − 1 zeros, worth `2^(b−1)`. The next digit length begins at `2^b`. So `2^(b−1) ≤ n < 2^b`. Taking the increasing base-two logarithm gives `b − 1 ≤ log₂ n < b`, hence `⌊log₂ n⌋ = b − 1`. This uses integers only and has no rounding error. The two integer columns agree in every row. At zero, `bit_length()` returns 0 but `log₂ 0` is undefined; for negative integers it counts the digits of the absolute value. Those inputs are outside this halving problem.
- Rows 1000 and 1024: the count jumps from 9 to 10 exactly at the power of two. A million needs 19 halvings and a billion 29: the "about 20" and "about 30" of the list above, rounded down.
- The trace shows the values 10, 5, 2, 1 of the hand calculation.

#### Idea 4: all subsets, and all members of all subsets

**Say it aloud.** `2^n`: "two to the n", the number of subsets of n items. `n·2^(n−1)`: "n times two raised to the quantity n minus one", the total number of members written when every subset is printed in full.

**How to think about it.**

1. *Why `2^n`?* Each item is in or out: 2 choices, n times (lesson 019).
2. *Why `n·2^(n−1)` memberships?* Fix one item. The subsets that contain it are fixed by the in-or-out choices of the other n − 1 items: `2^(n−1)` subsets. That holds for each of the n items. Lesson 019, problem 7 of its added practice, proves the same number as `Σ k·C(n,k)`.
3. *Two different operations, two different counts.* "Visit each subset" costs `2^n` visits. "Print each member of each subset" costs `n·2^(n−1)` prints. The second is `n/2` times the first. The text's instruction "always say which operation is counted" is about exactly this.
4. *How fast does it grow?* Adding one item doubles the number of subsets. No machine helps for long: 60 items give more than `10^18` subsets.

**By hand, every step.** n = 3, items a, b, c.

1. Subsets: {}, {a}, {b}, {c}, {a,b}, {a,c}, {b,c}, {a,b,c}. Count: 8. (Listing.)
2. `2³ = 8`. Equal.
3. Members written: `0 + 1 + 1 + 1 + 2 + 2 + 2 + 3`. Partial sums: 0, 1, 2, 3, 5, 7, 9, 12. Total 12. (Adding the sizes.)
4. Formula: `3 × 2² = 3 × 4 = 12`. Equal.
5. Check by a different route: the letter a appears in {a}, {a,b}, {a,c}, {a,b,c}: 4 subsets, `2² = 4`. The same for b and for c: `3 × 4 = 12`.

**In Python, line by line.**

<!-- run:020-12 -->
```python
from itertools import combinations

for n in range(6):
    items = "abcde"[:n]
    subsets = [s for k in range(n + 1) for s in combinations(items, k)]
    memberships = sum(len(s) for s in subsets)
    formula = n * 2 ** (n - 1) if n >= 1 else 0
    print("n =", n, "| subsets", len(subsets), "| 2**n =", 2**n, "| memberships", memberships, "| n*2**(n-1) =", formula)

print(["".join(s) for k in range(4) for s in combinations("abc", k)])
```
<!-- out:020-12 -->
```text
n = 0 | subsets 1 | 2**n = 1 | memberships 0 | n*2**(n-1) = 0
n = 1 | subsets 2 | 2**n = 2 | memberships 1 | n*2**(n-1) = 1
n = 2 | subsets 4 | 2**n = 4 | memberships 4 | n*2**(n-1) = 4
n = 3 | subsets 8 | 2**n = 8 | memberships 12 | n*2**(n-1) = 12
n = 4 | subsets 16 | 2**n = 16 | memberships 32 | n*2**(n-1) = 32
n = 5 | subsets 32 | 2**n = 32 | memberships 80 | n*2**(n-1) = 80
['', 'a', 'b', 'c', 'ab', 'ac', 'bc', 'abc']
```

- `"abcde"[:n]` is the first n characters of the text: the n items. For n = 0 it is the empty text.
- `[s for k in range(n + 1) for s in combinations(items, k)]` lists the subsets of every size k from 0 to n, each as a tuple.
- `sum(len(s) for s in subsets)` adds up the sizes: the number of memberships.
- `n * 2 ** (n - 1) if n >= 1 else 0` is a **conditional expression**: it gives the formula's value when n ≥ 1 and 0 otherwise. The formula was derived for n ≥ 1; at n = 0 the single subset is empty and has no members.
- The last line prints the eight subsets of a, b, c as texts; the first is the empty text, for the empty subset.

**Picture.**

![Five growth curves on a logarithmic vertical axis: n, n squared and two to the n from 1 to 24; the unrounded log base two of n and n times the quantity n minus one, all divided by two, from 2 to 24 because their values at 1 are zero. Two to the n rises far above the others.](../../figures/020_growth_curves.png)

**Moving picture.** [Loop counts and growth](../../viz/pages/020_loop_counts_and_growth.html) At n = 4, dots count 4 single visits, 16 ordered pairs and 6 unordered pairs. Compare eventual bounds for 3n² + 2n + 7, the failure of n² = O(n), and the chain graph’s 16 matrix entries versus 10 list entries. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an input-size slider, a loop choice, a logarithmic-axis switch, sliders for C and n₀, and a switch to the impossible linear bound, 2 questions to answer before you look, and a Python program that prints the same numbers. Count the pairs with i < j for n = 4 and check 3 × 4² + 2 × 4 + 7 by hand first.

Look first at the red curve with diamond markers, `2^n`: on this axis it is a straight line that climbs through seven gridlines, and each gridline is ten times the one below. The horizontal axis is n, the number of items; the vertical axis shows the curve value on a logarithmic scale. The `log₂ n` curve is a comparison curve, not the exact integer-division count: that count is `⌊log₂ n⌋`. At n = 10 the curve is approximately 3.322 (three decimal places), while the loop performs 3 halvings. Each curve has its own marker and line style as well as its own colour: triangles pointing down for `log₂ n`, circles for n, triangles pointing up for `n(n−1)/2`, squares for `n²`, diamonds for `2^n`. Now compare `n²` and `n(n−1)/2`: their ratio is `n² / [n(n−1)/2] = 2n/(n−1)` for n ≥ 2. It is 4 at n = 2 and `48/23 ≈ 2.087` at n = 24 (rounded to three decimals), and approaches 2. Their vertical gap therefore narrows toward a constant distance; it is not constant yet. The two curves with value zero at n = 1 start at n = 2 because zero has no logarithm. Conclude two things. Curves that differ by a constant factor look parallel on this scale and belong to the same growth class. For the pair `n²` and `n(n−1)/2`, whose ratio stays between positive constants for n ≥ 2, that class is Θ(n²); the next section defines it. Other pairs can share a different class: n and 2n share Θ(n). For these plotted growth functions, curves from different Θ classes separate without limit; this is not a rule for arbitrary functions. For example, let f(n) = n, and let g(n) = n for even n and n² for odd n. Then g/f is 1 at every even n and n at every odd n. No fixed upper factor bounds this ratio, so the functions belong to different Θ classes, yet their curves meet at arbitrarily large even n. In the plotted examples, at n = 24, `n²` is 576 and `2^n` is 16,777,216.

**Why a researcher cares.** [Chapter 8](../../../tutorial/08_math_deep_dive.md) uses these counts for a particular Transformer layer. Fix one sequence of n tokens and a model width d: each position carries d numbers. A matrix is a rectangular table of numbers; its product forms sums of matching products. Count only dense matrix multiply-adds in one forward pass. The layer has four d-by-d attention projections, which transform each position's list of d numbers into another list of d numbers. Its feed-forward network applies two matrices at each position: first from d numbers to `d_ff` numbers, then back to d. Thus `d_ff`, read "d sub f f", is the hidden width.

**By hand, every step.** The architectural assumptions set the coefficient.

1. Each projection uses d multiply-adds for each of d outputs at each of n positions: `nd²`. Four give `4nd²`.
2. The feed-forward products cost `nd·d_ff` and `nd_ff·d`. Add them: `2nd·d_ff`.
3. If `d_ff = 4d`, this becomes `8nd²`. Add the projections: `4nd² + 8nd² = 12nd²`.
4. Across heads of total width d, the score product and the product that combines values each cost `n²d`, so their sum is `2n²d`.
5. For positive n and d, divide `2n²d > 12nd²` by `2nd`. The result is `n > 6d`. For n = 13 and d = 2, the two sides count 676 and 624 multiply-adds, consistent with `13 > 12`.
6. Change the hidden width to `d_ff = d`: projections plus feed-forward products now cost `4nd² + 2nd² = 6nd²`, and the crossover is `n > 3d`. The coefficient is not universal.

These counts exclude score scaling, masks, softmax, biases, activation functions and normalization; they are not counts of every operation in an arbitrary layer. [Chapter 25](../../../tutorial/25_efficient_attention_and_ssms.md) compares this matrix-product model with measured time. The pair count also explains the mask's storage: `make_causal_mask` in [code/transformer.py](../../../code/transformer.py) (line 254) builds a T by T table, T² entries, of which the T(T+1)/2 with j ≤ i are true. Doubling the context length quadruples that table. A researcher planning a longer context must redo this count before choosing hardware.

## Asymptotic bounds quantify eventual growth

For nonnegative functions T(n) and positive g(n) on sufficiently large integers, write **T(n)=O(g(n))** if there exist constants C>0 and n₀ such that for every integer n≥n₀, `T(n)≤C g(n)`. O is an eventual upper bound, not an equality of exact counts. Constants C and n₀ must be fixed independently of n.

For `T(n)=3n²+2n+7` and n≥1, use `n≤n²` and `1≤n²`, giving `T(n)≤12n²`. Thus T=O(n²). Also `T(n)≥3n²`, an eventual lower bound. Write **T(n)=Ω(g(n))** when `T(n)≥c g(n)` for fixed c>0 beyond some n₀. Write **T(n)=Θ(g(n))** when both bounds hold. Here T=Θ(n²).

An O bound need not be tight: 3n+2 is O(n²) as well as O(n), but it is Θ(n), not Θ(n²). To refute O(n) for n², suppose `n²≤Cn` for all n≥n₀. Dividing by positive n requires `n≤C`, contradicted by any integer n larger than both C and n₀. This is a quantifier argument: one fixed C cannot cover every large n.

The input case also matters. Searching an unsorted list may find a match immediately, a best-case constant number of comparisons, but may inspect all n entries in the worst case. An average-case statement requires a distribution of inputs. O notation by itself does not specify best, worst, or average case.

### Step by step: O, Ω and Θ, one quantifier at a time

This part slows down six ideas: (1) the definition of O and its quantifiers, (2) a proof of an upper bound, (3) Ω and Θ, (4) a bound that is true and not tight, (5) a proof that a bound does not hold, (6) which input the count is about.

#### Idea 1: the definition of O

**Say it aloud.** `T(n) = O(g(n))`: "T of n is big O of g of n" or "T is order g". By meaning: "from some point on, T of n is at most a fixed multiple of g of n." Do NOT read the `=` as "equals": nothing is equal to anything here. It is a fixed way of writing "T belongs to the class of functions bounded by a multiple of g". It cannot be turned round: nobody writes `O(n²) = T(n)`.

In symbols, with the quantifiers of lesson 009: there exist `C > 0` and `n₀` such that for every integer `n ≥ n₀`, `T(n) ≤ C·g(n)`. Say: "there exist a positive constant C and a threshold n nought, such that for every n from n nought on, T of n is at most C times g of n."

**How to think about it.**

1. *What kind of object is the statement?* A claim about two functions, T and g, on the natural numbers. It is true or false. It is not a number and not a running time.
2. *What is chosen, and in what order?* First C and `n₀` are chosen, once. Then the inequality must hold for every `n ≥ n₀` with those same two numbers. C may not be changed when n changes. "There exist ... such that for every ..." has a different meaning from "for every ... there exist ...".
3. *What does C allow?* Ignoring constant factors: 3n² and 300n² are both O(n²).
4. *What does `n₀` allow?* Ignoring small inputs: the inequality may fail for finitely many n.
5. *What is it NOT saying?* It is an upper bound only. It does not say that T is close to g, that T ever reaches C·g, or anything about the best, worst or average input (Idea 6).
6. *How is it proved?* By naming one C and one `n₀` and showing the inequality for all `n ≥ n₀`. The pair is called a **witness**. Many witnesses work; one is enough.
7. *How is it refuted?* By showing that every pair (C, `n₀`) fails: for each pair there is some `n ≥ n₀` that breaks the inequality (Idea 5).

#### Idea 2: proving an upper bound

**Say it aloud.** `3n² + 2n + 7 ≤ 12n²` for `n ≥ 1`: "three n squared plus two n plus seven is at most twelve n squared, for n at least one."

**How to think about it.** The term with the highest power, `3n²`, decides the growth. Each lower term is replaced by a multiple of `n²` that is at least as large, which is allowed once `n ≥ 1`. Then the coefficients are added. For a nonzero polynomial P of degree d with nonnegative coefficients, the method proves `P(n) = O(n^d)`: for `n ≥ 1`, each `n^i ≤ n^d` when `0 ≤ i ≤ d`. Multiply by its nonnegative coefficient and add. Choose C as the sum of the coefficients, which is positive because the leading coefficient is positive, and `n₀ = 1`. The zero polynomial needs a separate choice: `0 ≤ 1·n^d` for any nonnegative integer d and n ≥ 1, so C = 1 works; the zero coefficient sum would not be an allowed C.

**By hand, every step.** Show `T(n) = 3n² + 2n + 7 ≤ 12n²` for every integer `n ≥ 1`.

1. Assume `n ≥ 1`. (The range for which the bound is claimed.)
2. Multiply both sides of `n ≥ 1` by n, which is positive: `n² ≥ n`. (Multiplying an inequality by a positive number keeps its direction, lesson 007.)
3. So `n ≤ n²`. (Step 2, read from right to left.)
4. Multiply by 2: `2n ≤ 2n²`. (Positive factor.)
5. From `n ≥ 1` and step 2: `n² ≥ n ≥ 1`, so `1 ≤ n²`. (Chaining two inequalities.)
6. Multiply by 7: `7 ≤ 7n²`. (Positive factor.)
7. Add the true statement `3n² ≤ 3n²` to the inequalities of steps 4 and 6: `3n² + 2n + 7 ≤ 3n² + 2n² + 7n²`. (Adding inequalities that point the same way.)
8. Collect: `3n² + 2n² + 7n² = (3 + 2 + 7)n² = 12n²`. (Distributive law.)
9. So `T(n) ≤ 12n²` for every `n ≥ 1`. The witness is `C = 12`, `n₀ = 1`. Therefore `T(n) = O(n²)`.
10. Check with numbers: `T(1) = 3 + 2 + 7 = 12` and `12 × 1² = 12`: equality, the bound is met exactly. `T(2) = 12 + 4 + 7 = 23` and `12 × 4 = 48`. `T(10) = 300 + 20 + 7 = 327` and `12 × 100 = 1200`.

A second witness, to show that witnesses are not unique: `C = 4`, `n₀ = 4`. `T(n) ≤ 4n²` means `2n + 7 ≤ n²`. At n = 3: `13 ≤ 9` is false. At n = 4: `15 ≤ 16` is true. For n ≥ 4: `n² = n × n ≥ 4n = 2n + 2n ≥ 2n + 8 > 2n + 7`. A smaller C needed a larger `n₀`.

#### Idea 3: Ω and Θ

**Say it aloud.** `T(n) = Ω(g(n))`: "T of n is big omega of g of n". By meaning: "from some point on, T is at least a fixed positive multiple of g": an eventual lower bound. `T(n) = Θ(g(n))`: "T of n is theta of g of n". By meaning: "T is bounded above and below by fixed positive multiples of g": T grows at the same rate as g, up to constant factors.

**How to think about it.**

1. *Ω is O with the inequality turned round.* There exist `c > 0` and `n₀` such that for every `n ≥ n₀`, `T(n) ≥ c·g(n)`. The constant c must be positive; with c = 0 the statement would say nothing.
2. *Θ is both at once.* `c·g(n) ≤ T(n) ≤ C·g(n)` for all `n ≥ n₀`. T is trapped in a band around g. If the lower bound holds from `n₁` and the upper bound from `n₂`, choose `n₀ = max(n₁, n₂)`. Every n ≥ n₀ is above both thresholds, so both inequalities hold there. For example, the lower bound `3n²` holds from 1 and the upper bound `4n²` from 4; both hold from `max(1, 4) = 4`.
3. *Which one is meant in speech?* People often say "O" when they mean Θ. In writing, use Θ when both bounds are known and O when only the upper bound is.

**By hand, every step.** Show `T(n) = 3n² + 2n + 7 ≥ 3n²` for `n ≥ 1`, and conclude Θ.

1. For `n ≥ 1`: `2n ≥ 2 > 0` and `7 > 0`, so `2n + 7 > 0`. (Sum of positive numbers.)
2. Add `3n²` to both sides of `2n + 7 ≥ 0`: `3n² + 2n + 7 ≥ 3n²`. (Adding the same number to both sides.)
3. So `T(n) ≥ 3n²` for every `n ≥ 1`: `T(n) = Ω(n²)` with witness `c = 3`, `n₀ = 1`.
4. With Idea 2: `3n² ≤ T(n) ≤ 12n²` for every `n ≥ 1`. Therefore `T(n) = Θ(n²)`.
5. Check with numbers at n = 10: `300 ≤ 327 ≤ 1200`.

**Picture.**

![Left: the curve of T of n equals three n squared plus two n plus seven for n from 1 to 10, lying inside a shaded band between three n squared and twelve n squared. Right: the parabola n squared and the straight line twenty n, crossing at n equals twenty.](../../figures/020_big_o_bounds.png)

Look first at the left panel: the black line with circles is T(n). The dotted blue line with upward triangles is the lower bound `3n²`, the dashed red line with downward triangles is the upper bound `12n²`, and the shaded band is everything between them. The horizontal axis is n and the vertical axis is the operation count. T stays inside the band for every n shown; the arrow marks n = 1, where T touches the upper bound. That picture is Θ(n²). Then look at the right panel: the black curve is `n²` and the dashed red line is `C·n` with C = 20. They meet at n = 20, marked with a circle, and to the right of it the curve is above the line for good. Conclude that a straight line through the origin, however steep, cannot stay above the parabola: `n²` is not O(n).

**In Python, line by line.**

<!-- run:020-13 -->
```python
from fractions import Fraction

def T(n):
    return 3 * n * n + 2 * n + 7

print("  n   3n^2   T(n)  12n^2   T(n)/n^2")
for n in [1, 2, 3, 4, 10, 100, 1000]:
    ratio = Fraction(T(n), n * n)
    print(f"{n:5d} {3 * n * n:8d} {T(n):8d} {12 * n * n:8d}   {float(ratio):.6f}")

print("3n^2 <= T(n) <= 12n^2 for n = 1..10000:", all(3 * n * n <= T(n) <= 12 * n * n for n in range(1, 10001)))
print("T(n) <= 4n^2 fails for n in:", [n for n in range(1, 50) if T(n) > 4 * n * n])
print("T(n) <= 3n^2 fails for how many n in 1..10000:", sum(1 for n in range(1, 10001) if T(n) > 3 * n * n))
```
<!-- out:020-13 -->
```text
  n   3n^2   T(n)  12n^2   T(n)/n^2
    1        3       12       12   12.000000
    2       12       23       48   5.750000
    3       27       40      108   4.444444
    4       48       63      192   3.937500
   10      300      327     1200   3.270000
  100    30000    30207   120000   3.020700
 1000  3000000  3002007 12000000   3.002007
3n^2 <= T(n) <= 12n^2 for n = 1..10000: True
T(n) <= 4n^2 fails for n in: [1, 2, 3]
T(n) <= 3n^2 fails for how many n in 1..10000: 10000
```

- `def T(n): return 3 * n * n + 2 * n + 7` is the count as a Python function. `n * n` is n squared.
- `Fraction(T(n), n * n)` is the exact ratio `T(n)/n²`; `float(...)` converts it for display and `:.6f` shows six decimals. The ratio starts at 12 and falls towards 3. It never goes below 3 and never above 12: the two constants of the band.
- `all(... for n in range(1, 10001))` tests the two inequalities for ten thousand values of n. It prints `True`. This is evidence that the algebra has no slip. It is not the proof: the proof covers every `n ≥ 1`, the test only those tried.
- The next line lists failures of the second witness's inequality among n = 1 through 49: n = 1, 2, 3. The algebra in Idea 2, not this finite search, proves that `C = 4` works with `n₀ = 4` for every n ≥ 4.
- The last line tries `C = 3` as an upper bound: it fails for all ten thousand values, because T(n) is always larger than `3n²`. The upper constant must be larger than 3.

#### Idea 4: a true bound need not be tight

**Say it aloud.** "3n + 2 is O of n squared, and it is also O of n, and it is theta of n, and it is not theta of n squared."

**How to think about it.** O is "at most". A person at most 2 metres tall is also at most 10 metres tall; the second statement is true and less informative. A bound is **tight** when the matching lower bound also holds, that is, when it is a Θ. To claim Θ(n²) for 3n + 2 one would need `3n + 2 ≥ c·n²` for all large n with some fixed c > 0, and that fails for the same reason as in Idea 5.

**By hand, every step.**

1. `3n + 2 ≤ 3n + 2n = 5n` for `n ≥ 1`. (Because `2 ≤ 2n` when `n ≥ 1`.) So O(n), witness `C = 5`, `n₀ = 1`.
2. `5n ≤ 5n²` for `n ≥ 1`. (Because `n ≤ n²`.) So `3n + 2 ≤ 5n²`: O(n²) with the same witness. True, and loose.
3. `3n + 2 ≥ 3n` for every `n ≥ 0`. So Ω(n), witness `c = 3`. With step 1: Θ(n).
4. Check with numbers at n = 100: `3n + 2 = 302`; `5n = 500`; `5n² = 50,000`. The O(n²) bound is true and overshoots by a factor of more than 100, and the factor keeps growing with n.

#### Idea 5: proving that a bound does not hold

**Say it aloud.** "n squared is not O of n." By meaning: "no fixed multiple of n stays above n squared for all large n."

**How to think about it.**

1. *What must be shown?* The negation of "there exist C and `n₀` such that for all `n ≥ n₀` ...". By the rules of lesson 009 the negation is: "for every C and every `n₀` there exists an `n ≥ n₀` with `n² > C·n`."
2. *What proof method?* Contradiction: suppose a witness (C, `n₀`) existed, and produce an n that breaks it.
3. *Which n?* One that is larger than C and at least `n₀`. Such an integer exists because the integers have no largest element.
4. *What is the common wrong attempt?* Showing that one particular C fails ("C = 10 does not work"). That refutes one witness, not all of them.

The proof, restated slowly.

- **To show.** There are no `C > 0` and `n₀` with `n² ≤ C·n` for every integer `n ≥ n₀`.
- **Assume the opposite.** Such C and `n₀` exist. Fix them.
- **Step 1.** Take any integer n with `n ≥ n₀` and `n ≥ 1`. By the assumption `n² ≤ C·n`.
- **Step 2.** Divide both sides by n. This is allowed and keeps the direction because n is positive. Result: `n ≤ C`.
- **Step 3.** So every integer `n ≥ max(n₀, 1)` is at most C.
- **Step 4.** Choose an integer N that is larger than C and at least `max(n₀, 1)`; for example the first integer above `max(C, n₀, 1)`. It exists.
- **Step 5.** By step 3, `N ≤ C`. By the choice of N, `N > C`. Contradiction.
- **Conclusion.** No witness exists. `n²` is not O(n).

**By hand, every step.** Try a concrete would-be witness, `C = 1000`, `n₀ = 1`.

1. Claim to test: `n² ≤ 1000n` for all `n ≥ 1`.
2. At n = 10: `100 ≤ 10,000`. True.
3. At n = 1000: `1,000,000 ≤ 1,000,000`. True, with equality.
4. At n = 1001: `1001² = 1,002,001` and `1000 × 1001 = 1,001,000`. Is `1,002,001 ≤ 1,001,000`? No.
5. The witness fails at `n = C + 1`, as the proof says it must. A larger C only moves the failure further out.

**In Python, line by line.**

<!-- run:020-14 -->
```python
for C in [10, 1000, 10**6, 10**12]:
    n = C + 1
    print("C =", C, "| first failing n:", n, "| n*n =", n * n, "> C*n =", C * n, "|", n * n > C * n)

C = 1000
checked = all(n * n <= C * n for n in range(1, 1001))
print("n*n <= 1000*n for every n from 1 to 1000:", checked)
print("and at n = 1001:", 1001 * 1001 <= C * 1001)
```
<!-- out:020-14 -->
```text
C = 10 | first failing n: 11 | n*n = 121 > C*n = 110 | True
C = 1000 | first failing n: 1001 | n*n = 1002001 > C*n = 1001000 | True
C = 1000000 | first failing n: 1000001 | n*n = 1000002000001 > C*n = 1000001000000 | True
C = 1000000000000 | first failing n: 1000000000001 | n*n = 1000000000002000000000001 > C*n = 1000000000001000000000000 | True
n*n <= 1000*n for every n from 1 to 1000: True
and at n = 1001: False
```

- The loop takes four values of C, each much larger than the last, and tests `n = C + 1`. In every row the inequality `n² > C·n` is true: the would-be bound is broken. Python integers are exact at any size, so the row for `C = 10¹²` is not affected by rounding.
- The second part is the trap: a test over n = 1 to 1000 says `True`, and the very next value of n says `False`.

**Common mistake.** Treating a table of checked values as a proof of an O bound. The snippet's second part shows a false claim (`n² = O(n)` with C = 1000) passing a thousand checks. An O statement says "for every n beyond `n₀`"; no finite table covers that. Notice the mistake when the "proof" is a list of test values or a plot. The repair is algebra for the universal part (as in Idea 2), with the table as a check against slips. The opposite error is also common: reading "O(n)" as "exactly n operations". `5n + 9` is O(n) and is never equal to n.

#### Idea 6: best case, worst case, average case

**Say it aloud.** "The worst-case number of comparisons is n." "The best-case number of comparisons is one." Name the case and the operation, then give the bound: "worst-case comparisons are theta of n."

**How to think about it.**

1. *Why is a case needed?* For one input size n there are many inputs, and the count can differ between them. T(n) is a function of n only after a rule picks one number per n: the largest count over all inputs of size n (**worst case**), the smallest (**best case**), or the mean over a stated distribution of inputs (**average case**).
2. *O, Ω and Θ are separate from the case.* They describe how a function grows; the case says which function. "Worst case" is not a synonym for O. The best case of a search can have a Θ bound; the worst case can be given an Ω bound.
3. *What does an average need?* A **distribution**: a rule that says how likely each input is. Without it "on average" has no meaning. Lesson 051 onward makes this precise; here the distribution is "the target is equally likely to be at each of the n positions".

**By hand, every step.** Search for a target in an unsorted list of n = 8 different items by comparing from the front.

1. Target at position 1: 1 comparison. Best case: 1.
2. Target at position 8: 8 comparisons. Target absent: 8 comparisons, all failing. Worst case: 8 = n.
3. Average, target equally likely at each position: positions 1, ..., 8 cost 1, ..., 8 comparisons.
4. Sum `1 + 2 + ... + 8 = 8 × 9/2 = 36`. (Arithmetic sum, lesson 015.)
5. Mean `= 36/8 = 4.5`. In general `(n+1)/2`.
6. Check the general formula at n = 8: `(8 + 1)/2 = 4.5`. Equal.

**In Python, line by line.**

<!-- run:020-15 -->
```python
from fractions import Fraction

def comparisons_to_find(items, target):
    count = 0
    for x in items:
        count += 1
        if x == target:
            return count
    return count

items = [40, 10, 70, 20, 80, 30, 60, 50]
n = len(items)
costs = [comparisons_to_find(items, t) for t in items]
print("cost for each present target:", costs)
print("best case:", min(costs), "| worst case, present:", max(costs), "| absent target:", comparisons_to_find(items, 99))
average = Fraction(sum(costs), n)
print("average over the", n, "positions:", average, "=", float(average), "| (n + 1)/2 =", Fraction(n + 1, 2))
```
<!-- out:020-15 -->
```text
cost for each present target: [1, 2, 3, 4, 5, 6, 7, 8]
best case: 1 | worst case, present: 8 | absent target: 8
average over the 8 positions: 9/2 = 4.5 | (n + 1)/2 = 9/2
```

- `comparisons_to_find` walks through the list. `count += 1` counts one comparison, and `if x == target: return count` stops at the first match and gives back the count so far. If the loop ends without a match, the last line returns the full count.
- `costs` holds the count for each of the 8 items as target, in list order: 1 for the first item up to 8 for the last.
- `min(costs)` and `max(costs)` are the best and worst cases among present targets; the absent target 99 also costs 8.
- `Fraction(sum(costs), n)` is the exact mean, `36/8`, which Python reduces to `9/2`.
- The same program and the same n give three different counts: 1, 4.5 and 8. Which one a sentence about "the cost" refers to must be said.

**Why a researcher cares.** Papers state costs in this notation, and reading it loosely leads to wrong plans. [CS foundations 1](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md), item 4, puts the central warning in one line: "Big O is an eventual upper bound, not a synonym for worst case." The Transformer paper's own Table 1 gives self-attention a per-layer complexity of O(n²·d) and a recurrent layer O(n·d²), and the paper notes that self-attention is the cheaper of the two when n is smaller than d: the notation alone does not say which is faster for the sizes in use; the constants and the actual n and d decide. [Chapter 25](../../../tutorial/25_efficient_attention_and_ssms.md) shows the other gap, between a count and a stopwatch: memory fitted as `T^1.93` and time as worse than quadratic on that CPU, where the operation count says exactly 2. A measured exponent is an observation under recorded conditions; a Θ bound is a theorem about a count. Neither replaces the other.

## Memory and representation also have growth

An n×n **adjacency matrix** reserves one entry for every ordered vertex pair, n² entries, recording whether each edge exists. An **adjacency list** stores neighbors per vertex, using Θ(n+m) entries for n vertices and m edges under a conventional representation. An undirected edge appears in two neighbor lists, changing a factor of two but not the order. These are representation counts, not exact bytes in a particular Python runtime.

A sparse graph has relatively few of the possible edges; a dense graph has many. A matrix may make edge lookup convenient while lists avoid reserving entries for absent edges. Later data structures and tensor lessons will connect these counts to actual layouts, access costs, and memory measurements.

Measured time also includes constants, interpreter overhead, hardware, caches, and input behavior. An algorithm with better eventual growth can be slower on small inputs. A mathematical operation-count model supports a conditional resource estimate; benchmarking tests an implementation under recorded conditions.

### Step by step: two ways to store a graph, counted

This part slows down three ideas: (1) the adjacency matrix and its n² entries, (2) the adjacency list and its n + 2m entries for an undirected graph (n + m for a directed graph), (3) what these counts do and do not say about bytes and seconds.

#### Idea 1: the adjacency matrix

**Say it aloud.** "An n by n adjacency matrix: the entry in row i, column j is one if there is an edge from vertex i to vertex j, and zero if not." `A[i][j]`: "A sub i j" or "A at row i, column j".

**How to think about it.**

1. *What kind of object?* A square table of numbers with one row and one column per vertex. (Lesson 023 studies matrices as objects; here a matrix is only a table.)
2. *How many entries?* One for every ordered pair (row vertex, column vertex), equal vertices included: `n × n = n²`, whether the edges exist or not.
3. *What does an undirected edge do?* It sets two entries, `A[i][j]` and `A[j][i]`. So the table is **symmetric**: it is unchanged when rows and columns are swapped. The number of ones is `2m`, where m is the number of edges.
4. *What is on the diagonal?* The entries `A[i][i]`. In a simple graph they are all 0: no self-loops.
5. *What does a row tell?* Row i lists the neighbours of vertex i, and the sum of row i is the degree of vertex i.
6. *What is it good for?* The question "is there an edge between i and j?" is answered by reading one entry.

**By hand, every step.** The chain A–B–C–D with the vertices in the order A, B, C, D.

1. Entries reserved: `4 × 4 = 16`.
2. Edge {A,B}: set row A, column B and row B, column A to 1.
3. Edge {B,C}: set row B, column C and row C, column B to 1.
4. Edge {C,D}: set row C, column D and row D, column C to 1.
5. The table, rows from A to D: `0 1 0 0` / `1 0 1 0` / `0 1 0 1` / `0 0 1 0`.
6. Ones: `2 × 3 = 6`. Zeros: `16 − 6 = 10`.
7. Row sums: 1, 2, 2, 1. These are the degrees found in the first part of this lesson.
8. Check: the total of all entries is `1 + 2 + 2 + 1 = 6 = 2m`. That is the degree-sum theorem, read off the table.

#### Idea 2: the adjacency list

**Say it aloud.** "An adjacency list stores, for each vertex, the list of its neighbours." `Θ(n + m)`: "theta of n plus m": "a number of entries that grows in proportion to the number of vertices plus the number of edges."

**How to think about it.**

1. *What kind of object?* A table with one row per vertex; row v holds the neighbours of v and nothing else.
2. *How many entries?* n rows, one per vertex, also for vertices with no neighbour. Plus one entry for each neighbour of each vertex, which is the degree sum, `2m` for an undirected graph. Total `n + 2m`. For a directed graph store each arrow only in its starting vertex's list: the outgoing degrees add to m, so the total is `n + m`.
3. *Why is that Θ(n + m)?* `n + m ≤ n + 2m ≤ 2(n + m)`. So `n + 2m` lies between 1 times and 2 times `n + m`: the constants are c = 1 and C = 2. This is a Θ statement with two size parameters, n and m, in place of one.
4. *What is it good for?* "Visit all neighbours of v" costs `degree(v)` steps instead of n. Nothing is stored for the pairs that are not edges.
5. *What does it cost?* "Is there an edge between i and j?" now means searching the list of i: up to `degree(i)` comparisons.

**By hand, every step.** Compare the two for the chain, then for a larger sparse graph.

1. Chain: n = 4, m = 3. Lists: A: [B]; B: [A, C]; C: [B, D]; D: [C].
2. Entries in the lists: `1 + 2 + 2 + 1 = 6 = 2m`. With the 4 rows: `4 + 6 = 10`.
3. Matrix: 16 entries. For this tiny graph the two are close.
4. Now n = 1000 vertices and m = 3000 edges. Matrix: `1000² = 1,000,000` entries.
5. Lists: `1000 + 2 × 3000 = 1000 + 6000 = 7000` entries.
6. Ratio: `1,000,000/7000`, about 143. The matrix reserves about 143 times as many entries.
7. How full is the matrix? `6000` ones among `1,000,000` entries: `0.6 %`. This is a **sparse** graph: it has few of the `C(1000,2) = 499,500` possible edges, `3000/499,500`, which is also about `0.6 %`. A **dense** graph has a large share of them.

**Picture.**

![Left: a four by four grid of zeros and ones, the adjacency matrix of the chain, with the six ones striped. Right: four rows, one per vertex, each followed by boxes for its neighbours, the adjacency list.](../../figures/020_matrix_vs_list.png)

Look first at the left grid: rows are the first vertex, columns the second. The six striped orange cells with a 1 are the three edges, each appearing twice, and they mirror each other across the diagonal from top left to bottom right. The ten white cells are reserved and hold 0. Then look at the right: one plain blue box per vertex and, after it, one striped box per neighbour: 4 + 6 = 10 boxes, none for an absent edge. Row B of the grid, `1 0 1 0`, and row B of the list, `A, C`, say the same thing. Conclude that the matrix pays for every possible pair and the list pays only for what exists.

**In Python, line by line.** First plain Python lists, then the same matrix as a NumPy array. NumPy is a library for tables of numbers; its array type stores all entries in one block and can add along rows in one call.

<!-- run:020-16 -->
```python
import numpy as np

names = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("C", "D")]
index = {name: i for i, name in enumerate(names)}
n, m = len(names), len(edges)

matrix = [[0] * n for _ in range(n)]
for u, v in edges:
    matrix[index[u]][index[v]] = 1
    matrix[index[v]][index[u]] = 1
for name, row in zip(names, matrix):
    print(name, row, "row sum", sum(row))

adjacency = {name: [] for name in names}
for u, v in edges:
    adjacency[u].append(v)
    adjacency[v].append(u)
print(adjacency)

list_entries = len(adjacency) + sum(len(nb) for nb in adjacency.values())
print("matrix entries:", n * n, "| list entries:", list_entries, "= n + 2m =", n + 2 * m)

A = np.array(matrix)
print("shape:", A.shape, "| ones:", int(A.sum()), "| degrees:", A.sum(axis=1).tolist())
print("symmetric:", bool((A == A.T).all()), "| diagonal:", np.diag(A).tolist())
print("edge B-C?", bool(A[index["B"], index["C"]]), "| edge A-D?", bool(A[index["A"], index["D"]]))
print("for n = 1000, m = 3000: matrix", 1000 * 1000, "| lists", 1000 + 2 * 3000)
```
<!-- out:020-16 -->
```text
A [0, 1, 0, 0] row sum 1
B [1, 0, 1, 0] row sum 2
C [0, 1, 0, 1] row sum 2
D [0, 0, 1, 0] row sum 1
{'A': ['B'], 'B': ['A', 'C'], 'C': ['B', 'D'], 'D': ['C']}
matrix entries: 16 | list entries: 10 = n + 2m = 10
shape: (4, 4) | ones: 6 | degrees: [1, 2, 2, 1]
symmetric: True | diagonal: [0, 0, 0, 0]
edge B-C? True | edge A-D? False
for n = 1000, m = 3000: matrix 1000000 | lists 7000
```

- `index = {name: i for i, name in enumerate(names)}` maps each vertex name to its row number: A to 0, B to 1, C to 2, D to 3.
- `matrix = [[0] * n for _ in range(n)]` builds n separate rows, each a list of n zeros. The name `_` is a convention for a loop variable that is not used. (Writing `[[0] * n] * n` would be a mistake: it makes n references to one single row.)
- `matrix[index[u]][index[v]] = 1` sets the entry in the row of u and the column of v. The next line sets the mirror entry. Plain Python: lists of lists.
- `zip(names, matrix)` pairs each name with its row for printing. `sum(row)` is the row sum, the degree.
- `adjacency` is the neighbour table of the first part. `len(adjacency)` counts its n rows and the `sum(...)` counts the neighbour entries.
- `A = np.array(matrix)` converts the list of lists into a NumPy array. `A.shape` is `(4, 4)`: 4 rows and 4 columns.
- `A.sum()` adds all 16 entries; `int(...)` turns NumPy's integer into a plain Python integer for printing. `A.sum(axis=1)` adds along each row and returns the four row sums; `.tolist()` turns them into a Python list.
- `A.T` is the **transpose**: the table with rows and columns swapped. `(A == A.T).all()` is true when every entry equals its mirror image: the symmetry test.
- `np.diag(A)` returns the diagonal entries, all 0.
- `A[index["B"], index["C"]]` reads one entry with NumPy's row-comma-column indexing: the edge lookup in one step.

**Common mistake.** Setting only one of the two mirror entries for an undirected edge.

<!-- run:020-17 -->
```python
import numpy as np

names = ["A", "B", "C", "D"]
edges = [("A", "B"), ("B", "C"), ("C", "D")]
index = {name: i for i, name in enumerate(names)}

A = np.zeros((4, 4), dtype=int)
for u, v in edges:
    A[index[u], index[v]] = 1

print(A)
print("row sums (meant to be degrees):", A.sum(axis=1).tolist())
print("total:", int(A.sum()), "but 2m =", 2 * len(edges))
print("symmetric:", bool((A == A.T).all()))
print("is C a neighbour of B?", bool(A[index["B"], index["C"]]), "| is B a neighbour of C?", bool(A[index["C"], index["B"]]))

A = A + A.T
print("after A + A.T, symmetric:", bool((A == A.T).all()), "| degrees:", A.sum(axis=1).tolist())
```
<!-- out:020-17 -->
```text
[[0 1 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 0 0 0]]
row sums (meant to be degrees): [1, 1, 1, 0]
total: 3 but 2m = 6
symmetric: False
is C a neighbour of B? True | is B a neighbour of C? False
after A + A.T, symmetric: True | degrees: [1, 2, 2, 1]
```

`np.zeros((4, 4), dtype=int)` creates a 4 by 4 array of integer zeros; without `dtype=int` the zeros would be floats. With only one entry per edge the table describes a *directed* graph `A→B→C→D`: B has C as a neighbour and C does not have B. The row sums 1, 1, 1, 0 are not the degrees, and the total is m in place of 2m. No error is raised. Notice it with the two checks the theory supplies: the table of an undirected graph must be symmetric, and its entries must add to 2m. The repair here is `A + A.T`, which adds the mirror image; it is correct because no edge was entered in both directions and the diagonal is zero.

#### Idea 3: entries are not bytes, and counts are not seconds

**How to think about it.**

1. *Entries to bytes.* A count of entries becomes memory only after a representation is fixed: bytes per entry, plus overhead. A NumPy array of 32-bit floats uses 4 bytes per entry; a Python list of integers uses much more per entry, because each entry is a reference to an object. The count `n²` is the same in both.
2. *A worked conversion.* A table with one 4-byte entry for each pair of 4,096 positions has `4096² = 16,777,216` entries and `16,777,216 × 4 = 67,108,864` bytes. One mebibyte is `1024² = 1,048,576` bytes, so that is `67,108,864/1,048,576 = 64` mebibytes (MiB). A megabyte (MB) is 1,000,000 bytes, so the same payload is `67,108,864/1,000,000 = 67.108864` MB.
3. *Counts to seconds.* The text lists what a measured time contains besides the count: constant factors, interpreter overhead, hardware, caches and the behaviour of the particular input. An algorithm with slower growth can lose on small inputs because its constant is larger.
4. *What each kind of evidence supports.* An operation-count model supports a conditional estimate: "if each operation costs about the same, doubling n will cost about four times as much." A benchmark supports an observation: "this implementation, on this machine, with this input, took this long."

**Why a researcher cares.** An attention pattern is a weighted adjacency matrix on the tokens: one number per (query, key) pair, n² numbers per head per layer. [Chapter 25 of the main tutorial](../../../tutorial/25_efficient_attention_and_ssms.md) reports the conversion of point 2 from a measurement: "The $4096^2$ float32 matrix is 64 MiB". That is 67,108,864 bytes, or 67.108864 MB. (Until 2026-12-09 the chapter wrote "64 MB" there; it was corrected after this lesson's review pointed it out.) Its remedy for the quadratic table is to make the graph sparse: `sliding_window_mask` in [code/17_efficient_attention.py](../../../code/17_efficient_attention.py) (line 220) allows "query i may attend key j" only when `0 <= i - j < window`, so each position has at most `window` neighbours and the number of allowed pairs grows like `n × window` in place of `n²`. The dense implementation in that chapter still stores the full table, as the chapter itself says; the saving appears only when the representation changes too. That is this section in one sentence: growth depends on the representation chosen, not only on the graph.

## Python calculation

Predict the output before running. Each inner loop runs from its beginning for every outer index. `range(i+1,n)` starts strictly after i, counting unordered pairs exactly once. `+= 1` adds one to the current integer count and rebinds the name. Empty ranges execute no loop body.

```python
n = 4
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
```

Expect `16`, `6`, `6`, `16`. The first sixteen counts ordered index pairs including self-pairs; the last sixteen counts subsets, a different collection with the same size at n=4. Repeat with n=0 and n=1. The empty set still has one subset, while neither case has a distinct unordered pair.

### Step by step: the lesson's program, one line at a time

The program of this section is repeated here in the checked format, with its real output, then traced, then run for n = 0 and n = 1 as the text asks.

**Say it aloud.** `for i in range(n):` is "for i in range n", meaning "for each i from zero to n minus one". `for j in range(i + 1, n):` is "for j in range i plus one to n", meaning "for each j from i plus one to n minus one". `ordered += 1` is "ordered plus-equals one", meaning "add one to ordered". `n * (n - 1) // 2` is "n times the quantity n minus one, then floor-divide the product by two". `2**n` is "two to the power n".

**How to think about it.**

1. *What does each counter count?* `ordered` counts the pairs (i, j) with both indices in 0..n−1: ordered pairs with equal indices included. `unordered` counts the pairs with i < j: each unordered pair of different indices once.
2. *How are the loops nested?* Read the indentation. Both inner `for j` loops are indented one level under `for i`, so each runs completely for every value of i, one after the other. They are not inside each other.
3. *What should be predicted?* Four numbers for n = 4: `n²`, `n(n−1)/2` from the loop, the same from the formula, and `2^n`.
4. *Which coincidence must not be over-read?* For n = 4, `n² = 16` and `2^n = 16`. They count different collections, ordered index pairs and subsets, which happen to have the same size at n = 4 (and at n = 2). At n = 5 they are 25 and 32.

**By hand, every step.** A trace for n = 4. Each row is one pass of the outer loop; the counters are shown after the pass.

| i | first inner loop: j runs over | `ordered` after | second inner loop: j runs over | `unordered` after |
| --- | --- | --- | --- | --- |
| 0 | 0, 1, 2, 3 | 4 | 1, 2, 3 | 3 |
| 1 | 0, 1, 2, 3 | 8 | 2, 3 | 5 |
| 2 | 0, 1, 2, 3 | 12 | 3 | 6 |
| 3 | 0, 1, 2, 3 | 16 | (nothing) | 6 |

1. After the loops: `ordered = 16`, `unordered = 6`. (Last row of the trace.)
2. `n * (n - 1) // 2 = 4 × 3 // 2 = 12 // 2 = 6`. (Formula.)
3. `2**n = 2⁴ = 16`. (Power.)
4. Predicted output: 16, 6, 6, 16.
5. Check by a different route: `ordered = n + 2 × unordered = 4 + 12 = 16`.

**In Python, line by line.**

<!-- run:020-18 -->
```python
n = 4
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
```
<!-- out:020-18 -->
```text
16
6
6
16
```

- `n = 4` binds the name n to the integer 4.
- `ordered = 0` and `unordered = 0` start two counters at zero.
- `for i in range(n):` runs its indented block four times, with i equal to 0, 1, 2, 3.
- `for j in range(n):` runs four times for each i. Its body `ordered += 1` therefore runs `4 × 4 = 16` times.
- `for j in range(i + 1, n):` runs `n − 1 − i` times: 3, 2, 1, 0 times for i = 0, 1, 2, 3. The name j is reused; the first inner loop has finished before the second begins, so there is no conflict.
- `unordered += 1` runs `3 + 2 + 1 + 0 = 6` times.
- The four `print` lines are not indented, so they run once, after the outer loop has finished.
- `n * (n - 1) // 2`: Python multiplies first, `4 * 3 = 12`, then floor-divides, `12 // 2 = 6`. The brackets around `n - 1` are needed; `n * n - 1 // 2` would compute `n*n − 0`.

The text asks for n = 0 and n = 1. The same loops, wrapped in a function, for several n:

<!-- run:020-19 -->
```python
def run(n):
    ordered = 0
    unordered = 0
    for i in range(n):
        for j in range(n):
            ordered += 1
        for j in range(i + 1, n):
            unordered += 1
    return ordered, unordered, n * (n - 1) // 2, 2**n

print("n | ordered | unordered | n(n-1)/2 | 2**n")
for n in [0, 1, 2, 3, 4, 5]:
    print(n, "|", *run(n))
print("range(0):", list(range(0)), "| range(1, 1):", list(range(1, 1)))
```
<!-- out:020-19 -->
```text
n | ordered | unordered | n(n-1)/2 | 2**n
0 | 0 0 0 1
1 | 1 0 0 2
2 | 4 1 1 4
3 | 9 3 3 8
4 | 16 6 6 16
5 | 25 10 10 32
range(0): [] | range(1, 1): []
```

- `print(n, "|", *run(n))`: the star unpacks the tuple that `run` returns, so its four values are printed as separate items.
- Row n = 0: `range(0)` is empty, the outer loop body never runs, and both counters stay 0. The formula gives `0 × (−1) // 2 = 0`. And `2**0 = 1`: the empty set has one subset, itself.
- Row n = 1: one ordered pair, (0, 0), and no unordered pair, because `range(1, 1)` is empty. The single item has `2¹ = 2` subsets.
- Rows n = 2 and n = 4 are the two places where `n²` equals `2^n`. Row 3 has 9 and 8; row 5 has 25 and 32.

**Common mistake.** Indenting the second inner loop one level too far, so that it sits inside the first inner loop.

<!-- run:020-20 -->
```python
n = 4
unordered = 0
for i in range(n):
    for j in range(n):
        for j in range(i + 1, n):
            unordered += 1
print("wrongly nested:", unordered)
print("expected n(n-1)/2:", n * (n - 1) // 2, "| got n times that:", n * (n * (n - 1) // 2))
```
<!-- out:020-20 -->
```text
wrongly nested: 24
expected n(n-1)/2: 6 | got n times that: 24
```

The program runs without error and prints 24 in place of 6: the pair loop is now repeated n times for each i. In Python the indentation is the nesting; four extra spaces change the count from `n(n−1)/2` to `n × n(n−1)/2`, from Θ(n²) to Θ(n³). Notice it by comparing the counter with the formula for a small n, which is why the lesson's program prints both. The repair is to align the second `for j` with the first. Both nested loops here use the name j, but each loop has its own iterator, which remembers which value to supply next. The inner loop overwrites j; it does not move the outer iterator. At the next outer pass Python assigns that iterator's next value to j again. Thus the outer loop still runs n times. Separate names would make this easier to trace, but would not repair the extra indentation.

## Mental model

A graph separates objects from their relationships. A dependency order follows the direction in which values become available. Complexity bounds describe how a chosen resource count grows as the input increases. A graph drawing or a timing table illustrates one instance; neither supplies the missing universal quantifiers of a theorem.

## Speaking the language

Say “vertex,” “edge,” “degree,” “reachable,” “directed cycle,” “topological order,” “worst-case comparisons,” and “theta of n squared.” Read O(n²) as “an eventual constant-times-n-squared upper bound,” then name the resource and input case. Avoid calling Θ(n²) simply “n squared seconds.”

## Translation practice

“Compare each distinct pair once” becomes `Σ_{i=0}^{n-1}(n−1−i)=n(n−1)/2` and the `j in range(i+1,n)` loop. Repair “O(n) means exactly n operations”: the notation permits constant factors and sufficiently large input thresholds. Repair “no directed edge from A to B means B is unreachable”: a multi-edge path may still connect them.

## Exercises

1. A simple undirected graph has degrees 2, 2, 2, 2. How many edges does it have? Do these degrees alone specify the labeled edge set?
2. Count edges in a complete simple undirected graph on five vertices and a complete directed graph with one edge for every ordered pair of distinct vertices.
3. For edges A→B, A→C, B→D, C→D, give two topological orders. What happens if D→A is added?
4. Give explicit constants proving `5n+9=O(n)` for n≥1, and a lower bound proving Θ(n).
5. Count visits of a loop whose inner index runs from zero through i for each i=0,...,n−1.
6. Is `n²=O(n)`? Write the quantifier-based contradiction.
7. Can a graph with five vertices and four edges fail to be a tree? Construct one.
8. Distinguish the claims “this program ran in 0.1 seconds at n=100” and “its worst-case visit count is Θ(n²).” What evidence would support each?

## Worked solutions

1. Degree sum eight means four edges. Different labeled four-cycles can have those degrees, so the exact edge set is not fixed.
2. C(5,2)=10 and `5×4=20`. Undirected edges ignore ordering; directed edges do not.
3. A,B,C,D and A,C,B,D. Adding D→A forms directed cycles such as A→B→D→A, so no topological order exists.
4. `5n+9≤14n` for n≥1, so C=14 and n₀=1 work. Also `5n+9≥5n`; choose c=5 for the lower bound.
5. Each outer index contributes i+1 visits. Total `1+2+...+n=n(n+1)/2`, including zero at n=0.
6. No. Any proposed fixed C,n₀ would require n≤C for every positive integer n≥n₀. Choose an integer larger than both to contradict it.
7. A triangle on A,B,C plus one edge D–E has five vertices and four edges, yet is disconnected and cyclic.
8. A reproducible timed run supports the observation under its machine and input conditions. A resource definition and bounds covering all sufficiently large allowed inputs support the asymptotic claim. Neither claim alone establishes the other.

## Checkpoint

Prove `n(n−1)/2=Θ(n²)` for n≥2: it is at most n²/2 and at least n²/4 because n−1≥n/2. State the input domain and resource: distinct unordered pair visits among n items. Then complete the [algebra assessment](../../assessments/02_algebra_core.md) and [resource growth project](../../projects/02_resource_growth/README.md).

[Previous lesson](019_counting_and_combinatorics.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

For a graph:

1. **What are the vertices and what does an edge mean?** Say it as a sentence: "an edge from u to v means ...".
2. **Directed or undirected? Are self-loops and duplicate edges allowed?** Decide before counting anything.
3. **How many vertices n and edges m?** For an undirected graph, does the degree sum equal 2m? For a directed graph, do the incoming degrees and outgoing degrees each sum to m?
4. **Which question is being asked: adjacent or reachable?** One edge, or a path of any length?
5. **Is there a cycle?** If the edges are dependencies, a directed cycle means no valid order exists.
6. **Which theorem am I about to use, and have I checked its hypotheses?** "Tree" needs connected and acyclic; "topological order exists" needs finite and acyclic.
7. **How is the graph stored?** Matrix, n² entries; or lists, n + 2m entries for an undirected graph and n + m for a directed graph.

For the cost of an algorithm:

8. **What is n?** Items, vertices, tokens, bits.
9. **Which operation is counted?** Visits, comparisons, multiplications, entries stored.
10. **Which input case?** Best, worst, or average over a stated distribution.
11. **What is the exact count for small n?** Derive it, then check it with a counter in code.
12. **Which bound is claimed: O, Ω or Θ?** With which constants and from which n₀?
13. **Is the claim a theorem about a count or a measurement of a time?** Each needs its own kind of evidence.

### Where this lives in real systems

Each pointer was opened and checked on 2026-12-08.

- **Attention as a complete graph.** `scaled_dot_product_attention` in [code/transformer.py](../../../code/transformer.py) (line 49) computes `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)` (line 57), one score for every ordered pair of positions: n² per sequence per head.
- **The causal mask as a set of allowed edges.** `make_causal_mask` in the same file (line 254) is described by its own comment as "lower-triangular: position i may attend to j <= i": a directed graph with `n(n+1)/2` edges, self-loops included.
- **The cost model.** [Chapter 8](../../../tutorial/08_math_deep_dive.md), section 8.13: for one sequence, model width d, four d-by-d attention projections and feed-forward width `d_ff = 4d`, the two attention matrix products cost `2n²d` multiply-adds and the projection/feed-forward products cost `12nd²`. The former exceeds the latter when n > 6d. This comparison excludes other operations, as derived above.
- **The quadratic wall, measured.** [Chapter 25](../../../tutorial/25_efficient_attention_and_ssms.md): memory fitted as `T^1.93`, a `4096²` float32 matrix with a payload of 64 MiB (67.108864 MB), and windowed attention as the sparse alternative, implemented by `sliding_window_mask` in [code/17_efficient_attention.py](../../../code/17_efficient_attention.py) (line 220).
- **Topological order and automatic differentiation.** [CS foundations 1](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md), item 23, with `topo` in [code/cs/cs1.py](../../../code/cs/cs1.py) (line 92). Items 4 (O, Ω, Θ), 20 (graph representations) and 25 (connected components) of the same chapter take this lesson's topics further.

### A small investigation

**Question.** If only the operation counts of a program can be observed at a few sizes, can its growth be read off from them? A standard move is the **doubling experiment**: measure the count at n and at 2n and take `log₂` of the ratio. If the count behaves like `c·n^p`, the ratio is `c(2n)^p/(c·n^p) = 2^p`, so the logarithm estimates the exponent p.

**Prediction (written before running).** For the single loop the estimate is exactly 1. For the ordered-pair loop it is exactly 2. For the unordered-pair loop the count is `n(n−1)/2`, which is not exactly `c·n²`; the ratio is `2(2n−1)/(n−1)`, a little more than 4, so the estimate will be slightly above 2 and will fall towards 2 as n grows. For the halving loop, doubling n adds one halving, so the ratio tends to 1 and the estimate falls towards 0: a logarithm looks like "exponent zero" to this method.

**By hand, every step.** For the unordered-pair count, let `U(n) = n(n−1)/2` and take n ≥ 2 so the denominator below is nonzero.

1. Substitute 2n for n: `U(2n) = 2n(2n−1)/2`.
2. Divide by `U(n)` by multiplying by its reciprocal: `U(2n)/U(n) = [2n(2n−1)/2] · [2/(n(n−1))]`.
3. Cancel the nonzero factors n and 2: `U(2n)/U(n) = 2(2n−1)/(n−1)`.
4. Expand the numerator: `2(2n−1) = 4n−2 = 4(n−1)+2`.
5. Divide each term by n − 1: the ratio is `4 + 2/(n−1)`. It exceeds 4, and the excess shrinks as n grows. At n = 2 it is 6, so "a little more" refers to the larger sizes in this experiment.
6. Factor out 4 and use the logarithm's product rule: the estimated exponent is `2 + log₂(1 + 1/[2(n−1)])`. Its excess above 2 is the last logarithm.
7. Why expect that excess to roughly halve? Write `x = 1/[2(n−1)]`. Doubling n changes x to `1/[2(2n−1)]`, whose ratio to x is `(n−1)/(2n−1)`, close to one half for large n.
8. To compare the logarithms, start with `(sqrt(1+x)−1)/1`. Multiply its numerator and denominator by the same nonzero number `sqrt(1+x)+1`. This gives `(sqrt(1+x)−1)(sqrt(1+x)+1)/(sqrt(1+x)+1)`; the denominator is positive because x > 0.
9. Expand the numerator as a difference of squares: `(sqrt(1+x)−1)(sqrt(1+x)+1) = (sqrt(1+x))² − 1² = (1+x) − 1 = x`. Substitution gives `sqrt(1+x)−1 = x/(sqrt(1+x)+1)`.
10. For small positive x the denominator is close to 2, so `sqrt(1+x)−1` is close to x/2. Add 1: `sqrt(1+x)` is close to `1+x/2`. The base-two logarithm of the square root is exactly half of `log₂(1+x)` by the power rule. This explains the approximate halving; it is not an exact recurrence. The table checks the trend at the chosen sizes.

**Method.** Run the real loops with counters for n = 32, 64, ..., 1024. For each doubling print the estimated exponent of each of the four counts.

**Criterion (decided before running).** The prediction for unordered pairs is confirmed if the estimate at the last doubling (512 to 1024) is above 2 and within 0.01 of 2, and if the estimates decrease from one doubling to the next. The prediction for halving is confirmed if its estimates decrease and the last one is below 0.2.

<!-- run:020-21 -->
```python
import math

def measure(n):
    single = 0
    ordered = 0
    unordered = 0
    for i in range(n):
        single += 1
        for j in range(n):
            ordered += 1
        for j in range(i + 1, n):
            unordered += 1
    halvings = 0
    m = n
    while m > 1:
        m = m // 2
        halvings += 1
    return single, ordered, unordered, halvings

sizes = [32, 64, 128, 256, 512, 1024]
counts = {n: measure(n) for n in sizes}
print("     n   single   ordered  unordered  halvings")
for n in sizes:
    print(f"{n:6d} {counts[n][0]:8d} {counts[n][1]:9d} {counts[n][2]:10d} {counts[n][3]:9d}")

print("estimated exponent log2(count(2n) / count(n)):")
print("  n -> 2n      single  ordered  unordered  halvings")
for n in sizes[:-1]:
    estimates = [math.log2(counts[2 * n][k] / counts[n][k]) for k in range(4)]
    print(f"{n:5d} -> {2 * n:4d}  " + "  ".join(f"{e:7.4f}" for e in estimates))
```
<!-- out:020-21 -->
```text
     n   single   ordered  unordered  halvings
    32       32      1024        496         5
    64       64      4096       2016         6
   128      128     16384       8128         7
   256      256     65536      32640         8
   512      512    262144     130816         9
  1024     1024   1048576     523776        10
estimated exponent log2(count(2n) / count(n)):
  n -> 2n      single  ordered  unordered  halvings
   32 ->   64   1.0000   2.0000   2.0231   0.2630
   64 ->  128   1.0000   2.0000   2.0114   0.2224
  128 ->  256   1.0000   2.0000   2.0057   0.1926
  256 ->  512   1.0000   2.0000   2.0028   0.1699
  512 -> 1024   1.0000   2.0000   2.0014   0.1520
```

**Result.** Both predictions are confirmed. The single loop gives exactly 1.0000 and the ordered-pair loop exactly 2.0000 at every doubling. The unordered-pair loop gives 2.0231, 2.0114, 2.0057, 2.0028, 2.0014: always above 2, decreasing, and 0.0014 from 2 at the last doubling, inside the 0.01 that was set. Each estimate's excess above 2 is about half the excess of the one before, which is what the ratio `2(2n−1)/(n−1)` predicts. The halving loop gives 0.2630 down to 0.1520: decreasing and below 0.2 at the end, but slowly. A reader who saw only the last row might report "about n to the 0.15" for a count that is a logarithm; a power law is the wrong model for it, and the steady fall of the estimate is the sign.

**What would have changed my mind.** An estimate for unordered pairs that stayed away from 2, or moved away from it, would have meant that `n(n−1)/2` does not behave like a multiple of `n²`, against the Θ(n²) proof of the checkpoint. An estimate for the ordered pairs different from exactly 2 would have pointed to a bug in the counter. What this does not show: the experiment uses exact counts. With measured times in place of counts the same method gives noisy exponents, and Chapter 25 reports fitted exponents of 1.93 for memory and above 2.5 for time where the count says 2. The method estimates; the algebra proves.

In the snippet, `counts = {n: measure(n) for n in sizes}` stores the four counters for each size. `counts[2 * n][k] / counts[n][k]` is the ratio for counter number k. `f"{e:7.4f}"` prints a float in a field of width 7 with 4 decimals. `sizes[:-1]` is every size except the last, because the last has no double in the table.

### Say it in one minute

"A graph is a set of vertices and a collection of edges between them. Before I count anything I say whether edges have a direction and whether loops or repeated edges are allowed. In a simple undirected graph the degrees add up to twice the number of edges, because each edge is counted once at each end. A path is a sequence of edges that repeats no vertex; reachable means joined by a path, which is weaker than adjacent. A tree is connected and has no cycle, and then it has n minus one edges; the edge count alone does not make a tree. When arrows mean 'must come before' and there is no directed cycle, I can always list the vertices so that every arrow points forward: I keep removing a vertex that nothing remaining points to. That is a topological order: it schedules a forward pass, and its reverse schedules a backward pass. For cost, I pick an operation and count it as a function of the input size: n for one loop, n squared for all ordered pairs, n times the quantity n minus one, all divided by two, for unordered pairs, the floor of log base two of n for repeated integer halving, two to the n for all subsets. Big O says: from some threshold on, at most a fixed constant times g. Omega is the same with at least, theta is both. The constant and the threshold are chosen once and may not depend on n; a table of checked values does not prove such a bound, and n squared is not O of n because any fixed constant is overtaken. Finally, a count is not a time: the notation hides constants, the input case must be named, and a measurement holds only for its machine and its input."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand): degrees and the edge count

A simple undirected graph has vertices 1, 2, 3, 4, 5 and edges {1,2}, {1,3}, {2,3}, {3,4}, {4,5}. Find every degree, check the degree-sum theorem, and say whether the graph is a tree.

**Solution.**

1. Vertex 1 is an end of {1,2} and {1,3}: degree 2.
2. Vertex 2 is an end of {1,2} and {2,3}: degree 2.
3. Vertex 3 is an end of {1,3}, {2,3} and {3,4}: degree 3.
4. Vertex 4 is an end of {3,4} and {4,5}: degree 2.
5. Vertex 5 is an end of {4,5}: degree 1.
6. Sum: `2 + 2 = 4`, `4 + 3 = 7`, `7 + 2 = 9`, `9 + 1 = 10`.
7. Edges: 5. `2 × 5 = 10`. The theorem holds.
8. Tree? Connected: from 1 reach 2 and 3; from 3 reach 4; from 4 reach 5. All five reached: connected. Cycle: 1, 2, 3 are pairwise joined, so `1–2–3–1` is a cycle. Not a tree.
9. Check with the edge count: a tree on 5 vertices has `5 − 1 = 4` edges. This graph has 5, so it cannot be a tree. (Used in this direction the theorem is a valid test: a wrong edge count rules a tree out. A right edge count would prove nothing.)

Answer: degrees 2, 2, 3, 2, 1; sum 10 = 2 × 5; connected, contains a cycle, not a tree.

### Problem 2 (by hand): a topological order for a small model

One training step computes these values, where an arrow means "is needed to compute": `tokens→embed`, `embed→attention`, `embed→add`, `attention→add`, `add→logits`, `logits→loss`, `labels→loss`. (The value `embed` is used twice: by the attention and by the addition that follows it, a residual connection.) Find a topological order with the in-degree procedure, breaking ties alphabetically. How many topological orders are there in all?

**Solution.**

1. In-degrees (arrows arriving): add 2 (from embed, attention); attention 1 (embed); embed 1 (tokens); labels 0; logits 1 (add); loss 2 (logits, labels); tokens 0.
2. Ready: labels, tokens. Output **labels**. Its arrow `labels→loss` lowers loss from 2 to 1.
3. Ready: tokens. Output **tokens**. Its arrow `tokens→embed` lowers embed from 1 to 0.
4. Ready: embed. Output **embed**. Its arrows lower attention from 1 to 0 and add from 2 to 1.
5. Ready: attention. Output **attention**. Its arrow lowers add from 1 to 0.
6. Ready: add. Output **add**. logits goes from 1 to 0.
7. Ready: logits. Output **logits**. loss goes from 1 to 0.
8. Ready: loss. Output **loss**. Nothing remains.
9. Order: labels, tokens, embed, attention, add, logits, loss.
10. Check every edge against the positions labels 0, tokens 1, embed 2, attention 3, add 4, logits 5, loss 6: `1 < 2`, `2 < 3`, `2 < 4`, `3 < 4`, `4 < 5`, `5 < 6`, `0 < 6`. All seven point forward.
11. How many orders? The six values tokens, embed, attention, add, logits, loss are forced into exactly this order: each needs the one before it (add needs attention, attention needs embed). The value labels has one constraint: before loss. In a row of the six forced values there are 6 places to insert labels before loss (in front of tokens, or after any of tokens, embed, attention, add, logits). So there are 6 topological orders.

<!-- run:020-22 -->
```python
from itertools import permutations

V = ["tokens", "labels", "embed", "attention", "add", "logits", "loss"]
E = [("tokens", "embed"), ("embed", "attention"), ("embed", "add"), ("attention", "add"),
     ("add", "logits"), ("logits", "loss"), ("labels", "loss")]

def is_topological(order, edges):
    position = {v: i for i, v in enumerate(order)}
    return all(position[u] < position[v] for u, v in edges)

valid = [p for p in permutations(V) if is_topological(p, E)]
print("permutations:", len(list(permutations(V))), "| valid orders:", len(valid))
for p in valid:
    print(" ", ", ".join(p))
print("hand answer is valid:", is_topological(["labels", "tokens", "embed", "attention", "add", "logits", "loss"], E))
```
<!-- out:020-22 -->
```text
permutations: 5040 | valid orders: 6
  tokens, labels, embed, attention, add, logits, loss
  tokens, embed, labels, attention, add, logits, loss
  tokens, embed, attention, labels, add, logits, loss
  tokens, embed, attention, add, labels, logits, loss
  tokens, embed, attention, add, logits, labels, loss
  labels, tokens, embed, attention, add, logits, loss
hand answer is valid: True
```

The brute-force check tries all `7! = 5040` orders and finds the 6 predicted, differing only in where `labels` stands. For the backward pass, reverse any of them: loss first, and `embed` only after both `add` and `attention`, the two values that use it, have been handled.

### Problem 3 (find and repair the error)

A student writes: "Let `T(n) = n² + 100n`. Then `T(n) = O(n)`, because `n² ≤ 100n` whenever `n ≤ 100`, so `T(n) ≤ 100n + 100n = 200n`. I checked n = 1, 2, ..., 100 and the bound holds every time. Witness: C = 200." Find the error and repair it.

**Solution.**

1. Compare with the definition: there must be C and `n₀` such that the inequality holds for **every** `n ≥ n₀`. The student's inequality `n² ≤ 100n` was shown only for `n ≤ 100`: for small n. The definition needs all large n. The quantifier points the wrong way; this is the error.
2. Confirm that the claimed bound fails. At n = 101: `T(101) = 101² + 100 × 101 = 10,201 + 10,100 = 20,301`, and `200 × 101 = 20,200`. `20,301 > 20,200`: the bound is broken at the first n beyond the checked range.
3. Could a larger C rescue the claim? No. `T(n) ≥ n²`, and `n²` is not O(n) (shown in the lesson): for any `C > 0` and any threshold n₀, choose the first integer n above `max(C, n₀, 1)`. Then n ≥ n₀ and n > C, so multiplying by positive n gives `n² > C·n`. This also defeats `T(n) ≤ C·n`. For example, C = 10.5 and n₀ = 20 give n = 21: `441 > 220.5`.
4. Repair, upper bound: for `n ≥ 1`, `n ≤ n²`, so `100n ≤ 100n²`, so `T(n) = n² + 100n ≤ n² + 100n² = 101n²`. Witness `C = 101`, `n₀ = 1`: `T(n) = O(n²)`.
5. Lower bound: `100n ≥ 0`, so `T(n) ≥ n²` for `n ≥ 0`. Witness `c = 1`: `T(n) = Ω(n²)`.
6. Together: `T(n) = Θ(n²)`.
7. Check with numbers at n = 1000: `T = 1,000,000 + 100,000 = 1,100,000`; lower bound `1,000,000`; upper bound `101,000,000`. Inside the band.

The lesson for research: for n up to 100 the term `100n` really is the larger one, and a table of small cases shows "linear" behaviour. An experiment run only at small sizes can report the wrong growth class.

### Problem 4 (explain aloud)

A colleague says: "This attention layer is O(n²), so with 1,000 tokens it takes a million steps, which is its worst case." Explain aloud, in under a minute, the three things wrong with the sentence.

**Model answer.** "Three separate things are mixed up. First, O of n squared is an upper bound up to a constant factor, not a count. It says: from some size on, the count is at most some fixed constant times n squared. The constant could be 2 or 2,000, so a million is not what the notation gives; the count for the two dense attention matrix products for one sequence of width d, two n squared d multiply-adds, is a different and stronger statement. Second, O does not mean worst case. Worst, best and average say which input the count is taken over; O, omega and theta say how that count grows. For this dense attention calculation with fixed width d, the count is the same for every input of length n, so best and worst coincide, and I would say theta of n squared. Third, steps does not name what is counted. I must specify the operation, such as multiply-adds, and say whether d stays fixed. If I also wanted seconds, I would need a hardware measurement."

What makes this a good answer: it separates the bound from the count, the growth notation from the input case, and an unspecified step from a named operation, and for each it says what the correct statement is.

### Problem 5 (coding)

Write a function `components(vertices, edges)` that returns the connected components of an undirected graph as a list of sorted lists. Test it on a graph with two pieces and an isolated vertex, on a graph with no edges, and on a graph with no vertices.

**Solution.** Use the reachability method of the lesson: take a vertex that has not been assigned, collect everything reachable from it, record that set as one component, and repeat until every vertex is assigned.

<!-- run:020-23 -->
```python
def components(vertices, edges):
    table = {v: [] for v in vertices}
    for u, v in edges:
        table[u].append(v)
        table[v].append(u)
    assigned = set()
    result = []
    for start in vertices:
        if start in assigned:
            continue
        reached = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for w in table[current]:
                if w not in reached:
                    reached.add(w)
                    frontier.append(w)
        assigned.update(reached)
        result.append(sorted(reached))
    return result

print(components(["A", "B", "C", "D", "E", "F"], [("A", "B"), ("B", "C"), ("D", "E")]))
print(components(["A", "B", "C"], []))
print(components([], []))
print(components(["A", "B", "C", "D"], [("A", "B"), ("B", "C"), ("C", "D")]))
```
<!-- out:020-23 -->
```text
[['A', 'B', 'C'], ['D', 'E'], ['F']]
[['A'], ['B'], ['C']]
[]
[['A', 'B', 'C', 'D']]
```

Line by line: `table` is the neighbour table. `assigned` is the set of vertices already placed in some component. The `for start in vertices:` loop tries each vertex as a starting point; `continue` skips to the next vertex when this one is already assigned. The `while` loop is the reachability search of the lesson. `assigned.update(reached)` marks the whole component, and `result.append(sorted(reached))` records it. The four tests: three components, one of them the isolated vertex F; three isolated vertices give three components; no vertices give an empty list, zero components; the chain gives one component, which is the meaning of "connected". How much work is it? Count each dictionary/set operation, list append/pop, and vertex comparison as one basic operation. This is a cost model, not a guarantee about arbitrary Python objects or hash collisions. Every vertex is taken from a frontier once and each neighbour list is scanned once, so the traversal takes Θ(n + m) such operations. But the function also calls `sorted(reached)`. Here we use an additional sorting result: Python's merge-based sort has an O(k log k) worst-case comparison bound for k ≥ 2, under constant-cost comparisons. We assume that result here; the graph traversal does not prove it. Sorting a component also takes O(k) work to build its result; a singleton takes constant work. Since component sizes sum to n and each is at most n, the sorting comparisons total at most O(n log n). Thus the full function has the upper bound O(n log n + m) for n ≥ 2 under this cost model. The empty and one-vertex cases take constant work. A chain still has this extra sorting step, but its graph shape alone does not force Θ(n log n) comparisons: Python can exploit an already ordered sequence. The requirement to return sorted lists is why this function does more than traversal.

### Problem 6 (connects to machine learning): how many attention pairs?

A sequence has n = 1,024 tokens. Count the (query, key) pairs that are allowed under (a) full attention, where every position attends to every position, (b) a causal mask, where position i attends to positions j ≤ i, and (c) a causal sliding window of width w = 128, where position i attends to position j when `0 ≤ i − j < w`. Then say how each count grows when n doubles and w stays fixed.

**Solution.** Number the positions 0 to n − 1.

(a) Every ordered pair, equal positions included: `n² = 1024²`. `1024 × 1024 = 1,048,576`.

(b) Position i attends to j = 0, ..., i: `i + 1` positions. Sum over i from 0 to n − 1: `1 + 2 + ... + n = n(n+1)/2`.

1. `1024 × 1025 = 1,049,600`.
2. `1,049,600/2 = 524,800`.

(c) Position i attends to the positions from `i − w + 1` to i, but not below 0. So row i has `i + 1` allowed keys when `i + 1 ≤ w`, and exactly w otherwise.

3. The first w rows (i = 0, ..., w − 1) contribute `1 + 2 + ... + w = w(w+1)/2 = 128 × 129/2`.
4. `128 × 129 = 16,512`, and `16,512/2 = 8,256`.
5. The other `n − w = 1024 − 128 = 896` rows contribute w each: `896 × 128 = 114,688`.
6. Total: `8,256 + 114,688 = 122,944`.
7. Shares of the full table: (b) `524,800/1,048,576`, about 50.05 %. (c) `122,944/1,048,576`, about 11.7 %.

Growth when n doubles to 2,048 with w = 128:

8. (a) `2048² = 4,194,304`: 4 times as many. Θ(n²).
9. (b) `2048 × 2049/2 = 2,098,176`: about 4 times `524,800`. Θ(n²), with leading coefficient 1/2 rather than 1.
10. (c) `8,256 + (2048 − 128) × 128 = 8,256 + 245,760 = 254,016`: about 2.07 times `122,944`. For fixed w this is Θ(n).

<!-- run:020-24 -->
```python
import numpy as np

def pair_counts(n, w):
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    diff = i - j
    full = np.ones((n, n), dtype=bool)
    causal = diff >= 0
    window = (diff >= 0) & (diff < w)
    return int(full.sum()), int(causal.sum()), int(window.sum())

for n in [8, 1024, 2048]:
    w = 3 if n == 8 else 128
    full, causal, window = pair_counts(n, w)
    print("n =", n, "w =", w, "| full", full, "| causal", causal, "= n(n+1)/2 =", n * (n + 1) // 2,
          "| window", window, "= w(w+1)/2 + (n-w)w =", w * (w + 1) // 2 + (n - w) * w)

small = (np.arange(6)[:, None] - np.arange(6)[None, :])
print(((small >= 0) & (small < 3)).astype(int))
print("np.tril gives the causal table:", bool((np.tril(np.ones((6, 6), dtype=int)) == (small >= 0)).all()))
```
<!-- out:020-24 -->
```text
n = 8 w = 3 | full 64 | causal 36 = n(n+1)/2 = 36 | window 21 = w(w+1)/2 + (n-w)w = 21
n = 1024 w = 128 | full 1048576 | causal 524800 = n(n+1)/2 = 524800 | window 122944 = w(w+1)/2 + (n-w)w = 122944
n = 2048 w = 128 | full 4194304 | causal 2098176 = n(n+1)/2 = 2098176 | window 254016 = w(w+1)/2 + (n-w)w = 254016
[[1 0 0 0 0 0]
 [1 1 0 0 0 0]
 [1 1 1 0 0 0]
 [0 1 1 1 0 0]
 [0 0 1 1 1 0]
 [0 0 0 1 1 1]]
np.tril gives the causal table: True
```

This snippet uses NumPy. `np.arange(n)` is the array 0, 1, ..., n − 1. `[:, None]` turns it into a column (n rows, 1 column) and `[None, :]` into a row (1 row, n columns). Subtracting a row from a column makes NumPy fill in the whole n by n table of differences `i − j`; this automatic filling-in is called **broadcasting**, and later lessons study it. `diff >= 0` is a table of true/false values, true where j ≤ i. `&` combines two such tables entry by entry with "and". `.sum()` on a true/false table counts the true entries. The printed 6 by 6 table shows the window pattern for w = 3: a band of ones on the diagonal and directly below it. `np.tril` returns the lower triangle of a table, and the last line confirms that it equals the causal pattern; `torch.tril` builds the mask in `make_causal_mask` the same way. The condition in the code is the one in `sliding_window_mask` in [code/17_efficient_attention.py](../../../code/17_efficient_attention.py): `(diff >= 0) & (diff < window)`.

What a researcher takes from this: a causal mask retains `n(n+1)/2` pairs, a fraction `[n(n+1)/2]/n² = (n+1)/(2n) = 1/2 + 1/(2n)` of the full table for n ≥ 1. This approaches one half; it is not exactly half. At n = 1024, half the full table is 524,288 pairs, and the causal mask retains `524,288 + 512 = 524,800`. Its growth remains Θ(n²). Among these three patterns, a fixed-width window changes allowed-pair growth to Θ(n).

A fixed bound on every position's neighbours is sufficient for a linear upper bound, but it is not necessary. For a different causal pattern, let positions 0 through n − 2 attend only to themselves and let the final position attend to all n positions. Its total is `(n−1) + n = 2n−1`. For n ≥ 1, `n ≤ 2n−1 ≤ 2n`, so it is Θ(n), although the final position has n neighbours. For n = 4 the row counts are 1, 1, 1, 4, totalling 7. In both sparse examples the saving concerns *allowed pairs*. Whether memory and time also fall depends on whether the implementation still builds the full n by n table.

### Problem 7 (hard): every tree with at least two vertices has at least two leaves

Prove it, using the two theorems of this lesson: the degree sum equals `2|E|`, and a tree with n vertices has n − 1 edges.

**Solution.**

- **To show.** If T is a tree with n ≥ 2 vertices, then at least two vertices of T have degree exactly 1.
- **May be assumed.** T is connected and has no cycle; `|E| = n − 1`; `Σ degree(v) = 2|E|`.

1. Every vertex of T has degree at least 1. Reason: take a vertex v. Since n ≥ 2 there is another vertex u, and since T is connected there is a path from v to u. It has length at least 1, so its first edge is an edge at v. *Hypotheses used:* n ≥ 2 and connected.
2. Let L be the number of leaves, the vertices of degree exactly 1. The other `n − L` vertices have degree at least 2, by step 1 and because their degree is not 1.
3. Bound the degree sum from below: `Σ degree(v) ≥ L × 1 + (n − L) × 2`. (Each leaf contributes 1, every other vertex at least 2.)
4. Simplify the right side: `L + 2n − 2L = 2n − L`. (Distributive law; collect L.)
5. Compute the degree sum exactly: `Σ degree(v) = 2|E| = 2(n − 1) = 2n − 2`. *Hypotheses used:* the degree-sum theorem and the edge count of a tree.
6. Combine steps 3 to 5: `2n − 2 ≥ 2n − L`.
7. Subtract 2n from both sides: `−2 ≥ −L`. (Same number subtracted from both sides.)
8. Multiply both sides by −1, which reverses the inequality: `2 ≤ L`. (Multiplying an inequality by a negative number reverses its direction.)
9. So `L ≥ 2`: at least two leaves.

*Check on examples.* The chain A–B–C–D has degrees 1, 2, 2, 1: two leaves, exactly the minimum. The star with centre A has degrees 3, 1, 1, 1: three leaves. *Where would the proof fail without the hypotheses?* For n = 1 the single vertex has degree 0, step 1 fails, and there is no leaf. For a graph with a cycle, such as the square A–B–C–D–A, `|E| = n`, step 5 gives 2n, and step 6 becomes `2n ≥ 2n − L`, which allows L = 0; and the square indeed has no leaf.

<!-- run:020-25 -->
```python
from itertools import combinations

def is_tree(n, edges):
    reached = {0}
    changed = True
    while changed:
        changed = False
        for u, v in edges:
            if (u in reached) != (v in reached):
                reached.update([u, v])
                changed = True
    return len(reached) == n and len(edges) == n - 1

for n in [2, 3, 4, 5, 6]:
    possible_edges = list(combinations(range(n), 2))
    leaf_counts = []
    for edges in combinations(possible_edges, n - 1):
        if is_tree(n, edges):
            degree = [0] * n
            for u, v in edges:
                degree[u] += 1
                degree[v] += 1
            leaf_counts.append(degree.count(1))
    print("n =", n, "| trees found:", len(leaf_counts), "| fewest leaves:", min(leaf_counts), "| most leaves:", max(leaf_counts))
```
<!-- out:020-25 -->
```text
n = 2 | trees found: 1 | fewest leaves: 2 | most leaves: 2
n = 3 | trees found: 3 | fewest leaves: 2 | most leaves: 2
n = 4 | trees found: 16 | fewest leaves: 2 | most leaves: 3
n = 5 | trees found: 125 | fewest leaves: 2 | most leaves: 4
n = 6 | trees found: 1296 | fewest leaves: 2 | most leaves: 5
```

The snippet builds every graph with n − 1 edges on n labelled vertices and keeps those that are connected. A connected graph with n − 1 edges has no cycle: if it had one, an edge u–v of the cycle could be removed and the graph would stay connected. Any path that used u–v can detour from u to v around the rest of the cycle, which does not use the removed edge. This gives a walk; delete repeated-vertex loops as in the reachability proof to obtain a path. Thus removing that edge preserves connectedness, and repeating this would end in a tree with fewer than n − 1 edges, against the theorem. So the kept graphs are exactly the trees. For every n from 2 to 6 the fewest leaves among all trees is 2, as proved, and the most is n − 1 for n ≥ 3 (the star). The run is a check of the proof on small cases; the proof is what covers every n.

## Notebook

The companion notebook is [pq020_graphs_and_growth_of_algorithms.ipynb](../../../notebooks/prereq_steps/pq020_graphs_and_growth_of_algorithms.ipynb) (source: `notebooks/prereq_steps/pq020_graphs_and_growth_of_algorithms.py`). It follows this lesson in order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. It draws the six figures of this lesson live, lets you change the graph, the dependency edges, the loop sizes, the constants of a bound and the window of an attention mask (every changeable value is marked `# <- edit me`), and ends with five "Try it" exercises whose worked answers run. Open it with `OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/` from the repository root.

## Sources

Sources 1–10 retain the source checks recorded during authoring and the first repair on 2026-12-08. Sources 11–12 were opened for the second review, dated 2026-12-08; source 10's CPython design notes were also reopened.

**Primary sources**

1. Oscar Levin, *Discrete Mathematics: An Open Introduction*, 3rd edition, section 4.1 "Definitions". <https://discrete.openmathbooks.org/dmoi3/sec_gt-intro.html> (accessed 2026-12-08). Defines graph, adjacent, degree, walk, path, cycle, connected and complete graph, and states the Handshake Lemma: "In any graph, the sum of the degrees of vertices in the graph is always twice the number of edges." Used in: the parts on graphs and on paths.
2. Oscar Levin, the same book, section 4.2 "Trees". <https://discrete.openmathbooks.org/dmoi3/sec_trees.html> (accessed 2026-12-08). Defines a tree as "a connected graph containing no cycles", proves that a tree with v vertices has v − 1 edges by induction with the removal of a vertex of degree one, and states that a tree with at least two vertices has at least two vertices of degree one. Used in: the part on trees and problem 7.
3. Paul E. Black (ed.), *Dictionary of Algorithms and Data Structures*, National Institute of Standards and Technology, entries "big-O notation", "Θ" and "Ω". <https://xlinux.nist.gov/dads/HTML/bigOnotation.html>, <https://xlinux.nist.gov/dads/HTML/theta.html>, <https://xlinux.nist.gov/dads/HTML/omegaCapital.html> (accessed 2026-12-08). Give the formal definitions with positive constants c and k "for all n ≥ k", and the remark that the constants "must be fixed for the function f and must not depend on n". Used in: the part on asymptotic bounds.
4. *graphlib — Functionality to operate with graph-like structures*, Python 3.13 documentation. <https://docs.python.org/3.13/library/graphlib.html> (accessed 2026-12-08). Defines a topological order, states that "A complete topological ordering is possible if and only if the graph has no directed cycles", and documents `TopologicalSorter`, `static_order` and `CycleError`. Used in: the part on DAGs.
5. *Built-in Types*, Python 3.13 documentation. <https://docs.python.org/3.13/library/stdtypes.html> (accessed 2026-12-08). States the contents of a `range` and when it is empty, "Integers have unlimited precision", the meaning of `int.bit_length()`, `//` as the floored quotient, that `frozenset` is immutable and hashable and that sets are compared by their members, and the behaviour of `append`, `set.add` and `set.update`. Used in: every Python part.
6. *math — Mathematical functions* and *itertools*, Python 3.13 documentation. <https://docs.python.org/3.13/library/math.html>, <https://docs.python.org/3.13/library/itertools.html> (accessed 2026-12-08). `math.log2` returns the base-2 logarithm; `combinations` and `permutations` produce selections whose number is given by `math.comb` and `math.perm`. Used in: the edge counts, the halving count, the brute-force checks.
7. *NumPy v2.5 Manual*, reference pages for `numpy.array`, `numpy.zeros`, `numpy.arange`, `numpy.sum`, `numpy.tril`, `numpy.diag` and `ndarray.T`, and the user guide page "Broadcasting". <https://numpy.org/doc/2.5/reference/generated/numpy.array.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.zeros.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.arange.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.sum.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.tril.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.diag.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.ndarray.T.html>, <https://numpy.org/doc/2.5/user/basics.broadcasting.html> (accessed 2026-12-08). `zeros` has default dtype `numpy.float64`; `arange(stop)` generates values in the half-open interval from 0 to stop; `sum` adds over a given axis; `tril` is the "Lower triangle of an array"; `T` is the "View of the transposed array"; broadcasting "describes how NumPy treats arrays with different shapes during arithmetic operations". Used in: the part on representations and problem 6.
8. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762v7. <https://arxiv.org/html/1706.03762v7> (accessed 2026-12-08). Table 1 lists complexity per layer O(n²·d) and maximum path length O(1) for self-attention, O(n·d²) and O(n) for a recurrent layer, and O(r·n·d) and O(n/r) for restricted self-attention; section 4 says self-attention layers are faster than recurrent layers when n is smaller than d. Used in: the researcher notes on path length and on asymptotic bounds.

9. Python 3.13 language reference, "The for statement". <https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement> (accessed 2026-12-08). "An iterator is created for that iterable." Used in the explanation after `020-20`: each loop keeps its own iterator even when both assign to j.
10. Python 3.13, "Sorting Techniques", and CPython 3.13 sorting design notes. <https://docs.python.org/3.13/howto/sorting.html>, <https://raw.githubusercontent.com/python/cpython/3.13/Objects/listsort.txt> (accessed 2026-12-08). The guide says `sorted()` "builds a new sorted list from an iterable". The design notes describe an "adaptive, stable, natural mergesort" with "as few as N-1" comparisons on partially ordered inputs. Used in problem 5 to account for sorting separately from traversal and to avoid claiming that every chain forces worst-case sorting.

11. Python 3.13, *Built-in Functions*, `round`. <https://docs.python.org/3.13/library/functions.html#round> (accessed 2026-12-08). "Return number rounded to ndigits precision after the decimal point." Used after `020-11` to distinguish rounding a numeric value from formatting trailing zeros.
12. National Institute of Standards and Technology, *Prefixes for binary multiples*. <https://physics.nist.gov/cuu/Units/binary.html> (accessed 2026-12-08). "1 MiB = 2²⁰ B = 1 048 576 B"; "1 MB = 10⁶ B = 1 000 000 B". Used in the memory conversion and the clarification of Chapter 25's quoted unit.

**Secondary sources to expand with**

- Oscar Levin, *Discrete Mathematics: An Open Introduction*, chapter 4 (the same free book as primary sources 1 and 2): planar graphs, colouring, Euler paths, with exercises and solutions.
- The main tutorial's [CS foundations 1: complexity and data structures](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md): the same ideas at the next level, with breadth-first and depth-first search, topological sorting for autograd, and measured tables next to operation counts.
- The main tutorial's [Chapter 25: efficient attention](../../../tutorial/25_efficient_attention_and_ssms.md): what the n² of this lesson costs on a real machine and what is done about it.

**Unverified**

- The original description of the in-degree procedure for topological ordering is usually credited to A. B. Kahn (1962). That paper was not opened today, so the credit is recorded here and not stated in the lesson. Two standard print textbooks (Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*; Lehman, Leighton and Meyer, *Mathematics for Computer Science*) cover this lesson's topics in depth; they were not opened today and are not cited for any statement.
