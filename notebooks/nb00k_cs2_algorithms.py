# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0k-CS2: The lesson's algorithms, traced one step at a time
#
# Companion to [Algorithms & Data Structures, Part 2](../tutorial/00_cs_foundations_2_algorithms.md).
# The lesson's code lives in `code/cs/cs2.py`: one small function or class per technique, and a dictionary `SNIPPETS` holding the exact few-line program printed in each lesson section. This notebook imports that file (nothing is copied).
#
# Reading an algorithm's code tells you what it *says*. Watching its variables change tells you what it *does*. So this notebook runs the lesson's own functions under a small **tracer**: a helper that asks Python to report after every executed line, and prints the line together with the variables that just changed. You change the input, the real function runs, and you read its state step by step.
#
# **What you can tinker with**
# - the list given to merge sort (call tree and comparison count)
# - the jobs of the greedy interval scheduler, and the coins and amount where greedy fails and dynamic programming does not
# - Huffman weights; the beam-search tree and width
# - two strings for the edit-distance table (drawn as a grid); the knapsack items and capacity, with the update direction reversed on purpose
# - `n` for memoized Fibonacci; the numbers and target of the backtracking search
# - the stream, capacity and seed of reservoir sampling (with a fairness check over many seeds, plotted); the stream of Misra–Gries
# - float32 values for Kahan summation; base and exponent for binary exponentiation
# - a weighted graph and heuristic for Dijkstra / A*; union–find operations; pattern and text for KMP
# - the tokens of a BPE merge loop; the list and rank of quickselect; probabilities and threshold for top-p
# - operations on an LRU cache and a token-bucket rate limiter
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk. The lesson's `benchmark()` (which writes a JSON file and a figure) is never called, and the `concurrency` snippet (threads and spawned data-loader worker processes) stays in the lesson.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code and build the tracer
#
# Three helpers are defined here.
#
# - `show_item(name)` prints one lesson snippet and what it prints when the lesson's own `cs2.run_item` runs it.
# - `trace(fn, *args, watch=(...))` calls `fn(*args)` and, after each executed line of `fn`, prints that line and every watched variable whose value changed. `watch` is a tuple of names (or small expressions such as `"self.p"`).
# - `trace(fn, *args, calls=("name",))` prints, for a recursive function, each **call** with its arguments and each **return** value, indented by depth.
#
# The tracer uses `sys.settrace`, the hook Python debuggers are built on. It reads variables; it never changes them, so the function computes exactly what it computes without tracing.
#
# **Say it aloud:** `sys.settrace(tracer)` is "from now on, call `tracer` every time a function is entered or a line is about to run".

# %%
import sys
sys.path.insert(0, "../code/cs")       # the lesson's script lives here
sys.path.insert(0, ".")

import contextlib
import io
import linecache
import math
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import cs2
# %matplotlib inline


def show_item(name):
    """Print a lesson snippet and the output of the lesson's own runner for it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cs2.run_item(name)
    print(f"--- lesson snippet '{name}' ---")
    print(cs2.SNIPPETS[name])
    print("--- what it prints ---")
    print(buf.getvalue().rstrip())


def show(v):
    """A short, stable text form of a value (floats to ten significant digits)."""
    if isinstance(v, np.ndarray):
        return show(v.tolist())
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    if isinstance(v, list):
        return "[" + ", ".join(show(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(show(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{show(k)}: {show(x)}" for k, x in v.items()) + "}"
    return repr(v)


def trace(fn, *args, watch=(), calls=(), note=None, max_lines=70, **kwargs):
    """Run fn(*args, **kwargs) from the lesson's file and print its state as it runs.

    watch: names/expressions looked up in fn's local variables after every line;
           a line is printed when at least one of them changed.
    calls: names of functions (fn itself or functions defined inside it) whose
           calls and return values are printed, indented by recursion depth.
    note:  optional function(locals) -> text appended to each printed call.
    """
    target = fn.__code__
    filename = target.co_filename
    printed, depth = [0], [0]

    def say(text):
        printed[0] += 1
        if printed[0] <= max_lines:
            print(text)
        elif printed[0] == max_lines + 1:
            print(f"   ... (more than {max_lines} lines; pass max_lines= to see the rest)")

    def snapshot(frame):
        now = {}
        for expr in watch:
            try:
                now[expr] = show(eval(expr, {}, frame.f_locals))
            except Exception:           # the variable does not exist yet
                pass
        return now

    def follow(state):
        def step(frame, event, arg):
            if state["watching"] and event in ("line", "return"):
                now = snapshot(frame)
                changed = [f"{k} = {v}" for k, v in now.items() if state["seen"].get(k) != v]
                if changed and state["line"] is not None:
                    src = linecache.getline(filename, state["line"]).strip()
                    src = src if len(src) <= 56 else src[:53] + "..."
                    say(f"{'   ' * state['depth']}{src:<56} | " + ",  ".join(changed))
                state["seen"], state["line"] = now, frame.f_lineno
            if event == "return" and state["is_call"]:
                depth[0] -= 1
                say(f"{'   ' * depth[0]}return {show(arg)}")
            return step
        return step

    def tracer(frame, event, arg):
        code = frame.f_code
        if event != "call" or code.co_filename != filename:
            return None
        is_call = code.co_name in calls
        if code is not target and not is_call:
            return None
        if is_call:
            names = code.co_varnames[:code.co_argcount]
            text = f"{'   ' * depth[0]}call {code.co_name}(" + ", ".join(f"{n}={show(frame.f_locals[n])}" for n in names) + ")"
            say(text + (f"   {note(frame.f_locals)}" if note else ""))
            depth[0] += 1
        return follow({"seen": {}, "line": None, "depth": depth[0], "is_call": is_call, "watching": code is target})

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = fn(*args, **kwargs)
    finally:
        sys.settrace(old)
    print("result:", show(result))
    return result


print("number of lesson snippets:", len(cs2.SNIPPETS))
print("their names:", ", ".join(cs2.SNIPPETS))
print()
print("a first trace, of the lesson's two_sum (find two positions whose values add up to the target):")
_ = trace(cs2.two_sum, [1, 2, 4], 6, watch=("j", "x", "seen"))

# %% [markdown]
# **What to notice.** Read a trace line as: *the code on the left has just run; the values on the right are what changed*. In the first trace, `seen` is a dictionary from a value to the position where it was seen. For each new `x` the function asks "is `target - x` already in `seen`?": one dictionary lookup instead of a scan over all earlier items. The last line of every trace is the function's return value. One rule to remember for all the traces below: a variable is shown only when its value **changed**. If a loop assigns the same value twice in a row (the same `x` again, or a random draw that repeats), no new line appears for it. A source line that holds two statements can appear twice, once for each change.

# %% [markdown]
# ## Step 1 (lesson §1): divide and conquer: merge sort
#
# **Divide and conquer** solves a problem by splitting it into smaller copies of itself, solving those, and combining the answers. Merge sort splits a list in half, sorts each half by calling itself, then **merges** two sorted halves by repeatedly taking the smaller front item. A list of length zero or one is already sorted: that is the **base case** that stops the recursion.
#
# We trace the calls and returns. Then we count comparisons by sorting `Key` objects whose `<=` adds one to a counter.
#
# **Say it aloud:** `merge_sort(a[:m]), merge_sort(a[m:])` is "sort the left half, sort the right half".
#
# **Predict first:** for `[4, 1, 3, 2]`, write the tree of calls. How many times is `merge_sort` called in total? How many comparisons does the lesson's worked example count?

# %%
a = [4, 1, 3, 2]                        # <- edit me

_ = trace(cs2.merge_sort, a, calls=("merge_sort",))


class Key:
    """A number whose <= comparison is counted."""
    count = 0

    def __init__(self, v):
        self.v = v

    def __le__(self, other):
        Key.count += 1
        return self.v <= other.v


Key.count = 0
out = cs2.merge_sort([Key(v) for v in a])
print(f"\ncomparisons made while sorting {a}: {Key.count}   (n = {len(a)}, n*log2(n) = {len(a) * math.log2(len(a)):.1f})")
print()
show_item("merge")

# %% [markdown]
# **What to notice.** Indentation is recursion depth. Every call on a list of two or more items makes two deeper calls and then returns a merged, sorted list; every call on a single item returns at once. No sorting happens on the way *down*; all the work is in the merges on the way back *up*. The comparison count for the default list is the lesson's count for its worked example.

# %% [markdown]
# ## Step 2 (lesson §3): a greedy choice that is right, and one that is wrong
#
# A **greedy** algorithm makes the locally best-looking choice and never takes it back. Sometimes that is provably optimal, sometimes not.
#
# *Right:* to fit the most non-overlapping jobs, sort by **finish time** and take every job that starts no earlier than the last chosen finish. The lesson's `cs2.intervals` does this; each job is a pair `(start, stop)`.
#
# *Wrong:* to make change with the fewest coins, "take the largest coin that fits" can lose. We run that greedy rule (written here, because the lesson only describes it) against the lesson's exact dynamic program `cs2.min_coins`.
#
# **Say it aloud:** `if start >= end` is "if this job starts at or after the end of the last job we took".
#
# **Predict first:** for jobs `(0,3)`, `(0,1)`, `(1,2)`, which jobs are taken? For coins 1, 3, 4 and amount 6, how many coins does largest-first use, and what is the true minimum?

# %%
jobs = [(0, 3), (0, 1), (1, 2)]         # <- edit me (start, stop) pairs
_ = trace(cs2.intervals, jobs, watch=("start", "stop", "end", "out"))

coins, amount = [1, 3, 4], 6            # <- edit me
left, picked = amount, []
for coin in sorted(coins, reverse=True):
    while coin <= left:
        picked.append(coin)
        left -= coin
        print(f"largest-first: take {coin}, remaining {left}")
print(f"largest-first uses {len(picked)} coins: {picked}" if left == 0 else f"largest-first got stuck with {left} left")
print(f"the true minimum (lesson's min_coins) is {cs2.min_coins(coins, amount)} coins")
print()
show_item("greedy")

# %% [markdown]
# **What to notice.** In the interval trace the jobs arrive in order of finish time, not in the order you typed them; the long job arrives last and is rejected because it starts before the current `end`. For coins, largest-first commits to the biggest coin and then has to pay with small ones, while two middle coins would have done. The same *style* of algorithm is optimal for one problem and wrong for another: a greedy rule needs a proof (the lesson's exchange argument), not just a plausible story.

# %% [markdown]
# ## Step 3 (lesson §4): Huffman coding: merge the two lightest, repeat
#
# Huffman's algorithm builds an optimal prefix code. Keep all weights in a min-heap; repeatedly remove the two smallest, add them, and push the sum back. The sum of all the merged weights is the total cost: the sum over symbols of weight times code length.
#
# **Say it aloud:** `w = heapq.heappop(h) + heapq.heappop(h)` is "w is the two smallest weights, added".
#
# **Predict first:** for weights 5, 2, 1, 1, which pairs are merged, in which order, and what is the total?

# %%
weights = [5, 2, 1, 1]                  # <- edit me
total = trace(cs2.huffman_cost, weights, watch=("h", "w", "total"))
print(f"average code length = total / sum of weights = {total} / {sum(weights)} = {total / sum(weights):.6f}")
print()
show_item("huffman")

# %% [markdown]
# **What to notice.** `h` is a heap (Step 13 of the CS1 notebook): its first item is always the smallest, but it is not sorted. Each loop turn shortens the heap by one, so `n` weights need `n - 1` merges. A weight that is merged early takes part in many later sums; that is how rare symbols end up with long codes and frequent ones with short codes.

# %% [markdown]
# ## Step 4 (lesson §5): beam search: keep the best few prefixes
#
# The tree maps a prefix (a string) to its possible next symbols with their probabilities. **Beam search** of width `B` extends every kept prefix by every next symbol, scores each by the product of probabilities, and keeps only the `B` best. Width one is plain greedy decoding.
#
# **Say it aloud:** `beam = sorted(...)[:width]` is "sort the candidates, best first, and keep the first width of them".
#
# **Predict first:** with width 1, which first symbol is kept, and what is the final sequence and its probability? With width 2, does the answer change?

# %%
tree = {"": [("a", .6), ("b", .4)],
        "a": [("x", .5), ("y", .5)],
        "b": [("x", .9), ("y", .1)]}    # <- edit me
depth = 2                               # <- edit me

for width in [1, 2]:                    # <- edit me
    print(f"width {width}:")
    _ = trace(cs2.beam_paths, tree, width, depth, watch=("beam",))
print()
print("every complete path, best first:",
      show(sorted(((p * q, s + t) for s, p in tree[""] for t, q in tree[s]), key=lambda x: -x[0])))
print()
show_item("beam")

# %% [markdown]
# **What to notice.** Each trace line is the beam after one depth. With width one, the first step keeps only the more probable first symbol, and the best complete path (which starts with the *other* symbol) is thrown away before it can be scored: compare the width-one result with the first entry of "every complete path". Width two keeps both prefixes and finds it. A wider beam costs more work per step and is still not a guarantee in general: this example refutes greedy; it does not prove any fixed width optimal.

# %% [markdown]
# ## Step 5 (lesson §6): dynamic programming: fill a table of smaller answers
#
# **Dynamic programming** (DP) names a **state** (here: an amount of money `v`), writes the answer for a state in terms of answers for smaller states (a **recurrence**), and fills a table from small to large. For coins: `d[v] = 1 + min(d[v - c])` over every coin `c` that fits, with `d[0] = 0` and `inf` for amounts that cannot be made.
#
# **Say it aloud:** `d[v] = min(1 + d[v - c] for c in coins if c <= v)` is "the fewest coins for v is one coin plus the fewest for what is left, taking the best coin".
#
# **Predict first:** fill the table for coins 1, 3, 4 and amounts 0 to 6 by hand. Which three candidates are compared at amount 6?

# %%
coins, amount = [1, 3, 4], 6            # <- edit me
_ = trace(cs2.min_coins, coins, amount, watch=("v", "d"))

print(f"\nthe candidates compared at amount {amount}:")
for c in coins:
    if c <= amount:
        print(f"   use coin {c}: 1 + d[{amount} - {c}] = 1 + {cs2.min_coins(coins, amount - c)} = {1 + cs2.min_coins(coins, amount - c)}")
print("a state that cannot be reached: min_coins([2], 3) =", cs2.min_coins([2], 3))
print()
show_item("dp")

# %% [markdown]
# **What to notice.** The table `d` starts as zero followed by `inf` and is filled left to right; each new entry only reads entries to its left, which are already final. That ordering is the whole trick: every sub-answer is computed once and reused. The candidates at the last amount show the recurrence choosing the best coin, including the choice greedy missed in Step 2. An amount no combination can make stays `inf`.

# %% [markdown]
# ## Step 6 (lesson §7): edit distance, one table cell at a time
#
# **Edit distance** between a reference `a` and a hypothesis `b` is the fewest single-character insertions, deletions and substitutions that turn one into the other. The state is a pair `(i, j)`: "the first `i` characters of `a` against the first `j` characters of `b`". Each cell takes the cheapest of three neighbours:
#
# - the cell above plus one (delete a character of `a`),
# - the cell to the left plus one (insert a character of `b`),
# - the diagonal cell plus one if the two characters differ, plus zero if they match.
#
# **Say it aloud:** `d[i-1, j-1] + (x != y)` is "the diagonal cell, plus one if x and y differ" (Python counts `True` as one).
#
# **Predict first:** for `cat` against `cut`, what are the first row and first column? What is the bottom-right cell?

# %%
ref, hyp = "cat", "cut"                 # <- edit me (keep them short to read the trace)

d = trace(cs2.edit_table, ref, hyp, watch=("i", "x", "j", "y", "d[i]"), max_lines=60)
distance = int(d[-1, -1])
print(f"edit distance = bottom-right cell = {distance};  character error rate = {distance} / {len(ref)} = {distance / len(ref):.6f}")

fig, ax = plt.subplots(figsize=(1.1 * (len(hyp) + 2), 0.9 * (len(ref) + 2)))
ax.imshow(d, cmap="Blues")
for i in range(d.shape[0]):
    for j in range(d.shape[1]):
        ax.text(j, i, int(d[i, j]), ha="center", va="center", color="black", fontsize=12)
ax.set_xticks(range(len(hyp) + 1)); ax.set_xticklabels(["(empty)"] + list(hyp))
ax.set_yticks(range(len(ref) + 1)); ax.set_yticklabels(["(empty)"] + list(ref))
ax.set_xlabel("hypothesis prefix"); ax.set_ylabel("reference prefix")
ax.set_title("d[i, j]: edits between prefixes", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("edit")

# %% [markdown]
# **What to notice.** The first row and column are just 0, 1, 2, ...: turning an empty string into `j` characters takes `j` insertions. After that, the trace visits the cells row by row: `x` and `y` are the two characters compared, and `d[i]` is the row being filled (when a new row starts it still holds zeros beyond its first entry; each later line shows it with one more cell written; a cell whose correct value is zero looks unchanged, so the tracer prints no line for it). Where the characters match, the value is copied from the diagonal at no cost; where they differ, one is added to the cheapest neighbour. The answer is the bottom-right cell. Dividing by the reference length gives the character error rate; the same table over words gives the word error rate used for speech and translation.

# %% [markdown]
# ## Step 7 (lesson §9): knapsack, and why the loop runs backwards
#
# **0/1 knapsack:** each item has a weight and a value and may be taken at most once; maximize value within a weight capacity. The lesson keeps one row `d`, where `d[c]` is the best value with capacity `c`, and for each item updates `d[c] = max(d[c], d[c - w] + v)` with `c` going **downward**.
#
# We trace the lesson's function. Then we run the same update with `c` going **upward** (written here, as a deliberate mistake) to see what the direction protects.
#
# **Say it aloud:** `d[c] = max(d[c], d[c - w] + v)` is "either skip this item, or take it and add its value to the best for the capacity that is left".
#
# **Predict first:** for items `(2,3)`, `(3,4)`, `(4,5)` (weight, value) and capacity 5, what is the best value? For the single item `(2,3)` and capacity 4, what should `d` be, given the item can be used once?

# %%
items, capacity = [(2, 3), (3, 4), (4, 5)], 5   # <- edit me: (weight, value) pairs
_ = trace(cs2.knapsack, items, capacity, watch=("w", "v", "c", "d"))

one_item, cap = [(2, 3)], 4             # <- edit me
print(f"\nlesson's direction (downward) for {one_item}, capacity {cap}: {cs2.knapsack(one_item, cap)}")
up = [0] * (cap + 1)
for w, v in one_item:
    for c in range(w, cap + 1):         # the WRONG direction for 0/1 knapsack: upward
        up[c] = max(up[c], up[c - w] + v)
        print(f"   upward: c = {c}: d[{c}] = max(d[{c}], d[{c - w}] + {v}) -> {up}")
print(f"upward direction gives {up}: at capacity {cap} the single item was counted {up[cap] // one_item[0][1]} times")
print()
show_item("knapsack")

# %% [markdown]
# **What to notice.** Going downward, `d[c - w]` is always a value from *before* this item was considered, so the item is added at most once. Going upward, `d[c - w]` may already include the item, so it gets taken again: that solves a different problem (unlimited copies of each item). In the trace, watch `d` after each item: these are the rows of the lesson's worked example. The last entry is the best value for the full capacity.

# %% [markdown]
# ## Step 8 (lesson §10): memoization: remember each answer the first time
#
# Fibonacci is defined by `f(k) = f(k-1) + f(k-2)` with `f(0) = 0`, `f(1) = 1`. Computed naively, the same sub-answers are recomputed again and again. **Memoization** stores each result under its argument, so the function body runs once per distinct argument. The lesson's `cs2.memo_fib(n)` wraps the inner function `f` in `functools.cache` and returns the answer together with the number of cache **misses** (calls that had to do the work).
#
# The tracer below prints a line only when the *body* of `f` runs. A cache hit never enters the body, so it is invisible in the trace.
#
# **Say it aloud:** `@cache` is "wrap this function so that repeated calls with the same argument return the stored result".
#
# **Predict first:** for `n = 6`, how many times does the body of `f` run? How many calls would the naive version make?

# %%
n = 6                                   # <- edit me

answer, misses = trace(cs2.memo_fib, n, calls=("f",))


def naive_calls(k):
    """Number of calls a Fibonacci without a cache makes for f(k)."""
    return 1 if k < 2 else 1 + naive_calls(k - 1) + naive_calls(k - 2)


print(f"\nf({n}) = {answer}; body ran {misses} times (cache misses); without the cache: {naive_calls(n)} calls")
for k in [10, 20, 25]:
    print(f"   n = {k}: with cache {cs2.memo_fib(k)[1]} body runs, without {naive_calls(k)} calls")
print()
show_item("memo")

# %% [markdown]
# **What to notice.** The trace is one straight descent, not a tree: `f(6)` needs `f(5)`, which needs `f(4)`, and so on down to the base cases. On the way back up, each second request (`f(k-2)`) is already stored and returns without a trace line. The body runs once per distinct argument, `n + 1` times, while the uncached call count grows explosively. This is the same table as Step 5, filled top-down on demand instead of bottom-up in a loop.

# %% [markdown]
# ## Step 9 (lesson §12): backtracking with pruning
#
# **Backtracking** explores choices one at a time: for each number, first try *leaving it out*, then try *taking it*. A branch is **pruned** (abandoned at once) when it provably cannot reach the target: the running total already exceeds it, or even adding every remaining number would fall short. The lesson's `cs2.subsets_sum(a, target)` finds every subset of nonnegative numbers that adds up to the target; its inner function is `visit(i, total, chosen)`.
#
# The tracer prints each call of `visit`; the note beside it evaluates the lesson's pruning test for that call so you can see why a branch stops.
#
# **Say it aloud:** `total + sum(a[i:]) < target` is "even if I take everything that is left, I cannot reach the target".
#
# **Predict first:** for `[2, 3, 5]` and target 5, which subsets work? Does the branch that takes 2 and 5 get explored to the end?

# %%
numbers, target = [2, 3, 5], 5          # <- edit me (nonnegative numbers)


def why(local):
    i, total, a, tgt = local["i"], local["total"], local["a"], local["target"]
    if total > tgt:
        return f"<- pruned: total {total} > target {tgt}"
    if total + sum(a[i:]) < tgt:
        return f"<- pruned: {total} + everything left {sum(a[i:])} < target {tgt}"
    if i == len(a):
        return "<- leaf: SOLUTION" if total == tgt else "<- leaf: not the target"
    return f"(next decision: number {a[i]})"


def count_visits(a, tgt):
    """How many times the lesson's visit() is entered, counted from a silent trace."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trace(cs2.subsets_sum, a, tgt, calls=("visit",), max_lines=10 ** 6)
    return sum(line.strip().startswith("call visit") for line in buf.getvalue().splitlines())


solutions = trace(cs2.subsets_sum, numbers, target, calls=("visit",), note=why)
print(f"solutions found: {solutions}")
print(f"calls of visit: {count_visits(numbers, target)}; a search with no pruning at all would make {2 ** (len(numbers) + 1) - 1}"
      f" (every node of the decision tree, {2 ** len(numbers)} of them leaves)")
print()
show_item("backtrack")

# %% [markdown]
# **What to notice.** `i` is the position of the number being decided, `total` the sum so far, `chosen` the numbers taken. Under every call that is not pruned and not a leaf there are two deeper calls: first without the number, then with it. Pruned calls return immediately, so everything below them is never visited. Compare the two counts in the last line: with the default numbers every cut happens at the very last level, where there is nothing below to save, so the counts are equal; pruning pays when a branch is cut *early*, which Try it 3 measures on a longer list. Pruning must be *exact*: it may only cut branches that provably contain no solution, which is why the function insists on nonnegative numbers.

# %% [markdown]
# ## Step 10 (lesson §13): reservoir sampling: a fair sample of a stream of unknown length
#
# Keep `k` items from a stream without knowing how long it is. The first `k` items fill the **reservoir**. Item number `i` (counting from zero) after that draws a random integer `j` from `0` to `i`; if `j < k` it replaces slot `j`, otherwise it is dropped. The claim: at every moment each item seen so far is in the reservoir with the same probability.
#
# We trace one run, then test the claim: run many seeds and count how often each stream position ends up kept.
#
# **Say it aloud:** `j = rng.randrange(i + 1)` is "j is a random whole number from zero up to and including i".
#
# **Predict first:** for a stream of 8 items and `k = 3`, what fraction of runs should keep position 0? Position 7? Are early items favoured?

# %%
stream, k, seed = list(range(8)), 3, 0  # <- edit me
_ = trace(cs2.reservoir, stream, k, seed, watch=("i", "x", "j", "out"))

n_seeds = 4000                          # <- edit me
kept = Counter(x for s in range(n_seeds) for x in cs2.reservoir(stream, k, seed=s))
expected = k / len(stream)
print(f"\nover {n_seeds} seeds, each position should be kept in k/n = {k}/{len(stream)} = {expected:.4f} of the runs")
for x in stream:
    print(f"   position {x}: kept in {kept[x]:>5} runs = {kept[x] / n_seeds:.4f}")
print(f"largest deviation from k/n: {max(abs(kept[x] / n_seeds - expected) for x in stream):.4f}"
      f"   (one standard error of such a fraction is about {math.sqrt(expected * (1 - expected) / n_seeds):.4f})")

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.bar([str(x) for x in stream], [kept[x] / n_seeds for x in stream])
ax.axhline(expected, color="r", ls="--", label=f"k/n = {expected:.3f}")
ax.set_xlabel("stream item"); ax.set_ylabel("fraction of runs kept"); ax.legend(fontsize=8)
ax.set_title(f"reservoir of {k} from {len(stream)} items, {n_seeds} seeds", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("reservoir")

# %% [markdown]
# **What to notice.** In the trace, the first `k` items go straight in. After that each item draws `j`; when `j` is a valid slot the item overwrites it, and when `j` is too large nothing changes (the line shows `j` but no new `out`; and if a draw happens to repeat the previous `j`, the tracer shows no line for it at all). Later items are admitted less often (probability `k / (i + 1)`), which exactly balances the fact that earlier items have had more chances to be overwritten. The bars agree with `k/n` to within a few standard errors: no position is favoured. A fixed seed makes one run repeatable; fairness is a statement about many runs.

# %% [markdown]
# ## Step 11 (lesson §18): heavy hitters with Misra–Gries
#
# Find the items that occur very often in a stream using only a few counters. With parameter `k` the algorithm keeps at most `k - 1` counters. A new item either increments its counter, or takes a free counter, or (if none is free) **every counter is reduced by one** and counters that reach zero are dropped. Guarantee: every item occurring more than `N / k` times in a stream of length `N` is still among the counters at the end. The counts themselves are underestimates, so a second exact pass verifies.
#
# **Say it aloud:** `c = {y: n - 1 for y, n in c.items() if n > 1}` is "take one off every counter and drop the ones that reach zero".
#
# **Predict first:** for the stream `abacada` with `k = 3`, which letters remain at the end? Is every remaining letter truly a heavy hitter?

# %%
stream = list("abacada")                # <- edit me
k = 3                                   # <- edit me (at most k - 1 counters)

candidates = trace(cs2.misra_gries, stream, k, watch=("x", "c"))
print(f"\nstream length N = {len(stream)}; threshold N/k = {len(stream) / k:.3f}")
for x in candidates:
    print(f"   candidate {x!r}: counter {candidates[x]}, true count {stream.count(x)}, above the threshold? {stream.count(x) > len(stream) / k}")
print("true heavy hitters:", sorted(x for x in set(stream) if stream.count(x) > len(stream) / k))
print()
show_item("heavy")

# %% [markdown]
# **What to notice.** Follow `c`. When a third distinct letter arrives and both counters are in use, the new letter is not stored; instead everything loses one, which can empty the table. A counter never exceeds the true count. The guarantee runs one way only: every true heavy hitter is among the candidates, but a candidate need not be a heavy hitter (the last letter to arrive can sit there with a small count). Hence the exact second pass in the output.

# %% [markdown]
# ## Step 12 (lesson §19): Kahan summation: carry the lost low digits along
#
# A 32-bit float has about seven significant decimal digits. Near one hundred million, neighbouring float32 values are eight apart, so adding one changes nothing: the one is rounded away. **Kahan summation** keeps a second variable `c`, the **compensation**, holding what the last addition lost, and feeds it back into the next term.
#
# **Say it aloud:** `c = (t - s) - y` is "what the sum actually grew by, minus what we meant to add": the rounding error, with its sign.
#
# **Predict first:** adding eight ones to `1e8` in float32, one at a time, what does the plain loop return? What should the exact answer be?

# %%
values = np.array([1e8] + [1.0] * 8, dtype=np.float32)   # <- edit me

print("spacing between neighbouring float32 values at 1e8:", float(np.spacing(np.float32(1e8))))
s = np.float32(0)
for x in values:
    s = np.float32(s + x)
print("plain float32 loop:", show(s))
print("Kahan, traced:")
result = trace(cs2.kahan, values, watch=("x", "y", "t", "c", "s"))
print("exact sum of the same inputs (math.fsum):", show(math.fsum(map(float, values))))
print()
show_item("kahan")

# %% [markdown]
# **What to notice.** In the trace, `x` is shown once for the large value and once for the first one (the later ones are the same value, so they are not repeated); `y` is the next term *plus what was lost before* (minus `c`); `t` is the new rounded sum; `c` then records how far `t` fell short. For the first few ones, `t` does not move and the debt in `c` grows by one each time. When the accumulated `y` is large enough to cross a rounding boundary, `t` jumps by a whole float32 step and `c` is settled accordingly. The plain loop loses every one; Kahan returns the exact sum of these inputs. Two float variables instead of one buy back the lost digits.

# %% [markdown]
# ## Step 13 (lesson §21): binary exponentiation: square, and multiply when the bit is one
#
# To compute `a**n`, read the exponent `n` in binary from its lowest bit. Keep squaring the base (`a`, `a**2`, `a**4`, `a**8`, ...) and multiply the result by the current base whenever the current bit of `n` is one.
#
# **Say it aloud:** `n & 1` is "the lowest binary digit of n"; `n >>= 1` is "shift n right by one bit", that is, halve it and drop the remainder.
#
# **Predict first:** for `3**5` (five is `101` in binary), which powers of three get multiplied into the result? How many loop turns are needed, compared with multiplying by three five times?

# %%
base, exponent = 3, 5                   # <- edit me
print(f"exponent {exponent} in binary: {exponent:b}")
r = trace(cs2.binary_power, base, exponent, watch=("n", "a", "out"))
print(f"check: {base}**{exponent} = {base ** exponent}; loop turns = number of binary digits = {exponent.bit_length()}")

modulus = 7                             # <- edit me
print(f"\nwith a modulus (every product reduced mod {modulus}):")
r = trace(cs2.binary_power, base, exponent, modulus, watch=("n", "a", "out"))
print(f"check: pow({base}, {exponent}, {modulus}) = {pow(base, exponent, modulus)}")
big = 10 ** 18
print(f"an exponent of {big:,} needs only {big.bit_length()} loop turns")
print()
show_item("binexp")

# %% [markdown]
# **What to notice.** `a` runs through the repeated squares; `out` picks up exactly the squares whose bit in `n` is one; `n` loses one bit per turn until it is zero. The number of turns is the number of binary digits of the exponent, so the work grows with the *logarithm* of `n`. With a modulus, every intermediate number stays small. The same loop works for anything with an associative multiplication, matrices included.

# %% [markdown]
# ## Step 14 (lesson §22): Dijkstra and A*: shortest paths with a priority queue
#
# The graph maps each node to a list of `(neighbour, weight)` edges; weights must be nonnegative. `dist` holds the best known distance to each node found so far. The heap holds `(priority, distance, node)` triples; the node with the smallest priority is expanded next, and each of its edges is **relaxed**: if going through it is shorter than what `dist` holds, `dist` is lowered and a new heap entry is pushed. Old entries for the same node stay in the heap and are skipped when popped (**stale** entries).
#
# For plain Dijkstra the priority is the distance `g`. **A\*** adds a **heuristic** `h(node)`, an estimate of the remaining distance to the goal, so the priority is `g + h`.
#
# **Say it aloud:** `if ng < dist.get(v, math.inf)` is "if the new distance to v beats the best known one (infinity if v is new)".
#
# **Predict first:** from `s` to `t` with edges s→a (2), s→t (5), a→t (1): what is the shortest distance? Which entry in the heap becomes stale?

# %%
graph = {"s": [("a", 2), ("t", 5)], "a": [("t", 1)], "t": []}   # <- edit me
start, goal = "s", "t"                  # <- edit me
h_values = {"s": 3, "a": 1, "t": 0}     # <- edit me (estimated remaining distance to the goal)

print("Dijkstra (priority = distance so far):")
_ = trace(cs2.shortest, graph, start, goal, watch=("u", "g", "dist", "heap"))
print("\nA* (priority = distance so far + heuristic):")
_ = trace(cs2.shortest, graph, start, goal, h_values.__getitem__, watch=("u", "g", "dist", "heap"))
print()
show_item("dijkstra")

# %% [markdown]
# **What to notice.** Each "pop" line shows the node `u` being expanded and its distance `g`; each "push" line shows `dist` improving and the heap growing. The goal is first reached by the direct edge, then a cheaper route through the middle node lowers `dist[goal]` and pushes a second entry; the function returns when the goal is *popped*, not when it is first seen, and the older, more expensive entry is left behind in the heap as stale. With the heuristic, the heap's first numbers change (they include the estimate) but the answer does not, because this heuristic never overestimates and is consistent.

# %% [markdown]
# ## Step 15 (lesson §23): union–find: who is in the same group?
#
# **Union–find** tracks a partition of items into groups. Each item has a parent pointer `p[x]`; following parents leads to the group's **representative** (an item that is its own parent). `union(a, b)` links the representative of the smaller group under the larger one (`size` records group sizes) and returns `False` if the two were already together. `find(x)` also shortens the path as it walks: each visited node is re-pointed to its grandparent (**path halving**).
#
# **Say it aloud:** `self.p[x] = self.p[self.p[x]]` is "point x at its grandparent".
#
# **Predict first:** after `union(0,1)`, `union(2,3)`, `union(1,2)`, how many groups are there among four items? What does `union(0,3)` return?

# %%
n_items = 4                             # <- edit me
operations = [(0, 1), (2, 3), (1, 2), (0, 3)]   # <- edit me

u = cs2.UnionFind(n_items)
print(f"start:        parents p = {u.p}   sizes = {u.size}")
for a_, b_ in operations:
    merged = u.union(a_, b_)
    groups = len({u.find(i) for i in range(n_items)})
    print(f"union({a_}, {b_}) -> {str(merged):<5}  parents p = {u.p}   sizes = {u.size}   groups = {groups}")

chain = cs2.UnionFind(5)
chain.p = [0, 0, 1, 2, 3]               # <- edit me: a hand-made chain 4 -> 3 -> 2 -> 1 -> 0
print(f"\na long chain of parents: p = {chain.p}; now find(4), traced:")
_ = trace(chain.find, 4, watch=("x", "self.p"))
print()
show_item("union")

# %% [markdown]
# **What to notice.** A union changes exactly one parent pointer and one size. The last union in the default list returns `False` and changes nothing: both items already have the same representative. In the chain, `find` walks up two steps at a time and rewrites pointers as it goes, so the chain is about half as long afterwards: the next `find` on the same items is cheaper. Unions of balanced sizes plus this shortening are what make both operations nearly constant time on average.

# %% [markdown]
# ## Step 16 (lesson §25): KMP: never re-read the text
#
# To find a pattern in a text, the naive way restarts from scratch after every mismatch. **KMP** first computes, for each position `i` of the pattern, `pi[i]`: the length of the longest proper prefix of the pattern that is also a suffix of `pattern[:i+1]`. On a mismatch after `j` matched characters, the search falls back to `j = pi[j-1]`: it keeps the part of the match that is still usable and never moves backwards in the text.
#
# **Say it aloud:** `while j and pattern[i] != pattern[j]: j = pi[j-1]` is "while there is a partial match that fails to extend, fall back to the next shorter one".
#
# **Predict first:** for the pattern `abab`, what is `pi`? In the text `ababab`, at which positions does the pattern occur?

# %%
pattern, text = "abab", "ababab"        # <- edit me

print(f"prefix function of {pattern!r}:")
pi = trace(cs2.prefix_function, pattern, watch=("i", "j", "pi"))
print(f"\nsearching {text!r} for {pattern!r}  (j = number of pattern characters matched so far):")
found = trace(cs2.kmp, text, pattern, watch=("i", "c", "j", "out"))
print("check with Python's own search:", [i for i in range(len(text)) if text.startswith(pattern, i)])
print()
show_item("strings")

# %% [markdown]
# **What to notice.** In the search trace `i` only ever goes up: each text character is read once. `j` climbs by one per matching character. When `j` reaches the pattern's length, a match is recorded and `j` drops to `pi[j-1]`, not to zero, so an overlapping second match is found without re-reading anything. The last line of the lesson snippet runs Rabin–Karp with a tiny modulus, where many hash values collide, and still gets the right positions because every hash hit is verified by comparing the actual characters.

# %% [markdown]
# ## Step 17 (lesson §27): the BPE merge loop
#
# **Byte-pair encoding** (BPE) builds a tokenizer's vocabulary: count every adjacent pair of tokens, pick the most frequent pair (ties go to the alphabetically smallest), and replace each non-overlapping occurrence, left to right, by one merged token. Repeat for a number of rounds. The lesson's `cs2.bpe` returns the final tokens, the list of merged pairs, and `scans`: the number of adjacent pairs it looked at, its unit of work.
#
# **Say it aloud:** `Counter(zip(tokens, tokens[1:]))` is "count each pair made of a token and the token after it".
#
# **Predict first:** for the tokens `a b a b` and two rounds, which pair is merged first? What are the tokens after each round? In `a a a`, how many `aa` pairs are counted, and how many merges happen?

# %%
tokens, rounds = list("abab"), 2        # <- edit me (try list("banana bandana"), 6)

for step_tokens in [tokens]:
    print("adjacent pairs before round 1:", dict(Counter(zip(step_tokens, step_tokens[1:]))))
final, history, scans = trace(cs2.bpe, tokens, rounds, watch=("scans", "pair", "tokens"))
print(f"final tokens {final}; merges in order {history}; adjacent pairs scanned {scans}")
print("\noverlapping pairs:", dict(Counter(zip("aaa", "aaa"[1:]))), "->", cs2.bpe(list("aaa"), 1)[0])
print()
show_item("bpe")

# %% [markdown]
# **What to notice.** Each round does three things, visible as three trace lines: `scans` grows by the number of adjacent pairs (one less than the number of tokens), a `pair` is chosen, and `tokens` gets shorter. Because the token list shrinks, later rounds scan less. In `aaa`, the pair `aa` is counted at two overlapping positions but can only be replaced once, left to right. This simple loop rescans everything every round; real tokenizer trainers avoid that with incremental pair counts, which is the complexity point of the lesson section.

# %% [markdown]
# ## Step 18 (lesson §28): quickselect and top-p
#
# **Quickselect** finds the item that would be at sorted position `k` (counting from zero) without sorting: pick a random **pivot** `p`, split the items into those lower than, equal to, and greater than the pivot, and continue only in the part that contains position `k`.
#
# **Top-p** (nucleus) sampling keeps the shortest list of most probable tokens whose probabilities add up to at least `p`.
#
# **Say it aloud:** `if k < len(lo): a = lo` is "if position k falls among the lower items, continue there".
#
# **Predict first:** which value is at sorted position 2 of `[4, 1, 3, 2]`? For probabilities 0.5, 0.3, 0.2 and `p = 0.7`, which token indices are kept?

# %%
data, rank, seed = [4, 1, 3, 2], 2, 0   # <- edit me (try a longer list and other seeds)
value = trace(cs2.quickselect, data, rank, seed, watch=("p", "lo", "eq", "k", "a"))
print(f"check: sorted({data})[{rank}] = {sorted(data)[rank]}")

longer = [9, 4, 7, 1, 8, 2, 6, 3, 5, 0]  # <- edit me
print(f"\na longer list, rank 7 of {longer}:")
value = trace(cs2.quickselect, longer, 7, 1, watch=("p", "lo", "eq", "k", "a"))
print(f"check: sorted(...)[7] = {sorted(longer)[7]}")

probs = [.5, .3, .2]                    # <- edit me (must sum to one)
for p_threshold in [.5, .7, .9]:        # <- edit me
    keep = cs2.top_p(probs, p_threshold)
    print(f"top-p with p = {p_threshold}: keep token indices {keep}, total mass {sum(probs[i] for i in keep):.2f}")
print()
show_item("select")

# %% [markdown]
# **What to notice.** Each quickselect turn shows the pivot `p`, the items lower than it and equal to it, and then either the answer or a smaller list `a` to continue in. When the wanted position lies in the *upper* part, `k` is reduced by the number of items discarded below, because positions are counted again from zero in the smaller list. Only one part is ever continued, which is why this is cheaper on average than sorting everything. Top-p keeps adding tokens, most probable first, until the running total reaches the threshold: a threshold exactly equal to the first probability keeps just one token.

# %% [markdown]
# ## Step 19 (lesson §31 and §32): two small machines with state: an LRU cache and a token bucket
#
# These are classes, so "the state after every step" is the object's fields after every method call.
#
# - An **LRU cache** (least recently used) holds at most `capacity` entries. Reading or writing a key makes it the most recent; when the cache is over capacity, the *least* recently used entry is evicted. `c.data` is an ordered dictionary, oldest first.
# - A **token bucket** rate limiter holds up to `capacity` tokens and refills at `rate` tokens per second. A request at time `now` is allowed if a token is available, and then uses it.
#
# **Say it aloud:** `min(self.capacity, self.tokens + (now - self.last) * self.rate)` is "refill for the time that passed, but never beyond capacity".
#
# **Predict first:** capacity-two cache: put a, put b, get a, put c. Which key is evicted? Bucket with capacity 2 and rate 1 per second: requests at times 0, 0, 0, 0.5, 1. Which are allowed?

# %%
cache_capacity = 2                      # <- edit me
ops = [("put", "a", 1), ("put", "b", 2), ("get", "a"), ("put", "c", 3), ("get", "b")]   # <- edit me

c = cs2.LRU(cache_capacity)
for op in ops:
    if op[0] == "put":
        c.put(op[1], op[2])
        print(f"put({op[1]!r}, {op[2]})   -> order oldest..newest: {list(c.data.items())}")
    else:
        got = c.get(op[1])
        print(f"get({op[1]!r}) = {got!s:<5}-> order oldest..newest: {list(c.data.items())}")

bucket_capacity, rate = 2, 1            # <- edit me
times = [0, 0, 0, .5, 1]                # <- edit me (must not go backwards)
b = cs2.TokenBucket(bucket_capacity, rate)
print(f"\nbucket starts with {b.tokens} tokens")
for t in times:
    before, last = b.tokens, b.last
    allowed = b.allow(t)
    refilled = min(b.capacity, before + (t - last) * b.rate)
    print(f"request at t = {t:<4}: refilled to min({b.capacity}, {before} + ({t} - {last})*{b.rate}) = {refilled:<4} allowed? {str(allowed):<5} tokens left {b.tokens}")
print()
show_item("lru")
print()
show_item("limiter")

# %% [markdown]
# **What to notice.** In the cache, a `get` reorders the entries without changing their number; the eviction removes the first (oldest) entry, which after the `get` is no longer the key that was inserted first. In the bucket, every request first refills according to the time since the previous request, *even when the request is then refused*: the timestamp moves forward either way, so the same waiting time is never counted twice. A burst is allowed up to the capacity; after that requests pass only as fast as the refill rate.

# %% [markdown]
# ## Step 20: the lesson's other snippets, run as they are
#
# The remaining snippets are short results rather than loops to follow (transforms, hashing, matrix iterations, bit packing). The cell runs each one through the lesson's `cs2.run_item`, so every output you see is computed now. The `concurrency` snippet is skipped on purpose: it starts threads and spawned worker processes, which belongs in a terminal (the lesson shows how), not in a notebook kernel.
#
# **Say it aloud:** "run_item of name" is "execute the lesson's snippet called name, using the lesson's functions".
#
# **Predict first:** pick two snippets from the list, read their code in the lesson, and write down what they print before you look.

# %%
already_traced = ["merge", "greedy", "huffman", "beam", "dp", "edit", "knapsack", "memo", "backtrack", "reservoir",
                  "heavy", "kahan", "binexp", "dijkstra", "union", "strings", "bpe", "select", "lru", "limiter"]
skipped = ["concurrency"]
others = [name for name in cs2.SNIPPETS if name not in already_traced + skipped]
print(f"{len(cs2.SNIPPETS)} snippets = {len(already_traced)} traced above + {len(others)} run here + {len(skipped)} skipped ({', '.join(skipped)})\n")
for name in others:
    show_item(name)
    print()

# %% [markdown]
# **What to notice.** Every block is the exact text the lesson prints (a test in `code/cs/test_cs2.py` keeps the two identical), and each output here is the lesson's "[run here]" output reproduced on your machine. If one differs from the lesson, that is worth a note in your log: it would mean the code or a library changed.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked values and re-run. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1 (Step 2 and Step 5).** With coins `[1, 5, 10, 25]` (ordinary cash), is largest-first ever worse than the dynamic program for amounts 1 to 99? Now use coins `[1, 3, 4]` and list every amount up to 20 where largest-first loses.

# %%
def largest_first(coins, amount):
    count = 0
    for coin in sorted(coins, reverse=True):
        count += amount // coin
        amount %= coin
    return count if amount == 0 else math.inf


for coin_set, top in [([1, 5, 10, 25], 99), ([1, 3, 4], 20)]:
    losses = [(v, largest_first(coin_set, v), cs2.min_coins(coin_set, v)) for v in range(1, top + 1)
              if largest_first(coin_set, v) > cs2.min_coins(coin_set, v)]
    print(f"coins {coin_set}, amounts 1..{top}: largest-first loses at {len(losses)} amounts")
    for v, g_, d_ in losses:
        print(f"   amount {v}: largest-first {g_} coins, optimum {d_}")

# %% [markdown]
# **Try it 2 (Step 6).** Predict the edit distance between `kitten` and `sitting`, and name the edits. Then check, and read one cheapest path off the table.

# %%
ref2, hyp2 = "kitten", "sitting"
d2 = cs2.edit_table(ref2, hyp2)
print(d2)
print("distance:", int(d2[-1, -1]), "| character error rate:", round(int(d2[-1, -1]) / len(ref2), 4))
i, j, path = len(ref2), len(hyp2), []
while i or j:                           # walk back from the bottom-right cell along cheapest moves
    if i and j and d2[i, j] == d2[i - 1, j - 1] + (ref2[i - 1] != hyp2[j - 1]):
        path.append(f"keep {ref2[i - 1]}" if ref2[i - 1] == hyp2[j - 1] else f"substitute {ref2[i - 1]}->{hyp2[j - 1]}")
        i, j = i - 1, j - 1
    elif j and d2[i, j] == d2[i, j - 1] + 1:
        path.append(f"insert {hyp2[j - 1]}"); j -= 1
    else:
        path.append(f"delete {ref2[i - 1]}"); i -= 1
print("one cheapest sequence of edits:", ", ".join(reversed(path)))

# %% [markdown]
# **Try it 3 (Step 9).** For the numbers `[1, 2, 3, 4, 5, 6]` and target 7, predict how many subsets work. How many calls of `visit` does the pruned search make, compared with a search that visits every node of the full decision tree?

# %%
numbers3, target3 = [1, 2, 3, 4, 5, 6], 7
sols = cs2.subsets_sum(numbers3, target3)
visits = count_visits(numbers3, target3)
full_tree = 2 ** (len(numbers3) + 1) - 1
print(f"{len(sols)} solutions: {sols}")
print(f"calls of visit with pruning: {visits}; nodes in the full decision tree: {full_tree}")

# %% [markdown]
# **Try it 4 (Step 12).** Put the large number **last**: `[1, 1, 1, 1, 1, 1, 1, 1, 1e8]` in float32. Predict the plain loop's result now. Does the order of addition matter for the plain loop? For Kahan?

# %%
for label, vals in [("large first", [1e8] + [1.0] * 8), ("large last", [1.0] * 8 + [1e8])]:
    arr = np.array(vals, dtype=np.float32)
    s = np.float32(0)
    for x in arr:
        s = np.float32(s + x)
    print(f"{label:<12}: plain loop {show(s)}   Kahan {show(cs2.kahan(arr))}   exact {show(math.fsum(map(float, arr)))}")
print("small numbers added first can accumulate into something big enough to register; Kahan is right in both orders")

# %% [markdown]
# **Try it 5 (Step 13).** How many loop turns, and how many multiplications into `out`, does `binary_power` need for exponent 1000? Predict from the binary form of 1000 before running. Then compare with the 999 multiplications of the obvious loop.

# %%
e = 1000
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    r = trace(cs2.binary_power, 2, e, watch=("n", "out"), max_lines=10 ** 6)
lines = buf.getvalue().splitlines()
turns = sum(l.startswith("n >>= 1") for l in lines)
mults = sum(l.startswith("out *= a") for l in lines)
print(f"{e} in binary is {e:b}: {e.bit_length()} digits, {bin(e).count('1')} of them ones")
print(f"loop turns counted from the trace: {turns}; multiplications into out: {mults}; result correct? {r == 2 ** e}")
print(f"the obvious loop would use {e - 1} multiplications")
