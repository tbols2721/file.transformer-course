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
# # Notebook 0k-CS1: Counting work, then timing it, step by step
#
# Companion to [CS foundations 1: Complexity and data structures](../tutorial/00_cs_foundations_1_complexity_and_data_structures.md).
# The lesson's code lives in `code/cs/cs1.py`: the functions (`merge_sort`, `doubling`, `lower_bound`, ...), a dictionary `SNIPPETS` holding the exact small program printed in each lesson section, `run_item(name)` which runs one snippet and returns what it prints, and `timed(fn, repeats, loops)` which is the lesson's stopwatch. This notebook imports that file (nothing is copied) and feeds it sizes you can change.
#
# The lesson keeps two kinds of evidence apart, and so does this notebook:
#
# - a **count** of named operations (additions, comparisons, element reads, copies). A count is exact and is the same on every machine.
# - a **timing** in milliseconds. A timing belongs to one machine, one interpreter and one moment. The numbers printed below are from the machine that last executed this notebook; yours will differ. The text never quotes a timing; it only says which column to compare with which.
#
# **What you can tinker with**
# - the list being summed, and the size of a pair loop (counted against `n(n-1)/2`)
# - the constants `c`, `C`, `n0` of a big-O / big-Theta claim, checked over a range you choose
# - the sizes `n` of a growth sweep: counted reads of a scan and of the lesson's binary search, counted pair visits, plotted on log-log axes against `n`, `log2 n` and `n**2`
# - the input of merge sort, with its comparisons counted against `n log2 n`
# - the number of appends in the toy doubling array, against a grow-by-one array, and against what CPython's list really does
# - list versus `deque` as a queue; list versus `dict`/`set` for a missing key; the keys and bucket count of a toy hash table
# - a heap's contents and the `k` of a top-k query (heap versus full sort)
# - the stopwatch's `repeats` and `loops`
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about ten seconds on a laptop CPU. Nothing is written to disk. The lesson's own `--bench` sweep (which goes up to ten million items and writes a JSON file) is deliberately not run here; this notebook stops at one million.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# We put `code/cs` on Python's search path and import `cs1`. We also define `show_item(name)`, which prints one of the lesson's snippets and then what it prints when run by the lesson's own `cs1.run_item`.
#
# **Say it aloud:** `sys.path.insert(0, "../code/cs")` is "put the folder code/cs first in the list of places Python looks for modules".

# %%
import sys
sys.path.insert(0, "../code/cs")       # the lesson's script lives here
sys.path.insert(0, ".")

import heapq
import json
import math
import platform
import random
from collections import deque
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cs1
# %matplotlib inline

print("python", platform.python_version(), "on", platform.machine())
print("number of lesson snippets:", len(cs1.SNIPPETS))
print("their names:", ", ".join(cs1.SNIPPETS))


def show_item(name):
    print(f"--- lesson snippet '{name}' ---")
    print(cs1.SNIPPETS[name])
    print("--- what it prints ---")
    print(cs1.run_item(name))


# %% [markdown]
# **What to notice.** One snippet per lesson section. `cs1.run_item` runs a snippet with Python's `exec` and captures the printed text, so the outputs you see below are produced now, not pasted in.

# %% [markdown]
# ## Step 1 (lesson §1 and §2): an algorithm, and one counted operation
#
# An **algorithm** is a finite list of steps that, for every allowed input, stops and gives an output with a stated relation to the input. Before we ask "how fast", we choose **what to count**. Here: one addition per item.
#
# **Say it aloud:** `for x in a: total += x` is "for each x in a, add x to total".
#
# **Predict first:** for `a = [3, 1, 4]`, what is the total, and how many additions happen? What about an empty list?

# %%
a = [3, 1, 4]                           # <- edit me (try [] too)

total = 0
adds = 0
print(f"start: total = {total}, adds = {adds}")
for x in a:
    total += x
    adds += 1
    print(f"read {x}: total = {total}, adds so far = {adds}")
print(f"output {total}; input length {len(a)}; additions counted {adds}")
print()
show_item("algorithm")
print()
show_item("ram")

# %% [markdown]
# **What to notice.** The number of additions equals the length of the list, whatever the values are. That sentence is a **cost function**: additions as a function of the input size `n`. The third number of the `ram` snippet is a storage count (eight bytes per word times the number of words in the model), not a Python memory report.

# %% [markdown]
# ## Step 2 (lesson §2, exercise 4): two nested loops, counted
#
# A loop inside a loop visits **pairs**. For each `i`, the inner loop visits every `j` greater than `i`. The lesson derives the count `n(n-1)/2`. We count the visits one by one and compare with the formula.
#
# **Say it aloud:** `n * (n - 1) // 2` is "n times n-minus-one, divided by two, rounded down" (it always divides exactly).
#
# **Predict first:** for `n = 5`, how many pairs `(i, j)` with `i < j` are there? If `n` doubles, does the count double?

# %%
sizes = [1, 2, 5, 10, 20, 40]           # <- edit me

for n in sizes:
    visits = 0
    for i in range(n):
        for j in range(i + 1, n):
            visits += 1
    formula = n * (n - 1) // 2
    print(f"n = {n:>3}: counted pair visits = {visits:>4}   formula n(n-1)/2 = {formula:>4}   equal? {visits == formula}")

n_small = 5                             # <- edit me
print(f"\nthe pairs for n = {n_small}:", [(i, j) for i in range(n_small) for j in range(i + 1, n_small)])
print("ratio of counts when n doubles (20 -> 40):", (40 * 39 // 2) / (20 * 19 // 2))

# %% [markdown]
# **What to notice.** Two short loop statements, but the count grows with the *square* of `n`: doubling `n` multiplies the work by about four (the printed ratio is a little above four because of the `-1`). The number of lines of code tells you nothing about the amount of work.

# %% [markdown]
# ## Step 3 (lesson §4): what "big O" and "big Theta" actually claim
#
# `T(n) = O(g(n))` means: **there exist** a positive constant `C` and a starting size `n0` such that **for every** `n >= n0`, `T(n) <= C * g(n)`. Big Omega is the same with `>=` and a positive constant `c`. Big Theta means both hold. The lesson's example is `T(n) = 5n + 9` with `g(n) = n`.
#
# **Say it aloud:** `T(n) = O(n)` is "T of n is big O of n": from some size on, T is at most a constant times n.
#
# **Predict first:** with `c = 5`, `C = 14`, `n0 = 1`, does `c*n <= 5n + 9 <= C*n` hold for every `n` from 1 to 1000? What if you tighten `C` to 6: from which `n` on does it hold?

# %%
def T(n):
    return 5 * n + 9


c, C, n0 = 5, 14, 1                     # <- edit me (try C = 6: the claim then needs a larger n0)
n_max = 1000                            # <- edit me

ns = np.arange(1, n_max + 1)
lower_ok = c * ns <= T(ns)
upper_ok = T(ns) <= C * ns
print("T(n) for n = 1..5:", T(ns[:5]).tolist())
print(f"claim: {c}*n <= T(n) <= {C}*n for every n >= {n0}")
both = (lower_ok & upper_ok)[ns >= n0]
print(f"checked for n = {n0}..{n_max}: holds everywhere? {bool(both.all())}")
if not upper_ok.all():
    first_ok = int(ns[np.argmax(np.cumsum(~upper_ok[::-1])[::-1] == 0)])
    print(f"the upper bound T(n) <= {C}*n fails for n in {ns[~upper_ok].tolist()}; it holds from n = {first_ok} on")

fig, ax = plt.subplots(figsize=(5.5, 3.4))
show = ns[:30]
ax.plot(show, T(show), "ko-", ms=3, label="T(n) = 5n + 9")
ax.plot(show, c * show, "C0--", label=f"c*n = {c}n  (lower)")
ax.plot(show, C * show, "C3--", label=f"C*n = {C}n  (upper)")
ax.axvline(n0, color="gray", lw=1, ls=":")
ax.set_xlabel("n"); ax.set_ylabel("count"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title("Theta(n): T is sandwiched between two multiples of n", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("asymptotic")

# %% [markdown]
# **What to notice.** The check over a finite range is only a check of instances; the proof is the algebra in the lesson (`9 <= 9n` for `n >= 1`, so `5n + 9 <= 14n`). The constants are not unique: a smaller `C` also works if you allow a larger `n0`. What is *not* allowed is a constant that depends on `n`.

# %% [markdown]
# ## Step 4 (lesson §5 and §30): count the reads of a scan and of a binary search
#
# Now two real algorithms on a sorted list of `n` numbers, looking for a value that is larger than every item (so both must do their maximum work):
#
# - a **linear scan** reads items one by one;
# - the lesson's `cs1.lower_bound` (binary search) reads the middle item, throws away half, and repeats.
#
# To count reads without touching the lesson's code, we hand it a `CountingList`: a list that adds one to a counter each time an item is read with `a[i]`.
#
# **Say it aloud:** `math.log2(n)` is "log base two of n": how many times you can halve n before reaching one.
#
# **Predict first:** for `n = 1000`, how many reads does the scan make? Roughly how many does binary search make? When `n` grows a thousandfold to one million, how many *more* reads does binary search need?

# %%
class CountingList(list):
    """A list that counts how many times an element is read with a[i]."""
    reads = 0

    def __getitem__(self, i):
        self.reads += 1
        return list.__getitem__(self, i)


def scan_reads(a, target):
    """Linear scan through a[0], a[1], ...; returns the number of element reads."""
    a.reads = 0
    for i in range(len(a)):
        if a[i] >= target:
            break
    return a.reads


def binary_reads(a, target):
    """The lesson's lower_bound, run on a counting list; returns (answer, reads)."""
    a.reads = 0
    answer = cs1.lower_bound(a, target)
    return answer, a.reads


growth_sizes = [10, 100, 1000, 10_000, 100_000, 1_000_000]   # <- edit me

rows = []
print(f"{'n':>9} {'scan reads':>11} {'binary reads':>13} {'log2 n':>8} {'floor(log2(n+1))':>16} {'pair visits n(n-1)/2':>21}")
for n in growth_sizes:
    a = CountingList(range(n))
    s = scan_reads(a, n)                    # target n is larger than every item: the worst case
    answer, b = binary_reads(a, n)
    assert answer == n
    pairs = n * (n - 1) // 2                # computed, not run: a count, never a timing
    rows.append((n, s, b, pairs))
    print(f"{n:>9} {s:>11} {b:>13} {math.log2(n):>8.2f} {(n + 1).bit_length() - 1:>16} {pairs:>21}")

ns_, scan_, bin_, pairs_ = map(np.array, zip(*rows))
fig, ax = plt.subplots(figsize=(6.2, 4))
ax.loglog(ns_, pairs_, "s", color="C3", label="pair visits (computed)")
ax.loglog(ns_, ns_.astype(float) ** 2 / 2, "--", color="C3", lw=1, label="prediction n²/2")
ax.loglog(ns_, scan_, "o", color="C0", label="scan reads (counted)")
ax.loglog(ns_, ns_, "--", color="C0", lw=1, label="prediction n")
ax.loglog(ns_, bin_, "^", color="C2", label="binary-search reads (counted)")
ax.loglog(ns_, np.log2(ns_), "--", color="C2", lw=1, label="prediction log2 n")
ax.set_xlabel("n (log scale)"); ax.set_ylabel("operations (log scale)")
ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")
ax.set_title("counted operations against the big-O predictions", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("growth")

# %% [markdown]
# **What to notice.** Read the table by rows. The scan's reads equal `n` exactly. Binary search's reads equal `floor(log2(n + 1))` for this target (in Python, `(n + 1).bit_length() - 1`; a target *smaller* than every item costs at most one read more, which Try it 2 counts): each tenfold growth of `n` adds only three or four reads. On log-log axes a power law `n**p` is a straight line whose slope is `p`: the pair count has slope two, the scan slope one, and the logarithm is nearly flat. The pair-visit column is **computed** from the formula, as in the lesson's table: nobody ran a loop of that many steps.

# %% [markdown]
# ## Step 5 (lesson §6): merge sort's comparisons, counted level by level
#
# **Merge sort** splits the list in half, sorts each half (by calling itself), and merges the two sorted halves. The lesson's cost argument: every level of the call tree handles all `n` items, and there are `log2 n` levels, so the work is about `n log2 n`. We count the **comparisons** that the lesson's `cs1.merge_sort` makes by sorting `Key` objects whose `<=` adds one to a counter.
#
# **Say it aloud:** `T(n) = 2 T(n/2) + n` is "T of n equals two T of n over two, plus n": two half-size problems plus linear merging work.
#
# **Predict first:** for `n = 8` there are three merge levels with eight items each (the lesson's twenty-four). Is the number of comparisons more or fewer than `n log2 n`? Does a sorted input need fewer comparisons than a shuffled one?

# %%
class Key:
    """A number whose <= comparison is counted."""
    count = 0

    def __init__(self, v):
        self.v = v

    def __le__(self, other):
        Key.count += 1
        return self.v <= other.v


def merge_comparisons(values):
    Key.count = 0
    out = cs1.merge_sort([Key(v) for v in values])
    assert [k.v for k in out] == sorted(values)
    return Key.count


small = [4, 1, 3, 2]                    # <- edit me
print(f"merge_sort({small}) = {cs1.merge_sort(small)}   comparisons counted: {merge_comparisons(small)}")

merge_sizes = [8, 64, 512, 4096, 32768]   # <- edit me (powers of two keep the level picture exact)
rng = random.Random(0)
print(f"\n{'n':>6} {'levels log2 n':>14} {'n*log2 n':>10} {'shuffled':>9} {'sorted':>8} {'reversed':>9} {'shuffled / (n log2 n)':>22}")
ms_rows = []
for n in merge_sizes:
    shuffled = list(range(n)); rng.shuffle(shuffled)
    cs_, co_, cr_ = (merge_comparisons(v) for v in (shuffled, list(range(n)), list(range(n))[::-1]))
    nlogn = n * math.log2(n)
    ms_rows.append((n, nlogn, cs_))
    print(f"{n:>6} {math.log2(n):>14.0f} {nlogn:>10.0f} {cs_:>9} {co_:>8} {cr_:>9} {cs_ / nlogn:>22.3f}")

fig, ax = plt.subplots(figsize=(5.5, 3.4))
m_n, m_pred, m_cnt = map(np.array, zip(*ms_rows))
ax.loglog(m_n, m_cnt, "o", label="comparisons counted (shuffled input)")
ax.loglog(m_n, m_pred, "--", label="n log2 n")
ax.loglog(m_n, m_n.astype(float) ** 2 / 2, ":", color="gray", label="n²/2 (all pairs), for contrast")
ax.set_xlabel("n"); ax.set_ylabel("comparisons"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
plt.tight_layout(); plt.show()
print()
show_item("recurrence")

# %% [markdown]
# **What to notice.** The comparison count stays at or below `n log2 n` in every row, and for shuffled input the ratio in the last column creeps toward one as `n` grows: `n log2 n` is the right shape, with a constant near one. Already-sorted and reversed inputs need about half as many comparisons, because one half runs out early during each merge and the rest is copied without comparing. Merge sort still *moves* every item on every level in all three cases; comparisons are only one of the operations you could count. "Which operation, on which input" is part of every cost claim.

# %% [markdown]
# ## Step 6 (lesson §5): now the stopwatch, with honest repeat counts
#
# A **timing** is an observation on one machine. The lesson's `cs1.timed(fn, repeats, loops)` does three things worth saying out loud:
#
# 1. it calls `fn()` once **untimed** (a warm-up);
# 2. it then measures `repeats` separate samples; inside each sample it calls `fn()` `loops` times and divides by `loops` (a cheap call is far shorter than the clock's resolution, so it must be batched);
# 3. it returns every sample and their **median**, in milliseconds per call.
#
# We time a full scan (`sum(a)`) and the lesson's binary search for an absent value, and print all samples, so you can see the spread and not just one number.
#
# **Say it aloud:** `timed(lambda: sum(a), repeats=5)` is "time the call sum of a, five separate times, after one warm-up".
#
# **Predict first:** when `n` grows tenfold, by about what factor should the scan's time grow? And the binary search's time?

# %%
REPEATS = 5                             # <- edit me (samples per measurement)
time_sizes = [1000, 10_000, 100_000, 1_000_000]   # <- edit me


def fmt(samples):
    return "[" + ", ".join(f"{s:.6f}" for s in samples) + "]"


timing_rows = []
for n in time_sizes:
    a = list(range(n))
    scan = cs1.timed(lambda: sum(a), repeats=REPEATS, loops=1)
    binary = cs1.timed(lambda: cs1.lower_bound(a, n), repeats=REPEATS, loops=1000)
    timing_rows.append((n, scan["median_ms"], binary["median_ms"]))
    print(f"n = {n:>9,}")
    print(f"   scan   sum(a): {REPEATS} samples x 1 call     ms/call {fmt(scan['samples_ms'])}  median {scan['median_ms']:.6f}")
    print(f"   binary search: {REPEATS} samples x 1000 calls ms/call {fmt(binary['samples_ms'])}  median {binary['median_ms']:.6f}")

print("\ngrowth of the medians when n grows tenfold:")
for (n1, s1, b1), (n2, s2, b2) in zip(timing_rows, timing_rows[1:]):
    print(f"   n {n1:>9,} -> {n2:>9,}:  scan time x{s2 / s1:5.1f}   binary-search time x{b2 / b1:5.2f}"
          f"   (count model predicts x{n2 / n1:.0f} and x{((n2 + 1).bit_length() - 1) / ((n1 + 1).bit_length() - 1):.2f})")

t_n, t_scan, t_bin = map(np.array, zip(*timing_rows))
fig, ax = plt.subplots(figsize=(5.8, 3.6))
ax.loglog(t_n, t_scan, "o-", label="scan: measured median ms")
ax.loglog(t_n, t_scan[0] * t_n / t_n[0], "--", color="C0", lw=1, label="scan: first point scaled by n")
ax.loglog(t_n, t_bin, "^-", color="C2", label="binary search: measured median ms")
ax.loglog(t_n, t_bin[0] * np.log2(t_n) / np.log2(t_n[0]), "--", color="C2", lw=1, label="binary: first point scaled by log2 n")
ax.set_xlabel("n"); ax.set_ylabel("milliseconds per call"); ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")
ax.set_title("measured on this machine (your numbers will differ)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Compare the two "x" columns with the count model's prediction in brackets. The scan's time grows roughly in step with `n`; the binary search's time changes only a little, like the read count in Step 4 (it is so short that noise can push a ratio either way). Neither ratio is exactly the predicted one, and the samples inside one measurement differ from each other: that spread is the reason the lesson reports a median of several repeats and names the machine. A timing can agree with a growth law over the sizes you tried; it cannot prove the law for all sizes.

# %% [markdown]
# ## Step 7 (lesson §8): a dynamic array, and why appending is cheap on average
#
# A Python list keeps its items in one contiguous block with some spare slots (its **capacity**). When the block is full, a bigger block is allocated and existing items are **copied** across. The lesson's toy model `cs1.doubling(n)` doubles the capacity each time and returns, after every append, the triple `(size, capacity, copies so far)`.
#
# We compare it with a bad policy, growing by exactly one slot each time, which copies everything on every append.
#
# **Say it aloud:** "amortized cost" is "the total cost of a whole sequence of operations, divided by the number of operations".
#
# **Predict first:** after eight appends with doubling, how many item copies have happened in total? With grow-by-one? Is the doubling total ever as large as twice the number of appends?

# %%
n_appends = 8                           # <- edit me (try 9, 16, 17, 1000)

trace = cs1.doubling(n_appends)
if n_appends <= 20:
    print("size capacity copies-so-far")
    previous_capacity = 0
    for size, capacity, copies in trace:
        note = f"   <- full: new block of {capacity}, copied {size - 1} item(s)" if capacity != previous_capacity else ""
        print(f"{size:>4} {capacity:>8} {copies:>14}{note}")
        previous_capacity = capacity
copies_doubling = trace[-1][2]
copies_by_one = sum(range(n_appends))   # append number i+1 first copies the i items already stored
print(f"\n{n_appends} appends, doubling:    {copies_doubling} copies, {n_appends + copies_doubling} writes in total,"
      f" {(n_appends + copies_doubling) / n_appends:.3f} writes per append")
print(f"{n_appends} appends, grow by one: {copies_by_one} copies, {n_appends + copies_by_one} writes in total,"
      f" {(n_appends + copies_by_one) / n_appends:.3f} writes per append")

sweep = [2 ** k for k in range(1, 13)] + [2 ** k + 1 for k in range(1, 13)]   # just before and just after a resize
worst = max(sweep, key=lambda n: cs1.doubling(n)[-1][2] / n)
print(f"\nlargest copies / appends under doubling over {len(sweep)} sizes: {cs1.doubling(worst)[-1][2]} / {worst}"
      f" = {cs1.doubling(worst)[-1][2] / worst:.6f} at n = {worst};  below 2 for every size tried?",
      all(cs1.doubling(n)[-1][2] < 2 * n for n in sweep))
for n in [1000, 10_000, 100_000]:
    print(f"n = {n:>7}: doubling copies {cs1.doubling(n)[-1][2]:>7}   grow-by-one copies {n * (n - 1) // 2:>11}")
print()
show_item("dynamic")

# %% [markdown]
# **What to notice.** With doubling, the copies come in bursts of one, two, four, ... items: a geometric series whose sum is less than twice the last term, so the total copies stay below twice the number of appends and the average cost per append is bounded by a constant. That is **amortized O(1)**. It is an average over the sequence: the single append that triggers a resize is still expensive. Growing by one slot copies `0 + 1 + ... + (n-1) = n(n-1)/2` items, the quadratic count of Step 2. The three doubling counts in the last lines are the "copies under toy doubling model" column of the lesson's append table.

# %% [markdown]
# ## Step 8 (lesson §8, measured): what CPython's list really does
#
# The toy model doubles. CPython's real list uses its own over-allocation rule. `sys.getsizeof(a)` reports the list object's own size in bytes (the block of references, not the items it refers to); it jumps exactly when a bigger block was allocated. We append one item at a time, record every jump, and time a complete append loop.
#
# **Say it aloud:** `sys.getsizeof(a)` is "the shallow size of a, in bytes": the container without its contents.
#
# **Predict first:** does the size jump on every append? Do the jumps get further apart as the list grows?

# %%
n_watch = 100                           # <- edit me

a, jumps = [], []
old = sys.getsizeof(a)
print(f"empty list: {old} bytes")
for i in range(n_watch):
    a.append(i)
    size = sys.getsizeof(a)
    if size != old:
        jumps.append((i + 1, size, (size - old) // 8))
        old = size
print("(length at which the size changed, new size in bytes, extra 8-byte slots gained):")
for row in jumps:
    print("  ", row)
print(f"appends: {n_watch}; size changes: {len(jumps)}; appends that fitted in spare room: {n_watch - len(jumps)}")

print("\ntiming a complete loop of n appends (warm-up, then", REPEATS, "samples):")
for n in [1000, 10_000, 100_000]:      # <- edit me
    def append_all():
        out = []
        for i in range(n):
            out.append(i)
        return out
    t = cs1.timed(append_all, repeats=REPEATS)
    print(f"   n = {n:>7}: ms per loop {fmt(t['samples_ms'])}  median {t['median_ms']:.6f}  = {1e6 * t['median_ms'] / n:.1f} nanoseconds per append")

# %% [markdown]
# **What to notice.** Most appends change nothing: there was spare room. The jumps get further apart as the list grows, which is the geometric idea, though CPython's growth factor is much gentler than doubling. A size jump shows a larger block was requested; it does not prove items were copied (the allocator can sometimes extend a block in place). In the timing lines, compare the nanoseconds-per-append column across the three sizes: if appending were getting more expensive as the list grows, that column would climb with `n`.

# %% [markdown]
# ## Step 9 (lesson §10 and §11): a stack and a queue; list versus deque at the front
#
# A **stack** removes the newest item first (last in, first out); a list does this well with `append` and `pop()` at its *end*. A **queue** removes the oldest item first (first in, first out). Removing from the *front* of a list with `pop(0)` makes every remaining item shift one slot left. `collections.deque` ("deck") is built so that both ends are cheap.
#
# We first count the shifts under the array model (popping the front of a list of length `m` moves the other `m - 1` items), then time draining a list from the front against draining a deque.
#
# **Say it aloud:** `q.popleft()` is "remove and return the item at the left end of q".
#
# **Predict first:** draining a list of `n` items from the front shifts how many items in total? When `n` doubles, what happens to the drain time of the list, and of the deque?

# %%
show_item("stack")
print()
show_item("queue")

drain_sizes = [10_000, 20_000, 40_000, 80_000]   # <- edit me


def drain_list(n):
    q = list(range(n))
    while q:
        q.pop(0)


def drain_deque(n):
    q = deque(range(n))
    while q:
        q.popleft()


print(f"\n{'n':>7} {'shifts counted (model)':>23} {'list pop(0) ms':>15} {'deque popleft ms':>17}")
drain_rows = []
for n in drain_sizes:
    shifts = sum(m - 1 for m in range(n, 0, -1))        # one term per pop: the items left behind move
    assert shifts == n * (n - 1) // 2
    tl = cs1.timed(lambda: drain_list(n), repeats=3)
    td = cs1.timed(lambda: drain_deque(n), repeats=3)
    drain_rows.append((n, tl["median_ms"], td["median_ms"]))
    print(f"{n:>7} {shifts:>23,} {tl['median_ms']:>15.3f} {td['median_ms']:>17.3f}")
print("\nwhen n doubles, the median drain time is multiplied by:")
for (n1, l1, d1), (n2, l2, d2) in zip(drain_rows, drain_rows[1:]):
    print(f"   {n1:>6} -> {n2:>6}: list x{l2 / l1:.2f}   deque x{d2 / d1:.2f}   (models: quadratic x4, linear x2)")

# %% [markdown]
# **What to notice.** The shift count is the same `n(n-1)/2` again: a quadratic total hidden inside a loop that *looks* linear. In the timing columns, compare the growth factors, not the absolute numbers: the deque's factors scatter around two (linear), while the list's factors are larger and move toward four (quadratic) as `n` grows. At small `n` the list's shifting is a very fast memory move and the difference is modest; the gap opens with size. Both containers give the same values in the same order; only the cost differs.

# %% [markdown]
# ## Step 10 (lesson §12): a hash table by hand: buckets, collisions, load factor
#
# A **hash table** turns a key into a bucket number with a **hash function** and looks only in that bucket. The lesson's toy uses `h(k) = k % m` with `m` buckets. Two different keys in the same bucket are a **collision**. The **load factor** is keys divided by buckets.
#
# **Say it aloud:** `x % 4` is "x modulo four": the remainder after dividing x by four.
#
# **Predict first:** with keys 1, 5, 9 and four buckets, which buckets are used? How many stored keys must be compared to learn that 13 is absent? And 14?

# %%
keys = [1, 5, 9]                        # <- edit me (try [1, 2, 3], or more keys)
m = 4                                   # <- edit me (number of buckets)
absent = [13, 14]                       # <- edit me (keys to look up)

buckets = [[] for _ in range(m)]
for x in keys:
    print(f"insert {x}: {x} % {m} = {x % m} -> bucket {x % m}")
    buckets[x % m].append(x)
print("buckets:", buckets)
print(f"load factor = {len(keys)} keys / {m} buckets = {len(keys) / m}")
for q in absent:
    b = buckets[q % m]
    print(f"look up {q}: bucket {q % m} holds {b}; compared {len(b)} stored key(s); found? {q in b}")
print(f"average number of comparisons for a miss over all {m} buckets: {sum(map(len, buckets)) / m} (equals the load factor)")
print()
show_item("hash")

# %% [markdown]
# **What to notice.** A lookup never looks outside one bucket, so its cost is the length of that bucket, not the number of keys in the table. Averaged over buckets, a miss compares as many keys as the load factor. With the default keys every key lands in the same bucket: a hash is an address hint, not a guarantee, and a bad match between keys and hash function turns the table back into a list. Real tables keep the load factor bounded by growing, the same amortized idea as Step 7.

# %% [markdown]
# ## Step 11 (lesson §13 and the measured dictionary table): list miss versus dict and set miss
#
# The lesson's first measured hypothesis: *looking for an absent integer scales more slowly in a dictionary than in a list.* The independent variable is the collection length `n`; the query (`-1`) is absent; building the dictionary is timed **separately** so the comparison does not hide its price.
#
# Look at the repeat counts in the code: a list miss is batched ten times per sample, a dict or set miss ten thousand times, because a single hash lookup is far too short to time alone.
#
# **Say it aloud:** `-1 in d` is "is minus one a key of d?"
#
# **Predict first:** as `n` grows tenfold, what happens to the list-miss time? To the dict-miss time? Which of the three columns (list miss, dict miss, dict build) is the largest at every `n`?

# %%
show_item("dict")

lookup_sizes = [1000, 10_000, 100_000, 1_000_000]   # <- edit me

lookup_rows = []
print(f"\n{'n':>9} {'list miss ms':>13} {'dict miss ms':>13} {'set miss ms':>12} {'dict build ms':>14} {'build / list miss':>18}")
for n in lookup_sizes:
    a = list(range(n))
    d = dict.fromkeys(a)
    s = set(a)
    t_list = cs1.timed(lambda: -1 in a, repeats=3, loops=10)["median_ms"]
    t_dict = cs1.timed(lambda: -1 in d, repeats=3, loops=10000)["median_ms"]
    t_set = cs1.timed(lambda: -1 in s, repeats=3, loops=10000)["median_ms"]
    t_build = cs1.timed(lambda: dict.fromkeys(a), repeats=3)["median_ms"]
    lookup_rows.append((n, t_list, t_dict, t_set, t_build))
    print(f"{n:>9,} {t_list:>13.6f} {t_dict:>13.6f} {t_set:>12.6f} {t_build:>14.6f} {t_build / t_list:>18.2f}")

l_n, l_list, l_dict, l_set, l_build = map(np.array, zip(*lookup_rows))
print(f"\nover a {l_n[-1] // l_n[0]}-fold range of n on this machine:")
print(f"   list miss grew x{l_list[-1] / l_list[0]:.0f};  dict miss changed x{l_dict[-1] / l_dict[0]:.2f};  dict build grew x{l_build[-1] / l_build[0]:.0f}")

fig, ax = plt.subplots(figsize=(5.8, 3.6))
ax.loglog(l_n, l_build, "s-", label="dict build (whole index)")
ax.loglog(l_n, l_list, "o-", label="list miss (one query)")
ax.loglog(l_n, l_dict, "^-", label="dict miss (one query)")
ax.loglog(l_n, l_set, "v:", label="set miss (one query)")
ax.set_xlabel("n"); ax.set_ylabel("milliseconds"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
ax.set_title("measured on this machine (your numbers will differ)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The list-miss column climbs roughly in proportion to `n`; the dict-miss and set-miss columns barely move. That rules out "both scale alike" for absent integer keys. But look at the build column: it also grows with `n`, and it is larger than one list miss. A dictionary is not free; it is an index you pay for once. The last column, build time divided by one list miss, is the lesson's **break-even estimate**: roughly how many absent-key queries you must make before building the index pays off. The lesson's 🔬 Do block predicts this number stays roughly the same as `n` changes (because both the numerator and the denominator grow linearly); check whether your printed column agrees. The `dict` snippet at the top shows the *semantics*: a dictionary remembers insertion order, and deleting then re-inserting a key moves it to the end.

# %% [markdown]
# ## Step 12: the lesson's recorded table next to yours
#
# The lesson prints the author's measurements from another machine; the raw file is `runs/cs/cs1/benchmarks.json` (tracked, read-only here). We print its lookup table and environment beside this run, and compare the **shape** (growth factors), which should transfer, with the absolute numbers, which need not.
#
# **Say it aloud:** "the same experiment on two machines agrees in shape, not in milliseconds".
#
# **Predict first:** will the recorded list-miss growth factor be close to yours? Will the recorded milliseconds be?

# %%
recorded_path = Path("../runs/cs/cs1/benchmarks.json")
if recorded_path.exists():
    recorded = json.loads(recorded_path.read_text())
    env = recorded["environment"]
    print("recorded on:", env["platform"], "| python", env["python"].split()[0], "| repeats", env["repeats"])
    print("this run on:", platform.platform(), "| python", platform.python_version())
    print(f"\n{'n':>9} | {'recorded list miss':>18} {'dict miss':>10} {'dict build':>11} | {'this run list miss':>18} {'dict miss':>10} {'dict build':>11}")
    mine = {n: (tl, td, tb) for n, tl, td, _, tb in lookup_rows}
    rec_rows = []
    for row in recorded["lookup"]:
        n = row["n"]
        r = (row["list_miss"]["median_ms"], row["dict_miss"]["median_ms"], row["dict_build"]["median_ms"])
        rec_rows.append((n, *r))
        here = mine.get(n)
        here_txt = f"{here[0]:>18.6f} {here[1]:>10.6f} {here[2]:>11.6f}" if here else "(size not run here)"
        print(f"{n:>9,} | {r[0]:>18.6f} {r[1]:>10.6f} {r[2]:>11.6f} | {here_txt}")
    print(f"\nrecorded: list miss grew x{rec_rows[-1][1] / rec_rows[0][1]:.0f} from n = {rec_rows[0][0]:,} to {rec_rows[-1][0]:,};"
          f" dict miss changed x{rec_rows[-1][2] / rec_rows[0][2]:.2f}")
    print("recorded build / list miss per n:", [round(r[3] / r[1], 2) for r in rec_rows])
else:
    print("runs/cs/cs1/benchmarks.json is not present in this checkout; only this run's table (Step 11) is available.")

# %% [markdown]
# **What to notice.** The two machines disagree about milliseconds and agree about the shape: list misses grow with `n`, dictionary misses do not, and the build-to-miss ratio stays within a small range. That is what the lesson means by "timing is evidence from one environment": report the machine, the repeats and the workload, and claim only what should carry over.

# %% [markdown]
# ## Step 13 (lesson §19): a heap, and top-k without sorting everything
#
# A **binary min-heap** is a list arranged so that the item at index `i` is no larger than its two **children** at indices `2*i + 1` and `2*i + 2`. That is all: it is *not* sorted. The smallest item is always at index zero, and removing it costs about `log2 n` moves. We heapify a list, check the parent-child rule at every index, and pop the items one by one, printing the list after every pop.
#
# **Say it aloud:** `heapq.heappop(h)` is "remove and return the smallest item of the heap h, and repair the heap".
#
# **Predict first:** after `heapify`, is `h[1]` always the second-smallest item? In what order do the pops come out?

# %%
h = [9, 4, 7, 1, 8, 2, 6]               # <- edit me
print("before heapify:", h)
heapq.heapify(h)
print("after heapify: ", h, "  (sorted would be", sorted(h), ")")
for i in range(len(h)):
    kids = [(j, h[j]) for j in (2 * i + 1, 2 * i + 2) if j < len(h)]
    if kids:
        print(f"   parent h[{i}] = {h[i]}  children {kids}  parent <= every child? {all(h[i] <= v for _, v in kids)}")
print("second-smallest item:", sorted(h)[1], "| h[1] =", h[1], "| h[2] =", h[2])
popped = []
while h:
    popped.append(heapq.heappop(h))
    print(f"   pop -> {popped[-1]}   heap is now {h}")
print("pops in order:", popped)
print()
show_item("heap")

# %% [markdown]
# **What to notice.** The heapified list satisfies the parent rule at every index and is still not sorted. The second-smallest item is one of the root's two children, but which one depends on the data: compare the printed `h[1]` and `h[2]` with the printed second-smallest. Popping repeatedly returns the items in increasing order (that is heap sort).

# %% [markdown]
# ## Step 14 (lesson §19, measured): top-k by heap versus by full sort
#
# To get the `k` largest of `n` numbers you can sort everything and slice, or keep a heap of only `k` candidates (`heapq.nlargest`). The count model says the heap route costs about `n log2 k` and the sort route about `n log2 n`. We first check the two routes return the same list, then time both for a small, a medium and a large `k`.
#
# **Say it aloud:** `heapq.nlargest(k, a)` is "the k largest items of a, largest first".
#
# **Predict first:** for which `k` does the heap win? Is there a `k` for which it loses?

# %%
n_items = 100_000                       # <- edit me
ks = [10, 1000, 50_000]                 # <- edit me

values = np.random.default_rng(0).random(n_items).tolist()
print(f"{'k':>6} {'same answer?':>13} {'n*log2(k)':>11} {'n*log2(n)':>11} {'heap nlargest ms':>17} {'sort + slice ms':>16} {'faster':>7}")
for k in ks:
    same = heapq.nlargest(k, values) == sorted(values, reverse=True)[:k]
    th = cs1.timed(lambda: heapq.nlargest(k, values), repeats=3)["median_ms"]
    ts = cs1.timed(lambda: sorted(values, reverse=True)[:k], repeats=3)["median_ms"]
    print(f"{k:>6} {str(same):>13} {n_items * math.log2(k):>11.0f} {n_items * math.log2(n_items):>11.0f} {th:>17.3f} {ts:>16.3f} {'heap' if th < ts else 'sort':>7}")

# %% [markdown]
# **What to notice.** Both routes give the same answer (checked before timing, as the lesson does). The sort column hardly depends on `k`, because the sort does all its work before the slice. The heap column grows with `k`. For small `k` the heap route wins; for a `k` that is a large fraction of `n` the two count models are nearly equal (compare the two computed columns) and the constant factors decide: on the lesson's machine the full sort won there. "Use a heap for top-k" is advice with a condition attached: `k` much smaller than `n`.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked number and re-run. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1 (Step 3).** Someone claims `T(n) = 5n + 9` is `O(n)` with `C = 6`. Find the smallest `n0` that makes the claim true, first by algebra, then by checking.

# %%
# algebra: 5n + 9 <= 6n  <=>  9 <= n
check = [n for n in range(1, 2000) if not (5 * n + 9 <= 6 * n)]
print("the bound 5n + 9 <= 6n fails for n in", check)
print("so the smallest n0 is", max(check) + 1, "; at that n: T =", T(max(check) + 1), "and 6n =", 6 * (max(check) + 1))

# %% [markdown]
# **Try it 2 (Step 4).** A sorted list has one billion items. Predict the worst-case number of reads for the lesson's binary search **without building the list**, using the formula from Step 4 (target larger than every item). Then confirm the formula on sizes you can build, and count the other extreme too: a target smaller than every item.

# %%
big = 1_000_000_000
print(f"n = {big:,}: floor(log2(n + 1)) = {(big + 1).bit_length() - 1} reads (a scan would need {big:,})")
for n in [7, 8, 1000, 1024, 100_000]:
    high = binary_reads(CountingList(range(n)), n)[1]         # target above every item
    low = binary_reads(CountingList(range(n)), -1)[1]         # target below every item
    f_high, f_low = (n + 1).bit_length() - 1, n.bit_length()  # floor(log2(n+1)) and floor(log2 n) + 1
    print(f"   n = {n:>7}: target above all: counted {high}, formula {f_high}, equal? {high == f_high}"
          f"   | target below all: counted {low}, floor(log2 n) + 1 = {f_low}, equal? {low == f_low}")

# %% [markdown]
# **Try it 3 (Step 7).** Change the growth policy from doubling to "add ten slots each time the block is full". Predict whether the total copies for `n` appends grow like `n` or like `n**2`, then count them for several `n` and compare with doubling.

# %%
def copies_fixed_step(n, step):
    """Total item copies when a full block is replaced by one `step` slots larger."""
    capacity = copies = 0
    for size in range(n):
        if size == capacity:
            copies += size
            capacity += step
    return copies


for n in [1000, 2000, 4000, 8000]:
    fixed = copies_fixed_step(n, 10)
    print(f"n = {n:>5}: add-ten copies {fixed:>8}  ({fixed / n:6.1f} per append)   doubling copies {cs1.doubling(n)[-1][2]:>6}  ({cs1.doubling(n)[-1][2] / n:.2f} per append)")
print("add-ten: doubling n multiplies the copies by", round(copies_fixed_step(8000, 10) / copies_fixed_step(4000, 10), 2), "-> quadratic; only geometric growth gives a constant per append")
print("check: add-one in this function equals n(n-1)/2:", copies_fixed_step(1000, 1) == 1000 * 999 // 2)

# %% [markdown]
# **Try it 4 (Step 10).** Keep the keys 1, 5, 9 but use **five** buckets instead of four. Predict the buckets and the number of comparisons needed to learn that 13 is absent. Then explain why the number of buckets mattered.

# %%
keys5, m5 = [1, 5, 9], 5
b5 = [[] for _ in range(m5)]
for x in keys5:
    b5[x % m5].append(x)
print("buckets with m = 5:", b5, "| load factor", len(keys5) / m5)
print(f"look up 13: bucket {13 % m5} holds {b5[13 % m5]}; compared {len(b5[13 % m5])} key(s)")
print("the keys differ by 4, so modulo 4 they all collide; modulo 5 they spread out.",
      "longest bucket: m = 4 ->", max(len([x for x in keys5 if x % 4 == r]) for r in range(4)),
      "| m = 5 ->", max(map(len, b5)))

# %% [markdown]
# **Try it 5 (Step 11 and the lesson's 🔬 Do block).** Using *your* Step 11 table, predict the break-even number of absent-key queries at `n = 100,000` (build time divided by one list miss, rounded up). Then measure it directly, the lesson's way: for `q = 1, 2, 3, ...` time `q` list misses against "build the dict, then `q` dict misses", and report the first `q` at which the dictionary route is faster. Seven repeats, so you see the spread.

# %%
import statistics
import time

n_be = 100_000                          # <- edit me
QS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24)  # query counts tried, in order (the lesson's grid)


def list_route(keys, q):                # q absent-key queries by scanning
    t = time.perf_counter()
    for i in range(q):
        (-1 - i) in keys
    return time.perf_counter() - t


def dict_route(keys, q):                # build the index, then the same queries
    t = time.perf_counter()
    index = dict.fromkeys(keys)
    for i in range(q):
        (-1 - i) in index
    return time.perf_counter() - t


keys_be = list(range(n_be))
list_route(keys_be, 1); dict_route(keys_be, 1)          # untimed warm-up
per_repeat = [next((q for q in QS if dict_route(keys_be, q) < list_route(keys_be, q)), None) for _ in range(7)]
found = [q for q in per_repeat if q is not None]
predicted = {n: tb / tl for n, tl, _, _, tb in lookup_rows}.get(n_be)
if predicted is not None:
    print(f"prediction from the Step 11 table at n = {n_be:,}: build / list miss = {predicted:.2f} -> about {math.ceil(predicted)} queries")
print(f"measured break-even q in each of 7 repeats: {per_repeat}")
if found:
    print(f"median {statistics.median(found)}, range {min(found)}-{max(found)} (the grid only contains {QS})")
else:
    print("the dictionary route never won on this grid; try a longer QS")

# %% [markdown]
# **Reading the answer.** A handful of queries is enough to repay the index: if you will ask "is this key present?" more than a few times against the same collection, build a `dict` or `set` first. If your repeats disagree by more than one grid step, the timer is too noisy for this comparison on your machine at this size: batch more work before concluding, as the lesson says. What this does not show: hits near the front of a list, string keys, and the index's memory cost each need their own experiment.
