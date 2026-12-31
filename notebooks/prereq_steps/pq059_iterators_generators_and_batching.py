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
# # Prereq 059 workbench: iterators, generators and batching
#
# Companion to [lesson 059](../../prereq/lessons/07_scientific_python/059_iterators_generators_and_batching.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the source list, the number of requests, the values a generator totals, the number of items and the batch size, the seed and the number of epochs. Change one value, predict the new output, run again.
#
# **One rule for a notebook.** Cells share their names. An iterator made in one cell and used up in another stays used up. If a cell prints less than you expect, run the step again from its first cell: that is this lesson's subject showing itself.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. Everything except the plotting is the standard library. The lesson's figures are drawn by `code/prereq_steps/figures/f059.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from itertools import islice" makes the name `islice` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import inspect
import random
import shutil
import tempfile
from fractions import Fraction
from itertools import islice
from operator import length_hint
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f059.py"
spec = importlib.util.spec_from_file_location("f059", script)
f059 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f059)

TMP = Path(tempfile.mkdtemp(prefix="pq059_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f059)
             if name.startswith("_") and not name.startswith("__") and name != "_bare"))

# %% [markdown]
# **What to notice.** Four figure functions. `show(f059._batching_partition, n=7, k=3)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the iterator protocol by hand
#
# The cell asks a list for an iterator with `iter`, then makes one request after another with `next`. A request that finds nothing left raises `StopIteration`, which the cell catches and prints.
#
# **Say it aloud:** "cursor is an iterator over source. Next of cursor gives the next item, or raises StopIteration."
#
# **Predict first:** with three items and five requests, which requests succeed? What is in `source` afterwards?

# %%
source = [10, 20, 30]   # <- edit me
requests = 5            # <- edit me

cursor = iter(source)
print("type of source:", type(source).__name__, "| type of cursor:", type(cursor).__name__)
for request in range(1, requests + 1):
    try:
        item = next(cursor)
    except StopIteration as error:
        print(f"request {request}: {type(error).__name__}")
    else:
        print(f"request {request}: {item!r}")
print("source afterwards:", source)
print("iter(cursor) is cursor:", iter(cursor) is cursor)

# %% [markdown]
# **What to notice.** A list of `n` items allows exactly `n` successful requests. Every later request raises `StopIteration`, again and again. The list is unchanged: only the iterator's position moved. Asking an iterator for an iterator gives the same object back.

# %% [markdown]
# ## Step 2: two names for one iterator, and a second iterator
#
# `q = p` binds a second name to one iterator. `r = iter(source)` makes a second iterator. The cell prints how many items each iterator has left after each request (`length_hint` is a looking tool, not something to build logic on).
#
# **Say it aloud:** "p and q share one position; r has its own."
#
# **Predict first:** what do `next(p)`, `next(q)`, `next(r)` return, in that order?

# %%
source = [10, 20, 30]   # <- edit me
p = iter(source)
q = p
r = iter(source)
print("p is q:", p is q, "| p is r:", p is r)
for name, cursor in (("p", p), ("q", q), ("r", r)):
    item = next(cursor)
    print(f"next({name}) gave {item}; items left for p/q: {length_hint(p)}, for r: {length_hint(r)}")

# %% [markdown]
# **What to notice.** `next(q)` gave the second item, because `q` is the same object as `p`. `next(r)` gave the first item again, because `r` is a separate iterator. The picture below shows the same state.

# %%
show(f059._iterable_vs_iterator, values=source, shared_steps=2, other_steps=1)   # <- edit me

# %% [markdown]
# **What to notice.** The list is drawn once. Each iterator is a position over it. Change `shared_steps` to 3 and look at the arrow: the iterator is exhausted.

# %% [markdown]
# ## Step 3: a for statement, written out
#
# The cell performs by hand what `for value in source:` does: one call to `iter`, then `next` until `StopIteration`.
#
# **Say it aloud:** "ask for one iterator; request the next item, bind it, run the body; stop at StopIteration."
#
# **Predict first:** for three items, how many requests are made in total?

# %%
source = ["a", "b", "c"]   # <- edit me

cursor = iter(source)
requests = 0
while True:
    requests += 1
    try:
        value = next(cursor)
    except StopIteration:
        print(f"request {requests}: StopIteration, leave the loop")
        break
    print(f"request {requests}: body sees {value!r}")
print("requests made:", requests, "for", len(source), "items")

# %% [markdown]
# **What to notice.** A loop that runs to exhaustion over `n` items needs `n + 1` requests. A `break`, `return` or exception can end it earlier. The last request is how the loop learns that it is finished.

# %% [markdown]
# ## Step 4: the empty-epoch bug
#
# One iterator is made before a loop over epochs. The cell counts the records each epoch sees, then repeats with a new iterator made inside the epoch loop.
#
# **Say it aloud:** "an exhausted iterator stays exhausted; each epoch needs a new traversal."
#
# **Predict first:** how many records does each epoch see in the first version? In the second?

# %%
records = [3, 1, 4, 1, 5]   # <- edit me
epochs = 3                  # <- edit me

stream = iter(records)
reused = []
for epoch in range(epochs):
    reused.append(sum(1 for _ in stream))

fresh = []
for epoch in range(epochs):
    stream = iter(records)
    fresh.append(sum(1 for _ in stream))

print("one iterator made before the loop:", reused)
print("a new iterator in each epoch:     ", fresh)

# %% [markdown]
# **What to notice.** The first version sees every record in epoch 0 and none afterwards, with no error. The second sees every record in every epoch.

# %%
show(f059._epoch_exhaustion, records=len(records), epochs=epochs)

# %% [markdown]
# **What to notice.** The hatched bars fall to zero after epoch 0. Print this count in every training loop.

# %% [markdown]
# ## Step 5: pairing with zip, default and strict
#
# The cell pairs a features list with a shorter targets list, first with the default `zip` and then with `strict=True`.
#
# **Say it aloud:** "pair successive items; with strict, raise an error if one input ends first, when consumption reaches that point."
#
# **Predict first:** how many pairs does the default form give? At which request does the strict form fail?

# %%
features = [2, 4, 6]   # <- edit me
targets = [10, 20]     # <- edit me

print("default zip:", list(zip(features, targets)))
pairs = zip(features, targets, strict=True)
print("strict zip created; nothing read yet")
request = 0
while True:
    request += 1
    try:
        print(f"request {request}:", next(pairs))
    except ValueError as error:
        print(f"request {request}: {type(error).__name__}: {error}")
        break
    except StopIteration:
        print(f"request {request}: finished; the lengths agree")
        break

# %% [markdown]
# **What to notice.** The default form gives `min` of the two lengths and says nothing. The strict form gives the same pairs and then raises `ValueError`, but only when it is asked for the pair that does not exist.

# %% [markdown]
# ## Step 6: a generator paused and resumed
#
# `running_total` is a generator function. The cell creates a generator from it and prints its state and its local names before the first request and after each one.
#
# **Say it aloud:** "yield total: hand total to the caller and pause here."
#
# **Predict first:** before the first `next`, does the name `total` exist inside the generator? What are `total` and `value` after the second `next`?

# %%
values = [5, 7, 9]   # <- edit me


def running_total(values):
    total = 0
    for value in values:
        total = total + value
        yield total


gen = running_total(values)
print(f"{'created':<18}", inspect.getgeneratorstate(gen), inspect.getgeneratorlocals(gen))
for request in range(1, len(values) + 2):
    try:
        got = next(gen)
    except StopIteration:
        got = "StopIteration"
    print(f"request {request} -> {got!s:<6}", inspect.getgeneratorstate(gen), inspect.getgeneratorlocals(gen))

# %% [markdown]
# **What to notice.** After creation only the parameter exists: the body has not started. After each request the body is `GEN_SUSPENDED` and its local names hold their values. After the last request it is `GEN_CLOSED` and has no local names.

# %%
show(f059._generator_timeline, values=values)

# %% [markdown]
# **What to notice.** Two lanes, and only one is thick at any time. Each `next` runs the generator body until it yields or finishes; the final orange interval ends with `StopIteration`. An uncaught error can also end a request.

# %% [markdown]
# ## Step 7: the batcher, with its events printed
#
# The cell defines the batching generator with a `print` at each event and consumes it. This notebook isolates the per-item logic: its batchers assume an iterable and a positive integer size. The lesson's version 3 adds a public wrapper to reject invalid arguments at the call.
#
# **Say it aloud:** "append to pending; when pending is full, yield a tuple and pause. On the next request, reset pending and continue; at the end, yield what is left."
#
# **Predict first:** for 7 items and size 3, list the batches. Which line prints first after "generator created": a `read` line or a `received` line?

# %%
n_items = 7   # <- edit me
size = 3      # <- edit me


def batches_traced(values, size):
    pending = []
    for value in values:
        pending.append(value)
        print(f"    read {value}: pending={pending}")
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


stream = batches_traced(iter(range(1, n_items + 1)), size)
print("generator created")
for batch in stream:
    print("  received", batch)

# %% [markdown]
# **What to notice.** Nothing is read until the first request. Each full batch is handed over with `pending` still holding its items. The next request resumes after `yield`, resets `pending`, and continues. The remainder is handed over when the source ends.

# %%
show(f059._batching_partition, n=n_items, k=size)

# %% [markdown]
# **What to notice.** The count above each box is the length of `pending` after that item is read. The double arrows are the batches.

# %% [markdown]
# ## Step 8: how many batches (a plot you can change)
#
# The cell keeps the short final batch and counts the batches the generator gives for every batch size from 1 to `n`, compares the count with `(n + k - 1) // k`, and plots it. Sizes that divide `n` exactly are marked.
#
# **Say it aloud:** "n floor-divided by k full batches, plus one more if there is a remainder."
#
# **Predict first:** for `n = 23`, how many batches at `k = 5`? At which sizes is there no short batch?

# %%
n = 23   # <- edit me


def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


sizes = list(range(1, n + 1))
counts = [sum(1 for _ in batches(range(n), k)) for k in sizes]
assert counts == [(n + k - 1) // k for k in sizes]
exact = [k for k in sizes if n % k == 0]

fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.step(sizes, counts, where="mid", color="#0072B2", label="batches per epoch = (n + k - 1) // k")
ax.plot(exact, [n // k for k in exact], "o", color="#D55E00", markersize=9,
        label="k divides n: no short batch")
ax.set_xlabel("batch size k")
ax.set_ylabel("number of batches")
ax.set_title(f"n = {n} items: number of batches for each batch size")
ax.legend()
plt.show()
print("k = 5:", (n + 5 - 1) // 5, "batches | sizes with no short batch:", exact)

# %% [markdown]
# **What to notice.** The count falls quickly and then stays flat over long ranges of `k`. For a prime `n` such as 23, only `k = 1` and `k = n` leave no short batch. Try `n = 24`.

# %% [markdown]
# ## Step 9: the short last batch and averages
#
# A per-example loss is a numerical error score for one prediction against its target. Mean loss is the sum of these scores divided by the example count. The cell compares the mean of batch means with the mean over examples, exactly.
#
# **Say it aloud:** "equal batch sizes guarantee that the mean of batch means equals the mean over examples; unequal sizes do not give that guarantee."
#
# **Predict first:** with losses `[2, 4, 6, 8, 10, 12, 30]` and size 3, which mean is larger, and why?

# %%
losses = [2, 4, 6, 8, 10, 12, 30]   # <- edit me
size = 3                            # <- edit me

means = [Fraction(sum(batch), len(batch)) for batch in batches(losses, size)]
mean_of_means = sum(means) / len(means)
example_mean = Fraction(sum(losses), len(losses))
print("batch means:", [str(m) for m in means])
print("mean of batch means:", mean_of_means, "=", round(float(mean_of_means), 4))
print("mean over examples: ", example_mean, "=", round(float(example_mean), 4))

# %% [markdown]
# **What to notice.** The single example in the short batch has weight 1/3 in the first mean and 1/7 in the second. Change `size` to 7 or to 1: the two means agree, because all batches then have equal size. Unequal sizes can also happen to agree: try seven losses all equal to 5 with `size = 3`; both means are 5 despite lengths 3, 3, 1.

# %% [markdown]
# ## Step 10: shuffling with a seed, and keeping pairs together
#
# The cell shuffles a list of positions with a seeded random number generator and reads features and labels through it.
#
# **Say it aloud:** "r-n-g is a random number generator seeded with zero; shuffle order in place using r-n-g."
#
# **Predict first:** if you run the cell twice, do the printed orders change? How many pairs stay correct?

# %%
seed = 0     # <- edit me
epochs = 3   # <- edit me
features = [1, 2, 3, 4, 5, 6]
labels = [10 * x for x in features]

rng = random.Random(seed)
for epoch in range(epochs):
    order = list(range(len(features)))
    rng.shuffle(order)
    pairs = [(features[i], labels[i]) for i in order]
    correct = sum(1 for x, y in pairs if y == 10 * x)
    print(f"epoch {epoch}: order {order} | correct pairs {correct} of {len(pairs)}")

first, second = list(range(20)), list(range(20))
random.Random(0).shuffle(first)
random.Random(1).shuffle(second)
print("two fixed seeds give the same order:", first == second)

rng = random.Random(seed)
saved = rng.getstate()
first = list(range(20))
rng.shuffle(first)
rng.setstate(saved)
second = list(range(20))
rng.shuffle(second)
print("restoring state reproduces the order:", first == second)

# %% [markdown]
# **What to notice.** One random generator made before the loop shuffles again each epoch and reproduces this sequence of orders on rerunning the cell. A fresh shuffle can repeat an order. One index list keeps every pair together. The two fixed seeds above give different orders in this example; that does not guarantee that arbitrary shuffles differ. Restoring a saved state reproduces the shuffle of the same initial list, even if the generator was originally made without an explicit seed. Without a saved seed, state or permutation, do not expect to reproduce an unseeded order.

# %% [markdown]
# ## Step 11: a training loop that asks for a new stream each epoch
#
# The data follow `y = 3x`. The model predicts `w * x`. Calling `make_loader` constructs and shuffles a reusable index list at once; the pair generator and batch generator read examples later. The cell trains `w` with this loader called once per epoch, and prints the steps and example counts.
#
# For the default first batch, `x = 5, 3, 2` and `y = 15, 9, 6`. At `w = 0`, the errors are −15, −9, −6. The derivatives `2*(w*x-y)*x` are −150, −54, −24. Their sum is −228 and their mean is −228/3 = −76. The update is `0 − 0.01*(−76) = 0.76`. The cell continues through the other batches before printing each epoch result.
#
# **Say it aloud:** "a loader is something the loop can ask, once per epoch, for a new stream of batches."
#
# **Predict first:** with 7 examples and size 3, how many steps per epoch? What happens to the counts if `make_loader` returned the same generator every time?

# %%
size = 3      # <- edit me
epochs = 3    # <- edit me
xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
ys = [3.0 * x for x in xs]
rng = random.Random(0)


def make_loader():
    order = list(range(len(xs)))
    rng.shuffle(order)
    return batches(((xs[i], ys[i]) for i in order), size)


w = 0.0
for epoch in range(epochs):
    steps = seen = 0
    for batch in make_loader():
        gradient = sum(2 * (w * x - y) * x for x, y in batch) / len(batch)
        w = w - 0.01 * gradient
        steps += 1
        seen += len(batch)
    print(f"epoch {epoch}: {steps} steps, {seen} examples, w = {w:.4f}")

# %% [markdown]
# **What to notice.** Every epoch runs `(7 + 3 - 1) // 3 = 3` steps over 7 examples, and `w` moves toward 3. The per-epoch counts are the evidence that the data arrived.

# %% [markdown]
# ## Try it 1
#
# `source = [4, 7, 9]`, `p = iter(source)`, `q = p`, `r = iter(source)`. Predict `next(p)`, `next(r)`, `next(q)`, `list(p)`, `list(r)`.

# %%
source = [4, 7, 9]
p = iter(source)
q = p
r = iter(source)
answers = [next(p), next(r), next(q), list(p), list(r)]
print(answers)
assert answers == [4, 4, 7, [9], [7, 9]]

# %% [markdown]
# **Worked answer.** `p` and `q` are one iterator: it gives 4, then 7, then `list(p)` collects the 9 that is left. `r` is a second iterator: it gives 4, and `list(r)` collects 7 and 9.

# %% [markdown]
# ## Try it 2
#
# Write the generator `countdown(start)` that yields `start`, `start - 1`, ..., 1. What does `list` of it give for 4? What does a second `list` of the same generator give?

# %%
def countdown(start):
    current = start
    while current >= 1:
        yield current
        current -= 1


gen = countdown(4)
first_pass = list(gen)
second_pass = list(gen)
print(first_pass, second_pass)
assert first_pass == [4, 3, 2, 1] and second_pass == []

# %% [markdown]
# **Worked answer.** The first pass gives `[4, 3, 2, 1]`. The second gives `[]`: the generator is exhausted. To count down again, call `countdown(4)` again.

# %% [markdown]
# ## Try it 3
#
# 50,000 examples, batch size 64. How many steps per epoch, and how large is the last batch? Check with the generator on a smaller case: 500 examples, batch size 64.

# %%
n, k = 50_000, 64
print("steps:", (n + k - 1) // k, "| last batch:", n % k)
small = [len(batch) for batch in batches(range(500), 64)]
print("500 examples:", small)
assert (n + k - 1) // k == 782 and n % k == 16
assert small == [64] * 7 + [52]

# %% [markdown]
# **Worked answer.** `50,000 = 781 × 64 + 16`: 781 full batches and one of 16, so 782 steps. For 500: `500 = 7 × 64 + 52`: seven full batches and one of 52.

# %% [markdown]
# ## Try it 4
#
# This function is meant to return the mean of a stream of numbers. It fails on a generator. Find the cause and repair it to compute a mean for a finite, nonempty iterable in one pass and reject empty input. An endless stream never reaches the final division.

# %%
def mean_broken(stream):
    total = sum(stream)
    count = sum(1 for _ in stream)
    return total / count


def mean_one_pass(stream):
    total = 0
    count = 0
    for value in stream:
        total += value
        count += 1
    if count == 0:
        raise ValueError("the mean of no values is undefined")
    return total / count


try:
    mean_broken(x for x in [2, 4, 9])
except ZeroDivisionError as error:
    print("broken:", type(error).__name__ + ":", error)
print("repaired:", mean_one_pass(x for x in [2, 4, 9]))
assert mean_one_pass(x for x in [2, 4, 9]) == 5

# %% [markdown]
# **Worked answer.** `sum(stream)` uses the generator up, so the count is 0 and the division fails. The repair makes one pass and updates both running values inside it. It also refuses an empty stream by name.

# %% [markdown]
# ## Try it 5
#
# Take the first three batches of size 4 from the endless stream 0, 1, 2, ... without an infinite loop. How many items were pulled from the stream?

# %%
pulled = []


def natural_numbers():
    number = 0
    while True:
        pulled.append(number)
        yield number
        number += 1


first_three = list(islice(batches(natural_numbers(), 4), 3))
print(first_three)
print("items pulled:", len(pulled))
assert first_three == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)] and len(pulled) == 12

# %% [markdown]
# **Worked answer.** `islice(..., 3)` asks for three batches and stops. Three batches of four need 12 items, and exactly 12 were pulled. `list(batches(natural_numbers(), 4))` without `islice` would never finish.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/059_iterators_generators_and_batching.md) and work its "More practice, fully worked" section on paper.
