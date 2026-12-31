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
# # Prereq 060 workbench: classes, methods and object contracts
#
# Companion to [lesson 060](../../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the observations a recorder receives, the values of a rejected replacement, the weights of the layers, the input to the model, and the learning rate and number of steps of the training loop. Change one value, predict the new output, run again.
#
# **The looking tool.** `vars(obj)` returns the dictionary of an instance's own attributes: its state, by name. The notebook prints it after each step so that the state is never guessed.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. Everything except the plotting is the standard library. The lesson's figures are drawn by `code/prereq_steps/figures/f060.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import math" makes the module `math` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f060.py"
spec = importlib.util.spec_from_file_location("f060", script)
f060 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f060)

TMP = Path(tempfile.mkdtemp(prefix="pq060_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f060)
             if name.startswith("_") and not name.startswith("__") and name not in ("_bare", "_box")))

# %% [markdown]
# **What to notice.** Four figure functions. `show(f060._module_tree, x=2.0)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a class, two instances and their state
#
# The cell defines `Recorder`, makes two instances, calls a method on one, and prints the state of both with `vars`.
#
# **Say it aloud:** "record is a new Recorder made with the name run A; record dot add of four calls add on record."
#
# **Predict first:** after the loop, what is `vars(record)`? What is `vars(other)`?

# %%
observations = [4, 9]   # <- edit me


class Recorder:
    kind = "integer observations"

    def __init__(self, name):
        self.name = name
        self.values = []

    def add(self, value):
        self.values.append(value)


record = Recorder("run A")
other = Recorder("run B")
for value in observations:
    record.add(value)

print("Recorder is a", type(Recorder).__name__, "| record is a", type(record).__name__)
print("state of record:", vars(record))
print("state of other: ", vars(other))
print("record.name is a", type(record.name).__name__, "| record.add is a", type(record.add).__name__)

# %% [markdown]
# **What to notice.** The class is made once. Each instance has its own state. `record.name` is data and `record.add` is a method: the dot looks the same, and the type tells them apart.

# %% [markdown]
# ## Step 2: the two steps of construction, done by hand
#
# A class call creates an empty instance and then runs `__init__` on it. The cell performs the two steps separately. `object.__new__(Recorder)` is the creation step alone.
#
# **Say it aloud:** "init does not create the object; it fills in an object that already exists."
#
# **Predict first:** what is the state after step 1? What does `__init__` return?

# %%
raw = object.__new__(Recorder)
print("step 1, created:     type", type(raw).__name__, "| state", vars(raw))
returned = Recorder.__init__(raw, "by hand")
print("step 2, initialized: __init__ returned", returned, "| state", vars(raw))

# %% [markdown]
# **What to notice.** The new instance exists with the state `{}` before `__init__` runs. `__init__` returns `None`; the class call is what returns the instance.

# %% [markdown]
# ## Step 3: where `self` comes from
#
# The cell makes the same kind of call three ways: on the instance, on the class with the instance passed by hand, and through a saved bound method after the name has been rebound.
#
# **Say it aloud:** "record dot add of four is Recorder dot add of record and four."
#
# **Predict first:** after the last line, which object received 7: the one named `record` now, or the one it named before?

# %%
record = Recorder("A")
record.add(4)
Recorder.add(record, 5)
bound = record.add
print("bound.__self__ is record:", bound.__self__ is record, "| bound.__func__ is Recorder.add:",
      bound.__func__ is Recorder.add)
first_object = record
record = Recorder("B")
bound(7)
print("first object:", vars(first_object))
print("record now:  ", vars(record))

# %% [markdown]
# **What to notice.** A bound method is a pair: the function and one instance. It keeps that instance when the name `record` is bound to another object.

# %% [markdown]
# ## Step 4: a list on the class is one list for everyone
#
# `SharedRun` writes `losses = []` in the class body. `Run` creates the list in `__init__`. The cell logs losses for two instances of each.
#
# **Say it aloud:** "for these ordinary attributes, reading looks on the instance, then on the class; assigning stores on the instance."
#
# **Predict first:** what are the losses of `b` in each version? Is the name `losses` in `vars(a)`?

# %%
class SharedRun:
    losses = []

    def log(self, loss):
        self.losses.append(loss)


class Run:
    def __init__(self):
        self.losses = []

    def log(self, loss):
        self.losses.append(loss)


for cls in (SharedRun, Run):
    a = cls()
    b = cls()
    a.log(0.9)
    a.log(0.7)
    b.log(5.0)
    print(f"{cls.__name__:<10} a: {a.losses}  b: {b.losses}  one list: {a.losses is b.losses}  "
          f"vars(a): {vars(a)}")

# %% [markdown]
# **What to notice.** With the class attribute, both instances show all three losses and `vars(a)` is `{}`: the instance owns nothing. With `__init__`, each instance owns its list.

# %%
show(f060._class_and_instances, first=("A", (2, 5, 9)), second=("B", ()), shadow=True)   # <- edit me

# %% [markdown]
# **What to notice.** The dashed arrows are the search order of a read: the instance first, then the class. Set `shadow=False` and the left instance no longer holds its own `kind`.

# %% [markdown]
# ## Step 5: ownership at the way in and the way out
#
# `LeakyCounts` stores the caller's list. `CountVector` stores a validated tuple. The cell changes the caller's list after construction.
#
# **Say it aloud:** "after this line, does anyone outside hold a reference to the same mutable thing the object stores?"
#
# **Predict first:** after `source.append(-100)`, what does each object hold?

# %%
class LeakyCounts:
    def __init__(self, values):
        self.values = values


class CountVector:
    def __init__(self, values):
        self.replace(values)

    def replace(self, values):
        if type(values) not in (list, tuple):
            raise ValueError("values must be a finite list or tuple")
        candidate = tuple(values)
        if any(type(value) is not int or value < 0 for value in candidate):
            raise ValueError("counts must be nonnegative integers")
        self._values = candidate

    def values(self):
        return self._values


source = [2, 5]
leaky = LeakyCounts(source)
safe = CountVector(source)
source.append(-100)
print("leaky:", leaky.values, "| same list as the caller's:", leaky.values is source)
print("safe: ", safe.values())

# %% [markdown]
# **What to notice.** `replace` permits only a list or tuple, then builds a candidate tuple. `any(...)` tests entries until it finds an invalid one. `type(True)` is `bool`, so the exact-int check rejects it even though it is nonnegative. The assignment runs only after all tests pass. The leaky object changed with no method call. The safe object stored its own tuple, which nothing can change.

# %% [markdown]
# ## Step 6: a rejected update, in two designs
#
# `PartialUpdate.replace` clears and then checks while appending. `CountVector.replace` builds a candidate, checks all of it, then assigns once. The cell sends both a bad replacement.
#
# **Say it aloud:** "every line that can fail comes before the one line that changes the stored state."
#
# **Predict first:** after the rejection, what does each object hold?

# %%
old_values = [2, 5]    # <- edit me
new_values = [7, -1]   # <- edit me


class PartialUpdate:
    def __init__(self, values):
        self._values = []
        self.replace(values)

    def replace(self, values):
        self._values.clear()
        for value in values:
            if type(value) is not int or value < 0:
                raise ValueError("counts must be nonnegative integers")
            self._values.append(value)


for cls in (PartialUpdate, CountVector):
    counts = cls(old_values)
    before = tuple(counts._values)
    try:
        counts.replace(new_values)
        outcome = "accepted"
    except ValueError as error:
        outcome = f"rejected ({error})"
    after = tuple(counts._values)
    print(f"{cls.__name__:<14} {outcome}: before {before}, after {after}")

# %%
show(f060._validate_then_commit, old=old_values, new=new_values)

# %% [markdown]
# **What to notice.** Both designs raise the same error. Only the state afterwards tells them apart: the first is left with a partial list, the second is exactly as before. Try `new_values = [7, 1]`: both accept it, so the bug is invisible on good input.

# %% [markdown]
# ## Step 7: special methods, one at a time
#
# The cell defines `Counts` with `__init__`, `__repr__`, `__eq__`, `__len__` and `__getitem__`, and tries the syntax each one unlocks.
#
# **Say it aloud:** "repr of c, c equals d, len of c, c at zero: each one calls a method I defined on the class."
#
# **Predict first:** is `a == b` true? Is `a is b` true? How many `__getitem__` calls does a `for` loop over three counts make?

# %%
class Counts:
    getitem_calls = 0

    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Counts({list(self._values)!r})"

    def __eq__(self, other):
        if type(other) is not Counts:
            return NotImplemented
        return self._values == other._values

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        Counts.getitem_calls += 1
        return self._values[index]


a = Counts([2, 5, 9])   # <- edit me
b = Counts([2, 5, 9])
print("repr:", repr(a), "| inside a list:", [a])
print("a == b:", a == b, "| a is b:", a is b, "| a == (2, 5, 9):", a == (2, 5, 9))
print("len(a):", len(a), "| bool(Counts([])):", bool(Counts([])))
print("a[0]:", a[0], "| a[0:2]:", a[0:2])
Counts.getitem_calls = 0
seen = [value for value in a]
print("a for loop saw", seen, "using", Counts.getitem_calls, "__getitem__ calls")
try:
    hash(a)
except TypeError as error:
    print("hash(a):", type(error).__name__ + ":", error)

# %%
show(f060._special_methods)

# %% [markdown]
# **What to notice.** Equal values, two objects. A comparison with a tuple is declined and ends as `False`. An empty `Counts` is false in a truth test. The loop made one more `__getitem__` call than there are items: the last one raised `IndexError`, which ended the loop. Defining `__eq__` removed hashing. The table is the map of what each method unlocks.

# %% [markdown]
# ## Step 8: a callable object
#
# `Scale` defines `__call__`, so an instance can be called like a function while carrying its own state.
#
# **Say it aloud:** "triple of five runs Scale dot dunder call with triple as self and five as x."
#
# **Predict first:** what are `triple(5)` and `type(triple).__call__(triple, 5)`?

# %%
factor = 3   # <- edit me


class Scale:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, x):
        return self.factor * x


triple = Scale(factor)
print("triple(5):", triple(5), "| spelled out:", type(triple).__call__(triple, 5), "| callable:", callable(triple))
print("as a callback:", [triple(x) for x in (1, 2, 3)])

# %% [markdown]
# **What to notice.** The instance is an operation with state. A neural-network layer is this: an operation that carries its weights.

# %% [markdown]
# ## Step 9: a hash on a mutable object loses the entry
#
# The cell gives a mutable class both `__eq__` and `__hash__`, stores an instance as a dictionary key and then changes it. It also checks whether "differ by at most 1" is transitive.
#
# **Say it aloud:** "equal implies equal hash, and a stored key's hash must not change."
#
# **Predict first:** after the change, is `key in table` true? Is the key still listed in the table?

# %%
class HashedCounts:
    def __init__(self, values):
        self._values = tuple(values)

    def replace(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"HashedCounts({list(self._values)!r})"

    def __eq__(self, other):
        if type(other) is not HashedCounts:
            return NotImplemented
        return self._values == other._values

    def __hash__(self):
        return hash(self._values)


key = HashedCounts([2, 5])
table = {key: "run A"}
print("before:", key in table)
key.replace([7])
print("after: ", key in table, "| still listed:", list(table))


def close(x, y):
    return math.isclose(x, y, rel_tol=0.0, abs_tol=1.0)


print("close(0, 0.75):", close(0.0, 0.75), "| close(0.75, 1.5):", close(0.75, 1.5), "| close(0, 1.5):", close(0.0, 1.5))

# %% [markdown]
# **What to notice.** The entry is inside the dictionary and cannot be found: its hash changed after it was filed. And closeness is not transitive, so it cannot serve as the `==` of a container.

# %% [markdown]
# ## Step 10: a tiny Module
#
# The base class `Module` supplies `__call__` and `parameters()`. Derived classes supply the needed initialization and computation. `isinstance(value, Module)` includes subclasses such as `Affine`; `type(value) is Module` does not. This simplified base class has no initializer of its own, so there is no setup for `super().__init__()` to perform. The cell builds a model of three parts and calls it.
#
# **Say it aloud:** "model of x runs Module's dunder call, which looks up and calls forward on this instance."
#
# **Predict first:** for the weights below and `x = 2.0`, compute `first`, then `act`, then `second` by hand. How many parameters does the model have?

# %%
first_layer = (2.0, -1.0)    # <- edit me: weight, bias
second_layer = (-3.0, 0.5)   # <- edit me: weight, bias
x = 2.0                      # <- edit me


class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0

    def __repr__(self):
        return f"Parameter({self.value})"


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        for value in vars(self).values():
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                yield from value.parameters()


class Affine(Module):
    def __init__(self, weight, bias):
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def forward(self, x):
        return self.weight.value * x + self.bias.value


class ReLU(Module):
    def forward(self, x):
        return x if x > 0 else 0.0


class TwoStep(Module):
    def __init__(self, first, second):
        self.first = Affine(*first)
        self.act = ReLU()
        self.second = Affine(*second)

    def forward(self, x):
        return self.second(self.act(self.first(x)))


model = TwoStep(first_layer, second_layer)
after_first = model.first(x)
after_act = model.act(after_first)
print("first:", after_first, "| act:", after_act, "| second:", model.second(after_act))
print("model(x):", model(x))
print("parameters:", list(model.parameters()))
print("__call__ comes from Module:", type(model).__call__ is Module.__call__)

# %%
show(f060._module_tree, x=x, first=first_layer, second=second_layer)

# %% [markdown]
# **What to notice.** The implicit call finds `__call__` on the class or its base class. Inside it, `self.forward` uses ordinary attribute lookup: instance, class, then base class for these methods. Here no instance attribute shadows `forward`, so the class supplies a bound method. The call walks the tree along `forward`. `parameters()` walks the same tree and yields the four `Parameter` objects in the order of the red numbers. `Affine(*first)` spreads the pair into the two arguments.

# %% [markdown]
# ## Step 11: train a one-layer model through `parameters()` (a plot you can change)
#
# The data are three points of `y = 3x + 1`. The mean squared error is `L = (1/n) Σ error_i²`. With `error_i = w*x_i + b - target_i`, the chain rule gives contributions `2*error_i*x_i/n` for the weight and `2*error_i/n` for the bias. Reset gradients to zero before accumulating: old gradients were evaluated at old weights and must not be added to this step. The loop updates every parameter that `parameters()` yields. The cell plots the loss at every step.
#
# **Say it aloud:** "for p in line dot parameters: p dot value minus-equals rate times p dot grad."
#
# **Predict first:** toward which weight and bias should the model move? What happens to the curve if you raise `rate` to 0.25?

# %%
rate = 0.1    # <- edit me
steps = 120   # <- edit me

line = Affine(0.0, 0.0)
data = [(1.0, 4.0), (2.0, 7.0), (3.0, 10.0)]
history = []
for step in range(steps):
    for p in line.parameters():
        p.grad = 0.0
    loss = 0.0
    for x_i, target in data:
        error = line(x_i) - target
        loss += error * error / len(data)
        line.weight.grad += 2 * error * x_i / len(data)
        line.bias.grad += 2 * error / len(data)
    history.append(loss)
    for p in line.parameters():
        p.value -= rate * p.grad
    if step == 0:
        print(f"first update: gradients {line.weight.grad:.1f}, {line.bias.grad:.1f}  "
              f"weight {line.weight.value:.4f}  bias {line.bias.value:.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(steps), history, color="#0072B2", marker="o", markersize=3)
ax.set_yscale("log")
ax.set_xlabel("step")
ax.set_ylabel("mean squared error (log scale)")
ax.set_title(f"Training Affine(0, 0) on y = 3x + 1 with rate {rate}")
plt.show()
print(f"after {steps} steps: weight {line.weight.value:.4f}, bias {line.bias.value:.4f}, last loss {history[-1]:.6f}")

# %% [markdown]
# **What to notice.** The loss falls on a log scale and the parameters approach weight 3 and bias 1. The update code never names `weight` or `bias`: it reaches them through `parameters()`, and it changes the model because it holds the same `Parameter` objects the model holds.
#
# With the default rate 0.1, trace the first update in exact arithmetic. The initial predictions are zero, so the errors are -4, -7 and -10. Multiplying by inputs 1, 2 and 3 gives -4, -14 and -30; adding gives -48. Multiply by 2 to get -96, then divide by 3 to get the weight gradient -32. For the bias, add the errors to get -21, multiply by 2 to get -42, then divide by 3 to get -14. Rate times gradient gives -3.2 and -1.4. Subtract those from the zero parameters to get weight 3.2 and bias 1.4. The printed first update checks the loop, rounded to four decimal places; the stored float bias is 1.4000000000000001. Changing `rate` changes those updated values.

# %% [markdown]
# ## Try it 1
#
# Predict the three printed values.
#
# ```python
# class Meter:
#     unit = "tokens"
#     readings = []
# m1, m2 = Meter(), Meter()
# m1.unit = "bytes"
# m1.readings.append(10)
# print(m2.unit, m2.readings, vars(m1))
# ```

# %%
class Meter:
    unit = "tokens"
    readings = []


m1, m2 = Meter(), Meter()
m1.unit = "bytes"
m1.readings.append(10)
print(m2.unit, m2.readings, vars(m1))
assert (m2.unit, m2.readings, vars(m1)) == ("tokens", [10], {"unit": "bytes"})

# %% [markdown]
# **Worked answer.** `m1.unit = "bytes"` is an assignment: stored on `m1` only, so `m2.unit` still finds the class's `tokens`. `m1.readings.append(10)` is a read and a mutation: the list is found on the class and changed, so `m2.readings` shows `[10]`. `vars(m1)` holds only `unit`.

# %% [markdown]
# ## Try it 2
#
# Write a class `Temperature` that stores a value in kelvin. Its invariant: the value is a finite `float` that is at least 0. `set(value)` must leave the object unchanged when the value is rejected. Show a rejected update.

# %%
class Temperature:
    def __init__(self, kelvin):
        self.set(kelvin)

    def set(self, kelvin):
        if type(kelvin) not in (int, float) or not math.isfinite(kelvin) or kelvin < 0:
            raise ValueError(f"kelvin must be a finite number >= 0, got {kelvin!r}")
        self._kelvin = float(kelvin)

    def __repr__(self):
        return f"Temperature({self._kelvin})"


t = Temperature(300)
before = repr(t)
try:
    t.set(-5)
except ValueError as error:
    print("rejected:", error)
print(t)
assert repr(t) == before == "Temperature(300.0)"

# %% [markdown]
# **Worked answer.** The check comes before the single assignment to `self._kelvin`, so a rejection cannot change the state. `__init__` uses `set`, so construction and update share one rule.

# %% [markdown]
# ## Try it 3
#
# Give `Temperature` an `__eq__` that compares kelvin values and declines other types. Predict `Temperature(300) == Temperature(300.0)`, `Temperature(300) == 300.0`, and whether `hash` still works.

# %%
class Temperature2(Temperature):
    def __eq__(self, other):
        if not isinstance(other, Temperature2):
            return NotImplemented
        return self._kelvin == other._kelvin


same = Temperature2(300) == Temperature2(300.0)
with_float = Temperature2(300) == 300.0
try:
    hash(Temperature2(300))
    hashable = True
except TypeError:
    hashable = False
print(same, with_float, hashable)
assert (same, with_float, hashable) == (True, False, False)

# %% [markdown]
# **Worked answer.** Equal kelvin values compare equal. The comparison with a float is declined by both sides and ends as `False`. Defining `__eq__` without `__hash__` makes the class unhashable. `class Temperature2(Temperature):` derives from the first class, so it starts with its `__init__`, `set` and `__repr__`.

# %% [markdown]
# ## Try it 4
#
# Write a callable class `Clip(low, high)` whose instances return `low` for inputs below `low`, `high` for inputs above `high`, and the input otherwise. Apply `Clip(0.0, 1.0)` to `[-0.5, 0.25, 3.0]`.

# %%
class Clip:
    def __init__(self, low, high):
        if not low <= high:
            raise ValueError("low must not exceed high")
        self.low = low
        self.high = high

    def __call__(self, x):
        if x < self.low:
            return self.low
        if x > self.high:
            return self.high
        return x


clip = Clip(0.0, 1.0)
clipped = [clip(x) for x in [-0.5, 0.25, 3.0]]
print(clipped)
assert clipped == [0.0, 0.25, 1.0]

# %% [markdown]
# **Worked answer.** `__init__` stores the two limits after checking them. `__call__` uses them. `Clip(0.0, 1.0)` and `Clip(-1.0, 1.0)` are two different operations made from one class.

# %% [markdown]
# ## Try it 5
#
# `sum(1 for _ in net.parameters())` counts one per yielded parameter. `_` names an unused item. A generator has no `len`, and counting consumes it; later traversals need a fresh call.
#
# Using the `Module`, `Affine` and `ReLU` classes of step 10, build a model with three `Affine` layers and a `ReLU` after each of the first two. How many parameters does `parameters()` yield? Then make the third layer's weight the same object as the first layer's weight. How many does the walk yield now, and how many distinct objects are there?

# %%
class ThreeStep(Module):
    def __init__(self):
        self.a = Affine(1.0, 0.0)
        self.r1 = ReLU()
        self.b = Affine(2.0, 0.0)
        self.r2 = ReLU()
        self.c = Affine(3.0, 0.0)

    def forward(self, x):
        return self.c(self.r2(self.b(self.r1(self.a(x)))))


net = ThreeStep()
count_before = sum(1 for _ in net.parameters())
net.c.weight = net.a.weight
walked = list(net.parameters())
distinct = len({id(p) for p in walked})
print("before tying:", count_before, "| after tying, yielded:", len(walked), "| distinct objects:", distinct)
print("net(1.0):", net(1.0))
assert (count_before, len(walked), distinct) == (6, 6, 5)

# %% [markdown]
# **Worked answer.** Three `Affine` layers hold six parameters. After tying, the walk still yields six items, because it yields once per attribute, and two attributes now refer to one object: five distinct objects. An update loop over this walk would step the shared weight twice. A walk for real use must skip objects it has already yielded, compared by identity. `net(1.0)` is now `1 × 1 = 1`, then `2 × 1 = 2`, then `1 × 2 = 2`: the third layer uses the first layer's weight.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) and work its "More practice, fully worked" section on paper.
