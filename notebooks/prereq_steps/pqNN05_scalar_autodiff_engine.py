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
# # Prereq NN05 workbench: building a scalar automatic-differentiation engine
#
# Companion to [neural-network chapter 05](../../prereq/research/neural_networks/05_building_a_scalar_autodiff_engine.md). It follows the chapter's order: three ways to get a derivative, a value that remembers its inputs, the primitives and their local partials, the forward pass and the graph, the backward pass, the `=` bug, the order of the backward pass, the contract of `backward`, a network made of scalar nodes, independent routes, and training on XOR.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up, and the whole engine in thirty lines
#
# This cell imports the libraries, loads the chapter's figure script by its file path, and defines the engine: `leaf`, `add`, `mul`, `tanh`, `binary_loss`, `sum_nodes`, `mean_nodes` and `backward`. They mirror `prereq/research/neural_networks/autodiff/engine.py` without its validation. Every later step uses these functions.
#
# **Say it aloud:** "each primitive appends a record, value and parent occurrences, and returns the position of that record."
#
# **Predict first:** how many figures does the chapter show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN05.py"
spec = importlib.util.spec_from_file_location("fNN05", script)
fNN05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN05)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN05_"))
figure_paths = {p.name: p for p in fNN05.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exponential = math.exp(z)
    return exponential / (1.0 + exponential)


def binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    tape.append((loss, ((logit, sigmoid(z) - target),)))
    return len(tape) - 1


def sum_nodes(tape, nodes):
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def mean_nodes(tape, nodes):
    return mul(tape, sum_nodes(tape, nodes), leaf(tape, 1.0 / len(nodes)))


def backward(tape, output, seed=1.0, show_steps=False):
    adjoints = [0.0] * len(tape)
    adjoints[output] = seed
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
            if show_steps:
                print(f"child {child} -> parent {parent}: add {adjoints[child]} * {partial}   adjoints = {adjoints}")
    return adjoints


def show_tape(tape, names=None):
    for index, (value, parents) in enumerate(tape):
        name = names[index] if names else ""
        print(f"  {index:3d} {name:8s} value {value:<12.6g} parents {parents}")


# %% [markdown]
# **What to notice.** Nine figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode. Each primitive that appends a record returns `len(tape) - 1`, its new handle. Composition helpers return their result handle; `sum_nodes(tape, [0])` reuses handle 0 without appending. `backward` returns an adjoint list.

# %% [markdown]
# ## Step 1: three ways to get one derivative
#
# The cell differentiates `f(x) = tanh(x·x)` at one input by a symbolic formula, by the automatic route written out by hand, and by central finite differences with several steps.
#
# **Say it aloud:** "symbolic gives a formula, automatic gives a number with no step size, finite differences give a number that depends on the step."
#
# **Predict first:** which finite-difference step gives the smallest error: `1e-1`, `1e-5` or `1e-13`?

# %%
x0 = 0.5      # <- edit me

s = sp.Symbol("x")
formula = sp.diff(sp.tanh(s * s), s)
exact = float(formula.subs(s, sp.Rational(str(x0))).evalf(30))
print("symbolic formula:", formula)
print("symbolic value  :", exact)

a = x0 * x0
t = math.tanh(a)
automatic = (1.0 - t * t) * (x0 + x0)
print("automatic value :", automatic, " error", abs(automatic - exact))

for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
    estimate = (math.tanh((x0 + h) ** 2) - math.tanh((x0 - h) ** 2)) / (2 * h)
    print(f"h = {h:.0e}  finite difference = {estimate:.15f}  error = {abs(estimate - exact):.1e}")
show("NN05_three_routes_error.png")

# %% [markdown]
# **What to notice.** Among the sampled steps, the finite-difference error falls, reaches a minimum near `h = 1e-5` to `1e-6`, and rises again. This sampled minimum is not a lower bound over every possible step. The automatic value has no `h`. In the picture this is the V-shaped curve against the flat dashed line. Change `x0` and run again: the best step and the size of the smallest error depend on the input.

# %% [markdown]
# ## Step 2: a value that remembers its inputs
#
# The cell builds a tape by hand, without the helper functions: a leaf, then the record of `q = x·x`.
#
# **Say it aloud:** "the record of q is: value four, and two parent occurrences of handle zero, each with local partial two."
#
# **Predict first:** the record of `q` when the leaf holds 3 in place of 2.

# %%
x_value = 2.0      # <- edit me

tape = []
tape.append((x_value, ()))
x = len(tape) - 1
tape.append((tape[x][0] * tape[x][0], ((x, tape[x][0]), (x, tape[x][0]))))
q = len(tape) - 1
print("handles: x =", x, " q =", q)
show_tape(tape, ["x", "q = x*x"])
print("sum of q's partials:", sum(partial for _, partial in tape[q][1]), " (this is dq/dx = 2x)")
show("NN05_tape_records.png")

# %% [markdown]
# **What to notice.** The handle `x` is `0`; the value is `tape[x][0]`. The record of `q` lists handle 0 twice, once per slot of the product. In the picture (the tape of Step 5) every arrow points to an earlier record: append order is a topological order.

# %% [markdown]
# ## Step 3: addition and multiplication store their local partials
#
# The cell builds `a + b` and `a·b` with the engine functions and checks each stored partial by nudging one input of the primitive.
#
# **Say it aloud:** "the partial of a sum is one for each input; the partial of a product for one slot is the value in the other slot."
#
# **Predict first:** the two records for `a = 3`, `b = 4`.

# %%
a_value, b_value = 3.0, 4.0      # <- edit me

tape = []
a = leaf(tape, a_value)
b = leaf(tape, b_value)
s_node = add(tape, a, b)
p_node = mul(tape, a, b)
show_tape(tape, ["a", "b", "a + b", "a * b"])
h = 1e-6
print("nudged d(ab)/da:", round(((a_value + h) * b_value - (a_value - h) * b_value) / (2 * h), 6),
      " stored:", tape[p_node][1][0][1])
print("nudged d(ab)/db:", round((a_value * (b_value + h) - a_value * (b_value - h)) / (2 * h), 6),
      " stored:", tape[p_node][1][1][1])

# %% [markdown]
# **What to notice.** The sum's partials are `1.0, 1.0` whatever the inputs are. The product's partials are the two input values, swapped. They are numbers at this point, not formulas: change `a_value` and the stored partial for `b` changes.

# %% [markdown]
# ## Step 4: tanh and the binary loss, and what saturation does
#
# The cell applies `tanh` at several inputs and prints the stored partial `1 − t·t`, compares an input-based derivative formula at 20, then evaluates the binary-loss primitive.
#
# **Say it aloud:** "the local partial of tanh is one minus the output squared; the local partial of the binary loss is sigmoid of z minus y."
#
# **Predict first:** the stored partial of tanh at `z = 20`.

# %%
inputs = [0.0, 1.0, 2.5, 10.0, 20.0]      # <- edit me

for z_value in inputs:
    tape = []
    node = tanh(tape, leaf(tape, z_value))
    print(f"tanh({z_value:5.1f}) = {tape[node][0]!r:22}  stored partial = {tape[node][1][0][1]!r}")

u = math.exp(-2.0 * abs(20.0))
print("input-based tanh partial at 20:", 4.0 * u / (1.0 + u) ** 2)

tape = []
loss = binary_loss(tape, leaf(tape, 2.0), 1)
print("binary loss at z = 2, y = 1:", tape[loss])
show("NN05_local_slopes.png")

# %% [markdown]
# **What to notice.** At `z = 20` the float `tanh` is exactly `1.0` and the stored partial is exactly `0.0`, although the real derivative is about `1.7e-17`. With `u = exp(−2|z|)`, the equivalent formula `4u/(1+u)²` preserves that small positive derivative here. A zero local partial blocks this path; another branch can still contribute to an upstream parameter. The loss record has one parent (the logit) with partial `sigmoid(2) − 1 = −0.1192…`; the target is plain data, not a node.

# %% [markdown]
# ## Step 5: the forward pass of (x + y)·x and its graph
#
# The cell builds the chapter's example and prints the tape.
#
# **Say it aloud:** "x is used twice: once inside the sum and once directly by the product."
#
# **Predict first:** the four records for `x = 2`, `y = 3`.

# %%
x_value, y_value = 2.0, 3.0      # <- edit me

tape = []
x = leaf(tape, x_value)
y = leaf(tape, y_value)
summed = add(tape, x, y)
output = mul(tape, summed, x)
show_tape(tape, ["x", "y", "s = x+y", "f = s*x"])
show("NN05_graph_forward.png")

# %% [markdown]
# **What to notice.** Record 3 lists parent 2 with partial `x` and parent 0 with partial `s`. Handle 0 appears in records 2 and 3: two uses of x, two arrows leaving the box x in the picture.

# %% [markdown]
# ## Step 6: the backward pass, one multiply-add at a time
#
# The cell runs `backward` on the tape of Step 5 with the trace switched on, then again with seed 2.
#
# **Say it aloud:** "the adjoint of the parent gets, added to what it has, the adjoint of the child times the local partial."
#
# **Predict first:** fill the adjoint list `[x, y, s, f]` by hand after each of the four steps.

# %%
seed = 1.0      # <- edit me

first = backward(tape, output, seed=seed, show_steps=True)
print("df/dx =", first[x], "  df/dy =", first[y])
second = backward(tape, output, seed=2.0)
print("seed 2:", second[x], second[y], "  same list object as the first result?", first is second)
show("NN05_reverse_sweep.png")

# %% [markdown]
# **What to notice.** Four trace lines, one per edge. In the third line the adjoint of x goes from 5 to 7: the second route into x is added. With the default first seed 1, seed 2 doubles every adjoint. Each request computes the derivative multiplied by its seed; the unscaled derivative stays the same. Each call returns its own list.

# %% [markdown]
# ## Step 7: the bug that `=` makes
#
# The cell runs the backward loop with `=` in place of `+=` and compares with a nudged estimate.
#
# **Say it aloud:** "overwrite loses the first contribution to a node that is used twice."
#
# **Predict first:** the wrong value of `df/dx`.

# %%
def backward_with_bug(tape, output):
    adjoints = [0.0] * len(tape)
    adjoints[output] = 1.0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] = adjoints[child] * partial      # BUG
    return adjoints


def f_plain(xv, yv):
    return (xv + yv) * xv


h = 1e-6
bad = backward_with_bug(tape, output)
print("with =  : df/dx =", bad[x], "  df/dy =", bad[y])
print("with += : df/dx =", first[x] / seed, "  df/dy =", first[y] / seed)
print("nudged  : df/dx =", round((f_plain(x_value + h, y_value) - f_plain(x_value - h, y_value)) / (2 * h), 6))

# %% [markdown]
# **What to notice.** `df/dy` is right in both versions, because y is used once. `df/dx` is wrong with `=`: the contribution 5 from the product is replaced by the contribution 2 from the sum. The forward value is the same, so only a gradient check finds this.

# %% [markdown]
# ## Step 8: the order of the backward pass
#
# The cell finds a topological order of `L = 3q + (q + x)`, `q = x·x`, with a depth-first walk, and then runs the backward sweep in an order you choose.
#
# **Say it aloud:** "visit the parents first, then write the node down; read the list backward for the backward pass."
#
# **Predict first:** `dL/dx` at `x = 2` when q is processed before s.

# %%
parents = {"L": ["r", "s"], "r": ["three", "q"], "s": ["q", "x"], "q": ["x", "x"], "x": [], "three": []}
edges = {"L": [("r", 1.0), ("s", 1.0)], "r": [("three", 4.0), ("q", 3.0)], "s": [("q", 1.0), ("x", 1.0)],
         "q": [("x", 2.0), ("x", 2.0)], "x": [], "three": []}

order, visited = [], set()


def visit(name):
    if name in visited:
        return
    visited.add(name)
    for parent in parents[name]:
        visit(parent)
    order.append(name)


visit("L")
print("topological order:", order)


def sweep(sequence):
    adjoint = {name: 0.0 for name in parents}
    adjoint["L"] = 1.0
    for child in sequence:
        for parent, partial in edges[child]:
            adjoint[parent] += adjoint[child] * partial
    return adjoint["x"]


my_order = ["L", "r", "q", "s", "three", "x"]      # <- edit me: try other orders
print("reverse of the depth-first order:", order[::-1], "-> dL/dx =", sweep(order[::-1]))
print("my order                        :", my_order, "-> dL/dx =", sweep(my_order))
show("NN05_shared_node_order.png")

# %% [markdown]
# **What to notice.** The visited set makes each node appear once; without that guard the accumulating sweep can count contributions again. The valid order gives 17. With q before s the result is 13: q passed on an adjoint of 3 and the 1 from s arrived too late. Move `"s"` in front of `"q"` in `my_order` and the answer becomes 17 again.

# %% [markdown]
# ## Step 9: why accumulate at a node? Count the work
#
# The cell builds a chain of doublings `y ← y + y` and counts the multiply-add steps of the tape sweep and of a method that pushes every path separately.
#
# **Say it aloud:** "the sweep costs one step per edge; the path method costs one step per edge of every path."
#
# **Predict first:** the two counts for 10 doublings.

# %%
doublings = 10      # <- edit me (keep it below 20)

tape = [(1.0, ())]
for _ in range(doublings):
    last = len(tape) - 1
    tape.append((2 * tape[last][0], ((last, 1.0), (last, 1.0))))

sweep_steps = sum(len(record[1]) for record in tape)
stack, path_steps, total = [(len(tape) - 1, 1.0)], 0, 0.0
while stack:
    node, amount = stack.pop()
    if node == 0:
        total += amount
    for parent, partial in tape[node][1]:
        path_steps += 1
        stack.append((parent, amount * partial))
print("dy/dx by the sweep:", backward(tape, len(tape) - 1)[0], "  by paths:", total)
print("steps: sweep", sweep_steps, "  every path", path_steps)
show("NN05_path_count.png")

# %% [markdown]
# **What to notice.** Both give `2**doublings`. The sweep needs `2·doublings` steps, the path method `2**(doublings+1) − 2`. Accumulating with `+=` and then sending one message is what keeps reverse mode proportional to the number of edges.

# %% [markdown]
# ## Step 10: ancestors, unrelated nodes and later nodes
#
# The cell builds a tape with an unrelated leaf and a later node that uses the output, finds the ancestors of the chosen output, and shows which adjoints stay zero.
#
# **Say it aloud:** "the output depends on its ancestors only; everything else gets adjoint zero."
#
# **Predict first:** the adjoint of the unrelated leaf and of the later node `g`.

# %%
tape = []
x = leaf(tape, 2.0)
y = leaf(tape, 3.0)
u = leaf(tape, 7.0)                 # unrelated to f
f = mul(tape, add(tape, x, y), x)
g = mul(tape, f, u)                 # a later node that uses f
chosen = f                          # <- edit me: try g

ancestors, pending = set(), [chosen]
while pending:
    node = pending.pop()
    if node in ancestors:
        continue
    ancestors.add(node)
    pending.extend(parent for parent, _ in tape[node][1])
print("ancestors of the chosen output:", sorted(ancestors))
print("adjoints:", backward(tape, chosen))

# %% [markdown]
# **What to notice.** For output `f` the ancestors are `[0, 1, 3, 4]`; the unrelated leaf (index 2) and `g` (index 5) have adjoint 0. This small `backward` gets the zeros without the ancestor set, because non-ancestors never receive anything; the validated engine uses the set to skip them. Choose `g` and every node becomes an ancestor.

# %% [markdown]
# ## Step 11: the smallest network, node by node
#
# The cell builds a one-input, one-hidden-unit network on the tape and prints every value and adjoint.
#
# **Say it aloud:** "w times x, plus b, tanh, times v, plus c, then the binary loss."
#
# **Predict first:** the sign of each of the four parameter gradients when the target is 1 and the logit is negative.

# %%
w0, b0, v0, c0 = 0.5, 0.0, 2.0, -1.0      # <- edit me
x0, y0 = 1.0, 1                            # <- edit me

tape = []
w, b, v, c, xn = (leaf(tape, value) for value in (w0, b0, v0, c0, x0))
hidden = tanh(tape, add(tape, mul(tape, w, xn), b))
logit = add(tape, mul(tape, v, hidden), c)
loss = binary_loss(tape, logit, y0)
adjoints = backward(tape, loss)
names = ["w", "b", "v", "c", "x", "w*x", "a", "h", "v*h", "z", "loss"]
for index, name in enumerate(names):
    print(f"{index:3d} {name:5s} value {tape[index][0]: .6f}   adjoint {adjoints[index]: .6f}")
print("gradient (w, b, v, c):", [round(adjoints[node], 6) for node in (w, b, v, c)])

# %% [markdown]
# **What to notice.** All four gradients are negative: raising any parameter raises the logit, which lowers the loss for target 1. The input x also has an adjoint (`−0.408113`); it is computed and not used. Set `y0 = 0` and every sign flips.

# %% [markdown]
# ## Step 12: the full builder, checked by two other routes
#
# The cell builds the two-layer network for a batch, takes the gradient from the tape, and compares it with hand-written formulas and with central finite differences of a separate forward expression.
#
# **Say it aloud:** "the absolute difference is at most a-tol plus r-tol times the larger absolute value."
#
# **Predict first:** which comparison has the larger differences, and by roughly how many decimal places?

# %%
d, hidden_units, seed = 2, 3, 7      # <- edit me
examples = (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))


def initial_parameters(inputs, hidden, seed):
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(inputs) for _ in range(inputs * hidden)] + [0.0] * hidden
            + [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)] + [0.0])


def tape_loss_and_gradient(parameters, inputs, hidden, examples):
    tape = []
    p = [leaf(tape, number) for number in parameters]
    losses = []
    for xs, target in examples:
        x_nodes = [leaf(tape, number) for number in xs]
        acts = []
        for j in range(hidden):
            products = [mul(tape, p[j * inputs + k], x_nodes[k]) for k in range(inputs)]
            acts.append(tanh(tape, sum_nodes(tape, products + [p[inputs * hidden + j]])))
        products = [mul(tape, p[inputs * hidden + hidden + j], acts[j]) for j in range(hidden)]
        losses.append(binary_loss(tape, sum_nodes(tape, products + [p[-1]]), target))
    objective = mean_nodes(tape, losses)
    adjoints = backward(tape, objective)
    return tape[objective][0], [adjoints[node] for node in p], len(tape)


def plain_loss(parameters, inputs, hidden, examples):
    rows = [parameters[j * inputs:(j + 1) * inputs] for j in range(hidden)]
    biases = parameters[inputs * hidden:inputs * hidden + hidden]
    out = parameters[inputs * hidden + hidden:-1]
    total = 0.0
    for xs, target in examples:
        acts = [math.tanh(sum(wk * xk for wk, xk in zip(row, xs)) + bias) for row, bias in zip(rows, biases)]
        z = sum(vj * aj for vj, aj in zip(out, acts)) + parameters[-1]
        total += max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    return total / len(examples)


def manual_gradient(parameters, inputs, hidden, examples):
    rows = [parameters[j * inputs:(j + 1) * inputs] for j in range(hidden)]
    biases = parameters[inputs * hidden:inputs * hidden + hidden]
    out = parameters[inputs * hidden + hidden:-1]
    dw = [[0.0] * inputs for _ in range(hidden)]
    db, dv, dc = [0.0] * hidden, [0.0] * hidden, 0.0
    for xs, target in examples:
        acts = [math.tanh(sum(rows[j][k] * xs[k] for k in range(inputs)) + biases[j]) for j in range(hidden)]
        z = sum(out[j] * acts[j] for j in range(hidden)) + parameters[-1]
        dz = (sigmoid(z) - target) / len(examples)
        dc += dz
        for j in range(hidden):
            dv[j] += dz * acts[j]
            da = dz * out[j] * (1.0 - acts[j] ** 2)
            db[j] += da
            for k in range(inputs):
                dw[j][k] += da * xs[k]
    return [number for row in dw for number in row] + db + dv + [dc]


parameters = initial_parameters(d, hidden_units, seed)
loss_value, g_tape, nodes = tape_loss_and_gradient(parameters, d, hidden_units, examples)
g_manual = manual_gradient(parameters, d, hidden_units, examples)
g_fd = []
for i, original in enumerate(parameters):
    plus, minus = list(parameters), list(parameters)
    plus[i], minus[i] = original + 1e-5, original - 1e-5
    g_fd.append((plain_loss(plus, d, hidden_units, examples) - plain_loss(minus, d, hidden_units, examples))
                / (plus[i] - minus[i]))
print("loss", loss_value, " tape nodes", nodes, " parameters", len(parameters))
print("largest |tape - manual|           :", max(abs(a - b) for a, b in zip(g_tape, g_manual)))
print("largest |tape - finite difference|:", max(abs(a - b) for a, b in zip(g_tape, g_fd)))
scaled = max(abs(a - b) / (1e-8 + 1e-5 * max(abs(a), abs(b))) for a, b in zip(g_tape, g_fd))
print("largest finite-difference error as a fraction of its allowance:", scaled)
show("NN05_routes_agreement.png")

# %% [markdown]
# **What to notice.** Tape and manual formulas agree to about `1e-17`; tape and finite differences to about `1e-11`. The gap of six decimal places is the finite difference's own error. Both are far inside their allowances. With `hidden_units = 3` and three examples the tape has 89 nodes.

# %% [markdown]
# ## Step 13: train XOR, and a plot you can change
#
# The cell trains the two-layer network on the four XOR rows with full-batch gradient descent, rebuilding the tape at every update, and plots the loss.
#
# **Say it aloud:** "p becomes p minus the learning rate times the gradient; then build a new tape."
#
# **Predict first:** the loss before any update (think of a model that answers probability one half), and whether seed 0 passes the gate "four rows correct and final loss below 0.03".

# %%
train_seed = 0         # <- edit me
train_hidden = 4       # <- edit me
learning_rate = 0.5    # <- edit me
steps = 2000           # <- edit me (the chapter uses 4000)

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
parameters = initial_parameters(2, train_hidden, train_seed)
history = []
for step in range(steps + 1):
    loss_value, gradient, nodes = tape_loss_and_gradient(parameters, 2, train_hidden, XOR)
    history.append(loss_value)
    if step < steps:
        parameters = [p - learning_rate * g for p, g in zip(parameters, gradient)]
print("first loss", round(history[0], 6), " final loss", round(history[-1], 6), " tape nodes per step", nodes)

fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.semilogy(range(len(history)), history, color="#0072B2", linewidth=2, label=f"seed {train_seed}, {train_hidden} hidden units")
ax.axhline(0.03, color="#777777", linestyle="--", label="gate 0.03")
ax.set_xlabel("full-batch update")
ax.set_ylabel("mean binary loss (logarithmic axis)")
ax.set_title("XOR trained with the scalar tape engine")
ax.grid(True, which="major", color="#dddddd")
ax.legend()
plt.show()
show("NN05_xor_training.png")

# %% [markdown]
# **What to notice.** The first loss is close to `ln 2 = 0.693`. With the default settings the curve crosses the gate before update 500. The second picture is the chapter's figure for all five declared seeds and 4000 updates. Try `train_hidden = 1`: one hidden unit cannot represent XOR, and the loss stays near 0.48. Try `learning_rate = 5.0`: on this small problem the loss falls faster.

# %% [markdown]
# ## Try it 1
#
# Build the tape for `f = a·b + a` at `a = 3`, `b = 4` and compute both derivatives.
#
# **Say it aloud:** "a is used twice, so its adjoint is a sum of two contributions."
#
# **Predict first:** the four records and the two derivatives.

# %%
tape = []
a = leaf(tape, 3.0)
b = leaf(tape, 4.0)
f = add(tape, mul(tape, a, b), a)
show_tape(tape, ["a", "b", "a*b", "f"])
result = backward(tape, f, show_steps=True)
print("df/da =", result[a], "  df/db =", result[b])

# %% [markdown]
# **Worked answer.** Records: `(3, ())`, `(4, ())`, `(12, ((0, 4), (1, 3)))`, `(15, ((2, 1), (0, 1)))`. Backward: f sends 1 to the product and 1 to a; the product sends `1·4` to a and `1·3` to b. So `df/da = 1 + 4 = 5` and `df/db = 3`, equal to `b + 1` and `a`.

# %% [markdown]
# ## Try it 2
#
# Compute the derivative of `g = (x·x)·(x·x)` at `x = 3` where the square is one shared node.
#
# **Say it aloud:** "two edges from x to q and two edges from q to g: four paths."
#
# **Predict first:** the adjoint of q and the adjoint of x.

# %%
tape = []
x = leaf(tape, 3.0)
q = mul(tape, x, x)
g = mul(tape, q, q)
result = backward(tape, g)
print("value", tape[g][0], "  adjoint of q", result[q], "  dg/dx", result[x], "  4*x**3 =", 4 * 3.0 ** 3)

# %% [markdown]
# **Worked answer.** `q = 9`, `g = 81`. q is in both slots of the last product, each with partial 9, so its adjoint is `9 + 9 = 18`. x is in both slots of `q`, each with partial 3: `18·3 + 18·3 = 108 = 4x³`.

# %% [markdown]
# ## Try it 3
#
# Add a new primitive `square(tape, node)` with ONE parent occurrence and partial `2·value`, and check that it gives the same derivative as `mul(tape, x, x)`.
#
# **Say it aloud:** "one occurrence with partial two x, or two occurrences with partial x each: the same sum."
#
# **Predict first:** the two records at `x = 5`.

# %%
def square(tape, node):
    value = tape[node][0]
    tape.append((value * value, ((node, 2.0 * value),)))
    return len(tape) - 1


tape_a, tape_b = [], []
xa = leaf(tape_a, 5.0)
sa = square(tape_a, xa)
xb = leaf(tape_b, 5.0)
sb = mul(tape_b, xb, xb)
print("square record:", tape_a[sa], "  derivative", backward(tape_a, sa)[xa])
print("mul record   :", tape_b[sb], "  derivative", backward(tape_b, sb)[xb])

# %% [markdown]
# **Worked answer.** `(25.0, ((0, 10.0),))` and `(25.0, ((0, 5.0), (0, 5.0)))`. Both give derivative 10. A primitive may merge the occurrences of one input into one edge, as long as the stored partial is the sum of the slot partials.

# %% [markdown]
# ## Try it 4
#
# Show a stale tape: build `q = x·x` at `x = 2`, replace the leaf record by 3, and ask for the derivative. Then rebuild.
#
# **Say it aloud:** "the record of q was computed at the old point; editing the leaf does not recompute it."
#
# **Predict first:** the stale derivative and the correct one.

# %%
tape = []
x = leaf(tape, 2.0)
q = mul(tape, x, x)
tape[x] = (3.0, ())
print("stale  : q =", tape[q][0], "  dq/dx =", backward(tape, q)[x])
tape = []
x = leaf(tape, 3.0)
q = mul(tape, x, x)
print("rebuilt: q =", tape[q][0], "  dq/dx =", backward(tape, q)[x])

# %% [markdown]
# **Worked answer.** Stale: `q = 4.0`, `dq/dx = 4.0`, both for `x = 2`. Rebuilt: `9.0` and `6.0`. No error was raised by the stale tape; this is why the training loop builds a new tape at every step.

# %% [markdown]
# ## Try it 5
#
# One weight used for three examples: build `total = w·1 + w·2 + w·3` with a shared leaf, then with three equal leaves, and compare the derivatives.
#
# **Say it aloud:** "a shared leaf receives the sum of the contributions; equal leaves each receive one."
#
# **Predict first:** the derivative at the shared leaf and the three derivatives at the separate leaves.

# %%
tape = []
w = leaf(tape, 0.5)
total = sum_nodes(tape, [mul(tape, w, leaf(tape, value)) for value in (1.0, 2.0, 3.0)])
print("shared leaf  :", backward(tape, total)[w])

tape = []
copies = [leaf(tape, 0.5) for _ in range(3)]
total = sum_nodes(tape, [mul(tape, copy, leaf(tape, value)) for copy, value in zip(copies, (1.0, 2.0, 3.0))])
result = backward(tape, total)
print("three leaves :", [result[copy] for copy in copies], "  their sum:", sum(result[copy] for copy in copies))

# %% [markdown]
# **Worked answer.** Shared: `6.0 = 1 + 2 + 3`. Separate: `[1.0, 2.0, 3.0]`, whose sum is 6.0. Equal values do not tie parameters; using one handle does.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
