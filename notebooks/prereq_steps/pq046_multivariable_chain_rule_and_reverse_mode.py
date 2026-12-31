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
# # Prereq 046 workbench: the multivariable chain rule and reverse mode
#
# Companion to [lesson 046](../../prereq/lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the input point of a chain, an input direction, an output sensitivity, the input of the hand graph, the visiting order of the sweep, the seed, the sizes of the dense layer and the numbers of the one-neuron check. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `math` holds `tanh`, `exp` and `log`. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f046.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name `np`.
#
# **Predict first:** the lesson shows eight figures. How many drawing functions will the cell list?

# %%
import importlib.util
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f046.py"
spec = importlib.util.spec_from_file_location("f046", script)
f046 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f046)

TMP = Path(tempfile.mkdtemp(prefix="pq046_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


figures = [f046._chain_shapes, f046._push_forward_pull_back, f046._graph_values_and_adjoints, f046._five_paths,
           f046._topological_sweep, f046._cost_counts, f046._dense_shapes, f046._neuron_graph]
print([draw.__name__.strip("_") for draw in figures])
print(len(figures), "drawing functions")

# %% [markdown]
# **What to notice.** Eight drawing functions, one per figure of the lesson. `show(f046._five_paths, x=3.0)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the chain rule as a product of two Jacobians
#
# The cell composes `g(x, y) = (x + y, xy)` with `f(u, v) = u² + 3v`. It evaluates `g` at the input point to get the intermediate point, builds `A = J_g` at the input point and `B = J_f` at the intermediate point, multiplies `B @ A`, and compares with central differences of the composition.
#
# **Say it aloud:** "The Jacobian of f after g at a equals the Jacobian of f at g of a, times the Jacobian of g at a." "B at A" for `B @ A`.
#
# **Predict first:** at `a = (1, 2)` the intermediate point is `(3, 2)`. `A` is `[[1, 1], [2, 1]]` and `B` is `[6, 3]`. What is `B @ A`?

# %%
def g(v):
    x, y = v
    return np.array([x + y, x * y])


def f(w):
    u, v = w
    return u * u + 3 * v


def J_g(v):
    x, y = v
    return np.array([[1.0, 1.0], [y, x]])


def J_f(w):
    u, v = w
    return np.array([[2 * u, 3.0]])


a = np.array([1.0, 2.0])     # <- edit me: the input point

b = g(a)
A = J_g(a)
B = J_f(b)
product = B @ A
print("intermediate point g(a):", b)
print("A = J_g(a), shape", A.shape, ":", A.tolist())
print("B = J_f(g(a)), shape", B.shape, ":", B.tolist())
print("B @ A, shape", product.shape, ":", product.tolist())

step = 1e-6
numeric = np.zeros(2)
for j in range(2):
    e = np.zeros(2)
    e[j] = 1.0
    numeric[j] = (f(g(a + step * e)) - f(g(a - step * e))) / (2 * step)
print("central differences of the composition:", np.round(numeric, 6).tolist())
assert np.allclose(product[0], numeric, atol=1e-5)

# %% [markdown]
# **What to notice.** With the starting numbers the product is `[[12, 9]]`, a 1-by-2 array: one output, two inputs. The differences agree. `B` was evaluated at the intermediate point `g(a)`, not at `a`. Change `a` and both `A` and `B` change, because both points move.

# %% [markdown]
# ## Step 2: shapes in a chain of three maps
#
# The cell draws the lesson's first figure, then multiplies three Jacobians with shapes 1-by-2, 2-by-3 and 3-by-2 in both groupings.
#
# **Say it aloud:** "one by two, times two by three, times three by two, gives one by two; the inner sizes agree."
#
# **Predict first:** the intermediate product `Jf @ Jg` has which shape? And `Jk @ Jf`?

# %%
show(f046._chain_shapes, sizes=(2, 3, 2, 1), names=("g", "f", "k"))   # <- edit me: the sizes of the spaces

point = np.array([1.0, 2.0])                                  # <- edit me: the input point
gb = np.array([point[0] * point[1], point[0] + point[1], point[1] ** 2])   # g(x, y) = (xy, x + y, y²)
fc = np.array([gb[0] * gb[1], gb[1] + gb[2]])                              # f(u, v, w) = (uv, v + w)
Jg = np.array([[point[1], point[0]], [1.0, 1.0], [0.0, 2 * point[1]]])
Jf = np.array([[gb[1], gb[0], 0.0], [0.0, 1.0, 1.0]])
Jk = np.array([[2 * fc[0], 1.0]])                                          # k(p, q) = p² + q
print("shapes: Jk", Jk.shape, " Jf", Jf.shape, " Jg", Jg.shape)
print("Jf @ Jg has shape", (Jf @ Jg).shape, "   Jk @ Jf has shape", (Jk @ Jf).shape)
print("Jk @ (Jf @ Jg) =", (Jk @ (Jf @ Jg)).tolist())
print("(Jk @ Jf) @ Jg =", ((Jk @ Jf) @ Jg).tolist())
assert np.allclose(Jk @ (Jf @ Jg), (Jk @ Jf) @ Jg)

# %% [markdown]
# **What to notice.** Both groupings give the same 1-by-2 answer, `[[97, 65]]` with the starting numbers. Grouping from the right makes a 2-by-2 intermediate (as wide as the input). Grouping from the left makes a 1-by-3 intermediate (as tall as the output, which is 1). That difference in the size of the intermediates is the whole difference between forward mode and reverse mode.

# %% [markdown]
# ## Step 3: pushing one input direction forward
#
# The cell computes a Jacobian-vector product for the chain of Step 1 without forming `B @ A`: first `A @ v`, then `B @ (A @ v)`. It draws the lesson's two-lane figure with your direction.
#
# **Say it aloud:** "J times v: how the output changes, to first order, when the input moves in the direction v."
#
# **Predict first:** at `a = (1, 2)` with `v = (1, −1)`: `A @ v` is `(1 − 1, 2 − 1) = (0, 1)`. What is `B @ (0, 1)`?

# %%
v = np.array([1.0, -1.0])     # <- edit me: the input direction

a0 = np.array([1.0, 2.0])
A0, B0 = J_g(a0), J_f(g(a0))
Av = A0 @ v
BAv = B0 @ Av
print("A @ v =", Av.tolist())
print("B @ (A @ v) =", BAv.tolist())
t = 1e-6
print("difference quotient along v:", round((f(g(a0 + t * v)) - f(g(a0 - t * v))) / (2 * t), 6))
show(f046._push_forward_pull_back, direction=(float(v[0]), float(v[1])))

# %% [markdown]
# **What to notice.** With `v = (1, −1)` the result is 3, which is `12·1 + 9·(−1)`: the gradient `(12, 9)` dotted with the direction. One forward pass gave one number about one direction. To get both entries of the gradient this way you need two passes, with `v = (1, 0)` and `v = (0, 1)`. The bottom lane of the figure does not depend on `v`: it gives the whole gradient in one pass.

# %% [markdown]
# ## Step 4: pulling one output sensitivity backward
#
# The cell computes a vector-Jacobian product in both conventions for a map with 3 outputs and 2 inputs: the row form `z_bar @ J` and the column form `J.T @ z_bar`. It then shows what goes wrong without the transpose.
#
# **Say it aloud:** "x bar equals J transpose times z bar."
#
# **Predict first:** `J` is 3-by-2 and `z_bar` has 3 entries. Which of `J.T @ z_bar` and `J @ z_bar` is even possible?

# %%
J = np.array([[2.0, 1.0], [0.0, 3.0], [1.0, -1.0]])
z_bar = np.array([1.0, 2.0, -1.0])     # <- edit me: the sensitivity of the loss to each of the 3 outputs

print("row form    z_bar @ J   =", (z_bar @ J).tolist())
print("column form J.T @ z_bar =", (J.T @ z_bar).tolist())
try:
    J @ z_bar
except ValueError as error:
    print("J @ z_bar raises ValueError:", str(error)[:60])

# %% [markdown]
# **What to notice.** The two forms give the same two numbers, one per input: `(1, 8)` with the starting values. The seed `(1, 2, −1)` weights the three rows: this is a weighted sum of rows, not one row. A coordinate unit seed, such as `(1, 0, 0)`, selects one row. `J @ z_bar` is refused, because `J` has 2 columns and `z_bar` has 3 entries. With a square Jacobian the wrong product could run and give wrong numbers, which is why the lesson checks with unequal sizes.

# %% [markdown]
# ## Step 5: the hand graph, forward table and adjoint table
#
# The cell runs the lesson's graph `q = x·x`, `r = 3·q`, `s = q + x`, `L = r + s` as two lists: a forward pass that stores every value, and a list of edges `(child, parent, local derivative)`. It then sweeps `L, s, r, q` and prints the adjoints after every turn.
#
# **Say it aloud:** "the adjoint of a node is the derivative of the output with respect to that node." "Each child sends its adjoint times the local derivative to each parent, and the parent adds."
#
# **Predict first:** at `x = 2` the values are 4, 12, 6, 18. After the turn of `s`, what is `bar_x`? After the turn of `q`?

# %%
x_in = 2.0     # <- edit me: the input of the graph

value = {"x": x_in}
value["q"] = value["x"] * value["x"]
value["r"] = 3.0 * value["q"]
value["s"] = value["q"] + value["x"]
value["L"] = value["r"] + value["s"]
print("forward values:", value)

edges = {
    "q": [("x", value["x"]), ("x", value["x"])],
    "r": [("q", 3.0)],
    "s": [("q", 1.0), ("x", 1.0)],
    "L": [("r", 1.0), ("s", 1.0)],
}
bar = {name: 0.0 for name in value}
bar["L"] = 1.0
for child in ["L", "s", "r", "q"]:
    for parent, local in edges[child]:
        bar[parent] += bar[child] * local
    print(f"after the turn of {child}: ", bar)
print("check: L = 4x² + x, so dL/dx = 8x + 1 =", 8 * x_in + 1)
assert bar["x"] == 8 * x_in + 1
show(f046._graph_values_and_adjoints, x=x_in)

# %% [markdown]
# **What to notice.** At `x = 2`: after the turn of `s`, `bar_x` is 1 (the direct edge from `x` to `s`); after the turn of `q` it is `1 + 4·2 + 4·2 = 17`. `q` waited until both `r` and `s` had sent, so its adjoint was complete (4) when it sent. The edge list has two entries for `x` under `q`, because `q = x·x` uses `x` twice.

# %% [markdown]
# ## Step 6: the same derivative as a sum over paths
#
# The cell walks every path from `L` back to `x`, multiplying local derivatives along the way, and adds the products. It reuses `edges` from Step 5 and draws the five-paths figure.
#
# **Say it aloud:** "the derivative is the sum, over all paths from input to output, of the product of the local derivatives along each path."
#
# **Predict first:** how many paths are there from `x` to `L`? What are their products at `x = 2`?

# %%
def path_products(node, product):
    """Return the product for every path from `node` down to the input x."""
    if node == "x":
        return [product]
    found = []
    for parent, local in edges[node]:
        found += path_products(parent, product * local)
    return found


products = path_products("L", 1.0)
print("number of paths:", len(products))
print("products:", products, " sum:", sum(products))
assert sum(products) == bar["x"]
show(f046._five_paths, x=x_in)

# %% [markdown]
# **What to notice.** Five paths, with products 6, 6, 2, 2 and 1 at `x = 2`, summing to 17: the reverse sweep's answer. The sweep did 7 multiply-and-add steps, one per edge. The path walk did one product per path, and the number of paths can grow much faster than the number of edges (Try it 5).

# %% [markdown]
# ## Step 7: the visiting order matters
#
# The cell repeats the sweep of Step 5 with a visiting order you choose.
#
# **Say it aloud:** "a node may send only after every node that used it has sent."
#
# **Predict first:** with the order `L, r, q, s`, the node `q` sends before `s` has reported. Is the result for `bar_x` too large or too small?

# %%
order = ["L", "r", "q", "s"]     # <- edit me: try ["L", "s", "r", "q"] and ["L", "r", "s", "q"]

bar2 = {name: 0.0 for name in value}
bar2["L"] = 1.0
for child in order:
    for parent, local in edges[child]:
        bar2[parent] += bar2[child] * local
print("order", order, "gives bar_x =", bar2["x"], "  correct value:", 8 * x_in + 1)

# %% [markdown]
# **What to notice.** With `L, r, q, s` at `x = 2` the answer is 13, not 17. When `q` sent, its adjoint was 3 (only `r` had reported), so `x` received `3·2 + 3·2 = 12`, then 1 from `s`. The 1 that `s` later added to `bar_q` was never sent on. Both orders in the comment are reverse topological orders and both give 17 at `x = 2`. Valid orders agree in exact arithmetic; floating-point accumulation can round differently in different valid orders, as the lesson's large-cancellation example shows.

# %% [markdown]
# ## Step 8: engine, stage 1: a value that remembers how it was made
#
# The cell defines the class `Value`. Each `Value` stores a number (`data`), an accumulator for its adjoint (`grad`), and a tuple of `(parent, local derivative)` pairs. `__add__`, `__mul__` and `tanh` compute the new number and record those pairs.
#
# **Say it aloud:** "`a * b` calls `a.__mul__(b)`; it returns a new Value whose parents are a, with local derivative b's number, and b, with local derivative a's number."
#
# **Predict first:** for `p = Value(4.0) * Value(3.0)`, what are the two local derivatives stored in `p.parents`?

# %%
class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),))


p = Value(4.0) * Value(3.0)     # <- edit me: the two numbers
print("data:", p.data, "  local derivatives:", [local for _, local in p.parents])
sq = Value(5.0)
sq = sq * sq
print("x * x at 5: data", sq.data, "  local derivatives:", [local for _, local in sq.parents])

# %% [markdown]
# **What to notice.** The product's local derivatives are `[3.0, 4.0]`: each factor's derivative is the *other* factor. For `x * x` there are two parent entries, both pointing at the same object, each with local derivative 5: two edges, which is how the engine will arrive at `2x`.

# %% [markdown]
# ## Step 9: engine, stage 2: a topological order
#
# The cell defines `topological_order(output)`. It visits a node's parents first and appends the node afterwards, and it uses a set of already-seen nodes so that a shared node is listed once.
#
# **Say it aloud:** "visit the parents, then append the node; every node lands after all of its parents."
#
# **Predict first:** the lesson's graph built with the engine has the nodes `x`, the constant 3, `q`, `r`, `s`, `L`. How many nodes will the list have, and which is last?

# %%
def topological_order(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    return order


def lesson_graph(x_number):
    x = Value(x_number)
    q = x * x
    r = Value(3.0) * q
    s = q + x
    return x, r + s


x, L = lesson_graph(2.0)
nodes = topological_order(L)
print("nodes in order (by value):", [node.data for node in nodes])
print("number of nodes:", len(nodes), "  number of edges:", sum(len(node.parents) for node in nodes))

# %% [markdown]
# **What to notice.** Six nodes, the output `L = 18` last, every node after its parents. Eight edges: the seven of the hand table plus one from the constant 3 (the hand table folded that constant into a local derivative).

# %% [markdown]
# ## Step 10: engine, stage 3: the reverse sweep, checked against differences
#
# The cell defines `backward(output, seed)`: find the order, set every accumulator to zero, put the seed on the output, and sweep the order backward. It checks the lesson's graph and a second function with `tanh` against central differences, then draws the sweep figure.
#
# **Say it aloud:** "for each node in reverse order, for each parent: the parent's grad plus-equals the node's grad times the local derivative."
#
# **Predict first:** with seed 1 at `x = 2` the answer is 17. With seed `−2`?
#
# **By hand before running.** For the second graph, set `a=xy`, `b=a+x`, `h=tanh(a)`, `out=h·b`. Seed `bar_out=1`. The product sends `bar_h=b` and `bar_b=h`. The `tanh` sends `b(1−h²)` to `a`; the sum sends `h` to both `a` and `x`. Thus `bar_a=b(1−h²)+h`. Now `a=xy` sends `y·bar_a` to `x` and `x·bar_a` to `y`, so `bar_x=y·bar_a+h`, `bar_y=x·bar_a`. At `(0.5, −1.5)`, `a=−3/4`, `b=−1/4`; evaluating with unrounded `h=tanh(−3/4)` gives `bar_a≈−0.784295404`, `bar_x≈0.541294154`, `bar_y≈−0.392147702` (nine decimal places). The lesson also checks these expressions by differentiating `tanh(xy)(xy+x)` directly.

# %%
def backward(output, seed=1.0):
    order = topological_order(output)
    for node in order:
        node.grad = 0.0
    output.grad = seed
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative


seed = 1.0        # <- edit me: try -2.0
x_number = 2.0    # <- edit me: the input

x, L = lesson_graph(x_number)
backward(L, seed)
step = 1e-6
numeric = (lesson_graph(x_number + step)[1].data - lesson_graph(x_number - step)[1].data) / (2 * step)
print("L =", L.data, "  engine dL/dx times seed:", x.grad, "  central differences:", round(numeric, 6))
backward(L, seed)
backward(L, seed)
print("after two more calls:", x.grad)


def second(x_number, y_number):
    x, y = Value(x_number), Value(y_number)
    a = x * y
    return x, y, a.tanh() * (a + x)


x, y, out = second(0.5, -1.5)
backward(out)
nx = (second(0.5 + step, -1.5)[2].data - second(0.5 - step, -1.5)[2].data) / (2 * step)
ny = (second(0.5, -1.5 + step)[2].data - second(0.5, -1.5 - step)[2].data) / (2 * step)
print("tanh(xy)(xy + x): engine", round(x.grad, 6), round(y.grad, 6), "  differences", round(nx, 6), round(ny, 6))
assert abs(x.grad - nx) < 1e-6 and abs(y.grad - ny) < 1e-6
show(f046._topological_sweep)

# %% [markdown]
# **What to notice.** Seed 1 gives 17 and the differences agree. The seed multiplies every adjoint, so seed `−2` gives `−34`. Calling `backward` again does not double the result, because every call starts from fresh zeros. The second function has a shared value (`a` is used by `tanh` and by the sum) and a shared input (`x`); the engine handles both with the same accumulation rule.

# %% [markdown]
# ## Step 11: counting the work, with a plot you can change
#
# The cell counts operations for the gradient of `L = tanh(w₁x₁ + … + w_n x_n)` with respect to the `n` weights. One evaluation is `n` multiplications, `n − 1` additions and one `tanh`: `2n` operations. Forward mode repeats a doubled evaluation once per weight: `4n²`. Reverse mode is one evaluation plus one multiply-and-add per edge; the graph has `4n − 1` edges, so `6n − 1`. The cell counts edges with the engine instead of trusting that formula, then plots the three counts.
#
# **Say it aloud:** "To assemble a full Jacobian: one forward pass per input coordinate unit seed, or one reverse pass per output coordinate unit seed."
#
# **Predict first:** at `n = 100`, how many times more work is the forward-mode gradient than the reverse-mode gradient?

# %%
sizes = [1, 2, 4, 8, 16, 32, 64, 128]     # <- edit me: add 256 and 512


def count_edges(n):
    ws = [Value(0.1) for _ in range(n)]
    xs = [Value(0.2) for _ in range(n)]
    total = ws[0] * xs[0]
    for w, x in zip(ws[1:], xs[1:]):
        total = total + w * x
    out = total.tanh()
    return sum(len(node.parents) for node in topological_order(out))


evaluation = [2 * n for n in sizes]
forward_mode = [n * 4 * n for n in sizes]
reverse_mode = [2 * n + count_edges(n) for n in sizes]
for n, e, fw, rv in zip(sizes, evaluation, forward_mode, reverse_mode):
    print(f"n = {n:4d}   evaluation {e:5d}   forward mode {fw:7d}   reverse mode {rv:5d}   ratio forward/reverse {fw / rv:6.1f}")
assert reverse_mode == [6 * n - 1 for n in sizes]

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.loglog(sizes, evaluation, ":", color="#777777", marker="^", label="one evaluation: 2n")
ax.loglog(sizes, reverse_mode, "-", color="#0072B2", marker="s", label="gradient by reverse mode: 6n − 1")
ax.loglog(sizes, forward_mode, "--", color="#D55E00", marker="o", label="gradient by forward mode: 4n²")
ax.set_xlabel("number of inputs n")
ax.set_ylabel("counted operations")
ax.set_title("Work for the full gradient of one scalar output")
ax.grid(which="both", alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The counted reverse-mode work equals `6n − 1` for every size (the `assert` checks it). The ratio of forward to reverse grows in proportion to `n`: about 3 at `n = 4`, about 85 at `n = 128`. At `n = 100` it is `40000 / 599`, about 67. The reverse count grows with the input count: doubling `n` changes `6n−1` to twice that count plus one. Its ratio to one evaluation is `3−1/(2n)`, approaching 3. On the log-log plot those two lines approach parallel as `n` grows; the forward-mode line is steeper. These counts are for this function and this way of counting; the general statement is "a small constant times one evaluation" for reverse mode and "one doubled evaluation per input" for forward mode.

# %% [markdown]
# ## Step 12: the batched dense layer, by shapes
#
# The cell builds a dense layer `A = X Wᵀ + b` with sizes you choose, takes an arbitrary upstream sensitivity `G` with the shape of `A`, and computes the three backward results `Gᵀ X`, `G W` and the column sums of `G`. It checks each against central differences of the scalar `sum(G * A)`, and draws the shapes figure.
#
# **Say it aloud:** "the gradient for W is G transpose times X; the gradient for X is G times W; the gradient for b is G summed down the batch."
#
# **Predict first:** with batch `B = 4`, inputs `D = 3` and outputs `H = 2` (three different sizes, so no two different arrays share a shape by accident), what are the shapes of the three gradients?

# %%
B_size, D_size, H_size = 4, 3, 2     # <- edit me: batch, inputs, outputs (keep all three different to catch transposes)

rng = np.random.default_rng(46)
X = rng.normal(size=(B_size, D_size))
W = rng.normal(size=(H_size, D_size))
bias = rng.normal(size=H_size)
G = rng.normal(size=(B_size, H_size))

grad_W = G.T @ X
grad_X = G @ W
grad_b = G.sum(axis=0)
print("shapes: grad_W", grad_W.shape, " grad_X", grad_X.shape, " grad_b", grad_b.shape)


def probe():
    return float(np.sum(G * (X @ W.T + bias)))


def numeric_gradient(array, step=1e-6):
    result = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        saved = array[index]
        array[index] = saved + step
        up = probe()
        array[index] = saved - step
        down = probe()
        array[index] = saved
        result[index] = (up - down) / (2 * step)
    return result


for name, array, formula in [("W", W, grad_W), ("X", X, grad_X), ("b", bias, grad_b)]:
    gap = float(np.max(np.abs(numeric_gradient(array) - formula)))
    print(f"largest gap for {name}: below 1e-6? {gap < 1e-6}")
    assert gap < 1e-6
show(f046._dense_shapes, B=B_size, D=D_size, H=H_size)

# %% [markdown]
# **What to notice.** Each gradient has the shape of the array it belongs to: `(H, D)` for `W`, `(B, D)` for `X`, `(H,)` for `b`. All three agree with differences. The bias is added to every row of the batch, so it is used `B` times, and its gradient is a sum of `B` contributions: the accumulation rule again. Set `B_size = D_size = H_size = 2` and a transposed formula would no longer be caught by a shape error.

# %% [markdown]
# ## Step 13: one neuron, end to end
#
# The cell adds a `softplus` operation to the engine (`ln(1 + eᶻ)`, whose derivative is the sigmoid) and computes the loss `L = softplus(z) − y·z` for `a = w·x + b`, `h = tanh(a)`, `z = v·h + c`. It prints every derivative beside central differences and draws the neuron figure with your numbers. The code uses `z` twice, in `softplus(z)` and `−y·z`. Their reverse contributions add to `σ(z)−y`; the figure groups the entire loss into one operation with that local derivative.
#
# **Say it aloud:** "delta equals sigmoid of z minus y; every derivative behind z is delta times a product of local derivatives."
#
# **Predict first:** with `x = 2, w = 0.5, b = −1, v = 3, c = 0, y = 1`: `a = 0`, `h = 0`, `z = 0`, so `delta = 0.5 − 1 = −0.5`. What is the derivative with respect to `v` (its local derivative is `h`)?

# %%
def softplus(node):
    sigmoid = 1.0 / (1.0 + math.exp(-node.data))
    return Value(math.log(1.0 + math.exp(node.data)), ((node, sigmoid),))


def neuron_loss(n):
    made = {name: Value(number) for name, number in n.items()}
    a = made["w"] * made["x"] + made["b"]
    z = made["v"] * a.tanh() + made["c"]
    loss = softplus(z) + Value(-1.0) * (made["y"] * z)
    return made, loss


numbers = {"x": 2.0, "w": 0.5, "b": -1.0, "v": 3.0, "c": 0.0, "y": 1.0}     # <- edit me

made, loss = neuron_loss(numbers)
backward(loss)
print("loss:", round(loss.data, 6))
for name in ["w", "b", "v", "c", "x"]:
    up, down = dict(numbers), dict(numbers)
    up[name] += 1e-6
    down[name] -= 1e-6
    difference = (neuron_loss(up)[1].data - neuron_loss(down)[1].data) / 2e-6
    print(f"{name}: engine {made[name].grad:8.4f}   differences {difference:8.4f}")
    assert abs(made[name].grad - difference) < 1e-6
show(f046._neuron_graph, **numbers)

# %% [markdown]
# **What to notice.** With the starting numbers the loss is `ln 2 ≈ 0.693147` and the derivatives are `w: −3`, `b: −1.5`, `v: 0`, `c: −0.5`, `x: −0.75`, matching the lesson's hand calculation. The derivative for `v` is 0 because `h = 0`: the adjoint arriving at `z` is not zero, but the local derivative on `v`'s edge is. Change `b` to `−0.5` and `v` gets a nonzero derivative.

# %% [markdown]
# ## Try it 1
#
# For `g(x, y) = (x², xy, y)` and `f(u, v, w) = u + vw`, compute the gradient of `f∘g` at `(2, 1)` as a product of Jacobians and check it by central differences.

# %%
def g1(v):
    return np.array([v[0] ** 2, v[0] * v[1], v[1]])


def f1(t):
    return t[0] + t[1] * t[2]


at = np.array([2.0, 1.0])
mid = g1(at)
Jg1 = np.array([[2 * at[0], 0.0], [at[1], at[0]], [0.0, 1.0]])
Jf1 = np.array([[1.0, mid[2], mid[1]]])
answer = Jf1 @ Jg1
check = [(f1(g1(at + 1e-6 * e)) - f1(g1(at - 1e-6 * e))) / 2e-6 for e in np.eye(2)]
print("shapes:", Jf1.shape, "times", Jg1.shape, "gives", answer.shape)
print("product:", answer.tolist(), "  differences:", np.round(check, 6).tolist())
assert np.allclose(answer[0], check, atol=1e-5)

# %% [markdown]
# **Worked answer.** `g(2, 1) = (4, 2, 1)`. `J_g = [[4, 0], [1, 2], [0, 1]]` (3-by-2). `J_f = [1, w, v] = [1, 1, 2]` at the intermediate point (1-by-3). The product is `[1·4 + 1·1 + 2·0, 1·0 + 1·2 + 2·1] = [5, 4]`. Directly: `f∘g = x² + xy²`, with partial derivatives `2x + y² = 5` and `2xy = 4`.

# %% [markdown]
# ## Try it 2
#
# Use the engine on `a = x·y`, `b = a + x`, `L = a·b` at `x = 2`, `y = 3`. Predict `∂L/∂x` and `∂L/∂y` with an adjoint table on paper first.

# %%
x, y = Value(2.0), Value(3.0)
a_node = x * y
b_node = a_node + x
L2 = a_node * b_node
backward(L2)
print("L =", L2.data, "  dL/dx =", x.grad, "  dL/dy =", y.grad, "  bar_a =", a_node.grad, "  bar_b =", b_node.grad)
assert (x.grad, y.grad) == (48.0, 28.0)

# %% [markdown]
# **Worked answer.** Forward: `a = 6`, `b = 8`, `L = 48`. Sweep: `L` sends 8 to `a` and 6 to `b`. `b` sends 6 to `a` (now 14) and 6 to `x`. `a` sends `14·3 = 42` to `x` (now 48) and `14·2 = 28` to `y`. Check: `L = x²y² + x²y`, so `∂L/∂x = 2xy² + 2xy = 48` and `∂L/∂y = 2x²y + x² = 28`.

# %% [markdown]
# ## Try it 3
#
# Add an exponential to the engine as a function `exp_value(node)`, and use it to differentiate `L = e^(xy) + x` at `x = 0.5`, `y = 2`. The local derivative of `eᵘ` with respect to `u` is `eᵘ`.

# %%
def exp_value(node):
    e = math.exp(node.data)
    return Value(e, ((node, e),))


x, y = Value(0.5), Value(2.0)
L3 = exp_value(x * y) + x
backward(L3)
print("engine:", round(x.grad, 6), round(y.grad, 6))
print("by hand: y·e^(xy) + 1 =", round(2.0 * math.e + 1.0, 6), "  x·e^(xy) =", round(0.5 * math.e, 6))
assert abs(x.grad - (2.0 * math.e + 1.0)) < 1e-12 and abs(y.grad - 0.5 * math.e) < 1e-12

# %% [markdown]
# **Worked answer.** A new operation needs two things: its value and the local derivative for each parent. Here the value is `e^u` and the single local derivative is also `e^u`. Nothing in `topological_order` or `backward` changes. `x` has two paths to `L`: through the product (`y·e^(xy) = 2e`) and directly (1), and the engine adds them.

# %% [markdown]
# ## Try it 4
#
# Compute the full Jacobian of `F(x, y) = (x² + y, xy, x − 2y)` at `(2, 3)` with the engine, one reverse pass per output. How many passes are needed, and how many would forward mode need?

# %%
x, y = Value(2.0), Value(3.0)
outputs = [x * x + y, x * y, x + Value(-2.0) * y]
rows = []
for out in outputs:
    x.grad = y.grad = 0.0
    backward(out)
    rows.append([x.grad, y.grad])
print("reverse passes:", len(rows))
for row in rows:
    print("  ", row)
assert rows == [[4.0, 1.0], [3.0, 2.0], [1.0, -2.0]]

# %% [markdown]
# **Worked answer.** Three reverse passes, each seeded with 1 at one output and 0 at the others, each filling one row: `[4, 1]`, `[3, 2]`, `[1, −2]`. Each call zeroes the accumulators of the nodes it reaches, that is the output and its ancestors only. An input that a later output does not depend on is not reached and would keep the previous row's number, so the cell also resets `x.grad` and `y.grad` before each call. (For this `F` every output depends on both inputs, so the reset changes nothing here; for `(xy, x²)` the second row would come out as `[4, 2]` instead of `[4, 0]` without it.) Forward mode would need two passes, with coordinate unit seeds `(1, 0)` and `(0, 1)`, each filling a column. With more outputs than inputs, forward mode needs fewer passes.

# %% [markdown]
# ## Try it 5
#
# Build the doubling chain `y₀ = x`, `y_{k+1} = y_k · y_k` with `n = 10` levels at `x = 1`. Count the paths from `x` to the output and the edges of the graph, and compute the derivative with the engine.

# %%
levels = 10
x = Value(1.0)
top = x
for _ in range(levels):
    top = top * top


def count_paths(node):
    if not node.parents:
        return 1
    return sum(count_paths(parent) for parent, _ in node.parents)


backward(top)
edge_count = sum(len(node.parents) for node in topological_order(top))
print("paths:", count_paths(top), "  edges:", edge_count, "  derivative:", x.grad)
assert count_paths(top) == 2 ** levels and edge_count == 2 * levels and x.grad == 2.0 ** levels

# %% [markdown]
# **Worked answer.** Each level has two edges to the level below, so there are `2¹⁰ = 1024` paths and `2·10 = 20` edges. At `x = 1` every local derivative is 1, so every path's product is 1 and the derivative is the number of paths, 1024. The sweep found it with 20 multiply-and-add steps. In general `y_n = x^(2ⁿ)` and the derivative is `2ⁿ·x^(2ⁿ − 1)`.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) and work its "More practice, fully worked" section on paper. Then continue to lesson 047, where second derivatives are collected into the Hessian.
