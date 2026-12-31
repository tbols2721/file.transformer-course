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
# # Neural networks 03 workbench: building, testing and training a network
#
# Companion to [chapter 03](../../prereq/research/neural_networks/03_building_testing_and_training.md). It follows the chapter's order: the parameter layout, one training step by hand, the five-line training loop with parameters and gradients printed after every line, initialization and symmetry, the seven tests, the planted bugs, the expected first loss, the experiment and its loss curve, the checkpoint comparison, and the failed runs.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the learning rate, the seed, the hidden width, the planted bug. Change one thing at a time and predict the effect before you run.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, and defines the network used in most steps: `sigmoid`, `binary_loss`, `initialize`, `forward` and `loss_and_gradients`. The block mirrors `from_scratch/network.py` with the parameter list passed as the argument `p`.
#
# **Say it aloud:** "loss and gradients returns the mean loss and the list of mean derivatives, in the layout order."
#
# **Predict first:** how many figures does the chapter show, and how many parameters does the XOR network have?

# %%
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN03.py"
spec = importlib.util.spec_from_file_location("fNN03", script)
fNN03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN03)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN03_"))
figure_paths = {p.name: p for p in fNN03.make(figure_folder)}
# %matplotlib inline


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def binary_loss(z, y):
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def initialize(d, h, seed):
    rng = random.Random(seed)
    weights = [rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)]
    output = [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)]
    return weights + [0.0] * h + output + [0.0]


def forward(p, d, h, x):
    hidden = []
    for j in range(h):
        a = p[d * h + j]
        for k in range(d):
            a += p[j * d + k] * x[k]
        hidden.append(math.tanh(a))
    z = p[-1]
    for j in range(h):
        z += p[d * h + h + j] * hidden[j]
    return hidden, z


def loss_and_gradients(p, d, h, examples):
    gradient = [0.0] * len(p)
    loss = 0.0
    for x, y in examples:
        hidden, z = forward(p, d, h, x)
        loss += binary_loss(z, y)
        delta = sigmoid(z) - y
        gradient[-1] += delta
        for j in range(h):
            out = d * h + h + j
            gradient[out] += delta * hidden[j]
            hidden_delta = delta * p[out] * (1 - hidden[j] ** 2)
            gradient[d * h + j] += hidden_delta
            for k in range(d):
                gradient[j * d + k] += hidden_delta * x[k]
    n = len(examples)
    return loss / n, [g / n for g in gradient]


print(len(figure_paths), "figures:", sorted(figure_paths))
print("parameters of the XOR network:", len(initialize(2, 4, 0)))

# %% [markdown]
# **What to notice.** Six figures and 17 parameters. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: the parameter layout
#
# The cell lists the name stored at every position of the flat parameter list and then draws the chapter's layout figure.
#
# **Say it aloud:** "W sub j k is at position j times d plus k."
#
# **Predict first:** for `d = 2`, `h = 4`: the position of `W[3,1]`, of `b[2]` and of `c`.

# %%
d, h = 2, 4      # <- edit me


def layout(d, h):
    names = [f"W[{j},{k}]" for j in range(h) for k in range(d)]
    names += [f"b[{j}]" for j in range(h)] + [f"v[{j}]" for j in range(h)] + ["c"]
    return names


names = layout(d, h)
print(len(names), "parameters; formula d*h + 2*h + 1 =", d * h + 2 * h + 1)
for position, name in enumerate(names):
    print(f"  position {position:2d}  {name}")
show("NN03_parameter_layout.png")

# %% [markdown]
# **What to notice.** `W[3,1]` is at `3*2+1 = 7`, `b[2]` at `8+2 = 10`, `c` at 16, the last position. Set `d, h = 3, 2` and check exercise 1 of the chapter: 11 parameters, `c` at position 10.

# %% [markdown]
# ## Step 2: one training step by hand, then by machine
#
# The cell computes the forward pass, the loss, the four derivatives and the update for the smallest network `[W, b, v, c] = [0, 0, 3, 0]` with `x = 2`, `y = 1`, and prints every intermediate value.
#
# **Say it aloud:** "delta equals p minus y; delta hidden equals delta times v times one minus h squared."
#
# **Predict first:** the gradient list and the updated parameter list. (The chapter computes them by hand in 18 steps.)

# %%
x, y = 2.0, 1.0                 # <- edit me
W, b, v, c = 0.0, 0.0, 3.0, 0.0   # <- edit me
rate = 0.1                      # <- edit me

a = W * x + b
h = math.tanh(a)
z = v * h + c
p = sigmoid(z)
loss = binary_loss(z, y)
print(f"forward:  a = {a:.6f}  h = {h:.6f}  z = {z:.6f}  p = {p:.6f}  loss = {loss:.6f}")

delta = p - y
hidden_delta = delta * v * (1 - h * h)
gradient = [hidden_delta * x, hidden_delta, delta * h, delta]        # layout [W, b, v, c]
print("backward: delta =", round(delta, 6), " hidden_delta =", round(hidden_delta, 6))
print("gradient [W, b, v, c]:", [round(g, 6) for g in gradient])

new = [value - rate * g for value, g in zip([W, b, v, c], gradient)]
print("updated  [W, b, v, c]:", [round(value, 6) for value in new])
new_z = new[2] * math.tanh(new[0] * x + new[1]) + new[3]
print(f"loss after the update: {binary_loss(new_z, y):.6f}")

# %% [markdown]
# **What to notice.** Gradient `[-3.0, -1.5, -0.0, -0.5]`, updated list `[0.3, 0.15, 3.0, 0.05]`, loss 0.693147 → 0.132344. The `-0.0` is the floating-point negative zero: a negative number times zero. It equals `0.0`.

# %% [markdown]
# ## Step 3: the five-line training loop, parameters and gradients printed after every line
#
# The cell runs forward, loss, backward, update and zero for two steps and prints the parameter list and the gradient list after each line. Then it shows the chapter's read/write table.
#
# **Say it aloud:** "only the update writes to the parameters; backward and zero write to the gradients."
#
# **Predict first:** after which line do the parameters first change? After which lines do the gradients change?

# %%
x, y = 2.0, 1.0
params = [0.0, 0.0, 3.0, 0.0]     # layout [W, b, v, c]
grads = [0.0, 0.0, 0.0, 0.0]
rate = 0.1                        # <- edit me
zero_the_gradients = True         # <- edit me: False plants the "missing zero_grad" bug


def state(label):
    print(f"  {label:<21} params={[round(p, 6) for p in params]}  grads={[round(g, 6) for g in grads]}")


for number in (1, 2):
    print("step", number)
    state("start")
    W, b, v, c = params                          # line 1: forward
    h = math.tanh(W * x + b)
    z = v * h + c
    state("1 forward")
    p = sigmoid(z)                               # line 2: loss
    loss = binary_loss(z, y)
    state("2 loss")
    print(f"      loss={loss:.6f}")
    delta = p - y                                # line 3: backward
    hidden_delta = delta * v * (1.0 - h * h)
    grads[0] += hidden_delta * x
    grads[1] += hidden_delta
    grads[2] += delta * h
    grads[3] += delta
    state("3 backward")
    params = [value - rate * g for value, g in zip(params, grads)]     # line 4: update
    state("4 update")
    if zero_the_gradients:                       # line 5: zero the gradients
        grads = [0.0 for _ in grads]
    state("5 zero the gradients")
show("NN03_loop_state_table.png")

# %% [markdown]
# **What to notice.** The parameters change only at line 4. The gradients change at line 3 (filled) and at line 5 (cleared). Now set `zero_the_gradients = False`: step 1 is unchanged, and at step 2 the gradient used is `[-3.443719, -1.721859, -0.078733, -0.623961]`, the sum of both steps' gradients.

# %% [markdown]
# ## Step 4: initialization, the all-zero start and identical neurons
#
# The cell prints the starting loss for the five declared seeds, the gradient at the all-zero start, and the result of training four identical hidden neurons.
#
# **Say it aloud:** "at the all-zero start every derivative is exactly zero, so gradient descent never moves."
#
# **Predict first:** the starting losses (near which number?), and whether four identical neurons can fit XOR.

# %%
for seed in range(5):
    p = initialize(2, 4, seed)
    loss, gradient = loss_and_gradients(p, 2, 4, XOR)
    print(f"seed {seed}: starting loss {loss:.9f}   largest |derivative| {max(abs(g) for g in gradient):.6f}")

loss, gradient = loss_and_gradients([0.0] * 17, 2, 4, XOR)
print("all-zero start: loss", round(loss, 9), " every derivative zero:", gradient == [0.0] * 17)

p = [0.5, -0.5] * 4 + [0.0] * 4 + [0.3] * 4 + [0.0]
for _ in range(4000):
    p = [value - 0.5 * g for value, g in zip(p, loss_and_gradients(p, 2, 4, XOR)[1])]
rows = {tuple(p[2 * j:2 * j + 2]) for j in range(4)}
print("identical neurons after 4000 updates: distinct rows of W:", len(rows), "  loss:",
      round(loss_and_gradients(p, 2, 4, XOR)[0], 4))

# %% [markdown]
# **What to notice.** The five starting losses are the 'Initial mean loss' column of the recorded experiment report, close to `ln 2 ≈ 0.693147`. The all-zero start has loss exactly `ln 2` and a zero gradient. Four identical neurons stay identical (one distinct row) and stop at a loss near 0.48: they act as one neuron. Thresholding its monotone output is either an affine threshold on `w·x+b` or a constant prediction. Chapter 01's XOR impossibility proof therefore applies to every choice of its weights; the lesson gives the threshold argument.

# %% [markdown]
# ## Step 5: the array version of the network and the seven tests
#
# The cell defines the class `Net` (NumPy arrays, a whole batch at once, gradients kept in storage that must be zeroed) with switchable planted bugs, and seven test functions. Then it runs the seven tests on the correct code.
#
# NumPy's `default_rng(0)` uses PCG64; Python's `random.Random(0)` uses Mersenne Twister. The same seed number does not give the same draws across these generators. The test fixtures also change the data and widths. For a matched comparison, copy the parameter values and data.
#
# The update assigns through `self.p[name][...]` to keep each existing array, including the single-number array `c`. Rebinding `c` to the arithmetic result would make it a scalar here, so the gradient check would perturb a copy. `test_gradcheck` checks before training and after one update.
#
# **Say it aloud:** "assert that the absolute value of the first loss minus L N two is less than zero point one."
#
# **Predict first:** for each test, name the oracle: where does the expected value come from?

# %%
LN2 = math.log(2.0)


class Net:
    """The network of the previous snippet with five switchable bugs. bug=None is the correct code."""

    def __init__(self, d, h, seed=0, bug=None):
        rng = np.random.default_rng(seed)
        self.p = {"W": rng.uniform(-1, 1, (h, d)) / math.sqrt(d), "b": np.zeros(h),
                  "v": rng.uniform(-1, 1, h) / math.sqrt(h), "c": np.zeros(())}
        self.g = {name: np.zeros_like(value) for name, value in self.p.items()}
        self.bug = bug

    def forward(self, X):
        swapped = self.bug in ("transposed weight", "transposed everywhere")
        W = self.p["W"] if swapped else self.p["W"].T                              # planted bug 4
        H = np.tanh(X @ W + self.p["b"])
        return H, H @ self.p["v"] + self.p["c"]

    def loss(self, X, y):
        z = self.forward(X)[1]
        each = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(each.sum() if self.bug == "loss summed" else each.mean())     # planted bug 5

    def backward(self, X, y):
        H, z = self.forward(X)
        prob = 1.0 / (1.0 + np.exp(-z))
        delta = (y - prob if self.bug == "wrong sign" else prob - y) / len(y)      # planted bug 1
        hidden = np.outer(delta, self.p["v"]) * (1.0 - H**2)
        self.g["c"] += delta.sum()
        self.g["v"] += H.T @ delta
        self.g["b"] += hidden.sum(axis=0)
        self.g["W"] += X.T @ hidden if self.bug == "transposed everywhere" else hidden.T @ X

    def zero_grad(self):
        for value in self.g.values():
            value[...] = 0.0

    def step(self, rate):
        for name in self.p:
            self.p[name][...] = self.p[name] - rate * self.g[name]

    def train_step(self, X, y, rate):
        if self.bug != "missing zero_grad":                                        # planted bug 2
            self.zero_grad()
        self.backward(X, y)
        self.step(rate)
        if self.bug == "update applied twice":                                     # planted bug 3
            self.step(rate)


def data(n, d, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), (np.arange(n) % 2).astype(float)


def gradient_errors(net, X, y):
    """Absolute and relative difference between backward() and central differences, worst entry."""
    net.zero_grad()
    net.backward(X, y)
    worst_abs = worst_rel = 0.0
    for name in net.p:
        flat = net.p[name].reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-5
            plus = net.loss(X, y)
            flat[i] = old - 1e-5
            minus = net.loss(X, y)
            flat[i] = old
            numeric = (plus - minus) / 2e-5
            analytic = net.g[name].reshape(-1)[i]
            worst_abs = max(worst_abs, abs(numeric - analytic))
            worst_rel = max(worst_rel, abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12))
    return worst_abs, worst_rel


def test_shapes(bug):
    net = Net(2, 3, bug=bug)
    X, y = data(5, 2)
    H, z = net.forward(X)
    assert H.shape == (5, 3) and z.shape == (5,), f"hidden {H.shape}, logits {z.shape}"
    net.backward(X, y)
    for name in net.p:
        assert net.g[name].shape == net.p[name].shape, f"gradient of {name} has shape {net.g[name].shape}"


def test_hand(bug):
    net = Net(2, 2, bug=bug)
    net.p = {"W": np.array([[1.0, -1.0], [0.5, 2.0]]), "b": np.zeros(2), "v": np.array([2.0, -1.0]),
             "c": np.array(0.3)}
    z = net.forward(np.array([[1.0, 0.0]]))[1][0]
    by_hand = 2.0 * math.tanh(1.0) - 1.0 * math.tanh(0.5) + 0.3
    assert abs(z - by_hand) < 1e-12, f"logit {z:.6f}, by hand {by_hand:.6f}"


def test_init(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    first = net.loss(X, y)
    assert abs(first - LN2) < 0.1, f"initial loss {first:.4f}, expected near {LN2:.4f}"


def test_gradcheck(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for completed in (0, 1):
        if completed:
            net.train_step(X, y, 0.1)
        worst = gradient_errors(net, X, y)[1]
        assert worst < 1e-6, f"worst relative error {worst:.3g}"


def test_update(bug):
    net, ref = Net(3, 3, bug=bug), Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for number in (1, 2):
        ref.zero_grad()
        ref.backward(X, y)
        ref.p = {name: np.array(ref.p[name] - 0.1 * ref.g[name]) for name in ref.p}
        net.train_step(X, y, 0.1)
        for name in net.p:
            assert np.allclose(net.p[name], ref.p[name], rtol=0, atol=1e-12), \
                f"after step {number}, {name} is not old - rate*gradient"


def test_small(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    before = net.loss(X, y)
    net.train_step(X, y, 0.01)
    after = net.loss(X, y)
    assert after < before, f"loss went from {before:.6f} to {after:.6f}"


def test_overfit(bug):
    net = Net(3, 8, bug=bug)
    X, y = data(4, 3)
    for _ in range(2000):
        net.train_step(X, y, 0.5)
    final = net.loss(X, y)
    assert final < 0.01, f"loss after 2000 steps on 4 examples is not below 0.01 (above 1: {final > 1})"


TESTS = [test_shapes, test_hand, test_init, test_gradcheck, test_update,
         test_small, test_overfit]
BUGS = [None, "wrong sign", "missing zero_grad", "update applied twice", "transposed weight", "loss summed"]


for test in TESTS:
    test(None)
    print("pass ", test.__name__)

# %% [markdown]
# **What to notice.** Seven passes on the correct code. The oracles: the equations (shapes), a hand calculation (hand), mathematics (`ln 2` for near-zero logits and mean unweighted binary cross-entropy), central differences (gradcheck), the update rule applied by hand to a second copy (update), calculus (small step), and capacity (overfit).

# %% [markdown]
# ## Step 6: plant a bug and see which tests catch it
#
# The cell runs all seven tests against one planted bug and prints which tests fail and why. Then it shows the chapter's table for all five bugs.
#
# **Say it aloud:** "a missing zero grad still trains; only the update contract sees it."
#
# **Predict first:** for the bug you choose, which tests fail? Write the list before you run.

# %%
bug = "missing zero_grad"     # <- edit me: "wrong sign", "update applied twice", "transposed weight", "loss summed", None

for test in TESTS:
    try:
        with np.errstate(all="ignore"):
            test(bug)
        print("pass ", test.__name__)
    except (AssertionError, ValueError) as error:
        print("FAIL ", test.__name__, "->", type(error).__name__ + ":", str(error)[:80])
show("NN03_bug_detection_matrix.png")

# %% [markdown]
# **What to notice.** With `missing zero_grad` only `test_update` fails, at step 2. Try each of the other bugs and compare with the picture: `wrong sign` fails three tests, `update applied twice` one, `transposed weight` four, `loss summed` two. No single test fails for all five.

# %% [markdown]
# ## Step 7: why small initial logits give loss near ln 2
#
# The cell compares the measured first loss of the array network with `ln 2` and with the second-order estimate `ln 2 + mean(z(1/2 − y)) + mean(z²)/8`, then shows the chapter's figure.
#
# **Say it aloud:** "with no information the probability is one half and the loss is minus log one half, which is log two."
#
# **Predict first:** is the measured loss above or below `ln 2`, and by roughly how much?

# %%
net = Net(3, 3, seed=0)        # <- edit me: try another seed
X, y = data(8, 3)
z = net.forward(X)[1]
measured = net.loss(X, y)
estimate = LN2 + float(np.mean(z * (0.5 - y))) + float(np.mean(z**2)) / 8
print(f"measured {measured:.6f}   ln 2 {LN2:.6f}   estimate {estimate:.6f}")
print("logits:", np.round(z, 3))
show("NN03_initial_loss.png")

# %% [markdown]
# **What to notice.** The measured loss is 0.737832 and the estimate 0.737839: the two small correction terms explain almost all of the distance from `ln 2`. The band of ±0.1 belongs to this fixture. With another seed or initialization, check the logits and objective before deciding which band is justified; an untrained model need not give nearly uniform probabilities.

# %% [markdown]
# ## Step 8: run the experiment and draw the loss curve yourself
#
# The cell trains the XOR network under a protocol that you can edit and plots the loss after every update. This is the plot to change.
#
# **Say it aloud:** "the loss after k updates belongs to the parameters after k updates."
#
# **Predict first:** with the default settings, after about how many updates does the loss cross 0.03? What happens to the curve at rate 8 with seed 1?

# %%
seed = 0          # <- edit me (the declared seeds are 0, 1, 2, 3, 4)
hidden = 4        # <- edit me
rate = 0.5        # <- edit me
steps = 4000      # <- edit me

p = initialize(2, hidden, seed)
curve = [loss_and_gradients(p, 2, hidden, XOR)[0]]
for _ in range(steps):
    gradient = loss_and_gradients(p, 2, hidden, XOR)[1]
    p = [value - rate * g for value, g in zip(p, gradient)]
    curve.append(loss_and_gradients(p, 2, hidden, XOR)[0])
probabilities = [sigmoid(forward(p, 2, hidden, x)[1]) for x, _ in XOR]
correct = sum(int(q >= 0.5) == int(y) for q, (_, y) in zip(probabilities, XOR))
crossing = next((i for i, value in enumerate(curve) if value < 0.03), None)
print("starting loss", round(curve[0], 9), " final loss", round(curve[-1], 9))
print("probabilities for 00, 01, 10, 11:", [round(q, 6) for q in probabilities], " correct:", correct, "of 4")
print("first update count with loss below 0.03:", crossing)

fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.plot(range(len(curve)), curve, color="#0072B2", linewidth=2)
ax.axhline(math.log(2), color="#777777", linestyle="--", label="ln 2 (zero logits)")
ax.axhline(0.03, color="#777777", linestyle=":", label="success threshold 0.03")
ax.set_yscale("log")
ax.set_xlabel("number of full-batch updates completed")
ax.set_ylabel("mean training loss (logarithmic scale)")
ax.set_title(f"XOR: seed {seed}, width {hidden}, rate {rate}")
ax.legend()
ax.grid(True, which="both", color="#e3e3e3")
plt.show()

# %% [markdown]
# **What to notice.** With the defaults the starting loss is 0.694196128 and the final loss 0.000602141, the numbers of the recorded report; the loss first goes below 0.03 after a few hundred updates. Rate 8 with seed 1 does not meet the rule (the chapter's investigation); rate 0.05 classifies all four rows and is still above 0.03 after 2000 updates.

# %% [markdown]
# ## Step 9: the five declared seeds together
#
# The cell shows the chapter's loss-curve figure for seeds 0 to 4.
#
# **Say it aloud:** "all five declared seeds meet the rule; none was chosen after the fact."
#
# **Predict first:** do the five curves cross the threshold at the same update count?

# %%
show("NN03_loss_curves.png")

# %% [markdown]
# **What to notice.** All five start near `ln 2` and cross 0.03 within the first few hundred updates, at different counts. The vertical axis is logarithmic, so equal distances mean equal factors.

# %% [markdown]
# ## Step 10: checkpoint and resume
#
# The cell compares 300 uninterrupted updates with 123 updates, a JSON round trip, and 177 more. Then it does the same with momentum, with and without the velocity in the checkpoint.
#
# **Say it aloud:** "a checkpoint must hold everything the next update reads."
#
# **Predict first:** three answers, True or False: plain gradient descent; momentum without the velocity; momentum with the velocity.

# %%
first, second = 123, 177        # <- edit me (keep the sum at 300, or change the 300 below too)


def train(p, steps, rate):
    for _ in range(steps):
        p = [value - rate * g for value, g in zip(p, loss_and_gradients(p, 2, 4, XOR)[1])]
    return p


def train_momentum(p, velocity, steps, rate, mu=0.9):
    for _ in range(steps):
        gradient = loss_and_gradients(p, 2, 4, XOR)[1]
        velocity = [mu * v + g for v, g in zip(velocity, gradient)]
        p = [value - rate * v for value, v in zip(p, velocity)]
    return p, velocity


full = train(initialize(2, 4, 3), first + second, 0.5)
saved = json.loads(json.dumps({"parameters": train(initialize(2, 4, 3), first, 0.5), "learning_rate": 0.5}))
resumed = train(saved["parameters"], second, saved["learning_rate"])
print("plain gradient descent, resumed == uninterrupted:", resumed == full)

zeros = [0.0] * 17
full_m, _ = train_momentum(initialize(2, 4, 3), zeros, first + second, 0.1)
part, velocity = train_momentum(initialize(2, 4, 3), zeros, first, 0.1)
saved = json.loads(json.dumps({"parameters": part, "velocity": velocity}))
without, _ = train_momentum(saved["parameters"], zeros, second, 0.1)
with_velocity, _ = train_momentum(saved["parameters"], saved["velocity"], second, 0.1)
print("momentum, velocity not saved, resumed == uninterrupted:", without == full_m,
      "  largest difference:", round(max(abs(a - b) for a, b in zip(without, full_m)), 6))
print("momentum, velocity saved,     resumed == uninterrupted:", with_velocity == full_m)

# %% [markdown]
# **What to notice.** True, False, True. Without the velocity the resumed run differs (largest parameter difference 0.051601) although the file loaded without an error. The test of a checkpoint is the comparison with an uninterrupted run.

# %% [markdown]
# ## Step 11: four runs, three measurements
#
# The cell runs the reference and three failing runs and prints the loss, the largest derivative and the mean of `1 − h²`. Then it shows the chapter's figure.
#
# **Say it aloud:** "one minus h squared is the slope of tanh where the neuron is working; near zero means saturated."
#
# **Predict first:** runs B and C both end with a flat loss at 0.6931. Which measurement tells them apart, and what are its two values?

# %%
def measure(name, p, rate, steps=4000):
    print(name)
    for number in range(steps + 1):
        loss, gradient = loss_and_gradients(p, 2, 4, XOR)
        if number in (0, 10, 1000, 3998, 3999, 4000):
            slopes = [1 - value * value for x, _ in XOR for value in forward(p, 2, 4, x)[0]]
            shown = f"{loss:8.4f}" if loss < 1 else f"{loss:8.0f}"
            print(f"    update {number:4d}  loss {shown}  largest |derivative| {max(abs(g) for g in gradient):.6e}"
                  f"  mean of 1 - h*h {sum(slopes) / len(slopes):.6e}")
        if number == steps:
            break                         # measure after exactly steps updates
        p = [value - rate * g for value, g in zip(p, gradient)]


base = initialize(2, 4, 0)
measure("A reference", list(base), 0.5)
measure("B all-zero start", [0.0] * 17, 0.5)
measure("C saturated start", [100 * w for w in base[0:8]] + [50.0, -50.0, 50.0, -50.0] + base[12:17], 0.5)
measure("D rate 32", list(base), 32.0)          # <- edit me: try 8.0 or 2.0
show("NN03_failure_curves.png")

# %% [markdown]
# **What to notice.** The mean of `1 − h²` is exactly 1 in run B (not saturated at all; the gradient is zero by symmetry) and about `6.75·10⁻¹⁰` in run C (saturated). Scientific notation exposes the tiny nonzero value that six decimal places hid. The hidden parameters can move very little; output-layer changes dominate. The loss curves of B and C appear to coincide at the plotted scale. Run D uses the reference derivative formulas with a step that is too large. The consecutive late updates expose losses near 30, 10 and 30; the earlier even checkpoints hid the lower phase. A gradient check at the initial state alone does not certify derivatives at later states.

# %% [markdown]
# ## Try it 1
#
# For `d = 3`, `h = 2` (exercise 1 of the chapter) give the position ranges of `W`, `b`, `v` and `c`, and the positions of `W[1,2]` and `v[1]`.
#
# **Say it aloud:** "skip j rows of d weights, then move k places."
#
# **Predict first:** the six numbers asked for.

# %%
d, h = 3, 2
names = layout(d, h)
for position, name in enumerate(names):
    print(position, name)
print("W[1,2] at", 1 * d + 2, "  v[1] at", d * h + h + 1, "  total", len(names))

# %% [markdown]
# **Worked answer.** `W` occupies positions 0–5, `b` 6–7, `v` 8–9, `c` 10; eleven in total. `W[1,2]` is at `1·3+2 = 5` and `v[1]` at `6+2+1 = 9`.

# %% [markdown]
# ## Try it 2
#
# One complete training step for the smallest network with `W = 0`, `b = 0`, `v = −2`, `c = 0`, example `x = 1`, `y = 0`, rate 0.2 (Problem 2 of the chapter). Compute the gradient, the new parameters and the new loss.
#
# **Say it aloud:** "delta is one half; delta hidden is one half times minus two times one, which is minus one."
#
# **Predict first:** the gradient list `[W, b, v, c]` and whether the logit rises or falls.

# %%
x, y, rate = 1.0, 0.0, 0.2
W, b, v, c = 0.0, 0.0, -2.0, 0.0
h = math.tanh(W * x + b)
z = v * h + c
delta = sigmoid(z) - y
hidden_delta = delta * v * (1 - h * h)
gradient = [hidden_delta * x, hidden_delta, delta * h, delta]
new = [value - rate * g for value, g in zip([W, b, v, c], gradient)]
new_z = new[2] * math.tanh(new[0] * x + new[1]) + new[3]
print("gradient:", gradient)
print("new parameters:", [round(value, 6) for value in new])
print("logit", z, "->", round(new_z, 6), "  loss", round(binary_loss(z, y), 6), "->", round(binary_loss(new_z, y), 6))

# %% [markdown]
# **Worked answer.** Gradient `[-1.0, -1.0, 0.0, 0.5]`; new parameters `[0.2, 0.2, -2.0, -0.1]`; the logit falls from 0 to −0.859898 (the target is 0, so it should fall) and the loss falls from 0.693147 to 0.352912.

# %% [markdown]
# ## Try it 3
#
# For mean unweighted cross-entropy with nearly uniform probabilities, the baseline is `ln K`. Being untrained alone does not imply uniform probabilities. Compute `ln K` for K = 2, 10, 16 and 50257, and confirm with NumPy that equal scores give exactly that loss.
#
# **Say it aloud:** "equal scores give probability one over K, and minus log of one over K is log K."
#
# **Predict first:** the four numbers, to three decimals.

# %%
for K in (2, 10, 16, 50257):
    scores = np.zeros(K)                                    # the equal-score baseline
    probabilities = np.exp(scores) / np.exp(scores).sum()
    loss = -np.log(probabilities[0])                        # the target can be any class
    print(f"K = {K:5d}   ln K = {math.log(K):.6f}   loss with equal scores = {loss:.6f}")

# %% [markdown]
# **Worked answer.** 0.693, 2.303, 2.773 and 10.825. If the initialization should give nearly uniform probabilities, a first loss far below this baseline prompts a check for target leakage or an incorrect reduction; far above prompts a check for a summed loss or large scores. A different initialization can require a different baseline.

# %% [markdown]
# ## Try it 4
#
# Plant a new bug: a gradient that is divided by the batch size twice (the 'double averaging' control of chapter 04). Predict the relative error that the gradient check reports for a batch of 8, then measure it, and see what the overfit test reports.
#
# **Say it aloud:** "the claimed derivative is one eighth of the true one, so the relative error is seven eighths."
#
# **Predict first:** the relative error, and whether the loss on four examples still falls.

# %%
class DoubleAveraged(Net):
    def backward(self, X, y):
        before = {name: value.copy() for name, value in self.g.items()}
        super().backward(X, y)
        for name in self.g:                                  # divide the newly added part by n once more
            self.g[name] = np.asarray(before[name] + (self.g[name] - before[name]) / len(y))


net = DoubleAveraged(3, 3)
X, y = data(8, 3)
print("worst relative error:", round(gradient_errors(net, X, y)[1], 6), "  predicted 1 - 1/8 =", 1 - 1 / 8)
net = DoubleAveraged(3, 8)
X4, y4 = data(4, 3)
for _ in range(2000):
    net.train_step(X4, y4, 0.5)
print("loss on 4 examples after 2000 steps:", round(net.loss(X4, y4), 5), "  below 0.01:", net.loss(X4, y4) < 0.01)

# %% [markdown]
# **Worked answer.** The relative error is approximately 0.875, the exact ratio `1 − 1/8` for comparing a nonzero derivative with one eighth of itself above the denominator floor. Finite differences make the measured ratio approximate. Its size is consistent with a second division by eight. On four examples the loss after 2000 steps is 0.01204. It is falling and has not yet reached the test's threshold 0.01: with a batch of 4 the planted bug makes every step four times smaller, so the run looks like one that needs more steps, not like one with a bug. A gradient that is too small by a constant factor still points downhill. The gradient check sees the bug at once; the overfit test at best reports 'slow'.

# %% [markdown]
# ## Try it 5
#
# Momentum by hand: one parameter `w`, loss `w²/2` (derivative `w`), start `w = 1`, rate 0.1, momentum 0.9. Compute two updates without interruption, and two updates with a checkpoint after the first that saves only `w`.
#
# **Say it aloud:** "velocity gets mu times velocity plus gradient; w gets w minus rate times velocity."
#
# **Predict first:** the two final values of `w`.

# %%
def two_updates(save_velocity):
    w, velocity = 1.0, 0.0
    velocity = 0.9 * velocity + w          # update 1
    w = w - 0.1 * velocity
    checkpoint = {"w": w, "velocity": velocity if save_velocity else 0.0}
    w, velocity = checkpoint["w"], checkpoint["velocity"]
    velocity = 0.9 * velocity + w          # update 2
    w = w - 0.1 * velocity
    return w


print("velocity saved (same as uninterrupted):", round(two_updates(True), 6))
print("velocity not saved:                    ", round(two_updates(False), 6))

# %% [markdown]
# **Worked answer.** 0.72 with the velocity and 0.81 without. The difference 0.09 is `rate × momentum × old velocity = 0.1·0.9·1`. Plain gradient descent has no velocity, so its checkpoint needs the parameter only.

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
