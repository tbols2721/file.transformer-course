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
# # Prereq NN07 workbench: minibatches, model selection and held-out evaluation
#
# Companion to [neural-network chapter 07](../../prereq/research/neural_networks/07_minibatches_and_held_out_evaluation.md). It follows the chapter's order: a population and three samples; the loss on the rows you have and the risk on the rows you do not have; per-example gradients, their average, and a minibatch as an estimate of it; one step on the whole dataset against one step per batch; leakage made on purpose and repaired; the uncertainty of a held-out error.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** under a minute. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the chapter's figures into a temporary folder, and defines the helpers used below: `draw` (rows of the chapter's population) and `bce` (the stable binary cross-entropy).
#
# **Say it aloud:** "draw returns count rows of the population, made with the generator started from seed."
#
# **Predict first:** how many figures does the chapter show?

# %%
import importlib.util
import math
import random
import tempfile
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN07.py"
spec = importlib.util.spec_from_file_location("fNN07", script)
fNN07 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN07)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN07_"))
figure_paths = {p.name: p for p in fNN07.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))

C = [k / 32 for k in range(-32, 33) if k != 0]


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def draw(count, seed, flip=0.0):
    """count rows of the chapter's population; each label is flipped with probability flip."""
    rng = random.Random(seed)
    x = np.array([[rng.choice(C), rng.choice(C)] for _ in range(count)])
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    for i in range(count):
        if flip and rng.random() < flip:
            y[i] = 1 - y[i]
    return x, y


def bce(z, y):
    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


# %% [markdown]
# **What to notice.** Nine figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode. `draw` calls `rng.choice` twice per row, the way `generate` in `generalization/learning.py` does, so seed 1101 gives the laboratory's training rows.

# %% [markdown]
# ## Step 1: a population and three samples
#
# The cell counts the population exactly, then draws the three samples with the laboratory's seeds and counts labels and shared input pairs.
#
# **Say it aloud:** "C cross C has sixty-four times sixty-four pairs; Y is one when the two coordinates have the same sign."
#
# **Predict first:** the population has exactly half its pairs with label 1. Will the 257 training rows have exactly half? Can they?

# %%
seeds = {"training": (257, 1101), "validation": (257, 2202), "test": (738, 3303)}   # <- edit me

pairs = [(a, b) for a in C for b in C]
print("population pairs:", len(pairs), "  with label 1:", sum(a * b > 0 for a, b in pairs))
samples = {}
for role, (count, seed) in seeds.items():
    x, y = draw(count, seed)
    samples[role] = (x, y)
    print(f"{role:10s} rows {count:3d}  label 1: {int(y.sum()):3d}  distinct pairs: {len({tuple(r) for r in x})}")
train_pairs = {tuple(r) for r in samples["training"][0]}
test_pairs = {tuple(r) for r in samples["test"][0]}
print("distinct pairs in both training and test:", len(train_pairs & test_pairs))
show("NN07_population_and_sample.png")

# %% [markdown]
# **What to notice.** 126 of 257 training rows have label 1: a balanced population does not give a balanced sample, and an odd number of rows cannot be split evenly. 54 distinct pairs occur in both training and test although the draws are separate: independent draws with replacement coincide by chance. Change a seed and watch the counts move.

# %% [markdown]
# ## Step 2: the loss of one example, in two forms
#
# The cell computes the binary cross-entropy of four (logit, label) rows by the textbook formula and by the stable formula, then the mean loss and the error rate.
#
# **Say it aloud:** "the loss is minus the log of the probability the model gave to the label that occurred."
#
# **Predict first:** for logit 2, which label costs more, 1 or 0? What is the loss at logit 0?

# %%
rows = [(2.0, 1), (0.0, 1), (-1.0, 0), (2.0, 0)]   # <- edit me: (logit, label)

total, errors = 0.0, 0
for z, label in rows:
    p = 1 / (1 + math.exp(-z))
    textbook = -label * math.log(p) - (1 - label) * math.log(1 - p)
    stable = max(z, 0) - z * label + math.log1p(math.exp(-abs(z)))
    total += stable
    errors += (1 if z >= 0 else 0) != label
    print(f"z = {z:5.1f}  y = {label}  p = {p:.6f}  textbook {textbook:.6f}  stable {stable:.6f}")
print("mean loss:", round(total / len(rows), 6), "  error rate:", errors / len(rows))

# %% [markdown]
# **What to notice.** The two forms agree. Logit 2 with label 0 costs 2.127; with label 1 it costs 0.127. One confident error dominates the mean: the mean loss is 0.815, above ln 2 = 0.693, although three of four rows are classified correctly.

# %% [markdown]
# ## Step 3: the training loss is too small on average
#
# The smallest fit: a constant `c` chosen to minimise squared loss on two iid draws of a variable that is 0 or 2 with equal probability. Here "risk" means population mean squared loss, not classification error. The fixed-class, exact empirical-minimiser condition matters: arbitrary data-dependent fitting rules need not have downward training-loss bias. The cell enumerates the four possible training samples exactly.
#
# **Say it aloud:** "for this exact empirical minimiser, expected training squared loss is at most the best population squared loss, which is at most the fitted model's population squared loss."
#
# **Predict first:** the best constant is 1, with risk 1. Is the expected training loss of the fitted constant above or below 1?

# %%
values = [Fraction(0), Fraction(2)]   # <- edit me: the equally likely values of the variable
draws = 2                             # <- edit me: how many training draws


def risk(c):
    return sum((v - c) ** 2 for v in values) / len(values)


train_losses, risks = [], []
for sample in product(values, repeat=draws):
    c = sum(sample) / draws
    train_losses.append(sum((v - c) ** 2 for v in sample) / draws)
    risks.append(risk(c))
best = min(risk(Fraction(k, 100)) for k in range(0, 301))
print("expected training loss of the fit:", sum(train_losses) / len(train_losses))
print("best possible risk (searched on a grid):", best)
print("expected risk of the fit:", sum(risks) / len(risks))

# %% [markdown]
# **What to notice.** 1/2 < 1 < 3/2. The fit used the very deviations that the loss is meant to measure. Set `draws = 8`: the two outer numbers move toward 1 from both sides, and the order stays.

# %% [markdown]
# ## Step 4: overfit a small network on purpose
#
# `W1` uses input-by-hidden shape `(2,16)` and the forward product `X @ W1`. The laboratory instead stores hidden-by-input weights and uses their transpose: `X @ W₁.T`. These conventions represent the same map. Bias shape `(16,)` broadcasts across examples.
#
# A 2–16–1 tanh network is trained by whole-dataset gradient descent on a few rows with some labels flipped. `flip` is each label's flip probability, not an exact fraction of flipped labels. At the default settings, three of the 24 training labels are flipped: `3/24 = 12.5%`, although the flip probability is 0.15. The cell records the loss on the training rows and on 2000 fresh rows and plots both.
#
# **Say it aloud:** "the gap between the two curves is the amount by which the training loss flatters the model."
#
# **Predict first:** which curve keeps falling? Does the other one ever go above its starting value?

# %%
n_train = 24        # <- edit me
flip = 0.15         # <- edit me: probability of flipping each label
steps = 3000        # <- edit me
rate = 0.5          # <- edit me

x_train, y_train = draw(n_train, 1, flip)
x_fresh, y_fresh = draw(2000, 2, flip)
rng = np.random.default_rng(0)
W1 = rng.uniform(-1, 1, (2, 16)) * 2
b1 = np.zeros(16)
W2 = rng.uniform(-1, 1, 16) / 4
b2 = 0.0
history = []
for step in range(steps + 1):
    h = np.tanh(x_train @ W1 + b1)
    z = h @ W2 + b2
    if step % 10 == 0:
        z_fresh = np.tanh(x_fresh @ W1 + b1) @ W2 + b2
        history.append((step, bce(z, y_train).mean(), bce(z_fresh, y_fresh).mean()))
    d = (1 / (1 + np.exp(-z)) - y_train) / n_train
    dh = np.outer(d, W2) * (1 - h * h)
    W2 -= rate * (h.T @ d)
    b2 -= rate * d.sum()
    W1 -= rate * (x_train.T @ dh)
    b1 -= rate * dh.sum(axis=0)
history = np.array(history)
turn = history[history[:, 2].argmin()]
print(f"final training loss {history[-1, 1]:.4f}   final fresh-row loss {history[-1, 2]:.4f}")
print(f"lowest fresh-row loss {turn[2]:.4f} at step {int(turn[0])}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(history[1:, 0], history[1:, 1], label="training rows")
ax.plot(history[1:, 0], history[1:, 2], linestyle="--", label="fresh rows")
ax.axhline(math.log(2), color="grey", linestyle=":")
ax.set_xscale("log")
ax.set_xlabel("gradient-descent step (logarithmic scale)")
ax.set_ylabel("mean binary cross-entropy")
ax.set_title("Training loss against fresh-row loss")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The training loss only falls. The fresh-row loss turns a little after step 100 and climbs above ln 2 (the dotted line). Try `n_train = 200`: the gap shrinks, because 200 rows are harder to memorise and say more about the population. Try `flip = 0.0`: without label noise, memorising the rows is no longer harmful in the same way.

# %% [markdown]
# ## Step 5: per-example gradients and their average
#
# For the model `z = w x + b` at `w = 0, b = 0`, the cell computes the gradient of each example's loss and then the average, exactly.
#
# **Say it aloud:** "the gradient of the mean loss is the mean of the per-example gradients."
#
# **Predict first:** the four gradients with respect to w are −1/2, −1, −1/2 and 3/2. What is their average?

# %%
examples = [(1, 1), (2, 1), (-1, 0), (3, 0)]   # <- edit me: (x, y)

p = Fraction(1, 2)
grads = [((p - label) * x, p - label) for x, label in examples]
for (x, label), (gw, gb) in zip(examples, grads):
    print(f"x = {x:2d}  y = {label}   dl/dw = {str(gw):>4}   dl/db = {str(gb):>4}")
g_w = [g[0] for g in grads]
full = sum(g_w) / len(g_w)
print("whole-dataset gradient with respect to w:", full, "  with respect to b:", sum(g[1] for g in grads) / len(grads))
show("NN07_per_example_gradients.png")

# %% [markdown]
# **What to notice.** The average is −1/8: no single example has that gradient. In the picture the vertical line is the balance point of the four dots.

# %% [markdown]
# ## Step 6: every possible batch
#
# The cell lists every batch of `m` different rows, and every batch of `m` rows drawn with replacement, and computes the mean and the variance of the batch gradient exactly.
#
# **Say it aloud:** "the batch gradient is unbiased, and its variance is sigma squared over m, times n minus m over n minus one when rows are not repeated."
#
# **Predict first:** with m = 2, is the variance larger with or without replacement?

# %%
m = 2   # <- edit me: batch size, from 1 to 4

n = len(g_w)
sigma2 = sum((v - full) ** 2 for v in g_w) / n
without = [sum(g_w[i] for i in c) / m for c in combinations(range(n), m)]
with_rep = [sum(g_w[i] for i in c) / m for c in product(range(n), repeat=m)]
for name, means, formula in (("without replacement", without, sigma2 / m * Fraction(n - m, n - 1)),
                             ("with replacement", with_rep, sigma2 / m)):
    mean = sum(means) / len(means)
    variance = sum((v - mean) ** 2 for v in means) / len(means)
    print(f"{name:20s} batches {len(means):3d}  mean {mean}  variance {variance}  formula {formula}")

# %% [markdown]
# **What to notice.** Both means equal −1/8. The variances are 59/192 and 59/128, each equal to its formula. Set `m = 4`: without replacement the only batch is the whole dataset and the variance is 0; with replacement it is still positive.

# %% [markdown]
# ## Step 7: an epoch, a shuffle, a short last batch
#
# The cell traces epochs row by row, as `EpochSampler` does.
#
# **Say it aloud:** "an epoch visits every row once in a shuffled order; a step is one update."
#
# **Predict first:** 7 rows with batch size 3: how many steps per epoch, and how large is the last batch?

# %%
rows_total = 7    # <- edit me
batch_size = 3    # <- edit me
epochs = 2        # <- edit me

rng = random.Random(5401)
step = 0
for epoch in range(1, epochs + 1):
    order = list(range(rows_total))
    rng.shuffle(order)
    for start in range(0, rows_total, batch_size):
        step += 1
        print(f"epoch {epoch}  step {step}  rows {order[start:start + batch_size]}")
print("steps per epoch:", (rows_total + batch_size - 1) // batch_size)
show("NN07_epoch_trace.png")

# %% [markdown]
# **What to notice.** Three steps per epoch, the last with one row. The two printed epochs have different orders. The generator continues and draws another permutation; a previous order can recur. Set `rows_total = 257` and `batch_size = 32`: nine steps per epoch.

# %% [markdown]
# ## Step 8: the spread of the minibatch gradient against the batch size
#
# For an affine logistic model at fixed parameters, the cell computes all per-example gradients, draws many random batches for each batch size, and plots the measured spread with the prediction `sigma / sqrt(m)`.
#
# **Say it aloud:** "with independent draws with replacement at fixed parameters: four times the batch, half the noise."
#
# **Predict first:** on logarithmic axes, what shape is `sigma / sqrt(m)`, and what is its slope?

# %%
n_rows = 1024                                   # <- edit me
sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]      # <- edit me
n_batches = 3000                                # <- edit me
w = np.array([0.5, -0.3])                       # <- edit me
b = 0.1                                         # <- edit me

X, y = draw(n_rows, 1101)
p = 1 / (1 + np.exp(-(X @ w + b)))
G = np.column_stack([(p - y) * X[:, 0], (p - y) * X[:, 1], p - y])
full_gradient = G.mean(axis=0)
sigma = math.sqrt(((G - full_gradient) ** 2).sum(axis=1).mean())
rng = np.random.default_rng(0)
measured = []
for size in sizes:
    batch_gradients = G[rng.integers(0, n_rows, (n_batches, size))].mean(axis=1)
    measured.append(math.sqrt(((batch_gradients - full_gradient) ** 2).sum(axis=1).mean()))
    print(f"m = {size:4d}  measured {measured[-1]:.5f}  sigma/sqrt(m) {sigma / math.sqrt(size):.5f}")
slope = np.polyfit(np.log(sizes), np.log(measured), 1)[0]
print("fitted slope on logarithmic axes:", round(slope, 3))

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(sizes, [sigma / math.sqrt(s) for s in sizes], label="sigma / sqrt(m)")
ax.plot(sizes, measured, linestyle="none", marker="o", label="measured")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("batch size m (logarithmic scale)")
ax.set_ylabel("RMS distance from the whole-dataset gradient")
ax.set_title("Gradient noise against batch size")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The markers lie on the line and the fitted slope is close to −0.5. At fixed `w` and `b`, the independent draws with replacement give the theoretical slope −0.5. Changing these parameters can change sigma; the measured slope can fluctuate with the finite simulation. The chapter's figure adds batches without replacement, which fall below the line when the batch is a large part of the dataset.

# %% [markdown]
# ## Step 9: one whole-dataset step against one step per example
#
# Two losses, `theta²/2` and `(theta − 2)²/2`, starting at `theta = 1`. The cell takes one step with the mean gradient, and two single-example steps in each order, exactly.
#
# **Say it aloud:** "the second gradient is taken at parameters the first step has moved."
#
# **Predict first:** the mean gradient at 1 is 0. Where do the two sequential orders end, relative to 1?

# %%
eta = Fraction(1, 2)   # <- edit me


def gradient(example, theta):
    return theta if example == 1 else theta - 2


start = Fraction(1)
print("whole-dataset step:", start - eta * (gradient(1, start) + gradient(2, start)) / 2)
for order in ((1, 2), (2, 1)):
    theta = start
    for example in order:
        theta = theta - eta / 2 * gradient(example, theta)
    print("order", order, "->", theta, "  distance from 1:", theta - 1, "  eta^2/4 =", eta ** 2 / 4)
show("NN07_sequential_steps.png")

# %% [markdown]
# **What to notice.** 17/16 and 15/16: opposite sides of 1, at distance `eta²/4`. The order of the batches matters, which is one reason the order is reshuffled every epoch.

# %% [markdown]
# ## Step 10: leakage, made on purpose and repaired
#
# Three short experiments. The binomial scores in (c) are independent across candidates, repetitions and validation/test splits; this is a model assumption. (a) Centering with the all-rows mean makes the training inputs depend on a test row. (b) Copies of rows on both sides of a split. (c) Reporting the best of K test scores, against choosing on validation and scoring once on test. The last is plotted for your settings.
#
# **Say it aloud:** "fit preprocessing statistics on train, apply them to all; split by observation; choose declared candidate settings, including a threshold if tuned, on validation; score once on test."
#
# **Predict first:** every candidate has true accuracy 0.70. With K = 30 candidates and 200 test rows, roughly what will the best test score be?

# %%
true_accuracy = 0.70          # <- edit me
test_rows = 200               # <- edit me
Ks = [1, 3, 10, 30, 100]      # <- edit me

train_inputs = np.array([1.0, 3.0])
for test_value in (8.0, 20.0):
    all_inputs = np.append(train_inputs, test_value)
    print(f"(a) test row {test_value:4.0f}: training rows centered with training mean {train_inputs - train_inputs.mean()}"
          f"  with all-rows mean {train_inputs - all_inputs.mean()}")


def nearest_row_label(x_known, y_known, x_new):
    squared = ((x_new[:, None, :] - x_known[None, :, :]) ** 2).sum(axis=2)
    return y_known[squared.argmin(axis=1)]


rng = np.random.default_rng(1)
leak, repaired = [], []
for _ in range(100):
    x = rng.standard_normal((200, 2))
    labels = (x[:, 0] > 0).astype(int)
    labels = np.where(rng.random(200) < 0.25, 1 - labels, labels)
    picked = rng.integers(0, 200, 100)
    X2, Y2 = np.vstack([x, x[picked]]), np.concatenate([labels, labels[picked]])
    order = rng.permutation(300)
    leak.append((nearest_row_label(X2[order[:200]], Y2[order[:200]], X2[order[200:]]) == Y2[order[200:]]).mean())
    order = rng.permutation(200)
    repaired.append((nearest_row_label(x[order[:133]], labels[order[:133]], x[order[133:]]) == labels[order[133:]]).mean())
print(f"(b) copies on both sides: accuracy {np.mean(leak):.3f}   split without copies: {np.mean(repaired):.3f}")

rng = np.random.default_rng(2)
best_scores, honest_scores = [], []
for K in Ks:
    test = rng.binomial(test_rows, true_accuracy, (20000, K)) / test_rows
    validation = rng.binomial(test_rows, true_accuracy, (20000, K)) / test_rows
    best_scores.append(test.max(axis=1).mean())
    honest_scores.append(test[np.arange(20000), validation.argmax(axis=1)].mean())
    print(f"(c) K = {K:4d}  best test score {best_scores[-1]:.4f}   chosen on validation {honest_scores[-1]:.4f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(Ks, best_scores, marker="o", label="best test score among K (leak)")
ax.plot(Ks, honest_scores, marker="s", linestyle="--", label="chosen on validation, scored once on test")
ax.axhline(true_accuracy, color="grey", linestyle=":")
ax.set_xscale("log")
ax.set_xlabel("number of candidates K (logarithmic scale)")
ax.set_ylabel("mean reported accuracy")
ax.set_title("Reported accuracy when every candidate is equally good")
ax.legend()
plt.show()
show("NN07_leakage_three_ways.png")

# %% [markdown]
# **What to notice.** (a) The transformed training inputs depend on the test row. Whether the model's predictions change depends on its invariances: a shared mean cancels in nearest-row distances, `(x_test−μ)/s − (x_train−μ)/s = (x_test−x_train)/s`, for nonzero `s`. The lesson's nearest-row normalisation experiment changes distances through the fitted scales. (b) With copies, the stored-row classifier scores far higher than without, because a twin of the test row sits in training with the same noisy label. (c) Mean best-of-K accuracy rises in this independent-score simulation, although every candidate has true accuracy 0.70; mean accuracy after validation selection stays near the truth. This is not a guarantee for each realised run. If all candidates make identical predictions, their maximum score is unchanged as K grows. Set `test_rows = 2000`: the inflation shrinks, because each score is less noisy, and does not vanish.

# %% [markdown]
# ## Step 11: how uncertain a held-out error is
#
# This cell concerns one fixed classifier. For two models on the same rows, estimate the variance of their paired correctness differences; one marginal standard error does not determine it.
#
# The cell computes the estimated standard error, the Hoeffding radius and the clipped interval for a test result, and simulates how often the interval misses the true error.
#
# **Say it aloud:** "the estimated standard error is the square root of r hat times one minus r hat, over n; the radius is the square root of the log of two over delta, over two n."
#
# **Predict first:** for 738 rows and delta 0.05 the radius is just under 0.05. What happens to it when the test set is four times larger?

# %%
n_test = 738       # <- edit me
errors = 21        # <- edit me
delta = 0.05       # <- edit me

r_hat = errors / n_test
se = math.sqrt(r_hat * (1 - r_hat) / n_test)
radius = math.sqrt(math.log(2 / delta) / (2 * n_test))
print(f"r_hat = {r_hat:.6f}   standard error = {se:.6f}   Hoeffding radius = {radius:.6f}")
print(f"interval = [{max(0.0, r_hat - radius):.6f}, {min(1.0, r_hat + radius):.6f}]")
print(f"radius with four times the rows: {math.sqrt(math.log(2 / delta) / (8 * n_test)):.6f}")
rng = np.random.default_rng(0)
for true_error in (0.5, 0.1):
    simulated = rng.binomial(n_test, true_error, 200000) / n_test
    print(f"true error {true_error}: measured SD {simulated.std():.5f}  formula {math.sqrt(true_error * (1 - true_error) / n_test):.5f}"
          f"  miss rate {(np.abs(simulated - true_error) >= radius).mean():.5f}  (bound {delta})")
show("NN07_se_vs_n.png")

# %% [markdown]
# **What to notice.** The interval is `[0, 0.078448]`, the laboratory's recorded result. Four times the rows halve the radius. The measured standard deviation of the error rate equals the formula, and the miss rate is far below the bound: the bound is a guarantee for the worst case, not an estimate.

# %% [markdown]
# ## Try it 1
#
# A training set has 1000 rows and the batch size is 128. How many steps does one epoch take, how large is the last batch, and how many steps do 5 epochs take? Work it by hand, then run the answer.

# %%
n_rows_1, batch_1, epochs_1 = 1000, 128, 5
full_batches, last = divmod(n_rows_1, batch_1)
steps_per_epoch = (n_rows_1 + batch_1 - 1) // batch_1
print("full batches:", full_batches, "  last batch:", last, "rows")
print("steps per epoch:", steps_per_epoch, "  steps in", epochs_1, "epochs:", epochs_1 * steps_per_epoch)

# %% [markdown]
# **Worked answer.** `1000 = 7 · 128 + 104`, so there are 7 full batches and a last batch of 104 rows: 8 steps per epoch and 40 steps in 5 epochs. `divmod(a, b)` returns the quotient and the remainder.

# %% [markdown]
# ## Try it 2
#
# Three examples have per-example gradients 0, 1 and 5. For batches of two different rows, find the mean and the variance of the batch gradient by listing the batches, and compare with `(sigma²/m)(n − m)/(n − 1)`.

# %%
g3 = [Fraction(0), Fraction(1), Fraction(5)]
mean3 = sum(g3) / 3
sigma2_3 = sum((v - mean3) ** 2 for v in g3) / 3
batch_means = [(g3[i] + g3[j]) / 2 for i, j in combinations(range(3), 2)]
mean_of_batches = sum(batch_means) / 3
variance_of_batches = sum((v - mean_of_batches) ** 2 for v in batch_means) / 3
print("whole-dataset gradient:", mean3, "  sigma squared:", sigma2_3)
print("batch gradients:", [str(v) for v in batch_means], "  mean:", mean_of_batches, "  variance:", variance_of_batches)
print("formula:", sigma2_3 / 2 * Fraction(3 - 2, 3 - 1))

# %% [markdown]
# **Worked answer.** The mean is 2 and `sigma² = (4 + 1 + 9)/3 = 14/3`. The batches are `{0,1}`, `{0,5}`, `{1,5}` with gradients 1/2, 5/2, 3. Their mean is 2 (unbiased) and their variance is `(9/4 + 1/4 + 1)/3 = 7/6`. The formula gives `(14/3)/2 · 1/2 = 7/6`.

# %% [markdown]
# ## Try it 3
#
# A classifier fixed in advance makes 400 errors on 2000 independent test rows. Give the observed error rate, its estimated standard error, and the Hoeffding interval at `delta = 0.01`.

# %%
n3, errors3, delta3 = 2000, 400, 0.01
r3 = errors3 / n3
se3 = math.sqrt(r3 * (1 - r3) / n3)
radius3 = math.sqrt(math.log(2 / delta3) / (2 * n3))
print(f"error rate {r3:.4f}   standard error {se3:.5f}   radius {radius3:.5f}")
print(f"interval [{r3 - radius3:.5f}, {r3 + radius3:.5f}]")

# %% [markdown]
# **Worked answer.** The observed error rate is `r_hat = 400/2000 = 0.2` (stored in `r3`); the population error is unknown. The plug-in estimate of its standard error is `sqrt(0.2 · 0.8 / 2000) = sqrt(0.00008) ≈ 0.00894`. `radius = sqrt(ln(200)/4000) ≈ sqrt(5.2983/4000) ≈ 0.03639`. Interval `[0.1636, 0.2364]`. A smaller `delta` (a stricter guarantee) widens the interval.

# %% [markdown]
# ## Try it 4
#
# Five candidates each have true accuracy 0.60 and independent binomial scores on 100 test rows. Validation scores are independent of these and of each other. Estimate by simulation the expected value of the best test score, and of the test score of the candidate chosen on a separate validation set of 100 rows.

# %%
rng = np.random.default_rng(7)
test4 = rng.binomial(100, 0.60, (50000, 5)) / 100
validation4 = rng.binomial(100, 0.60, (50000, 5)) / 100
print("best of five on test:", round(test4.max(axis=1).mean(), 4))
print("chosen on validation, scored on test:", round(test4[np.arange(50000), validation4.argmax(axis=1)].mean(), 4))
print("standard error of one score:", round(math.sqrt(0.6 * 0.4 / 100), 4))

# %% [markdown]
# **Worked answer.** The best of five is about 0.657: inflated by more than one standard error (0.049) of a single score. The mean score after validation selection is about 0.600, close to the truth. These are averages over the simulated repetitions, not guarantees for one realised comparison.

# %% [markdown]
# ## Try it 5
#
# A sampler shuffles 6 rows at the start of each epoch. After epoch 1 you save (a) only the seed, or (b) the generator state. Show which of the two reproduces the order of epoch 2.

# %%
rng_reference = random.Random(11)
epoch_1 = list(range(6))
rng_reference.shuffle(epoch_1)
saved_state = rng_reference.getstate()
epoch_2 = list(range(6))
rng_reference.shuffle(epoch_2)

from_seed = random.Random(11)
order_a = list(range(6))
from_seed.shuffle(order_a)

from_state = random.Random(0)
from_state.setstate(saved_state)
order_b = list(range(6))
from_state.shuffle(order_b)

print("epoch 1:", epoch_1, "  epoch 2:", epoch_2)
print("(a) recreated from the seed:   ", order_a, "  equals epoch 2:", order_a == epoch_2)
print("(b) restored generator state:  ", order_b, "  equals epoch 2:", order_b == epoch_2)

# %% [markdown]
# **Worked answer.** A generator recreated from the seed starts again and repeats the order of epoch 1. The restored state continues where the first generator was, and gives the order of epoch 2. A checkpoint must store the generator's current state, not its seed.
