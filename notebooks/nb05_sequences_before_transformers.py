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
# # Notebook 5: Sequences before Transformers, step by step
#
# Companion to [Chapter 5: Sequences before Transformers](../tutorial/05_sequences_before_transformers.md), sections 5.4 to 5.8.
# The chapter's checked code is `code/sequence_memory.py`: `conditional_product` (multiply conditional probabilities), `rnn_step` (one recurrent update), `lstm_update` (one gated memory update) and three `*_demo` functions that print the chapter's observed outputs. This notebook imports that file (nothing is copied) and walks through each idea with numbers you can change.
#
# **What you can tinker with**
# - a tiny corpus, counted into a **bigram** table of conditional probabilities
# - the conditional probabilities multiplied into a **sequence probability** (§5.4)
# - the inputs and weights of an **RNN cell**, stepped by hand through three time steps (§5.5)
# - **backpropagation through time** written out line by line, checked against autograd
# - the size of the recurrent weights and the sequence length, with the **vanishing or exploding gradient** measured and plotted
# - every gate of one **LSTM** update (§5.6), and how long a cell keeps a value
# - the state size of an encoder, to measure the **bottleneck** of §5.7: what one fixed-size vector still knows about early tokens
# - the query of one **attention** step computed by hand (§5.8): scores, softmax weights, weighted average
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about five seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# **Say it aloud:** `import sequence_memory as sm` is "load the file sequence_memory.py and call it sm from now on".

# %%
import sys
sys.path.insert(0, "../code")          # the chapter's script lives here
sys.path.insert(0, ".")

import math
from collections import Counter

import numpy as np
import torch
import matplotlib.pyplot as plt
import sequence_memory as sm
# %matplotlib inline

np.set_printoptions(precision=6, suppress=True)
print("functions imported from the chapter:", [n for n in dir(sm) if not n.startswith("_") and callable(getattr(sm, n))])

# %% [markdown]
# **What to notice.** Three building blocks (`conditional_product`, `rnn_step`, `lstm_update`) and the three demos that print the chapter's "Observed output" blocks. We call the building blocks with our own numbers and the demos to compare with the chapter.

# %% [markdown]
# ## Step 1: count pairs of words (a bigram table)
#
# Before neural networks, the simplest sequence model just **counted**. A **bigram** is a pair of neighbouring tokens. Count how often each token follows each other token; divide each count by the total for that previous token; the result is an estimate of the **conditional probability** "next token given the previous token". We add a start marker `<bos>` and an end marker `<eos>` to every sentence so that "which word starts a sentence" and "where does it end" are counted too.
#
# **Say it aloud:** `P(next | prev) = count(prev, next) / count(prev)` is "the probability of next given prev equals the number of times next followed prev, divided by the number of times prev appeared with anything after it".
#
# **Predict first:** in the three sentences below, what fraction of the time is `the` followed by `cat`?

# %%
corpus = ["the cat sat", "the cat ran", "the dog sat"]     # <- edit me (one sentence per string)

pair_counts = Counter()
prev_counts = Counter()
for sentence in corpus:
    tokens = ["<bos>"] + sentence.split() + ["<eos>"]
    print("tokens:", tokens)
    for prev, nxt in zip(tokens[:-1], tokens[1:]):
        pair_counts[(prev, nxt)] += 1
        prev_counts[prev] += 1

print("\ncounts and conditional probabilities:")
bigram = {}
for (prev, nxt), n in sorted(pair_counts.items()):
    bigram[(prev, nxt)] = n / prev_counts[prev]
    print(f"  count({prev!r:>8}, {nxt!r:<8}) = {n}   count({prev!r}) = {prev_counts[prev]}   P({nxt} | {prev}) = {n}/{prev_counts[prev]} = {bigram[(prev, nxt)]:.4f}")
for prev in prev_counts:
    total = sum(p for (a, _), p in bigram.items() if a == prev)
    print(f"  probabilities after {prev!r} add to {total:.4f}")

# %% [markdown]
# **What to notice.** For each previous token the probabilities of all the possible next tokens add to one: it is a complete distribution over "what comes next". The model's entire memory is **one** previous token. It cannot know that a sentence began with `the dog` by the time it sees `sat`; that limit is what the rest of the chapter works to remove.

# %% [markdown]
# ## Step 2 (§5.4): multiply conditional probabilities into a sequence probability
#
# The probability of a whole sequence is the product of one conditional probability per token: the first token given nothing, the second given the first, and so on. This is the **chain rule of probability**; a model that predicts one token at a time and feeds it back in is called **autoregressive**. The chapter's function `sm.conditional_product` does the multiplication and rejects anything that is not a probability.
#
# **Say it aloud:** `P(the cat <eos>) = P(the) * P(cat | the) * P(<eos> | the cat)` is "the probability of the, times the probability of cat given the, times the probability of end given the cat".
#
# **Predict first:** with factors 0.5, 0.4 and 0.8, what is the product? What is the product of an empty list of factors?

# %%
factors = [0.5, 0.4, 0.8]               # <- edit me (the chapter's table: the, cat | the, <eos> | the cat)

running = 1.0
for k, p in enumerate(factors, 1):
    print(f"after factor {k}: {running:.4f} * {p} = {running * p:.4f}")
    running *= p
print(f"sm.conditional_product({factors}) = {sm.conditional_product(factors):.6f}")
print(f"empty list of factors: {sm.conditional_product([]):.1f}")

sentence = "the dog ran"                # <- edit me (score a sentence under the bigram table of Step 1)
tokens = ["<bos>"] + sentence.split() + ["<eos>"]
bigram_factors = [bigram.get(pair, 0.0) for pair in zip(tokens[:-1], tokens[1:])]
for pair, p in zip(zip(tokens[:-1], tokens[1:]), bigram_factors):
    print(f"  P({pair[1]} | {pair[0]}) = {p:.4f}")
print(f"bigram probability of {sentence!r}: {sm.conditional_product(bigram_factors):.6f}")
print("\nthe chapter's own demo:")
sm.probability_demo()

# %% [markdown]
# **What to notice.** Each factor shrinks the running product: longer sequences have smaller probabilities. An empty product is one (no restriction yet). One zero factor makes the whole sequence impossible: `the dog ran` never appeared as `dog` followed by `ran` in the corpus, so the counting model gives it probability zero even though it is a perfectly good sentence. Counting cannot generalise to pairs it has not seen, and making the context longer (trigrams, 4-grams) makes unseen cases far more common. A neural model replaces the count table with a function that computes the next-token distribution from a **state**.

# %% [markdown]
# ## Step 3 (§5.5): an RNN cell, three time steps by hand
#
# A **recurrent neural network (RNN)** keeps a vector called the **hidden state**, written `h`. At each time step it reads one input vector `x` and computes a new state from the old state and the input:
#
# `z = W_h @ h_previous + W_x @ x + b`, then `h = tanh(z)`.
#
# `W_x` (shape `(H, D)`) maps the `D` input numbers into the `H` state numbers; `W_h` (shape `(H, H)`) mixes the previous state; `b` is a bias. The **same** three parameters are used at every time step. The weights and the first two inputs below are the chapter's; the third input is added here so that you see one more step.
#
# **Say it aloud:** `h = tanh(W_h @ h_previous + W_x @ x + b)` is "h equals tanh of W-sub-h times the previous h, plus W-sub-x times x, plus b".
#
# **Predict first:** the state starts at `(0, 0)` and the first input is `(1, 0)`. Compute `z` and `h` for step 1 by hand (`tanh(0.5)` is about 0.46 and `tanh(1)` about 0.76).

# %%
W_x = np.array([[0.5, -0.5], [1.0, 0.0]])    # <- edit me (H=2, D=2) input weights
W_h = np.array([[0.5, 0.0], [0.0, 0.5]])     # <- edit me (H=2, H=2) recurrent weights
b = np.zeros(2)                               # <- edit me (H=2,) bias
inputs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]   # <- edit me (one vector per time step)

h = np.zeros(2)                               # the initial state h_0
states = [h]
for t, x in enumerate(inputs, 1):
    from_state = W_h @ h
    from_input = W_x @ x
    z, h_new = sm.rnn_step(x, h, W_x, W_h, b)
    print(f"step {t}: input x_{t} = {x}")
    print(f"   W_h @ h_{t - 1} = {from_state}     (what the old state contributes)")
    print(f"   W_x @ x_{t}   = {from_input}     (what the new input contributes)")
    print(f"   z_{t} = sum + b = {z}")
    print(f"   h_{t} = tanh(z_{t}) = {h_new}")
    h = h_new
    states.append(h)
print("\nthe chapter's own demo (its first two lines are steps 1 and 2):")
sm.recurrent_demo()

# %% [markdown]
# **What to notice.** At step 1 the old state is zero, so only the input contributes. At step 2 the input contributes nothing to the second coordinate (`W_x @ x_2` has a zero there), yet the second coordinate of `h_2` is positive: that number is the **memory** of the first input, carried through `W_h`. Steps 1 and 2 match the chapter's printed lines. The state is the only thing passed from one step to the next, so step 3 cannot be computed before step 2: an RNN is sequential in time.

# %% [markdown]
# ## Step 4: how long does the state remember the first input?
#
# Run the same RNN on two sequences that differ **only in their first input**, then feed both the same later inputs. The distance between the two states at each step measures how much the state still knows about the first input.
#
# **Say it aloud:** `np.linalg.norm(h_a - h_b)` is "the length of the difference between the two states".
#
# **Predict first:** each step multiplies the old state by 0.5 and squashes it through tanh. After ten steps, is the difference about a half, a hundredth, or a thousandth of what it was at step 1?

# %%
first_a = np.array([1.0, 0.0])          # <- edit me (first input of sequence A)
first_b = np.array([-1.0, 0.0])         # <- edit me (first input of sequence B)
n_more = 12                             # <- edit me (identical later steps)
later = np.array([0.0, 1.0])            # <- edit me (the input both sequences get afterwards)

h_a = sm.rnn_step(first_a, np.zeros(2), W_x, W_h, b)[1]
h_b = sm.rnn_step(first_b, np.zeros(2), W_x, W_h, b)[1]
gaps = [np.linalg.norm(h_a - h_b)]
for _ in range(n_more):
    h_a = sm.rnn_step(later, h_a, W_x, W_h, b)[1]
    h_b = sm.rnn_step(later, h_b, W_x, W_h, b)[1]
    gaps.append(np.linalg.norm(h_a - h_b))
for t in (0, 1, 2, 5, n_more):
    print(f"{t:>2} steps after the first input: |h_A - h_B| = {gaps[t]:.6f}   ({gaps[t] / gaps[0]:.2e} of the initial gap)")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.semilogy(range(n_more + 1), gaps, "o-")
ax.set_xlabel("steps after the first input"); ax.set_ylabel("|h_A - h_B| (log scale)"); ax.grid(alpha=.3, which="both")
ax.set_title("the trace of the first input fades", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** On a log scale the gap falls along a nearly straight line: each step multiplies it by roughly the same factor (at most the 0.5 in `W_h`, a little less because tanh also compresses). The information about the first input is not deleted at any one step; it is divided again and again until it is too small to matter. Carrying a state does not guarantee remembering.

# %% [markdown]
# ## Step 5: backpropagation through time, by hand
#
# To train an RNN we need the gradient of a loss with respect to its parameters. The loss here is measured at the **last** step: `L = 0.5 * sum((h_T - target)**2)`. Because `h_T` depends on `h_{T-1}`, which depends on `h_{T-2}`, and so on, the chain rule walks **backwards through the time steps**. That is all "backpropagation through time" (BPTT) means.
#
# At each step, going backwards, with `dh` = "how much the loss changes per unit change of this step's state":
#
# 1. `dz = dh * (1 - h**2)`  (through tanh: its slope is one minus tanh squared)
# 2. `dW_h += outer(dz, h_previous)`, `dW_x += outer(dz, x)`, `db += dz`  (the same parameters are used at every step, so their gradients **add up** over time)
# 3. `dh = W_h.T @ dz`  (pass the signal to the previous step's state)
#
# **Say it aloud:** `dh = W_h.T @ dz` is "the previous state's gradient is W-sub-h transposed times dz": one multiplication by the recurrent matrix per step travelled back.
#
# **Predict first:** the loss is at step 3. Will the gradient reaching the state of step 1 be larger or smaller than the gradient at step 3?

# %%
target = np.array([0.5, -0.5])          # <- edit me (what we wish h_T were)

T = len(inputs)
dh = states[T] - target                 # dL/dh_T for L = 0.5*sum((h_T - target)**2)
loss = 0.5 * np.sum((states[T] - target) ** 2)
print(f"loss at step {T}: {loss:.6f}")
dW_h, dW_x, db = np.zeros_like(W_h), np.zeros_like(W_x), np.zeros_like(b)
norms = {}
for t in range(T, 0, -1):
    norms[t] = np.linalg.norm(dh)
    dz = dh * (1 - states[t] ** 2)
    print(f"step {t}: dh_{t} = {dh}   |dh_{t}| = {norms[t]:.6f}")
    print(f"        tanh slope 1-h**2 = {1 - states[t] ** 2}   dz_{t} = {dz}")
    dW_h += np.outer(dz, states[t - 1])
    dW_x += np.outer(dz, inputs[t - 1])
    db += dz
    dh = W_h.T @ dz
print(f"gradient reaching the initial state: dh_0 = {dh}   |dh_0| = {np.linalg.norm(dh):.6f}")
print(f"dW_h (summed over {T} steps):\n{dW_h}\ndW_x:\n{dW_x}\ndb: {db}")

# the same network in PyTorch; autograd does the backward pass by itself
tW_x, tW_h, tb = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (W_x, W_h, b)]
th = torch.zeros(2, dtype=torch.float64)
for x in inputs:
    th = torch.tanh(tW_h @ th + tW_x @ torch.tensor(x) + tb)
(0.5 * ((th - torch.tensor(target)) ** 2).sum()).backward()
print("max |hand - autograd|:  dW_h", f"{np.abs(dW_h - tW_h.grad.numpy()).max():.2e}",
      " dW_x", f"{np.abs(dW_x - tW_x.grad.numpy()).max():.2e}", " db", f"{np.abs(db - tb.grad.numpy()).max():.2e}")

# %% [markdown]
# **What to notice.** The hand-written backward pass agrees with autograd to rounding error. Follow `|dh|` from step 3 back to step 1: every step back multiplies by the tanh slope (at most one) and by `W_h` (here one half), so the signal shrinks. The step-1 input's share of `dW_x` is built from that shrunken signal: the parameters learn mostly from the *recent* steps. With only three steps the effect is mild. The next step measures it over long sequences.

# %% [markdown]
# ## Step 6: the vanishing (or exploding) gradient, measured against sequence length
#
# Now a larger RNN (eight state coordinates) with random inputs. We choose the recurrent matrix as `scale * Q`, where `Q` is a random **orthogonal** matrix (it rotates vectors without changing their length), so that `scale` alone sets how much one application of `W_h` stretches or shrinks a vector. For each sequence length `T` we run forward, put a loss on the last state, run BPTT, and record the length of the gradient that reaches the **first** state.
#
# To separate the two causes, we measure it twice: for the real `tanh` RNN, and for the same recurrence **without** tanh (`h = z`), where the only factor is `W_h` itself.
#
# **Say it aloud:** "the gradient at the first state is the gradient at the last state multiplied by one matrix per time step".
#
# **Predict first:** with `scale = 0.5` and no tanh, what is the gradient after 20 steps as a fraction of the starting gradient? What about `scale = 1.5`? Does tanh make the gradient bigger or smaller?

# %%
scales = [0.5, 0.9, 1.0, 1.5]           # <- edit me (size of the recurrent weights)
lengths = list(range(1, 61))            # <- edit me (sequence lengths T to measure)
H_big, D_big = 8, 4                     # <- edit me (state size, input size)

rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.standard_normal((H_big, H_big)))
Wx_big = rng.standard_normal((H_big, D_big)) * 0.5
xs_big = rng.standard_normal((max(lengths), D_big))
b_big = np.zeros(H_big)
start_grad = np.ones(H_big) / math.sqrt(H_big)       # the gradient placed on the last state (length one)


def first_state_gradient(W_rec, T_len, use_tanh):
    """Forward T_len steps, then BPTT a unit-length gradient from the last state back to the first state."""
    h_list = [np.zeros(H_big)]
    for t in range(T_len):
        if use_tanh:
            h_list.append(sm.rnn_step(xs_big[t], h_list[-1], Wx_big, W_rec, b_big)[1])
        else:
            h_list.append(W_rec @ h_list[-1] + Wx_big @ xs_big[t] + b_big)
    g = start_grad.copy()
    for t in range(T_len, 1, -1):                    # T_len - 1 steps back: from state T_len to state 1
        dz = g * (1 - h_list[t] ** 2) if use_tanh else g
        g = W_rec.T @ dz
    return np.linalg.norm(g)


results = {}
for s in scales:
    results[s] = {mode: [first_state_gradient(s * Q, T_len, mode == "tanh") for T_len in lengths] for mode in ("tanh", "linear")}
show_T = [T_len for T_len in (1, 5, 20, lengths[-1]) if T_len in lengths]
print(f"{'scale':>6} {'mode':>7}" + "".join(f"{'T=' + str(T_len):>14}" for T_len in show_T) + f"{'scale**(T-1) at T=' + str(show_T[-1]):>26}")
for s in scales:
    for mode in ("linear", "tanh"):
        row = results[s][mode]
        print(f"{s:>6} {mode:>7}" + "".join(f"{row[lengths.index(T_len)]:>14.3e}" for T_len in show_T)
              + (f"{s ** (show_T[-1] - 1):>26.3e}" if mode == "linear" else ""))

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
for s in scales:
    ax[0].semilogy(lengths, results[s]["linear"], label=f"scale {s}")
    ax[1].semilogy(lengths, results[s]["tanh"], label=f"scale {s}")
ax[0].set_title("no tanh: gradient = scale**(T-1)", fontsize=10); ax[1].set_title("with tanh (the real RNN)", fontsize=10)
for a in ax:
    a.set_xlabel("sequence length T"); a.legend(fontsize=8); a.grid(alpha=.3, which="both")
ax[0].set_ylabel("|gradient at the first state| (log scale)")
plt.tight_layout(); plt.show()
print("\nthe chapter's repeated factors:", f"0.9**100 = {0.9 ** 100:.8f},", f"1.1**100 = {1.1 ** 100:.3f}")

# %% [markdown]
# **What to notice.** Without tanh (left) the gradient is exactly `scale**(T-1)`, the last column of the table: a straight line on the log plot. Below one it **vanishes** exponentially with the sequence length; above one it **explodes**; only at exactly one does it keep its size. With tanh (right) every curve lies at or below its no-tanh partner, because the tanh slope `1 - h**2` is never more than one: tanh can only shrink the signal. Look at the largest scale: without tanh it explodes, with tanh it does not explode here, because large recurrent weights push the state towards plus or minus one where the slope is nearly zero (saturation). In this experiment the gradient of the tanh RNN vanishes at every scale in the list: small weights shrink it directly, large weights shrink it through saturation. A learning signal from step `T` barely reaches step 1 once `T` is more than a few dozen. The chapter's two "repeated factors" are the same arithmetic over 100 steps.

# %% [markdown]
# ## Step 7 (§5.6): one LSTM update, gate by gate
#
# An **LSTM** (long short-term memory) adds a second vector, the **cell state** `c`, and three **gates**. A gate is a number between zero and one, produced by the **sigmoid** function `1 / (1 + exp(-a))`, used as a multiplier: zero blocks, one lets everything through.
#
# - **forget gate** `f`: how much of the old cell to keep
# - **input gate** `i`: how much of the new candidate to write
# - **candidate** `g`: the new value proposed for writing, from tanh, between minus one and one
# - **output gate** `o`: how much of the cell to show as the hidden state
#
# The update is `c = f * c_previous + i * g`, then `h = o * tanh(c)`. Each gate's pre-activation is a weighted sum of the previous hidden state and the current input, joined into one vector. The numbers are the chapter's: one memory coordinate, previous hidden state 0.2, input 1.0, previous cell 0.8.
#
# **Say it aloud:** `c = f * c_previous + i * g` is "the new cell equals forget gate times old cell, plus input gate times candidate".
#
# **Predict first:** sigmoid of `ln 3` is `3/4`. With `f = 0.75`, `i = 0.5`, `g = 0.4` and old cell 0.8, what is the new cell?

# %%
h_previous = np.array([0.2])            # <- edit me (previous hidden state, H=1)
x_lstm = np.array([1.0])                # <- edit me (current input, D=1)
c_previous = np.array([0.8])            # <- edit me (previous cell state)
# one row per gate, columns = [weight on h_previous, weight on x]; biases are zero
W_gates = np.array([[0.0, math.log(3)],          # forget gate      <- edit me
                    [0.0, 0.0],                  # input gate
                    [0.0, math.log(4)],          # output gate
                    [0.0, math.atanh(0.4)]])     # candidate

joined = np.concatenate((h_previous, x_lstm))
a = W_gates @ joined
print(f"joined vector [h_previous, x] = {joined}")
for name, row, value in zip(("forget", "input", "output", "candidate"), W_gates, a):
    print(f"  {name:<9} pre-activation = {row[0]:.6f}*{joined[0]} + {row[1]:.6f}*{joined[1]} = {value:.6f}")
f_gate, i_gate, o_gate = 1 / (1 + np.exp(-a[:3]))
g_cand = np.tanh(a[3])
print(f"forget gate  f = sigmoid({a[0]:.6f}) = {f_gate:.6f}")
print(f"input gate   i = sigmoid({a[1]:.6f}) = {i_gate:.6f}")
print(f"output gate  o = sigmoid({a[2]:.6f}) = {o_gate:.6f}")
print(f"candidate    g = tanh({a[3]:.6f})    = {g_cand:.6f}")
kept, written = f_gate * c_previous[0], i_gate * g_cand
c_new = kept + written
h_new = o_gate * math.tanh(c_new)
print(f"kept    = f * c_previous = {f_gate:.6f} * {c_previous[0]} = {kept:.6f}")
print(f"written = i * g          = {i_gate:.6f} * {g_cand:.6f} = {written:.6f}")
print(f"new cell   c = kept + written = {c_new:.6f}")
print(f"new hidden h = o * tanh(c) = {o_gate:.6f} * {math.tanh(c_new):.6f} = {h_new:.6f}")

c_fn, h_fn = sm.lstm_update(c_previous, np.array([f_gate]), np.array([i_gate]), np.array([o_gate]), np.array([g_cand]))
print(f"sm.lstm_update gives cell {c_fn[0]:.6f}, hidden {h_fn[0]:.6f}")
print("\nthe chapter's own demo:")
sm.lstm_demo()

# %% [markdown]
# **What to notice.** The new cell happens to equal the old one, but it is not the same memory: part of the old value was removed (`kept` is less than the old cell) and a new contribution was written. The hidden state is smaller than the cell: the output gate shows only part of `tanh(c)`. The decisive difference from the plain RNN is the **plus sign** in `c = f * c_previous + i * g`: the old cell reaches the new cell through one multiplication by `f`, with no weight matrix and no tanh in the way. If `f` is close to one, memory (and the gradient travelling back along the cell) survives.

# %% [markdown]
# ## Step 8: how long does a cell keep a value?
#
# Write nothing new (`i = 0`) and apply the same forget gate for many steps, using `sm.lstm_update`. Each step multiplies the cell by `f`. Next to it, for comparison, one coordinate of the plain RNN of Step 3 with no input: `h = tanh(0.5 * h)`.
#
# **Say it aloud:** `0.8 * f**20` is "zero point eight times f to the power twenty": the cell after twenty steps of keeping a fraction f.
#
# **Predict first:** after 20 steps, how much of 0.8 is left with `f = 0.5`? With `f = 0.99`?

# %%
forget_values = [0.5, 0.9, 0.99, 1.0]   # <- edit me (forget gates to compare)
n_keep = 20                             # <- edit me (steps with no writing)

zero, one = np.array([0.0]), np.array([1.0])
fig, ax = plt.subplots(figsize=(6, 3.3))
for f_val in forget_values:
    c = np.array([0.8])
    trace = [c[0]]
    for _ in range(n_keep):
        c, _hidden = sm.lstm_update(c, np.array([f_val]), zero, one, zero)     # i = 0: write nothing
        trace.append(c[0])
    print(f"LSTM cell, f = {f_val:<4}: after {n_keep} steps {trace[-1]:.9f}   (formula 0.8 * f**{n_keep} = {0.8 * f_val ** n_keep:.9f})")
    ax.plot(trace, "o-", ms=3, label=f"LSTM cell, f = {f_val}")
h_plain = 0.8
plain = [h_plain]
for _ in range(n_keep):
    h_plain = math.tanh(0.5 * h_plain)
    plain.append(h_plain)
print(f"plain RNN coordinate h = tanh(0.5*h): after {n_keep} steps {plain[-1]:.9f}")
ax.plot(plain, "k--", label="plain RNN, weight 0.5")
ax.set_xlabel("steps without new input"); ax.set_ylabel("stored value"); ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The first, third and fourth lines reproduce the chapter's "no-write retention" lines. An LSTM does not remember for ever by magic: with a half-open forget gate it forgets as fast as the plain RNN. What it adds is a **learnable** retention: the network can set `f` close to one for a coordinate it needs to keep, and then the value (and the gradient) survives many steps. The gate values zero and one are ideal limits; a real sigmoid only gets close to them.

# %% [markdown]
# ## Step 9 (§5.7): the encoder–decoder bottleneck, measured
#
# For translation, the 2014 **sequence-to-sequence** design used two RNNs. The **encoder** reads the source sentence; its **final** hidden state is handed to the **decoder**, which writes the translation. Whatever the sentence length, the decoder receives **one vector of `H` numbers**. That is the **bottleneck**.
#
# We can measure what such a vector still knows. Take a fixed random RNN encoder (built from `sm.rnn_step`; it is not trained), feed it many random sequences of `n` tokens from a vocabulary of four (as one-hot vectors), and then fit the best **linear read-out** (least squares) that tries to recover the token at each position from the final state alone. We report the read-out's accuracy on fresh sequences. Chance is one in four.
#
# This is a faithful miniature and not a trained translation system: a trained encoder would use its state better. But the limit it shows is the real one: a fixed number of state coordinates has to be shared among all positions.
#
# **Say it aloud:** "can I tell which token was at position j by looking only at the final state?"
#
# **Predict first:** which position is easiest to recover from the final state: the first token or the last? What happens to the first token's accuracy as the sentence gets longer?

# %%
H_enc = 8                               # <- edit me (size of the one vector handed to the decoder)
vocab = 4                               # <- edit me (number of different tokens)
sentence_lengths = [2, 4, 8, 16]        # <- edit me
n_fit, n_test = 1500, 500

rng = np.random.default_rng(1)
Wx_enc = rng.standard_normal((H_enc, vocab))
Wh_enc = rng.standard_normal((H_enc, H_enc)) * (0.9 / math.sqrt(H_enc))
b_enc = np.zeros(H_enc)
eye = np.eye(vocab)


def encode(token_ids):
    """Run the encoder over one sequence; return every state (one per token)."""
    h_state, all_states = np.zeros(H_enc), []
    for tok in token_ids:
        h_state = sm.rnn_step(eye[tok], h_state, Wx_enc, Wh_enc, b_enc)[1]
        all_states.append(h_state)
    return np.array(all_states)                      # (n, H_enc)


def readout_accuracy(features_fit, labels_fit, features_test, labels_test):
    """Least-squares linear read-out from features (plus a constant) to one-hot labels; accuracy on the test rows."""
    A_fit = np.hstack([features_fit, np.ones((len(features_fit), 1))])
    A_test = np.hstack([features_test, np.ones((len(features_test), 1))])
    coef, *_ = np.linalg.lstsq(A_fit, eye[labels_fit], rcond=None)
    return float(((A_test @ coef).argmax(1) == labels_test).mean())


print(f"chance accuracy = 1/{vocab} = {1 / vocab:.2f};   decoder receives {H_enc} numbers whatever the length")
bottleneck_first, all_states_first = [], []
for n in sentence_lengths:
    seqs = rng.integers(0, vocab, size=(n_fit + n_test, n))
    states_all = np.array([encode(s) for s in seqs])             # (sequences, n, H_enc)
    final = states_all[:, -1, :]                                 # the bottleneck: only the last state
    acc_by_pos = [readout_accuracy(final[:n_fit], seqs[:n_fit, j], final[n_fit:], seqs[n_fit:, j]) for j in range(n)]
    own_state = readout_accuracy(states_all[:n_fit, 0, :], seqs[:n_fit, 0], states_all[n_fit:, 0, :], seqs[n_fit:, 0])
    bottleneck_first.append(acc_by_pos[0]); all_states_first.append(own_state)
    shown = ", ".join(f"{v:.2f}" for v in acc_by_pos[:4]) + (", ..., " + ", ".join(f"{v:.2f}" for v in acc_by_pos[-2:]) if n > 4 else "")
    print(f"length {n:>2}: accuracy by position from the FINAL state: [{shown}]   mean {np.mean(acc_by_pos):.2f}")
    print(f"           first token from the final state: {acc_by_pos[0]:.2f}    first token from its OWN state h_1: {own_state:.2f}")

fig, ax = plt.subplots(figsize=(5.8, 3.3))
ax.plot(sentence_lengths, bottleneck_first, "o-", label="from the final state only (bottleneck)")
ax.plot(sentence_lengths, all_states_first, "s-", label="from its own state h_1 (all states kept)")
ax.axhline(1 / vocab, color="gray", ls=":", label="chance")
ax.set_xscale("log", base=2); ax.set_xlabel("sentence length n"); ax.set_ylabel("accuracy recovering the FIRST token")
ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** From the final state, the **last** token is recovered almost perfectly and earlier tokens progressively worse; the first token of a long sentence is recovered at close to chance. The information did exist: read from its *own* state `h_1`, the first token is recovered perfectly at every length. It was lost by insisting on one final vector. Two limits act together: the fading of Step 4, and plain counting (a short sentence fits in the state; a long one cannot, however good the encoder). Increase `H_enc` and re-run to see how much a bigger vector postpones the collapse, and at which length it returns.

# %% [markdown]
# ## Step 10 (§5.8): attention, one step by hand
#
# The fix (Bahdanau, Cho and Bengio, 2014): **keep every encoder state**, and let the decoder build a fresh summary at each output step by choosing which states to look at. One attention step has three parts.
#
# 1. **Score** each encoder state against the decoder's current state (the **query**). Here the score is a **dot product**: multiply matching coordinates and add. A larger score means "more relevant now".
# 2. **Softmax** the scores into **weights** that are positive and add to one.
# 3. **Context** = the weighted average of the encoder states.
#
# The encoder states are the three states `h_1, h_2, h_3` of the RNN in Step 3, so every number can be traced back.
#
# **Say it aloud:** `weights = softmax(states @ query)` is "the attention weights are the softmax of each state's dot product with the query". `context = weights @ states` is "the context is the weighted average of the states".
#
# **Predict first:** the query below points in exactly the same direction as `h_2`. Which state gets the largest weight? (Careful: a dot product grows with the *length* of a vector as well as with how well it is aligned.)

# %%
encoder_states = np.array(states[1:])   # (3, 2): h_1, h_2, h_3 from Step 3
query = 4.0 * encoder_states[1]         # <- edit me (the decoder's state; here 4 times h_2)

print(f"encoder states (one row per source position):\n{encoder_states}")
print(f"query = {query}")
for j, h_j in enumerate(encoder_states, 1):
    cosine = float(h_j @ query / (np.linalg.norm(h_j) * np.linalg.norm(query)))
    print(f"h_{j}: length {np.linalg.norm(h_j):.6f}   cosine of the angle to the query {cosine:.6f}")
scores = []
for j, h_j in enumerate(encoder_states, 1):
    s_j = float(h_j @ query)
    scores.append(s_j)
    print(f"score {j} = h_{j} . query = ({h_j[0]:.6f})*({query[0]:.6f}) + ({h_j[1]:.6f})*({query[1]:.6f}) = {s_j:.6f}")
exps = [math.exp(s_j) for s_j in scores]
weights = np.array([e / sum(exps) for e in exps])
for j, (s_j, e, w_j) in enumerate(zip(scores, exps, weights), 1):
    print(f"weight {j} = exp({s_j:.6f}) / total = {e:.6f} / {sum(exps):.6f} = {w_j:.6f}")
print(f"weights add to {weights.sum():.6f}")
context = np.zeros(2)
for j, (w_j, h_j) in enumerate(zip(weights, encoder_states), 1):
    context += w_j * h_j
    print(f"  after adding {w_j:.6f} * h_{j}: context = {context}")
print(f"context = weights @ states = {weights @ encoder_states}")
check = torch.softmax(torch.tensor(encoder_states) @ torch.tensor(query), dim=0).numpy()
print(f"max |hand weights - torch.softmax| = {np.abs(weights - check).max():.2e}")

fig, ax = plt.subplots(figsize=(4.5, 2.8))
ax.bar([f"h_{j}" for j in range(1, len(weights) + 1)], weights)
ax.set_ylabel("attention weight"); ax.set_ylim(0, 1); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the starting numbers the winner is **not** `h_2`, even though the query points exactly along `h_2` (its cosine is one). A dot product equals length times length times cosine, and `h_3` is much longer than `h_2` while still pointing nearly the same way, so its score is larger. Dot-product attention rewards long vectors as well as aligned ones; this is one reason real models compare *learned projections* of the states (keys) and not the raw states. The context is a **blend** of all three states, pulled towards the winner but not equal to it, because softmax never gives a weight of exactly zero or one. The decisive property: the context reads `h_1` (or any state) **directly**, in one step, however far back that position is. Nothing has to survive a chain of recurrent updates. In the language the Transformer uses: the decoder state is the **query**, the encoder states act as both **keys** (what is compared) and **values** (what is averaged).

# %% [markdown]
# ### Step 10b: attention removes the bottleneck
#
# Return to the experiment of Step 9 with one change: the decoder may now attend over **all** encoder states. To recover the first token it uses a query that selects the first position. To keep the demonstration honest and simple we do not train that query: we give attention the weights `(1, 0, 0, ...)` (all weight on position 1), which is the limit of a sharp softmax, and read the token from the resulting context with the same linear read-out as before.
#
# **Say it aloud:** "the context is a weighted average of all the states, so with all the weight on position one it *is* the first state".
#
# **Predict first:** does accuracy for the first token still fall with sentence length?

# %%
for n in sentence_lengths:
    seqs = rng.integers(0, vocab, size=(n_fit + n_test, n))
    states_all = np.array([encode(s) for s in seqs])
    attn = np.zeros(n); attn[0] = 1.0                           # attention weights: look at position 1
    contexts = np.einsum("j,sjh->sh", attn, states_all)          # weighted average of the states, per sequence
    final = states_all[:, -1, :]
    acc_attn = readout_accuracy(contexts[:n_fit], seqs[:n_fit, 0], contexts[n_fit:], seqs[n_fit:, 0])
    acc_final = readout_accuracy(final[:n_fit], seqs[:n_fit, 0], final[n_fit:], seqs[n_fit:, 0])
    print(f"length {n:>2}: first token from the attention context {acc_attn:.2f}   from the final state alone {acc_final:.2f}")

# %% [markdown]
# **What to notice.** With attention the first token is recovered perfectly at every length; from the final state alone it falls towards chance. The path from the first source position to the decoder is one step long instead of `n`. In 2015 attention was still an add-on to an RNN: the states it looked at were still produced one after another. The Transformer's step (§5.10 and Chapter 6) is to drop the recurrence and build the states themselves with attention.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked value and re-run. Each exercise is followed by a worked answer cell that runs. Exercises 1, 2 and 4 are the chapter's own "Practice before opening the solution" prompts.
#
# **Try it 1 (§5.4).** In Step 2, change only the probability of `<eos>` after `the cat` to 0.2. Predict the sequence probability.

# %%
changed = [0.5, 0.4, 0.2]
print(f"0.5 * 0.4 = {0.5 * 0.4:.2f}; times 0.2 = {sm.conditional_product(changed):.6f}")
print(f"ratio to the original: {sm.conditional_product(changed) / sm.conditional_product([0.5, 0.4, 0.8]):.2f} (the last factor went from 0.8 to 0.2)")

# %% [markdown]
# **Try it 2 (§5.5).** Keep the chapter's weights and `h_0 = (0, 0)`. (a) Recompute step 2 when `x_2 = (1, 0)` instead of `(0, 1)`. (b) Set `W_h` to zero: which earlier input can still affect the second state? (c) With the original weights and no inputs at all (zero vectors), what state remains?

# %%
Wx_c = np.array([[0.5, -0.5], [1.0, 0.0]]); Wh_c = np.array([[0.5, 0.0], [0.0, 0.5]]); b_c = np.zeros(2)
z1, h1 = sm.rnn_step([1.0, 0.0], np.zeros(2), Wx_c, Wh_c, b_c)
z2, h2 = sm.rnn_step([1.0, 0.0], h1, Wx_c, Wh_c, b_c)
print(f"(a) z_2 = W_h@h_1 + W_x@x_2 = {Wh_c @ h1} + {Wx_c @ np.array([1.0, 0.0])} = {z2},  h_2 = {h2}")
for first in ([1.0, 0.0], [0.0, 1.0]):
    h1z = sm.rnn_step(first, np.zeros(2), Wx_c, np.zeros((2, 2)), b_c)[1]
    h2z = sm.rnn_step([1.0, 0.0], h1z, Wx_c, np.zeros((2, 2)), b_c)[1]
    print(f"(b) W_h = 0, first input {first}: h_2 = {h2z}   (the same whatever came first: no earlier input matters)")
hz = np.zeros(2)
for _ in range(3):
    hz = sm.rnn_step([0.0, 0.0], hz, Wx_c, Wh_c, b_c)[1]
print(f"(c) zero inputs, zero bias, zero start: the state stays {hz}, because tanh(0) = {math.tanh(0.0)}")

# %% [markdown]
# **Try it 3 (Step 6).** A one-coordinate RNN without tanh has recurrent weight `w`. The gradient after travelling back `n` steps is `w**n`. Predict it for `w = 0.9` and `w = 1.1` with `n = 100`, then find how many steps it takes for `w = 0.9` to shrink the gradient below one thousandth.

# %%
for w_val in (0.9, 1.1):
    g_val = 1.0
    for _ in range(100):
        g_val *= w_val
    print(f"w = {w_val}: gradient after 100 steps = {g_val:.8g}   (w**100 = {w_val ** 100:.8g})")
n_needed = math.ceil(math.log(1e-3) / math.log(0.9))
print(f"0.9**n < 0.001 first at n = {n_needed}: 0.9**{n_needed - 1} = {0.9 ** (n_needed - 1):.6f}, 0.9**{n_needed} = {0.9 ** n_needed:.6f}")

# %% [markdown]
# **Try it 4 (§5.6).** Start from the worked cell of Step 7 (`f = 0.75`, `i = 0.5`, `o = 0.8`, old cell 0.8). (a) Replace only the candidate by `-0.4`: predict the kept term, the written term, the new cell and the hidden state. (b) Keep that new cell but close the output gate (`o = 0`): what can a later step still use? (c) All weights, biases, inputs and initial states zero: compute every gate, the candidate and both new states.

# %%
f_w, i_w, o_w = np.array([0.75]), np.array([0.5]), np.array([0.8])
c_a, h_a = sm.lstm_update(np.array([0.8]), f_w, i_w, o_w, np.array([-0.4]))
print(f"(a) kept = 0.75*0.8 = {0.75 * 0.8:.2f}, written = 0.5*(-0.4) = {0.5 * -0.4:.2f}, cell = {c_a[0]:.6f}, hidden = 0.8*tanh({c_a[0]:.2f}) = {h_a[0]:.6f}")
c_b, h_b = sm.lstm_update(np.array([0.8]), f_w, i_w, np.array([0.0]), np.array([-0.4]))
print(f"(b) output gate closed: hidden = {h_b[0]:.6f} but the cell is still {c_b[0]:.6f}: the memory is hidden, not erased")
gate0 = 1 / (1 + math.exp(-0.0)); cand0 = math.tanh(0.0)
c_c, h_c = sm.lstm_update(np.array([0.0]), np.array([gate0]), np.array([gate0]), np.array([gate0]), np.array([cand0]))
print(f"(c) every gate = sigmoid(0) = {gate0}, candidate = tanh(0) = {cand0}, new cell = {c_c[0]}, new hidden = {h_c[0]}")

# %% [markdown]
# **Try it 5 (Step 10).** (a) Set the query to all zeros: predict the weights and the context. (b) Multiply the original query by 10, then by 100: predict what happens to the largest weight and to the context.

# %%
def attend(states_, query_):
    sc = states_ @ query_
    w_ = np.exp(sc - sc.max()); w_ = w_ / w_.sum()
    return w_, w_ @ states_


w_zero, ctx_zero = attend(encoder_states, np.zeros(2))
print(f"(a) zero query: every score is 0, weights {w_zero}, context = plain average of the states = {ctx_zero} (mean: {encoder_states.mean(0)})")
for factor in (1, 10, 100):
    w_f, ctx_f = attend(encoder_states, factor * 4.0 * encoder_states[1])
    winner = int(w_f.argmax())
    print(f"(b) query x {factor:>3}: weights {w_f}, largest {w_f.max():.6f} (on h_{winner + 1}), "
          f"distance of the context from h_{winner + 1} = {np.linalg.norm(ctx_f - encoder_states[winner]):.6f}")
print("A longer query makes the softmax sharper: the weights move towards 'all on one state' and the context towards that state.")
