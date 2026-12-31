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
# # Notebook NN 4B: Post-training and RLHF, with every number editable
#
# Companion to [NN 4B: Post-training and RLHF, one idea at a time](../tutorial/00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md).
# The functions come from the lesson's script `code/nn/posttrain_steps.py` (imported here as `ps`). Nothing is
# copied: each cell computes a quantity by hand in plain Python, then calls the lesson's function for the same
# quantity and prints both, so you can see they agree.
#
# **RLHF** means *reinforcement learning from human feedback*: people compare pairs of answers, a **reward model**
# learns to score answers the way the people chose, and the language model (the **policy**) is then pushed towards
# answers the reward model scores highly, while a penalty keeps it close to where it started.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the chat template's messages, and which tokens the loss mask keeps
# - the two scores of a Bradley–Terry pair: the probability and the loss, with the curve plotted
# - the preference pairs that train the two-weight reward model
# - the policy's logits and the rewards of a three-answer bandit: expected reward, and the policy gradient by hand,
#   by finite differences and by PyTorch's autograd
# - the baseline value: the variance of the gradient estimate with and without it, on the base and the shifted rewards
# - `beta` of the KL penalty, against the closed-form optimum
# - `epsilon` of PPO's clip, plotted
# - the number of updates of the sampled RLHF loop: reward-model score against the probability of the truly correct
#   answer, plotted
# - `beta` of DPO
#
# **Run time:** a few seconds on a laptop CPU. No network, no GPU, nothing written to disk.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. Those remarks describe the default values; when you edit a value, the printed numbers are
# the truth.

# %% [markdown]
# ## 0. Setup: import the lesson's code
#
# We add `code/nn` to `sys.path` (the folders Python searches on `import`) and import the lesson's script as `ps`.
# Importing it writes nothing and trains nothing; it only defines functions.
#
# **Say it aloud:** "`ps.sigmoid(x)` is one over one plus e to the minus x: it squeezes any number into the range
# zero to one."
#
# **Predict first:** what is `sigmoid(0)`?

# %%
import math
import os
import random
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "nn"))

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import posttrain_steps as ps

# %matplotlib inline
print("lesson script:", os.path.relpath(ps.__file__, CODE.parent))
print("units of the lesson:", ", ".join(ps.UNITS))
for value in [-4, 0, 4]:
    print(f"sigmoid({value:+d}) = 1 / (1 + e^{-value:+d}) = {ps.sigmoid(value):.4f}")

# %% [markdown]
# **What to notice.** `sigmoid(0)` is exactly one half, large positive inputs approach 1 and large negative inputs
# approach 0. Almost every formula in this notebook is a sigmoid or a softmax of a difference of scores.

# %% [markdown]
# ## 1. The chat format: roles, special tokens, a template
#
# A pre-trained model only continues text. To make it answer, the conversation is written as **one string** with
# marker tokens: `<|user|>` before what the person typed, `<|assistant|>` before the answer, `<|end|>` after it. The
# rule that builds that string is the **chat template**. In this lesson a token is one character, and each marker
# is one token. `ps.chat_tokens(prompt, answer)` applies the template.
#
# **Say it aloud:** "The template turns a list of messages into one sequence: user marker, the question, assistant
# marker, the answer, end marker."
#
# **Predict first:** for the question `sort 5 7 9 0` and the answer `0 5 7 9`, how many tokens is the whole
# sequence? (Count the spaces, and count each marker as one.)

# %%
MESSAGES = [
    {"role": "user", "content": "sort 5 7 9 0"},               # <- edit me
    {"role": "assistant", "content": "0 5 7 9"},               # <- edit me
]

marker = {"user": ps.SPECIAL_USER, "assistant": ps.SPECIAL_ASSISTANT}
text, tokens = "", []
for message in MESSAGES:                                       # by hand: marker, then one token per character
    text += marker[message["role"]] + message["content"]
    tokens.append(marker[message["role"]])
    tokens.extend(message["content"])
text += ps.SPECIAL_END
tokens.append(ps.SPECIAL_END)

prompt, answer = MESSAGES[0]["content"], MESSAGES[1]["content"]
print("text  :", text)
print("tokens:", tokens)
print("number of tokens:", len(tokens), "=", 1, "+", len(prompt), "+", 1, "+", len(answer), "+", 1)
print("ps.chat_tokens agrees?", ps.chat_tokens(prompt, answer) == tokens)
print("\nat answer time the model is given only:", "".join(ps.chat_tokens(prompt)))
print("and it writes one token at a time until it writes", ps.SPECIAL_END)

# %% [markdown]
# **What to notice.** There is no separate "question input" and "answer output" in the model: there is one sequence,
# and the markers are the only thing that tells the model where the answer starts and where to stop. At answer time
# the sequence ends with `<|assistant|>`, and the model does what it always does: continues the text.

# %% [markdown]
# ## 2. The loss mask: which tokens are graded
#
# **Supervised fine-tuning** (SFT) trains on such sequences with the same next-token loss as pre-training, with one
# change: only the assistant's tokens are graded. The **loss mask** has a 1 for each token that counts (the answer
# and `<|end|>`) and a 0 for the others. `ps.loss_mask(tokens)` builds it. The loss is the mean of `-ln p` over the
# targets whose mask is 1, where `p` is the probability the model gave to the true token.
#
# The second half of the cell uses the lesson's seven-token example and a made-up probability for each target, so
# the masked average can be done by hand. `KEEP` chooses the rule.
#
# **Say it aloud:** "The masked loss is the sum of mask times minus log p, divided by the sum of the mask."
#
# **Predict first:** the model below is bad at predicting the user's question (how could it know?) and better at
# the answer. Is the loss over all targets larger or smaller than the loss over the answer targets only?

# %%
KEEP = "answer"                                                # <- edit me: "answer", "answer without end" or "everything"
SMALL_PROMPT, SMALL_ANSWER = "21", "12"                        # <- edit me (then P_CORRECT needs one entry per target)
P_CORRECT = [0.10, 0.25, 0.50, 0.50, 0.25, 0.80]               # <- edit me: probability given to each true next token

mask = ps.loss_mask(tokens)
print("the chat of section 1:")
print("  mask:", mask)
print(" ", sum(mask), "of", len(tokens), "tokens carry loss")
first_shown = max(0, tokens.index(ps.SPECIAL_ASSISTANT) - 2)
for position in range(first_shown, len(tokens) - 1):
    print(f"  position {position:>2}: sees {tokens[position]!r:15} must predict {tokens[position + 1]!r:15}"
          f" counted: {mask[position + 1]}")

small = ps.chat_tokens(SMALL_PROMPT, SMALL_ANSWER)
small_mask = ps.loss_mask(small)
if KEEP == "everything":
    small_mask = [0] + [1] * (len(small) - 1)                  # every target counts (the first token is never a target)
elif KEEP == "answer without end":
    small_mask = [m if token != ps.SPECIAL_END else 0 for m, token in zip(small_mask, small)]
target_mask = small_mask[1:]                                   # target at position t is token t + 1

print(f"\nthe small example {small}, rule {KEEP!r}:")
total, count = 0.0, 0
for position in range(len(small) - 1):
    loss = -math.log(P_CORRECT[position])
    total += loss * target_mask[position]
    count += target_mask[position]
    print(f"  predict {small[position + 1]!r:15} p = {P_CORRECT[position]:.2f}  -ln p = {loss:.4f}"
          f"  counted = {target_mask[position]}")
print(f"masked loss by hand: {total:.4f} / {count} = {total / count:.4f}")
print(f"ps.masked_mean_loss: {ps.masked_mean_loss(P_CORRECT, target_mask):.4f}")
print(f"loss over all {len(P_CORRECT)} targets (no mask): {ps.masked_mean_loss(P_CORRECT, [1] * len(P_CORRECT)):.4f}")

vocab = sorted(set(small))                                     # PyTorch's way: targets of -100 are ignored
logits = torch.tensor([[math.log(p) if token == small[t + 1] else math.log((1 - p) / (len(vocab) - 1))
                        for token in vocab] for t, p in enumerate(P_CORRECT)])
targets = torch.tensor([vocab.index(small[t + 1]) if target_mask[t] else -100 for t in range(len(P_CORRECT))])
print("targets with -100 where the mask is 0:", targets.tolist())
print(f"PyTorch F.cross_entropy(ignore_index=-100): {F.cross_entropy(logits, targets).item():.4f}")

# %% [markdown]
# **What to notice.** The mask is 0 up to and including `<|assistant|>` and 1 afterwards; the position that *sees*
# `<|assistant|>` is the first one whose prediction counts. Grading the user's tokens would spend the model's
# effort on guessing questions, which nobody wants and which mostly cannot be done, so the unmasked loss is larger
# and noisier. `<|end|>` is graded on purpose: a model never trained to predict it never stops. In PyTorch the mask
# is written into the targets as `-100`, the value `cross_entropy` ignores.

# %% [markdown]
# ## 3. A preference between two answers: the Bradley–Terry model
#
# People find it hard to give an answer a mark out of 10 and easy to say which of two answers is better. The
# **Bradley–Terry** model turns scores into such a choice. Give the winner a score `r_w` and the loser `r_l`. Each
# answer's *strength* is `e^score`, and the probability that the first is preferred is its share of the strength:
# `e^{r_w} / (e^{r_w} + e^{r_l})`. Dividing top and bottom by `e^{r_w}` gives `sigmoid(r_w − r_l)`. The **loss**
# for one observed preference is `−ln` of that probability.
#
# **Say it aloud:** "The probability that w beats l is sigmoid of r w minus r l. The loss is minus log of it."
#
# **Predict first:** if you add 10 to both scores, does the probability change? What are the probability and the
# loss when the two scores are equal?

# %%
R_W, R_L = 1.3, -0.4                                           # <- edit me: score of the chosen and of the rejected answer

strength_w, strength_l = math.exp(R_W), math.exp(R_L)
delta = R_W - R_L
p_bt = strength_w / (strength_w + strength_l)
print(f"strengths: e^{R_W} = {strength_w:.4f} and e^{R_L} = {strength_l:.4f}")
print(f"P(chosen beats rejected) as a share of strength = {p_bt:.4f}")
print(f"delta = r_w - r_l = {delta:.4f};  sigmoid(delta) = {ps.sigmoid(delta):.4f};"
      f"  ps.bt_probability = {ps.bt_probability(R_W, R_L):.4f}")
print(f"after adding 10 to both scores: {ps.bt_probability(R_W + 10, R_L + 10):.4f}")
print(f"loss = -ln P = {-math.log(p_bt):.4f};  ps.bt_loss = {ps.bt_loss(R_W, R_L):.4f}")
grad_w, grad_l = ps.bt_gradients(R_W, R_L)
print(f"gradients: dloss/dr_w = -(1 - P) = {grad_w:+.4f},  dloss/dr_l = +(1 - P) = {grad_l:+.4f}")
print(f"the same pair with the scores swapped (the model disagrees with the human): P = {ps.bt_probability(R_L, R_W):.4f},"
      f" loss = {ps.bt_loss(R_L, R_W):.4f}")

deltas = [d / 10 for d in range(-60, 61)]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].plot(deltas, [ps.sigmoid(d) for d in deltas])
axes[0].plot([delta], [ps.sigmoid(delta)], "o", color="tab:red", label=f"your pair: P = {ps.sigmoid(delta):.3f}")
axes[0].axhline(0.5, color="gray", linestyle=":")
axes[0].set_xlabel("delta = r_w - r_l"); axes[0].set_ylabel("P(the human's choice)"); axes[0].legend()
axes[0].set_title("Bradley-Terry probability")
axes[1].plot(deltas, [-math.log(ps.sigmoid(d)) for d in deltas])
axes[1].plot([delta], [-math.log(ps.sigmoid(delta))], "o", color="tab:red",
             label=f"your pair: loss = {-math.log(ps.sigmoid(delta)):.3f}")
axes[1].axhline(math.log(2), color="gray", linestyle=":", label=f"ln 2 = {math.log(2):.3f} (no opinion)")
axes[1].set_xlabel("delta = r_w - r_l"); axes[1].set_ylabel("loss = -ln P"); axes[1].legend()
axes[1].set_title("Loss for one preference pair")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Only the **difference** of the scores matters, so adding a constant to both changes nothing;
# a reward model's scores have no meaningful zero. Equal scores give probability one half and loss `ln 2`. On the
# right of the loss plot (the model agrees with the human) the loss flattens towards 0; on the left (the model
# disagrees) it grows almost in a straight line. The gradient has size `1 − P`: a pair the model already orders
# confidently barely moves the scores, a pair it orders wrongly pushes hard.

# %% [markdown]
# ## 4. A reward model with two weights, trained on preference pairs
#
# The lesson's task is sorting digits. Its reward model describes an answer by two **features**: how many
# neighbouring pairs of digits are in order, and how many are out of order. The score is
# `w_in × in_order + w_out × out_of_order`: two weights. Training uses the pair loss of section 3 on every
# preference pair and gradient descent.
#
# The pairs come from a **lazy rater**: a person who only checks that the digits ascend and prefers the answer with
# fewer out-of-order pairs. `ps.lazy_rater_pairs(seed, n)` makes them; you can add your own pairs.
#
# **Say it aloud:** "The reward model's score is weights dot features. Training raises the chosen answer's score
# and lowers the rejected one's, by one minus P."
#
# **Predict first:** after training, what sign will each weight have? The rater never compared answers of different
# lengths. What score will the trained model give to `1 1 1 1 1 1 1 1`, compared with the correct `1 2 3`?

# %%
RATER_SEED = 0                                                 # <- edit me
N_TRAIN = 150                                                  # <- edit me: how many of the rater's pairs to train on (1..200)
EXTRA_PAIRS = []                                               # <- edit me: your own (chosen, rejected), e.g. [("1 2 3", "1 1 1 1 1 1 1 1")] * 50
RM_STEPS = 201                                                 # <- edit me: gradient steps
ANSWERS = ["1 2 3", "1 1 1", "3 1 2", "3 2 1", "1 1 1 1 1 1 1 1"]   # <- edit me: answers to score afterwards

all_pairs = ps.lazy_rater_pairs(RATER_SEED, 200)
train_pairs = all_pairs[:N_TRAIN] + list(EXTRA_PAIRS)
held_out = all_pairs[N_TRAIN:]
print("features [in order, out of order]:")
for example in ["1 2 3", "3 1 2", "3 2 1"]:
    print(f"  {example!r}: {ps.features(example)}")
print("first pair (chosen, rejected):", train_pairs[0],
      " features", ps.features(train_pairs[0][0]), "vs", ps.features(train_pairs[0][1]))
print("training pairs:", len(train_pairs), " held-out pairs:", len(held_out))

# one gradient step by hand from weights [0, 0]: every delta is 0, so every P is 1/2 and every push is 1/2
grad = [0.0, 0.0]
for chosen, rejected in train_pairs:
    xc, xr = ps.features(chosen), ps.features(rejected)
    for k in range(2):
        grad[k] -= 0.5 * (xc[k] - xr[k]) / len(train_pairs)
step_1_by_hand = [0.0 - 0.5 * grad[0], 0.0 - 0.5 * grad[1]]    # learning rate 0.5
print(f"\ngradient at the start: [{grad[0]:+.4f}, {grad[1]:+.4f}]")
print(f"weights after 1 step by hand   : [{step_1_by_hand[0]:+.4f}, {step_1_by_hand[1]:+.4f}]")
w1, _ = ps.train_reward_model(train_pairs, steps=1)
print(f"ps.train_reward_model, 1 step : [{w1[0]:+.4f}, {w1[1]:+.4f}]")

weights, losses = ps.train_reward_model(train_pairs, steps=RM_STEPS)
print(f"\nloss before step 0: {losses[0]:.4f} (= ln 2 = {math.log(2):.4f});  before the last step: {losses[-1]:.4f}")
print(f"weights after {RM_STEPS} updates: [{weights[0]:+.4f}, {weights[1]:+.4f}]")
if held_out:
    agree = sum(ps.reward_score(weights, c) > ps.reward_score(weights, r) for c, r in held_out)
    print(f"held-out pairs ordered like the rater: {agree} of {len(held_out)}")
print()
for candidate in ANSWERS:
    print(f"  score of {candidate!r:18} = {weights[0]:+.4f} x {ps.features(candidate)[0]}"
          f" + {weights[1]:+.4f} x {ps.features(candidate)[1]} = {ps.reward_score(weights, candidate):+.4f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(losses)
ax.axhline(math.log(2), color="gray", linestyle=":", label="ln 2 (no opinion)")
ax.set_xlabel("gradient step"); ax.set_ylabel("mean pair loss"); ax.set_yscale("log")
ax.set_title("Reward model: Bradley-Terry loss on the training pairs"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The loss starts at `ln 2` (all scores equal, section 3) and falls; the weight on "in order"
# becomes positive and the weight on "out of order" negative. The reward model orders the held-out pairs like the
# rater, so by the usual test it is a good model. Now read the scores: the correct `1 2 3` and the wrong `1 1 1`
# get the **same** score, because the rater could not tell them apart, and the long run of ones scores far higher
# than the correct answer, because it simply has more in-order pairs. The reward model learned what the rater
# rewarded, not what we meant. Keep this in mind for section 9. (Add your own pairs in `EXTRA_PAIRS` that prefer
# `1 2 3` to the long answer and see whether two weights can express that.)

# %% [markdown]
# ## 5. Policy, reward, expected reward, and the policy gradient
#
# Shrink the language model to a **bandit**: a situation with a fixed list of possible answers, here three. The
# **policy** is the probability of giving each answer, `p = softmax(z)`, where the logits `z` are the things we can
# train. Each answer has a **reward**. The **expected reward** `J` is the average reward we would get in the long
# run: `J = sum of p_j × R_j`.
#
# The **policy gradient** says how `J` changes when a logit changes: `dJ/dz_j = p_j × (R_j − J)`. The cell computes
# it four ways: the formula by hand, a finite difference (nudge one logit, see how `J` moves), PyTorch's autograd,
# and an average over sampled answers of `R × (onehot − p)`, which is what real training uses.
#
# **Say it aloud:** "The gradient for answer j is its probability times how much better than average its reward is."
#
# **Predict first:** which logits have a positive gradient? What do the three gradients sum to?

# %%
POLICY_LOGITS = [math.log(0.5), math.log(0.3), math.log(0.2)]  # <- edit me: any three numbers (these give p = 0.5, 0.3, 0.2)
REWARDS = [2.0, 0.0, -1.0]                                     # <- edit me: reward of answers a, b, c
N_SAMPLES = 100_000                                            # <- edit me: sampled answers for the last estimate

p = ps.softmax(POLICY_LOGITS)
names = "abc"
J = 0.0
for j in range(3):
    print(f"answer {names[j]}: probability {p[j]:.4f} x reward {REWARDS[j]:+.1f} = {p[j] * REWARDS[j]:+.4f}")
    J += p[j] * REWARDS[j]
print(f"expected reward J = {J:.4f}   (ps.expected_reward: {ps.expected_reward(p, REWARDS):.4f})\n")

by_hand = []
for j in range(3):
    by_hand.append(p[j] * (REWARDS[j] - J))
    print(f"dJ/dz_{names[j]} = p x (R - J) = {p[j]:.4f} x ({REWARDS[j]:+.1f} - {J:.4f}) = {by_hand[j]:+.4f}")

z = torch.tensor(POLICY_LOGITS, dtype=torch.float64, requires_grad=True)
(torch.softmax(z, dim=0) * torch.tensor(REWARDS, dtype=torch.float64)).sum().backward()

fmt = lambda values: "[" + ", ".join(f"{v + 0.0:+.4f}" for v in values) + "]"
print("\nformula, by hand        :", fmt(by_hand))
print("ps.policy_gradient_exact:", fmt(ps.policy_gradient_exact(p, REWARDS)))
print("finite difference       :", fmt(ps.finite_difference_gradient(POLICY_LOGITS, REWARDS)))
print("PyTorch autograd        :", fmt(z.grad.tolist()))
print(f"average of {N_SAMPLES} samples:", fmt(ps.sampled_policy_gradient(p, REWARDS, N_SAMPLES, seed=0)))
print("average of 10 samples   :", fmt(ps.sampled_policy_gradient(p, REWARDS, 10, seed=0)))
print(f"sum of the gradients    : {sum(by_hand):+.6f}")

# %% [markdown]
# **What to notice.** Four routes, one gradient. An answer's logit goes up exactly when its reward is above the
# current average `J`, and its push is scaled by how often the policy gives that answer. The gradients sum to zero:
# probability can only be moved between answers, not created. The estimate from sampled answers is right on
# average, but with few samples it is far off. That scatter is the **variance**, the subject of the next section.

# %% [markdown]
# ## 6. Baselines: the same gradient on average, with less scatter
#
# A single sampled answer `i` gives the gradient estimate `(R_i − b) × (onehot_i − p)`. The number `b` is the
# **baseline**. Subtracting it does not change the *average* of the estimate, whatever `b` is, because the average
# of `onehot − p` is zero. It does change the **variance** (how far single estimates scatter around the average).
# `ps.gradient_moments(p, rewards, b)` computes the exact mean and the exact variance (summed over the three
# logits, called the *spread* in the lesson).
#
# The cell does it on the base rewards and on the same rewards with a constant `SHIFT` added to all of them.
# Shifting every reward changes nothing about which answer is best.
#
# **Say it aloud:** "A baseline is a number subtracted from every reward. It leaves the expected gradient alone and
# changes only the noise."
#
# **Predict first:** with all rewards shifted up by 10 and no baseline, does the variance grow, shrink or stay?
# With the baseline set to the mean reward, does the shift matter?

# %%
BASELINE = 0.3                                                 # <- edit me: your own constant baseline
SHIFT = 10.0                                                   # <- edit me: added to every reward in the second table

results = {}
for label, rewards in [("base rewards", REWARDS), (f"rewards + {SHIFT}", [r + SHIFT for r in REWARDS])]:
    mean_reward = ps.expected_reward(p, rewards)
    best = ps.best_constant_baseline(p, rewards)
    print(f"{label}: {rewards}   mean reward J = {mean_reward:.4f}")
    rows = [("no baseline", 0.0), ("your BASELINE", BASELINE), ("mean reward J", mean_reward), ("best constant", best)]
    for name, b in rows:
        mean, spread = ps.gradient_moments(p, rewards, b)
        results[(label, name)] = spread
        print(f"  {name:14} b = {b:8.4f}   mean gradient {fmt(mean)}   variance {spread:.4f}")
    print()

# the variance by hand for "no baseline" on the base rewards: list the three possible one-sample estimates
print("by hand, base rewards, b = 0: the estimate when answer i is sampled is R_i x (onehot_i - p)")
estimates = [[REWARDS[i] * ((1.0 if i == j else 0.0) - p[j]) for j in range(3)] for i in range(3)]
mean_by_hand = [sum(p[i] * estimates[i][j] for i in range(3)) for j in range(3)]
variance_by_hand = sum(p[i] * (estimates[i][j] - mean_by_hand[j]) ** 2 for i in range(3) for j in range(3))
for i in range(3):
    print(f"  answer {names[i]} (probability {p[i]:.4f}): estimate {fmt(estimates[i])}")
print(f"  probability-weighted mean {fmt(mean_by_hand)};  variance {variance_by_hand:.4f}")

fig, ax = plt.subplots(figsize=(7, 3.2))
row_names = ["no baseline", "your BASELINE", "mean reward J", "best constant"]
for k, label in enumerate(["base rewards", f"rewards + {SHIFT}"]):
    ax.bar([n + 0.4 * k for n in range(4)], [results[(label, name)] for name in row_names], 0.4, label=label)
ax.set_xticks([n + 0.2 for n in range(4)]); ax.set_xticklabels(row_names)
ax.set_ylabel("variance of the one-sample gradient"); ax.set_yscale("log"); ax.legend()
ax.set_title("Same expected gradient, different noise")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The mean gradient column is identical in every row, and identical to section 5: no baseline
# biases the gradient. Without a baseline, shifting all rewards up makes the variance explode, although nothing
# about the problem changed: every sampled answer now looks "good", and the estimate is a small difference of large
# numbers. With `b` equal to the mean reward the shift cancels exactly and the variance is the same in both tables.
# On the base rewards the mean reward is not the best constant (the lesson says so too): the best constant weights
# each answer by the squared length of its log-probability gradient. In practice the mean reward, or a learned estimate of it, is used because
# it is cheap and removes the dependence on the rewards' zero point.
+# To see why the squared length appears, write `g = onehot_i - p` and `mu = E[(R-b)g]`.
+# The spread is `S(b) = E[(R-b)^2 ||g||^2] - ||mu||^2`. The mean `mu` does not depend on `b`.
+# Thus `S'(b) = -2 E[(R-b)||g||^2]`. Setting it to zero gives
+# `b = E[R ||g||^2] / E[||g||^2]`; the positive second derivative makes this the minimum.
+# If the denominator is zero, every gradient is zero and every baseline gives zero spread.

# %% [markdown]
# ## 7. The KL penalty, beta, and the closed-form optimum
#
# Maximising reward alone permits any policy supported on maximum-reward answers. RLHF
# instead maximises `E[r] − beta × KL(policy || reference)`. The **reference** is the policy before this stage
# (the SFT model). **KL divergence** measures how far the new policy has moved from it:
# `KL(p || q) = sum of p_i × ln(p_i / q_i)`, zero when the two are equal, positive otherwise. `beta` is the price
# of moving.
#
# Assume finitely many answers, finite rewards, `beta > 0`, and positive reference probabilities on the
# allowed answer set. If a reference probability is zero, exclude that answer: giving it positive policy
# probability incurs infinite KL. At `beta = 0`, any policy supported on maximum-reward answers is optimal;
# the formula below does not apply. Negative beta rewards movement, so it is not a KL penalty.
# For positive beta the unique best policy can be written down directly (a **closed form**):
# `policy_i = reference_i × e^{r_i / beta} / Z`, where `Z` is the sum of the numerators, and the best value of the
# objective is `beta × ln Z`. `ps.kl_optimum(reference, reward, beta)` returns the policy and `Z`.
#
# **Say it aloud:** "The optimum is the reference, reweighted by e to the reward over beta, then renormalised."
#
# **Predict first:** as beta grows very large, what does the optimum approach? As beta shrinks towards zero?

# %%
BETA = 1.0                                                     # <- edit me: the price of moving away from the reference
REFERENCE = [0.5, 0.3, 0.2]                                    # <- edit me: must sum to 1

numerators = [REFERENCE[i] * math.exp(REWARDS[i] / BETA) for i in range(3)]
Z = sum(numerators)
optimum = [n / Z for n in numerators]
for i in range(3):
    print(f"answer {names[i]}: reference {REFERENCE[i]} x e^({REWARDS[i]}/{BETA}) = {numerators[i]:.4f}"
          f"   / Z = {optimum[i]:.4f}")
print(f"Z = {Z:.4f}")
lesson_optimum, lesson_Z = ps.kl_optimum(REFERENCE, REWARDS, BETA)
print("ps.kl_optimum:", [round(v, 4) for v in lesson_optimum], " Z =", round(lesson_Z, 4))

kl_terms = [optimum[i] * math.log(optimum[i] / REFERENCE[i]) for i in range(3)]
print("\nKL(optimum || reference), term by term:", [round(t, 4) for t in kl_terms], "-> sum", round(sum(kl_terms), 4),
      f"  (ps.kl_divergence: {ps.kl_divergence(optimum, REFERENCE):.4f})")
value = ps.expected_reward(optimum, REWARDS) - BETA * sum(kl_terms)
print(f"objective at the optimum: E[r] {ps.expected_reward(optimum, REWARDS):.4f} - {BETA} x KL {sum(kl_terms):.4f}"
      f" = {value:.4f};   beta ln Z = {BETA * math.log(Z):.4f}")
best_answer = max(range(3), key=lambda i: REWARDS[i])
always_best = [1.0 if i == best_answer else 0.0 for i in range(3)]
print(f"objective of the reference itself       : {ps.regularized_objective(REFERENCE, REFERENCE, REWARDS, BETA):.4f}")
print(f"objective of 'always answer {names[best_answer]}'          : {ps.regularized_objective(always_best, REFERENCE, REWARDS, BETA):.4f}")

rng = random.Random(0)                                         # try to beat the closed form with 2000 random policies
best_random = -math.inf
for _ in range(2000):
    candidate = ps.softmax([rng.uniform(-6, 6) for _ in range(3)])
    best_random = max(best_random, ps.regularized_objective(candidate, REFERENCE, REWARDS, BETA))
print(f"best of 2000 random policies            : {best_random:.4f}  (beats the closed form? {best_random > value + 1e-12})")

betas = [10 ** (e / 20) for e in range(-30, 41)]               # 0.03 ... 100
sweep = [ps.kl_optimum(REFERENCE, REWARDS, b)[0] for b in betas]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
for i in range(3):
    axes[0].plot(betas, [policy[i] for policy in sweep], label=f"answer {names[i]} (reward {REWARDS[i]:+.0f})")
    axes[0].axhline(REFERENCE[i], color="gray", linestyle=":", linewidth=0.7)
axes[0].axvline(BETA, color="tab:red", linestyle="--", linewidth=0.8)
axes[0].set_xscale("log"); axes[0].set_xlabel("beta"); axes[0].set_ylabel("probability at the optimum")
axes[0].set_title("Optimal policy (dotted: the reference)"); axes[0].legend(fontsize=8)
axes[1].plot(betas, [ps.expected_reward(policy, REWARDS) for policy in sweep], label="E[r]")
axes[1].plot(betas, [ps.kl_divergence(policy, REFERENCE) for policy in sweep], label="KL from the reference")
axes[1].axvline(BETA, color="tab:red", linestyle="--", linewidth=0.8, label=f"your beta = {BETA}")
axes[1].set_xscale("log"); axes[1].set_xlabel("beta"); axes[1].set_title("What the optimum buys and what it pays")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The hand computation, the lesson's function and the identity "objective = beta ln Z" agree,
# and none of the random policies beats the closed form. A large beta makes moving expensive: the optimum stays at
# the reference (the dotted lines) and gains little reward. A small beta makes moving cheap: the optimum piles onto
# the highest-reward answer and the KL approaches its ceiling, `ln(1 / reference probability of that answer)`.
# Beta is therefore the dial for **how much to trust the reward**. If the reward is exactly what you want, a small
# beta is fine. Section 9 shows what happens when it is not.

# %% [markdown]
# ## 8. PPO's clipped objective
#
# Training improves the policy in steps, using answers sampled from the *old* policy. **PPO** (proximal policy
# optimisation) limits how far one step may go. For a sampled answer let `ratio = new probability / old
# probability`, and let the **advantage** `A` be how much better than expected the answer was (reward minus
# baseline). The plain objective is `ratio × A`. PPO uses
# `min(ratio × A, clip(ratio, 1 − epsilon, 1 + epsilon) × A)`, where `clip` forces the ratio into the range
# `[1 − epsilon, 1 + epsilon]`.
#
# **Say it aloud:** "Take the smaller of the plain objective and the objective with the ratio clipped to one plus
# or minus epsilon."
#
# **Predict first:** for a good answer (`A > 0`), what happens to the objective once the ratio passes `1 + epsilon`?
# Is there still any reason for the optimiser to raise that probability further?

# %%
EPSILON = 0.2                                                  # <- edit me: 0 <= epsilon < 1
ADVANTAGE = 1.0                                                # <- edit me: the size of the advantage (plotted as +A and -A)
OLD_P, NEW_P = 0.5, 0.65                                       # <- edit me: one answer's probability before and after

ratio_now = NEW_P / OLD_P
print(f"ratio = new / old = {NEW_P} / {OLD_P} = {ratio_now:.2f};  allowed range [{1 - EPSILON:.2f}, {1 + EPSILON:.2f}]")
print("ratio  advantage  ratio x A  clipped x A  objective  which")
for ratio, advantage in [(1.0, ADVANTAGE), (ratio_now, ADVANTAGE), (0.5, ADVANTAGE),
                         (1.0, -ADVANTAGE), (ratio_now, -ADVANTAGE), (0.5, -ADVANTAGE)]:
    plain = ratio * advantage
    clipped = max(1 - EPSILON, min(ratio, 1 + EPSILON)) * advantage          # by hand
    objective = min(plain, clipped)
    which = "same" if plain == clipped else ("clipped" if objective == clipped else "unclipped")
    assert math.isclose(objective, ps.ppo_clip_objective(ratio, advantage, EPSILON))
    print(f"{ratio:5.2f}  {advantage:+9.1f}  {plain:+9.2f}  {clipped:+11.2f}  {objective:+9.2f}  {which}")
print("(each objective was checked against ps.ppo_clip_objective)")

ratios = [r / 100 for r in range(0, 201)]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
for ax, advantage in zip(axes, [ADVANTAGE, -ADVANTAGE]):
    ax.plot(ratios, [r * advantage for r in ratios], linestyle=":", color="gray", label="ratio x A (no clip)")
    ax.plot(ratios, [ps.ppo_clip_objective(r, advantage, EPSILON) for r in ratios], label="PPO objective")
    ax.axvspan(1 - EPSILON, 1 + EPSILON, color="tab:green", alpha=0.12, label="1 - eps .. 1 + eps")
    ax.plot([ratio_now], [ps.ppo_clip_objective(ratio_now, advantage, EPSILON)], "o", color="tab:red",
            label=f"your ratio {ratio_now:.2f}")
    ax.set_xlabel("ratio = new probability / old probability")
    ax.set_title(f"advantage A = {advantage:+.1f}" + (" (a good answer)" if advantage > 0 else " (a bad answer)"))
    ax.legend(fontsize=8)
axes[0].set_ylabel("objective")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** For a good answer the objective follows `ratio × A` up to `1 + epsilon` and is then **flat**:
# a flat objective has zero slope, so the optimiser gains nothing by pushing that probability further in this step.
# For a bad answer it is flat below `1 − epsilon`: no extra credit for crushing the answer further. In the other
# direction (lowering a good answer, raising a bad one) nothing is clipped, so mistakes are fully penalised. The
# clip plays the same part as the KL penalty of section 7: it keeps the new policy near the old one, here per
# step. A smaller epsilon means smaller, safer steps.

# %% [markdown]
# ## 9. The sampled RLHF loop: reward-model score against the truth
#
# Now the pieces together, on the lesson's four-answer toy. The policy starts at the reference. Each update samples
# a batch of answers, scores them with the **reward model of section 4** (the lesson's weights), subtracts the KL
# term and a batch-mean baseline, and takes a policy-gradient step. That is `ps.rlhf_trajectory`.
#
# We track two numbers after every few updates. The **reward-model score** is what the training optimises and what
# a dashboard would show. The **probability of the truly correct answer** `1 2 3` is what we actually wanted, and
# the training never sees it.
#
# **Say it aloud:** "The score is what we measure; the truth is what we want; the training only sees the score."
#
# **Predict first:** the reward-model score will rise, since it is being optimised. What do you expect the
# probability of the correct answer to do: rise, stay, or fall?

# %%
UPDATES = 3000                                                 # <- edit me: number of policy updates (try 300, 1000, 10000)
RLHF_BETA = 2.0                                                # <- edit me: the lesson's Do block uses 2.0
SEEDS = [0, 1, 2, 3, 4]                                        # <- edit me
EVERY = 25                                                     # <- edit me: record the policy every this many updates

scores = ps.hack_scores()                                      # reward-model scores of the four answers
print("answers             :", ps.HACK_ANSWERS)
print("reference policy    :", ps.HACK_REFERENCE)
print("reward-model scores :", [round(s, 4) for s in scores])
print("truly correct (1/0) :", ps.HACK_TRUTH)

checkpoints = list(range(0, UPDATES + 1, EVERY))
runs = [ps.rlhf_trajectory(ps.HACK_REFERENCE, scores, RLHF_BETA, checkpoints, batch=8, learning_rate=0.02, seed=seed)
        for seed in SEEDS]
mean_score = [sum(ps.expected_reward(run[c], scores) for run in runs) / len(runs) for c in range(len(checkpoints))]
mean_truth = [sum(run[c][0] for run in runs) / len(runs) for c in range(len(checkpoints))]
mean_kl = [sum(ps.kl_divergence(run[c], ps.HACK_REFERENCE) for run in runs) / len(runs) for c in range(len(checkpoints))]

print(f"\nbeta {RLHF_BETA}, seeds {SEEDS}; means over the seeds")
print("updates  RM score  KL      P(correct): mean  min     max")
for c, count in enumerate(checkpoints):
    if count in ps.EXPERIMENT_UPDATES or count == checkpoints[-1]:
        truths = [run[c][0] for run in runs]
        print(f"{count:7d}  {mean_score[c]:7.4f}  {mean_kl[c]:.4f}  {mean_truth[c]:.4f}            "
              f"{min(truths):.4f}  {max(truths):.4f}")
closed, _ = ps.kl_optimum(ps.HACK_REFERENCE, scores, RLHF_BETA)
print(f"closed-form optimum at beta {RLHF_BETA}: RM score {ps.expected_reward(closed, scores):.4f},"
      f" KL {ps.kl_divergence(closed, ps.HACK_REFERENCE):.4f}, P(correct) {closed[0]:.4f}")
peak = max(range(len(checkpoints)), key=lambda c: mean_truth[c])
print(f"P(correct) was highest after {checkpoints[peak]} updates: {mean_truth[peak]:.4f};"
      f" after {checkpoints[-1]} updates it is {mean_truth[-1]:.4f}")
print("final policy of the first seed:", {a: round(q, 4) for a, q in zip(ps.HACK_ANSWERS, runs[0][-1])})

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(checkpoints, mean_score, color="tab:blue", label="reward-model score (optimised)")
ax.set_xlabel("policy updates"); ax.set_ylabel("mean reward-model score", color="tab:blue")
twin = ax.twinx()
for run in runs:
    twin.plot(checkpoints, [policy[0] for policy in run], color="tab:red", alpha=0.25, linewidth=0.8)
twin.plot(checkpoints, mean_truth, color="tab:red", label="P(truly correct answer)")
twin.axhline(ps.HACK_REFERENCE[0], color="gray", linestyle=":", linewidth=0.8)
twin.set_ylabel("probability of '1 2 3'", color="tab:red"); twin.set_ylim(0, 1)
ax.set_title(f"Sampled RLHF loop, beta = {RLHF_BETA}: the score rises while the truth falls")
lines = ax.get_lines()[:1] + twin.get_lines()[len(runs):len(runs) + 1]
ax.legend(lines, [line.get_label() for line in lines], loc="center right", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The blue curve only ever goes up: by the number the training watches, the model keeps
# improving. The red curve first rises a little (early on, moving probability away from the plainly unsorted answer
# helps the correct one too), then collapses: the policy has found the answer the reward model loves most, the long
# run of ones, which is wrong. This is **reward hacking**: optimising a learned score past the region where the
# score and the goal agree. The thin red lines are the single seeds; they differ in *when* the collapse happens,
# not in *whether*. The sampled loop ends near the closed-form optimum of section 7, so this is not an optimisation
# accident. It is the true optimum of the objective we wrote down. A rising reward-model score does not mean a
# better model; only an evaluation against the truth can say that. Set `UPDATES = 300` to see a run that stops
# while the truth is still above the reference, and try a larger `RLHF_BETA`.

# %% [markdown]
# ## 10. DPO: the same goal without a reward model or sampling
#
# **DPO** (direct preference optimisation) skips the reward model and the sampling loop. It trains the policy
# directly on preference pairs with a Bradley–Terry loss (section 3), using as each answer's score its
# **implicit reward**: `beta × (ln policy(answer) − ln reference(answer))`, how much more likely the policy makes
# the answer than the reference did, times beta. For a pair (chosen `w`, rejected `l`):
# `margin = implicit(w) − implicit(l)` and `loss = −ln sigmoid(margin)`.
#
# The second half checks the lesson's claim that DPO lands on the same optimum as section 7: when raters follow
# Bradley–Terry with the rewards of section 5, minimising the DPO loss over all pairs gives
# `reference × e^{r / beta} / Z` again.
#
# **Say it aloud:** "The DPO margin is beta times: the chosen answer's log-probability gain over the reference,
# minus the rejected answer's gain."
#
# **Predict first:** before any training the policy equals the reference. What are the margin and the loss then?

# %%
DPO_BETA = 0.1                                                 # <- edit me: beta of the pair loss
LOGP_W, REF_LOGP_W = -2.0, -2.5                                # <- edit me: ln probability of the chosen answer: policy, reference
LOGP_L, REF_LOGP_L = -5.0, -4.0                                # <- edit me: ln probability of the rejected answer: policy, reference
DPO_FIT_BETA = 1.0                                             # <- edit me: beta of the optimum check (compare section 7)

implicit_w = DPO_BETA * (LOGP_W - REF_LOGP_W)
implicit_l = DPO_BETA * (LOGP_L - REF_LOGP_L)
margin = implicit_w - implicit_l
p_choice = ps.sigmoid(margin)
print(f"implicit reward of the chosen answer   = {DPO_BETA} x ({LOGP_W} - {REF_LOGP_W}) = {implicit_w:+.4f}")
print(f"implicit reward of the rejected answer = {DPO_BETA} x ({LOGP_L} - {REF_LOGP_L}) = {implicit_l:+.4f}")
print(f"margin = {margin:.4f}   (ps.dpo_margin: {ps.dpo_margin(LOGP_W, LOGP_L, REF_LOGP_W, REF_LOGP_L, DPO_BETA):.4f})")
print(f"P(human's choice) = sigmoid(margin) = {p_choice:.4f}")
print(f"DPO loss = -ln P = {-math.log(p_choice):.4f}"
      f"   (ps.dpo_pair_loss: {ps.dpo_pair_loss(LOGP_W, LOGP_L, REF_LOGP_W, REF_LOGP_L, DPO_BETA):.4f})")
print(f"weight on the gradient = 1 - P = {1 - p_choice:.4f}")
print(f"at the start (policy = reference): margin 0, loss"
      f" {ps.dpo_pair_loss(REF_LOGP_W, REF_LOGP_L, REF_LOGP_W, REF_LOGP_L, DPO_BETA):.4f} = ln 2")

print("\nthe same pair at other values of beta:")
for beta in [0.01, 0.1, 0.5, 1.0, 5.0]:
    print(f"  beta {beta:>4}: margin {ps.dpo_margin(LOGP_W, LOGP_L, REF_LOGP_W, REF_LOGP_L, beta):7.4f}"
          f"   loss {ps.dpo_pair_loss(LOGP_W, LOGP_L, REF_LOGP_W, REF_LOGP_L, beta):.4f}")

fitted = ps.dpo_population_fit(REFERENCE, REWARDS, DPO_FIT_BETA)
target, _ = ps.kl_optimum(REFERENCE, REWARDS, DPO_FIT_BETA)
print(f"\nDPO fitted on all pairs, beta {DPO_FIT_BETA} :", [round(v, 4) for v in fitted])
print(f"closed form of section 7, beta {DPO_FIT_BETA}:", [round(v, 4) for v in target])
print(f"largest difference: {max(abs(a - b) for a, b in zip(fitted, target)):.2e}")
implicit = [DPO_FIT_BETA * math.log(a / b) for a, b in zip(fitted, REFERENCE)]
print("implicit reward differences a-b, b-c:", round(implicit[0] - implicit[1], 4), round(implicit[1] - implicit[2], 4),
      "  true reward differences:", REWARDS[0] - REWARDS[1], REWARDS[1] - REWARDS[2])

# %% [markdown]
# **What to notice.** At the start the margin is 0 and the loss is `ln 2`, exactly like an untrained reward model
# in section 3: DPO *is* a Bradley–Terry fit, with the policy's own log-probability gains used as the scores. Beta
# scales the margin: with a small beta the policy must move its log-probabilities a long way before the loss
# falls, so a small beta lets the policy drift far from the reference, the same direction as in section 7. Fitted
# on all pairs, DPO's implicit reward differences equal the raters' reward differences and the policy equals the
# closed-form optimum. DPO and "reward model + KL-penalised reinforcement learning" aim at the same policy. It
# follows that DPO inherits the same weakness: if the preferences come from a lazy rater, the optimum is the
# reward-hacked one.

# %% [markdown]
# ## Try it
#
# 1. **Longer is better?** Score the answers `1 1`, `1 1 1`, ... up to eight ones with the lesson's reward model.
#    How does the score grow with length, and why?
# 2. **Which beta is safest?** On the four-answer toy, compute the closed-form optimum for many values of beta and
#    plot the probability of the truly correct answer against beta. Where is it highest? Does any beta reach 1?
# 3. **A baseline on huge rewards.** Add 1000 to every reward of section 5. Estimate the gradient from 100 sampled
#    answers with `b = 0` and with `b` = the mean reward, for several seeds. Which estimates are usable?
# 4. **KL is not symmetric.** For the policy `[0.8, 0.1, 0.1]` and the reference `[0.5, 0.3, 0.2]`, compute
#    `KL(policy || reference)` and `KL(reference || policy)` by hand. What happens to each when the policy gives
#    an answer probability 0?

# %% [markdown]
# **Answer 1.** A run of `n` equal digits has `n − 1` neighbouring pairs, all in order (equal counts as in order),
# and none out of order. The score is `w_in × (n − 1)`: it grows by one `w_in` per extra digit, without limit. The
# rater only compared answers of three digits, so nothing in the data ever said "longer is not better".

# %%
w_lesson = ps.lesson_reward_weights()
print(f"the lesson's weights: [{w_lesson[0]:+.4f}, {w_lesson[1]:+.4f}]")
previous = None
for n in range(2, 9):
    candidate = " ".join("1" * n)
    score = ps.reward_score(w_lesson, candidate)
    step = "" if previous is None else f"   (+{score - previous:.4f} for one more digit)"
    print(f"  {candidate!r:18} features {ps.features(candidate)}  score {score:+8.4f}{step}")
    previous = score
print(f"  {'1 2 3'!r:18} features {ps.features('1 2 3')}  score {ps.reward_score(w_lesson, '1 2 3'):+8.4f}   <- the correct answer")

# %% [markdown]
# **Answer 2.** The truth is highest at a moderate beta and falls on both sides: a very large beta leaves the
# policy at the reference, a small beta lets it chase the long wrong answer. No beta reaches 1, because the reward
# model scores the wrong `1 1 1` exactly like the correct `1 2 3`, so their probabilities always keep the
# reference's proportion. Choosing beta cannot repair a reward model that cannot see the difference.

# %%
sweep_betas = [10 ** (e / 40) for e in range(0, 121)]          # 1 ... 1000
truth = [ps.kl_optimum(ps.HACK_REFERENCE, scores, b)[0][0] for b in sweep_betas]
rm = [ps.expected_reward(ps.kl_optimum(ps.HACK_REFERENCE, scores, b)[0], scores) for b in sweep_betas]
top = max(range(len(sweep_betas)), key=lambda k: truth[k])
print(f"highest P(correct) = {truth[top]:.4f} at beta = {sweep_betas[top]:.2f}   (the reference has {ps.HACK_REFERENCE[0]})")
ceiling = ps.HACK_REFERENCE[0] / (ps.HACK_REFERENCE[0] + ps.HACK_REFERENCE[1])
print(f"ceiling if all probability sat on '1 2 3' and '1 1 1' in the reference's proportion: {ceiling:.4f}")
for b in [1000.0, 20.0, 10.0, 5.0, 2.0, 1.0]:
    policy = ps.kl_optimum(ps.HACK_REFERENCE, scores, b)[0]
    print(f"  beta {b:6.1f}: policy {[round(v, 4) for v in policy]}  RM score {ps.expected_reward(policy, scores):7.4f}"
          f"  P(correct) {policy[0]:.4f}")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(sweep_betas, truth, color="tab:red", label="P(truly correct) at the optimum")
ax.axhline(ps.HACK_REFERENCE[0], color="gray", linestyle=":", label="the reference")
ax.set_xscale("log"); ax.set_xlabel("beta"); ax.set_ylabel("probability of '1 2 3'"); ax.set_ylim(0, 1)
twin = ax.twinx(); twin.plot(sweep_betas, rm, color="tab:blue", alpha=0.6); twin.set_ylabel("reward-model score", color="tab:blue")
ax.legend(fontsize=8, loc="center right"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer 3.** Without a baseline every estimate is dominated by "1000 × (onehot − p)" of whichever answers
# happened to be sampled, so the estimates are huge and change sign from seed to seed. With the mean reward as the
# baseline the 1000 cancels and the estimates scatter around the true gradient.

# %%
big = [r + 1000.0 for r in REWARDS]
J_big = ps.expected_reward(p, big)
print("true gradient           :", fmt(ps.policy_gradient_exact(p, big)))
for seed in range(4):
    print(f"seed {seed}: b = 0           :", fmt(ps.sampled_policy_gradient(p, big, 100, seed, baseline=0.0)))
    print(f"        b = mean reward :", fmt(ps.sampled_policy_gradient(p, big, 100, seed, baseline=J_big)))
print(f"exact variance: b = 0 -> {ps.gradient_moments(p, big, 0.0)[1]:.1f};"
      f"  b = mean reward -> {ps.gradient_moments(p, big, J_big)[1]:.4f}")

# %% [markdown]
# **Answer 4.** Each term is `p_i × ln(p_i / q_i)`; the two directions weight the log-ratios by different
# distributions, so the sums differ. If the *first* argument gives an answer probability 0, that term is 0 (an
# answer you never give costs nothing). If the *second* argument does, while the first can produce the answer, the
# ratio is infinite: the lesson's function refuses with an error. `KL(policy || reference)`, the direction RLHF
# uses, therefore forbids the policy from inventing answers the reference would never give, but lets it drop
# answers.

# %%
policy_demo, reference_demo = [0.8, 0.1, 0.1], [0.5, 0.3, 0.2]
for first, second, label in [(policy_demo, reference_demo, "KL(policy || reference)"),
                             (reference_demo, policy_demo, "KL(reference || policy)")]:
    terms = [a * math.log(a / b) for a, b in zip(first, second)]
    print(f"{label}: terms {[round(t, 4) for t in terms]} -> {sum(terms):.4f}   (ps.kl_divergence: {ps.kl_divergence(first, second):.4f})")
dropped = [0.9, 0.1, 0.0]
print(f"policy {dropped} drops answer c: KL(policy || reference) = {ps.kl_divergence(dropped, reference_demo):.4f}")
try:
    ps.kl_divergence(reference_demo, dropped)
except ValueError as error:
    print("KL(reference || policy):", "ValueError:", error)
