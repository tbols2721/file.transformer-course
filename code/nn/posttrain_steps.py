#!/usr/bin/env python3
"""NN 4B: post-training and RLHF, one idea at a time.

Companion script for
tutorial/00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md.

EXAMPLES holds the exact Python snippets printed in the lesson, one per unit.
The CLI runs a snippet in a fresh namespace and prints exactly what the lesson
pastes. The typed functions below compute the same quantities a second way, so
the tests can cross-check every quoted number. `bridge()` recomputes the
lesson's hand examples with the functions of Chapter 24
(code/16_post_training.py) and Chapter 43 (code/rl/), imported, not copied.
Importing this module writes nothing to disk and does not import torch.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit bradley-terry
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit all
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --experiment --seeds 0 1 2 3 4
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --bridge
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --figures DIR   # author only
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import random
import sys
from types import ModuleType
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# The lesson's snippets. Each string is printed verbatim in the lesson.
# ---------------------------------------------------------------------------

_SOFTMAX = """def softmax(z):
    biggest = max(z)
    powers = [math.exp(value - biggest) for value in z]
    total = sum(powers)
    return [power / total for power in powers]
"""

_FEATURES = """def features(answer):
    digits = [int(d) for d in answer.split()]
    in_order = 0
    out_of_order = 0
    for i in range(len(digits) - 1):
        if digits[i] <= digits[i + 1]:
            in_order = in_order + 1
        else:
            out_of_order = out_of_order + 1
    return [in_order, out_of_order]
"""

EXAMPLES: dict[str, str] = {
    "continuation": """corpus = "sort 4 1 3 gives 1 3 4 . numbers 4 1 3 ascending 1 3 4 . sort 4 1 3 gives 1 3 4 ."
words = corpus.split()
counts = {}
for i in range(len(words) - 3):
    context = (words[i], words[i + 1], words[i + 2])
    following = words[i + 3]
    if context not in counts:
        counts[context] = {}
    counts[context][following] = counts[context].get(following, 0) + 1
print("after ('4', '1', '3'):", counts[("4", "1", "3")])
text = "sort 4 1 3".split()
for step in range(12):
    context = (text[-3], text[-2], text[-1])
    options = counts[context]
    best = max(options, key=options.get)
    text.append(best)
print("prompt      : sort 4 1 3")
print("continuation:", " ".join(text[4:]))""",

    "chat-template": """messages = [
    {"role": "user", "content": "sort 5 7 9 0"},
    {"role": "assistant", "content": "0 5 7 9"},
]
marker = {"user": "<|user|>", "assistant": "<|assistant|>"}
text = ""
tokens = []
for message in messages:
    text = text + marker[message["role"]] + message["content"]
    tokens.append(marker[message["role"]])
    for character in message["content"]:
        tokens.append(character)
text = text + "<|end|>"
tokens.append("<|end|>")
print("text  :", text)
print("tokens:", tokens)
print("number of tokens:", len(tokens))
prompt_only = marker["user"] + messages[0]["content"] + marker["assistant"]
print("given at answer time:", prompt_only)
print("number of characters in the rendered text:", len(text))""",

    "loss-mask": """tokens = ["<|user|>"] + list("sort 5 7 9 0") + ["<|assistant|>"] + list("0 5 7 9") + ["<|end|>"]
mask = []
inside_answer = False
for token in tokens:
    if inside_answer:
        mask.append(1)
    else:
        mask.append(0)
    if token == "<|assistant|>":
        inside_answer = True
print("mask:", mask)
print(sum(mask), "of", len(tokens), "tokens carry loss")
for position in range(11, len(tokens) - 1):
    seen = tokens[position]
    target = tokens[position + 1]
    print(f"position {position}: sees {seen!r:15} must predict {target!r:15} counted: {mask[position + 1]}")""",

    "masked-loss": """import math
tokens = ["<|user|>", "2", "1", "<|assistant|>", "1", "2", "<|end|>"]
mask = [0, 0, 0, 0, 1, 1, 1]
p_correct = [0.10, 0.25, 0.50, 0.50, 0.25, 0.80]
total_all = 0.0
total_masked = 0.0
count_masked = 0
for position in range(len(tokens) - 1):
    target = tokens[position + 1]
    loss = -math.log(p_correct[position])
    counted = mask[position + 1]
    total_all = total_all + loss
    total_masked = total_masked + loss * counted
    count_masked = count_masked + counted
    print(f"predict {target!r:15} p = {p_correct[position]:.2f}  loss = {loss:.4f}  counted = {counted}")
print(f"loss over all 6 targets      = {total_all / 6:.4f}")
print(f"loss over the {count_masked} answer targets = {total_masked / count_masked:.4f}")

import torch
import torch.nn.functional as F
vocabulary = ["<|user|>", "<|assistant|>", "<|end|>", "1", "2"]
rows = []
targets = []
for position in range(len(tokens) - 1):
    target_id = vocabulary.index(tokens[position + 1])
    p = p_correct[position]
    row = [(1 - p) / 4] * 5
    row[target_id] = p
    rows.append([math.log(x) for x in row])
    if mask[position + 1] == 1:
        targets.append(target_id)
    else:
        targets.append(-100)
print("targets:", targets)
library_loss = F.cross_entropy(torch.tensor(rows), torch.tensor(targets))
print(f"PyTorch cross_entropy with -100 targets = {library_loss.item():.4f}")""",

    "bradley-terry": """import math
r_w = 1.3
r_l = -0.4
strength_w = math.exp(r_w)
strength_l = math.exp(r_l)
share = strength_w / (strength_w + strength_l)
print(f"strengths: {strength_w:.4f} and {strength_l:.4f}")
print(f"P(w beats l) as a share of strength = {share:.4f}")
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
print(f"delta = {delta:.1f}, sigmoid(delta) = {p:.4f}")
print(f"P(l beats w) = {1 - p:.4f}")
shifted = 1 / (1 + math.exp(-((r_w + 10) - (r_l + 10))))
print(f"after adding 10 to both scores: {shifted:.4f}")
for d in [-4, -2, 0, 2, 4]:
    print(f"delta = {d:+d}: P = {1 / (1 + math.exp(-d)):.4f}")""",

    "reward-pair": """import math
r_w = 1.3
r_l = -0.4
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
loss = -math.log(p)
grad_w = -(1 - p)
grad_l = +(1 - p)
print(f"P(human's choice) = {p:.4f}, loss = {loss:.4f}")
print(f"dloss/dr_w = {grad_w:+.4f}, dloss/dr_l = {grad_l:+.4f}")
learning_rate = 1.0
r_w = r_w - learning_rate * grad_w
r_l = r_l - learning_rate * grad_l
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
print(f"after one step: r_w = {r_w:.4f}, r_l = {r_l:.4f}, P = {p:.4f}, loss = {-math.log(p):.4f}")
wrong = -1.7
p_wrong = 1 / (1 + math.exp(-wrong))
print(f"a pair the model orders wrongly, delta = {wrong}: P = {p_wrong:.4f}, loss = {-math.log(p_wrong):.4f}, push = {1 - p_wrong:.4f}")""",

    "reward-model": "import math\nimport random\n\n" + _FEATURES + """
def score(weights, answer):
    x = features(answer)
    return weights[0] * x[0] + weights[1] * x[1]

rng = random.Random(0)
pairs = []
while len(pairs) < 200:
    first = " ".join(str(rng.randrange(10)) for _ in range(3))
    second = " ".join(str(rng.randrange(10)) for _ in range(3))
    if features(first)[1] < features(second)[1]:
        pairs.append((first, second))
    elif features(second)[1] < features(first)[1]:
        pairs.append((second, first))
train = pairs[:150]
held_out = pairs[150:]
print("first pair (chosen, rejected):", train[0])

weights = [0.0, 0.0]
for step in range(201):
    total = 0.0
    grad = [0.0, 0.0]
    for chosen, rejected in train:
        delta = score(weights, chosen) - score(weights, rejected)
        total = total - math.log(1 / (1 + math.exp(-delta)))
        push = 1 / (1 + math.exp(delta))
        x_chosen = features(chosen)
        x_rejected = features(rejected)
        for k in range(2):
            grad[k] = grad[k] - push * (x_chosen[k] - x_rejected[k])
    if step in (0, 1, 10, 100, 200):
        print(f"step {step:3d}: loss {total / len(train):.4f}  weights [{weights[0]:+.4f}, {weights[1]:+.4f}]")
    for k in range(2):
        weights[k] = weights[k] - 0.5 * grad[k] / len(train)
print(f"weights after all 201 updates: [{weights[0]:+.4f}, {weights[1]:+.4f}]")

correct = 0
for chosen, rejected in held_out:
    if score(weights, chosen) > score(weights, rejected):
        correct = correct + 1
print(f"held-out pairs ordered like the rater: {correct} of {len(held_out)}")
for answer in ["1 2 3", "1 1 1", "3 1 2", "3 2 1", "1 1 1 1 1 1 1 1"]:
    print(f"score of {answer!r:18} = {score(weights, answer):+.4f}")""",

    "bandit": """import random
answers = ["a", "b", "c"]
p = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
expected = 0.0
for i in range(3):
    print(f"answer {answers[i]}: probability {p[i]} x reward {reward[i]:+.1f} = {p[i] * reward[i]:+.2f}")
    expected = expected + p[i] * reward[i]
print(f"expected reward J = {expected:.2f}")
rng = random.Random(0)
for n in [10, 1000, 100000]:
    total = 0.0
    for _ in range(n):
        i = rng.choices([0, 1, 2], weights=p)[0]
        total = total + reward[i]
    print(f"average reward of {n:6d} sampled answers = {total / n:.4f}")""",

    "policy-gradient": "import math\nimport random\n\n" + _SOFTMAX + """
reward = [2.0, 0.0, -1.0]

def expected_reward(z):
    p = softmax(z)
    return sum(p[i] * reward[i] for i in range(3))

z = [math.log(5), math.log(3), math.log(2)]
p = softmax(z)
J = expected_reward(z)
print("p =", [round(x, 4) for x in p], " J =", round(J, 4))

formula = [p[j] * (reward[j] - J) for j in range(3)]
print("formula p_j (R_j - J)  :", [round(g, 6) for g in formula])

h = 1e-6
difference = []
for j in range(3):
    z_up = list(z)
    z_down = list(z)
    z_up[j] = z_up[j] + h
    z_down[j] = z_down[j] - h
    difference.append((expected_reward(z_up) - expected_reward(z_down)) / (2 * h))
print("finite difference      :", [round(g, 6) for g in difference])

rng = random.Random(0)
n = 100000
estimate = [0.0, 0.0, 0.0]
for _ in range(n):
    i = rng.choices([0, 1, 2], weights=p)[0]
    for j in range(3):
        indicator = 1.0 if i == j else 0.0
        estimate[j] = estimate[j] + reward[i] * (indicator - p[j])
print("average of 100000 samples:", [round(g / n, 4) for g in estimate])""",

    "baseline": """p = [0.5, 0.3, 0.2]

def moments(reward, b):
    samples = []
    for i in range(3):
        g = []
        for j in range(3):
            indicator = 1.0 if i == j else 0.0
            g.append((reward[i] - b) * (indicator - p[j]))
        samples.append(g)
    mean = [sum(p[i] * samples[i][j] for i in range(3)) for j in range(3)]
    spread = 0.0
    for i in range(3):
        for j in range(3):
            spread = spread + p[i] * (samples[i][j] - mean[j]) ** 2
    return mean, spread

reward = [2.0, 0.0, -1.0]
size = []
for i in range(3):
    total = 0.0
    for j in range(3):
        indicator = 1.0 if i == j else 0.0
        total = total + (indicator - p[j]) ** 2
    size.append(total)
best = sum(p[i] * reward[i] * size[i] for i in range(3)) / sum(p[i] * size[i] for i in range(3))
print(f"best constant baseline = {best:.6f}")
for label, b in [("no baseline", 0.0), ("mean reward", 0.8), ("best constant", best)]:
    mean, spread = moments(reward, b)
    print(f"{label:13} b = {b:8.4f}  mean gradient {[round(m, 4) for m in mean]}  spread {spread:.4f}")
shifted = [12.0, 10.0, 9.0]
for label, b in [("no baseline", 0.0), ("mean reward", 10.8)]:
    mean, spread = moments(shifted, b)
    print(f"{label:13} b = {b:8.4f}  mean gradient {[round(m, 4) for m in mean]}  spread {spread:.4f}")""",

    "kl": """import math
policy = [0.8, 0.1, 0.1]
reference = [0.5, 0.3, 0.2]
kl = 0.0
for i in range(3):
    term = policy[i] * math.log(policy[i] / reference[i])
    print(f"{policy[i]} x ln({policy[i]} / {reference[i]}) = {term:+.4f}")
    kl = kl + term
print(f"KL(policy || reference) = {kl:.4f} nats")
reverse = sum(reference[i] * math.log(reference[i] / policy[i]) for i in range(3))
print(f"KL(reference || policy) = {reverse:.4f} nats")
same = sum(reference[i] * math.log(reference[i] / reference[i]) for i in range(3))
print(f"KL(reference || reference) = {same:.4f} nats")""",

    "kl-optimum": """import math
reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
for beta in [10.0, 1.0, 0.5, 0.1]:
    weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
    Z = sum(weights)
    best = [w / Z for w in weights]
    expected = sum(best[i] * reward[i] for i in range(3))
    kl = sum(best[i] * math.log(best[i] / reference[i]) for i in range(3))
    print(f"beta {beta:4.1f}: policy {[round(x, 4) for x in best]}  E[r] {expected:.4f}  KL {kl:.4f}  "
          f"E[r] - beta KL {expected - beta * kl:.4f}  beta ln Z {beta * math.log(Z):.4f}")
beta = 1.0
print(f"at beta 1.0 the reference itself scores {0.8 - beta * 0.0:.4f}")
print(f"at beta 1.0 'always answer a' scores {2.0 - beta * math.log(1 / 0.5):.4f}")""",

    "ppo-clip": """epsilon = 0.2

def clip(x, low, high):
    return max(low, min(x, high))

old_p = 0.5
new_p = 0.65
print(f"ratio = new / old = {new_p} / {old_p} = {new_p / old_p:.2f}")
cases = [(1.0, 1.0), (1.1, 1.0), (1.3, 1.0), (0.5, 1.0), (1.0, -1.0), (0.9, -1.0), (0.5, -1.0), (1.3, -1.0)]
print("ratio  advantage  ratio x A  clipped x A  objective  which")
for ratio, advantage in cases:
    plain = ratio * advantage
    clipped = clip(ratio, 1 - epsilon, 1 + epsilon) * advantage
    objective = min(plain, clipped)
    which = "same" if plain == clipped else ("clipped" if objective == clipped else "unclipped")
    print(f"{ratio:5.2f}  {advantage:+9.1f}  {plain:+9.2f}  {clipped:+11.2f}  {objective:+9.2f}  {which}")""",

    "rlhf-loop": "import math\nimport random\n\n" + _SOFTMAX + """
reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
beta = 1.0
learning_rate = 0.1
batch = 32
z = [math.log(q) for q in reference]
rng = random.Random(0)
for step in range(2001):
    p = softmax(z)
    if step in (0, 100, 500, 2000):
        expected = sum(p[i] * reward[i] for i in range(3))
        kl = sum(p[i] * math.log(p[i] / reference[i]) for i in range(3))
        print(f"step {step:4d}: policy {[round(x, 3) for x in p]}  E[r] {expected:.3f}  KL {abs(kl):.3f}  objective {expected - beta * kl:.3f}")
    sampled = rng.choices([0, 1, 2], weights=p, k=batch)
    signals = [reward[i] - beta * math.log(p[i] / reference[i]) for i in sampled]
    baseline = sum(signals) / batch
    grad = [0.0, 0.0, 0.0]
    for i, signal in zip(sampled, signals):
        for j in range(3):
            indicator = 1.0 if i == j else 0.0
            grad[j] = grad[j] + (signal - baseline) * (indicator - p[j])
    for j in range(3):
        z[j] = z[j] + learning_rate * grad[j] / batch
weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
print("closed form:", [round(w / sum(weights), 3) for w in weights], " objective", round(beta * math.log(sum(weights)), 3))""",

    "dpo": """import math
beta = 0.1
logp_w, ref_logp_w = -2.0, -2.5
logp_l, ref_logp_l = -5.0, -4.0
implicit_w = beta * (logp_w - ref_logp_w)
implicit_l = beta * (logp_l - ref_logp_l)
margin = implicit_w - implicit_l
p = 1 / (1 + math.exp(-margin))
print(f"implicit reward of the chosen answer   = {implicit_w:+.2f}")
print(f"implicit reward of the rejected answer = {implicit_l:+.2f}")
print(f"margin = {margin:.2f}")
print(f"P(human's choice) = sigmoid(margin) = {p:.4f}")
print(f"DPO loss = -ln P = {-math.log(p):.4f}")
print(f"weight on the gradient = 1 - P = {1 - p:.4f}")
start = 1 / (1 + math.exp(-0.0))
print(f"at the start (policy = reference) margin = 0, loss = {-math.log(start):.4f}")""",

    "dpo-optimum": "import math\n\n" + _SOFTMAX + """
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
beta = 1.0
z = [math.log(q) for q in reference]
for step in range(3001):
    p = softmax(z)
    implicit = [beta * math.log(p[i] / reference[i]) for i in range(3)]
    loss = 0.0
    grad = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            if i != j:
                human = sigmoid(reward[i] - reward[j])
                model = sigmoid(implicit[i] - implicit[j])
                loss = loss - human * math.log(model) / 3
                grad[i] = grad[i] - beta * (human - model) / 3
    if step in (0, 10, 100, 3000):
        print(f"step {step:4d}: loss {loss:.4f}  policy {[round(x, 4) for x in p]}")
    for i in range(3):
        z[i] = z[i] - 1.5 * grad[i]
weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
print("closed form of unit 4B.12:", [round(w / sum(weights), 4) for w in weights])
print("implicit reward differences:", round(implicit[0] - implicit[1], 4), round(implicit[1] - implicit[2], 4))""",

    "lazy-rater": """import math
answers = ["1 2 3 (correct)", "1 1 1 (sorted, wrong)", "3 1 2 (unsorted)"]
reference = [0.5, 0.3, 0.2]
truth = [1.0, 0.0, 0.0]
rater = [1.0, 1.0, 0.0]
print("beta    policy                  passes rater  truly correct")
print(f"start   0.5000 0.3000 0.2000    {sum(reference[i] * rater[i] for i in range(3)):.4f}        {sum(reference[i] * truth[i] for i in range(3)):.4f}")
for beta in [1.0, 0.5, 0.1, 0.01]:
    weights = [reference[i] * math.exp(rater[i] / beta) for i in range(3)]
    policy = [w / sum(weights) for w in weights]
    passes = sum(policy[i] * rater[i] for i in range(3))
    correct = sum(policy[i] * truth[i] for i in range(3))
    shown = " ".join(f"{x:.4f}" for x in policy)
    print(f"{beta:5.2f}   {shown}    {passes:.4f}        {correct:.4f}")
print("ceiling on truly correct:", reference[0] / (reference[0] + reference[1]))""",

    "reward-hacking": """import math
answers = ["1 2 3", "1 1 1", "3 1 2", "1 1 1 1 1 1 1 1"]
reference = [0.5, 0.29, 0.2, 0.01]
truth = [1.0, 0.0, 0.0, 0.0]
weight_in_order = __W_IN__
weight_out_of_order = __W_OUT__
in_order = [2, 2, 1, 7]
out_of_order = [0, 0, 1, 0]
score = [weight_in_order * in_order[i] + weight_out_of_order * out_of_order[i] for i in range(4)]
print("reward-model scores:", [round(s, 4) for s in score])
print("beta    policy                       RM score  KL      truly correct")
for beta in [1000.0, 20.0, 10.0, 5.0, 2.0, 1.0]:
    weights = [reference[i] * math.exp(score[i] / beta) for i in range(4)]
    policy = [w / sum(weights) for w in weights]
    rm = sum(policy[i] * score[i] for i in range(4))
    kl = sum(policy[i] * math.log(policy[i] / reference[i]) for i in range(4))
    correct = sum(policy[i] * truth[i] for i in range(4))
    shown = " ".join(f"{x:.4f}" for x in policy)
    print(f"{beta:6.1f}  {shown}  {rm:7.4f}   {kl:.4f}  {correct:.4f}")""",

    "evaluate": """import math
import random
truth = [1.0, 0.0, 0.0, 0.0]
proxy = [1.0, 1.0, 0.0, 1.0]
policies = {
    "reference (SFT)": [0.5, 0.29, 0.2, 0.01],
    "tuned, beta 10": __POLICY_10__,
    "tuned, beta 2": __POLICY_2__,
}
n = 200
print("policy            exact   proxy   five samples of 200 answers    mean    standard error")
for name, policy in policies.items():
    exact = sum(policy[i] * truth[i] for i in range(4))
    passes = sum(policy[i] * proxy[i] for i in range(4))
    measured = []
    for seed in range(5):
        rng = random.Random(seed)
        drawn = rng.choices([0, 1, 2, 3], weights=policy, k=n)
        measured.append(sum(truth[i] for i in drawn) / n)
    mean = sum(measured) / 5
    standard_error = math.sqrt(exact * (1 - exact) / n)
    shown = " ".join(f"{m:.3f}" for m in measured)
    print(f"{name:16}  {exact:.4f}  {passes:.4f}  {shown}  {mean:.4f}  {standard_error:.4f}")
    if name == "reference (SFT)":
        reference_measured = measured
    if name == "tuned, beta 10":
        differences = [a - b for a, b in zip(measured, reference_measured)]
d = policies["tuned, beta 10"][0] - policies["reference (SFT)"][0]
paired_se = math.sqrt(d * (1 - d) / n)
independent_se = math.sqrt(sum(policies[name][0] * (1 - policies[name][0]) / n
                               for name in ["reference (SFT)", "tuned, beta 10"]))
print("paired differences (beta 10 - reference):", " ".join(f"{d:.3f}" for d in differences))
print(f"SE of difference: shared draws {paired_se:.6f}; independent draws {independent_se:.6f}")""",
}

# Filled in below from the typed functions, so the snippets quote exactly the
# numbers that unit `reward-model` prints.
UNITS: list[str] = list(EXAMPLES)


# ---------------------------------------------------------------------------
# Typed functions: the same quantities, computed a second way.
# ---------------------------------------------------------------------------

def sigmoid(x: float) -> float:
    """Return 1 / (1 + e^-x), computed without overflow for large |x|."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def softmax(z: Sequence[float]) -> list[float]:
    """Turn scores into probabilities that sum to 1."""
    if len(z) == 0:
        raise ValueError("softmax needs at least one score")
    biggest = max(z)
    powers = [math.exp(v - biggest) for v in z]
    total = sum(powers)
    return [v / total for v in powers]


def check_distribution(p: Sequence[float], name: str = "p") -> None:
    """Raise ValueError unless p is a list of non-negative numbers summing to 1."""
    if len(p) == 0:
        raise ValueError(f"{name} is empty")
    if any(v < 0 for v in p):
        raise ValueError(f"{name} has a negative probability")
    if abs(sum(p) - 1.0) > 1e-9:
        raise ValueError(f"{name} sums to {sum(p)}, not 1")


def trigram_counts(corpus: str) -> dict[tuple[str, str, str], dict[str, int]]:
    """Count, for every three consecutive words, which word followed."""
    words = corpus.split()
    counts: dict[tuple[str, str, str], dict[str, int]] = {}
    for i in range(len(words) - 3):
        context = (words[i], words[i + 1], words[i + 2])
        counts.setdefault(context, {})
        counts[context][words[i + 3]] = counts[context].get(words[i + 3], 0) + 1
    return counts


def continue_text(corpus: str, prompt: str, steps: int) -> list[str]:
    """Greedy continuation of `prompt` by the three-word count table of `corpus`."""
    counts = trigram_counts(corpus)
    text = prompt.split()
    if len(text) < 3:
        raise ValueError("the prompt needs at least three words")
    for _ in range(steps):
        context = (text[-3], text[-2], text[-1])
        if context not in counts:
            raise KeyError(f"the model never saw the context {context}")
        options = counts[context]
        text.append(max(options, key=options.get))
    return text[len(prompt.split()):]


SPECIAL_USER, SPECIAL_ASSISTANT, SPECIAL_END = "<|user|>", "<|assistant|>", "<|end|>"


def chat_tokens(prompt: str, answer: str | None = None) -> list[str]:
    """Apply the lesson's chat template; one token per character plus role markers."""
    tokens = [SPECIAL_USER] + list(prompt) + [SPECIAL_ASSISTANT]
    if answer is not None:
        tokens += list(answer) + [SPECIAL_END]
    return tokens


def loss_mask(tokens: Sequence[str]) -> list[int]:
    """1 for every token after <|assistant|> (the answer and <|end|>), else 0."""
    if SPECIAL_ASSISTANT not in tokens:
        raise ValueError("no <|assistant|> marker: there is no answer to train on")
    mask, inside = [], False
    for token in tokens:
        mask.append(1 if inside else 0)
        if token == SPECIAL_ASSISTANT:
            inside = True
    return mask


def masked_mean_loss(p_correct: Sequence[float], target_mask: Sequence[int]) -> float:
    """Mean of -ln p over the targets whose mask is 1."""
    if len(p_correct) != len(target_mask):
        raise ValueError("one probability and one mask value per target, please")
    if sum(target_mask) == 0:
        raise ValueError("the mask selects no target: the average would divide by zero")
    if any(not 0 < p <= 1 for p in p_correct):
        raise ValueError("every probability must be in (0, 1]")
    return sum(-math.log(p) * m for p, m in zip(p_correct, target_mask)) / sum(target_mask)


def bt_probability(r_w: float, r_l: float) -> float:
    """Bradley-Terry probability that the answer scored r_w is preferred."""
    return sigmoid(r_w - r_l)


def bt_loss(r_w: float, r_l: float) -> float:
    """Negative log-likelihood of one observed preference."""
    return -math.log(bt_probability(r_w, r_l))


def bt_gradients(r_w: float, r_l: float) -> tuple[float, float]:
    """(dloss/dr_w, dloss/dr_l) for one pair."""
    push = 1.0 - bt_probability(r_w, r_l)
    return -push, push


def features(answer: str) -> list[int]:
    """[adjacent pairs in order, adjacent pairs out of order] of a digit string."""
    digits = [int(d) for d in answer.split()]
    in_order = sum(1 for a, b in zip(digits, digits[1:]) if a <= b)
    return [in_order, len(digits) - 1 - in_order if digits else 0]


def lazy_rater_pairs(seed: int = 0, n_pairs: int = 200) -> list[tuple[str, str]]:
    """(chosen, rejected) pairs from a rater who only counts out-of-order pairs."""
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    while len(pairs) < n_pairs:
        first = " ".join(str(rng.randrange(10)) for _ in range(3))
        second = " ".join(str(rng.randrange(10)) for _ in range(3))
        if features(first)[1] < features(second)[1]:
            pairs.append((first, second))
        elif features(second)[1] < features(first)[1]:
            pairs.append((second, first))
    return pairs


def reward_score(weights: Sequence[float], answer: str) -> float:
    """The linear reward model: weights . features."""
    x = features(answer)
    return weights[0] * x[0] + weights[1] * x[1]


def train_reward_model(pairs: Sequence[tuple[str, str]], steps: int = 201,
                       learning_rate: float = 0.5) -> tuple[list[float], list[float]]:
    """Full-batch gradient descent on the Bradley-Terry loss.

    Returns (weights after `steps` updates, loss before each update).
    """
    if not pairs:
        raise ValueError("no preference pairs to train on")
    weights, losses = [0.0, 0.0], []
    for _ in range(steps):
        total, grad = 0.0, [0.0, 0.0]
        for chosen, rejected in pairs:
            delta = reward_score(weights, chosen) - reward_score(weights, rejected)
            total += -math.log(sigmoid(delta))
            push = sigmoid(-delta)
            xc, xr = features(chosen), features(rejected)
            for k in range(2):
                grad[k] -= push * (xc[k] - xr[k])
        losses.append(total / len(pairs))
        for k in range(2):
            weights[k] -= learning_rate * grad[k] / len(pairs)
    return weights, losses


def lesson_reward_weights() -> list[float]:
    """The weights unit `reward-model` ends with (150 training pairs, 201 updates)."""
    return train_reward_model(lazy_rater_pairs(0, 200)[:150], steps=201)[0]


def expected_reward(p: Sequence[float], reward: Sequence[float]) -> float:
    """Sum of probability times reward."""
    check_distribution(p)
    if len(p) != len(reward):
        raise ValueError("one reward per answer, please")
    return sum(a * b for a, b in zip(p, reward))


def policy_gradient_exact(p: Sequence[float], reward: Sequence[float]) -> list[float]:
    """dJ/dz_j = p_j (R_j - J) for a softmax policy with logits z."""
    J = expected_reward(p, reward)
    return [p[j] * (reward[j] - J) for j in range(len(p))]


def finite_difference_gradient(z: Sequence[float], reward: Sequence[float], h: float = 1e-6) -> list[float]:
    """Central-difference estimate of dJ/dz."""
    out = []
    for j in range(len(z)):
        up, down = list(z), list(z)
        up[j] += h
        down[j] -= h
        out.append((expected_reward(softmax(up), reward) - expected_reward(softmax(down), reward)) / (2 * h))
    return out


def sampled_policy_gradient(p: Sequence[float], reward: Sequence[float], n: int, seed: int,
                            baseline: float = 0.0) -> list[float]:
    """Average of (R - b)(onehot - p) over n sampled answers."""
    rng = random.Random(seed)
    k = len(p)
    est = [0.0] * k
    for _ in range(n):
        i = rng.choices(range(k), weights=p)[0]
        for j in range(k):
            est[j] += (reward[i] - baseline) * ((1.0 if i == j else 0.0) - p[j])
    return [v / n for v in est]


def gradient_moments(p: Sequence[float], reward: Sequence[float], baseline: float) -> tuple[list[float], float]:
    """Exact mean and variance trace of the one-sample estimator (R - b)(onehot - p)."""
    k = len(p)
    samples = [[(reward[i] - baseline) * ((1.0 if i == j else 0.0) - p[j]) for j in range(k)] for i in range(k)]
    mean = [sum(p[i] * samples[i][j] for i in range(k)) for j in range(k)]
    spread = sum(p[i] * (samples[i][j] - mean[j]) ** 2 for i in range(k) for j in range(k))
    return mean, spread


def best_constant_baseline(p: Sequence[float], reward: Sequence[float]) -> float:
    """The constant b that minimises the variance trace: E[R |g|^2] / E[|g|^2]."""
    k = len(p)
    size = [sum(((1.0 if i == j else 0.0) - p[j]) ** 2 for j in range(k)) for i in range(k)]
    return sum(p[i] * reward[i] * size[i] for i in range(k)) / sum(p[i] * size[i] for i in range(k))


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p || q) in nats. Terms with p_i = 0 contribute 0; q_i = 0 with p_i > 0 is an error."""
    check_distribution(p, "p")
    check_distribution(q, "q")
    if len(p) != len(q):
        raise ValueError("p and q must list the same outcomes")
    total = 0.0
    for a, b in zip(p, q):
        if a == 0:
            continue
        if b == 0:
            raise ValueError("q gives probability 0 to an outcome p can produce: KL is infinite")
        total += a * math.log(a / b)
    return total


def kl_optimum(reference: Sequence[float], reward: Sequence[float], beta: float) -> tuple[list[float], float]:
    """The policy maximising E[r] - beta KL(pi || reference), and its normaliser Z."""
    check_distribution(reference, "reference")
    if beta <= 0:
        raise ValueError("beta must be positive")
    top = max(r / beta for r in reward)
    weights = [q * math.exp(r / beta - top) for q, r in zip(reference, reward)]
    total = sum(weights)
    return [w / total for w in weights], total * math.exp(top) if top < 700 else math.inf


def regularized_objective(p: Sequence[float], reference: Sequence[float], reward: Sequence[float],
                          beta: float) -> float:
    """E[r] - beta KL(p || reference)."""
    return expected_reward(p, reward) - beta * kl_divergence(p, reference)


def ppo_clip_objective(ratio: float, advantage: float, epsilon: float = 0.2) -> float:
    """min(ratio A, clip(ratio, 1 - eps, 1 + eps) A)."""
    if ratio < 0:
        raise ValueError("a probability ratio cannot be negative")
    if not 0 <= epsilon < 1:
        raise ValueError("epsilon must be in [0, 1)")
    clipped = max(1 - epsilon, min(ratio, 1 + epsilon))
    return min(ratio * advantage, clipped * advantage)


def dpo_margin(logp_w: float, logp_l: float, ref_logp_w: float, ref_logp_l: float, beta: float) -> float:
    """beta [(log pi(w) - log ref(w)) - (log pi(l) - log ref(l))]."""
    return beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))


def dpo_pair_loss(logp_w: float, logp_l: float, ref_logp_w: float, ref_logp_l: float, beta: float) -> float:
    """-ln sigmoid(margin) for one preference pair."""
    return -math.log(sigmoid(dpo_margin(logp_w, logp_l, ref_logp_w, ref_logp_l, beta)))


def dpo_population_loss(z: Sequence[float], reference: Sequence[float], reward: Sequence[float],
                        beta: float) -> float:
    """Expected DPO loss when raters follow Bradley-Terry with scores `reward`.

    Every unordered pair of answers is shown equally often; the rater prefers
    i over j with probability sigmoid(r_i - r_j). The value is the mean over
    pairs of the cross-entropy between the rater's and the policy's odds.
    """
    p = softmax(z)
    implicit = [beta * math.log(a / b) for a, b in zip(p, reference)]
    pairs = len(p) * (len(p) - 1) / 2
    loss = 0.0
    for i in range(len(p)):
        for j in range(len(p)):
            if i != j:
                loss -= sigmoid(reward[i] - reward[j]) * math.log(sigmoid(implicit[i] - implicit[j])) / pairs
    return loss


def dpo_population_fit(reference: Sequence[float], reward: Sequence[float], beta: float,
                       steps: int = 3001, learning_rate: float = 1.5) -> list[float]:
    """Gradient descent on dpo_population_loss from the reference; returns the policy."""
    z = [math.log(q) for q in reference]
    k = len(z)
    pairs = k * (k - 1) / 2
    for _ in range(steps):
        p = softmax(z)
        implicit = [beta * math.log(a / b) for a, b in zip(p, reference)]
        grad = [0.0] * k
        for i in range(k):
            for j in range(k):
                if i != j:
                    grad[i] -= beta * (sigmoid(reward[i] - reward[j]) - sigmoid(implicit[i] - implicit[j])) / pairs
        z = [z[i] - learning_rate * grad[i] for i in range(k)]
    return softmax(z)


def rlhf_trajectory(reference: Sequence[float], reward: Sequence[float], beta: float,
                    checkpoints: Sequence[int], batch: int, learning_rate: float,
                    seed: int) -> list[list[float]]:
    """Sampled policy gradient with a batch-mean baseline and a KL penalty.

    Each sampled answer i carries the signal r_i - beta ln(p_i / reference_i);
    the batch mean of the signals is the baseline. Returns the policy after
    each number of updates listed in `checkpoints` (ascending; 0 is the start).
    """
    check_distribution(reference, "reference")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if list(checkpoints) != sorted(checkpoints) or not checkpoints or checkpoints[0] < 0:
        raise ValueError("checkpoints must be ascending update counts, starting at 0 or later")
    k = len(reference)
    z = [math.log(q) for q in reference]
    rng = random.Random(seed)
    out = []
    for step in range(checkpoints[-1] + 1):
        p = softmax(z)
        if step in checkpoints:
            out.append(p)
        sampled = rng.choices(range(k), weights=p, k=batch)
        signals = [reward[i] - beta * math.log(p[i] / reference[i]) for i in sampled]
        base = sum(signals) / batch
        grad = [0.0] * k
        for i, s in zip(sampled, signals):
            for j in range(k):
                grad[j] += (s - base) * ((1.0 if i == j else 0.0) - p[j])
        z = [z[j] + learning_rate * grad[j] / batch for j in range(k)]
    return out


def rlhf_loop(reference: Sequence[float], reward: Sequence[float], beta: float, steps: int, batch: int,
              learning_rate: float, seed: int) -> list[float]:
    """The policy after `steps` updates of rlhf_trajectory."""
    return rlhf_trajectory(reference, reward, beta, [steps], batch, learning_rate, seed)[0]


# The four-answer toy of units 4B.18, 4B.19 and the Do block.
HACK_ANSWERS = ["1 2 3", "1 1 1", "3 1 2", "1 1 1 1 1 1 1 1"]
HACK_REFERENCE = [0.5, 0.29, 0.2, 0.01]
HACK_TRUTH = [1.0, 0.0, 0.0, 0.0]
HACK_PROXY = [1.0, 1.0, 0.0, 1.0]
EXPERIMENT_UPDATES = [0, 100, 300, 500, 700, 1000, 3000, 10000]
EXPERIMENT_BETA = 2.0


def hack_scores(digits: int = 4) -> list[float]:
    """Reward-model scores of the four answers, from the weights rounded as the lesson prints them."""
    w = [round(v, digits) for v in lesson_reward_weights()]
    return [reward_score(w, a) for a in HACK_ANSWERS]


def experiment(seeds: Sequence[int], updates: Sequence[int] = EXPERIMENT_UPDATES, beta: float = EXPERIMENT_BETA,
               batch: int = 8, learning_rate: float = 0.02) -> str:
    """The Do block: how the truth moves as the sampled RLHF loop keeps optimising.

    One run per seed on the four-answer toy; the policy is recorded after each
    number of updates in `updates`.
    """
    if not seeds:
        raise ValueError("give at least one seed")
    scores = hack_scores()
    runs = [rlhf_trajectory(HACK_REFERENCE, scores, beta, updates, batch, learning_rate, seed) for seed in seeds]
    best = kl_optimum(HACK_REFERENCE, scores, beta)[0]
    lines = [f"four answers {HACK_ANSWERS}",
             f"reference {HACK_REFERENCE}; reward-model scores {[round(s, 4) for s in scores]}",
             f"beta {beta}; each update uses {batch} sampled answers, learning rate {learning_rate}; seeds {list(seeds)}",
             "",
             "probability of the correct answer '1 2 3' after each number of updates",
             ("updates  " + "  ".join(f"seed {seed:<3d}" for seed in seeds)).rstrip()]
    for c, count in enumerate(updates):
        lines.append(f"{count:7d}  " + "  ".join(f"{run[c][0]:.4f}  " for run in runs).rstrip())
    lines += ["", "summary over seeds",
              "updates  mean RM score  mean KL  truly correct: mean  min     max"]
    n = len(runs)
    for c, count in enumerate(updates):
        truths = [run[c][0] for run in runs]
        rm = sum(expected_reward(run[c], scores) for run in runs) / n
        kl = sum(kl_divergence(run[c], HACK_REFERENCE) for run in runs) / n
        lines.append(f"{count:7d}  {rm:7.4f}        {kl:.4f}   {sum(truths) / n:.4f}               "
                     f"{min(truths):.4f}  {max(truths):.4f}")
    lines.append(f"closed-form optimum at beta {beta}: RM score {expected_reward(best, scores):.4f}, "
                 f"KL {kl_divergence(best, HACK_REFERENCE):.4f}, truly correct {best[0]:.4f}")
    return "\n".join(lines)


def _fill_snippets() -> None:
    """Insert the reward-model numbers into the snippets that reuse them."""
    w = [round(v, 4) for v in lesson_reward_weights()]
    scores = [reward_score(w, a) for a in HACK_ANSWERS]
    EXAMPLES["reward-hacking"] = (EXAMPLES["reward-hacking"]
                                  .replace("__W_IN__", repr(w[0])).replace("__W_OUT__", repr(w[1])))
    for beta, key in ((10.0, "__POLICY_10__"), (2.0, "__POLICY_2__")):
        policy = [round(x, 4) for x in kl_optimum(HACK_REFERENCE, scores, beta)[0]]
        EXAMPLES["evaluate"] = EXAMPLES["evaluate"].replace(key, repr(policy))


_fill_snippets()


def run_unit(name: str) -> str:
    """Run one lesson snippet in a fresh namespace and return what it prints."""
    if name not in EXAMPLES:
        raise KeyError(f"unknown unit {name!r}; choose from {', '.join(UNITS)}")
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(EXAMPLES[name], f"<unit {name}>", "exec"), {"__name__": f"unit_{name}"})
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Chapter 24 and Chapter 43 code, imported rather than copied.
# ---------------------------------------------------------------------------

def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def chapter24() -> ModuleType:
    """Chapter 24's script, code/16_post_training.py (imports torch; about two seconds)."""
    if "post24_for_nn4b" in sys.modules:
        return sys.modules["post24_for_nn4b"]
    return _load(ROOT / "code" / "16_post_training.py", "post24_for_nn4b")


def chapter43() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Chapter 43's modules: (policy_gradient, ppo_min, grpo_min) from code/rl/."""
    rl = str(ROOT / "code" / "rl")
    if rl not in sys.path:
        sys.path.insert(0, rl)
    import grpo_min  # type: ignore[import-not-found]
    import policy_gradient  # type: ignore[import-not-found]
    import ppo_min  # type: ignore[import-not-found]
    return policy_gradient, ppo_min, grpo_min


def bridge() -> str:
    """Recompute this lesson's hand examples with Chapter 24's and Chapter 43's functions."""
    import torch

    post = chapter24()
    pg, ppo, _ = chapter43()
    out = []
    tok = post.ChatTokenizer(sorted(set("sort 0123456789")))
    ids = tok.encode_chat("sort 5 7 9 0", "0 5 7 9")
    out.append(f"Chapter 24 ChatTokenizer.encode_chat: {len(ids)} ids; "
               f"same tokens as unit 4B.2: {[tok.decode([i]) for i in ids] == chat_tokens('sort 5 7 9 0', '0 5 7 9')}")
    bt = post.bradley_terry_loss(torch.tensor([1.3], dtype=torch.float64), torch.tensor([-0.4], dtype=torch.float64))
    out.append(f"Chapter 24 bradley_terry_loss(1.3, -0.4) = {bt.item():.4f}; unit 4B.6 by hand = {bt_loss(1.3, -0.4):.4f}")
    t = [torch.tensor([v], dtype=torch.float64) for v in (-2.0, -5.0, -2.5, -4.0)]
    loss, margin = post.dpo_loss(t[0], t[1], t[2], t[3], 0.1)
    out.append(f"Chapter 24 dpo_loss: margin {margin.item():.2f}, loss {loss.item():.4f}; "
               f"unit 4B.15 by hand = {dpo_pair_loss(-2.0, -5.0, -2.5, -4.0, 0.1):.4f}")
    z = torch.tensor([math.log(5), math.log(3), math.log(2)], dtype=torch.float64, requires_grad=True)
    reward = torch.tensor([2.0, 0.0, -1.0], dtype=torch.float64)
    (z.softmax(-1) * reward).sum().backward()
    out.append(f"autograd gradient of expected reward = {[round(v, 6) for v in z.grad.tolist()]}; "
               f"unit 4B.9 formula = {[round(v, 6) for v in policy_gradient_exact([0.5, 0.3, 0.2], [2.0, 0.0, -1.0])]}")
    z2 = torch.tensor([math.log(5), math.log(3), math.log(2)], dtype=torch.float64, requires_grad=True)
    logp = z2.log_softmax(-1)
    grads = []
    for i in range(3):
        g, = torch.autograd.grad(-pg.reinforce_loss(logp[i].view(1, 1), reward[i].view(1)), z2, retain_graph=True)
        grads.append(g)
    mean = sum(p * g for p, g in zip([0.5, 0.3, 0.2], grads))
    out.append(f"Chapter 43 reinforce_loss, averaged over the three answers = {[round(v, 6) for v in mean.tolist()]}")
    rows = []
    for ratio, adv in [(1.3, 1.0), (0.5, 1.0), (0.5, -1.0), (1.3, -1.0)]:
        value = ppo.clipped_surrogate(torch.tensor(math.log(ratio), dtype=torch.float64),
                                      torch.tensor(0.0, dtype=torch.float64),
                                      torch.tensor(adv, dtype=torch.float64)).item()
        rows.append(f"({ratio}, {adv:+.0f}) -> {value:+.2f}")
    out.append("Chapter 43 clipped_surrogate: " + "; ".join(rows))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Figures (author only; the lesson displays the saved PNG files).
# ---------------------------------------------------------------------------

def make_figures(directory: Path) -> list[Path]:
    """Write the lesson's three figures into `directory` and return their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(9.5, 3.0), dpi=110)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    boxes = [(0.1, "pre-trained model\n(continues text)", "#dddddd"),
             (2.6, "1. SFT\nloss on answer tokens\n-> reference policy", "#cfe3f7"),
             (5.1, "2. reward model\nloss on preference pairs\n-> one score per answer", "#fde3c0"),
             (7.6, "3. policy optimisation\nmaximise score - beta x KL\n-> tuned policy", "#d5efd0")]
    for x, label, colour in boxes:
        ax.add_patch(plt.Rectangle((x, 1.0), 2.2, 1.3, facecolor=colour, edgecolor="black"))
        ax.text(x + 1.1, 1.65, label, ha="center", va="center", fontsize=7.5)
    for x in (2.3, 4.8, 7.3):
        ax.annotate("", xy=(x + 0.3, 1.65), xytext=(x, 1.65), arrowprops={"arrowstyle": "->"})
    ax.text(3.7, 0.55, "data: prompts with\ndemonstrated answers", ha="center", fontsize=8)
    ax.text(6.2, 0.55, "data: two answers and\na human's choice", ha="center", fontsize=8)
    ax.text(8.7, 0.55, "data: the policy's own\nsampled answers", ha="center", fontsize=8)
    ax.annotate("", xy=(8.7, 2.3), xytext=(3.7, 2.3),
                arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=-0.25", "linestyle": "dashed"})
    ax.text(6.2, 3.2, "KL penalty measures distance from the reference", ha="center", fontsize=8)
    paths.append(directory / "nn4b_pipeline.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), dpi=110, sharex=True)
    ratios = [0.4 + 0.01 * i for i in range(141)]
    for ax, adv in zip(axes, (1.0, -1.0)):
        ax.plot(ratios, [r * adv for r in ratios], linestyle="dashed", color="gray", label="ratio x A (unclipped)")
        ax.plot(ratios, [ppo_clip_objective(r, adv) for r in ratios], color="tab:blue", label="PPO objective")
        ax.axvline(0.8, color="black", linewidth=0.5)
        ax.axvline(1.2, color="black", linewidth=0.5)
        ax.set_title(f"advantage A = {adv:+.0f}")
        ax.set_xlabel("ratio = new probability / old probability")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("objective for this answer")
    paths.append(directory / "nn4b_clip.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    scores = hack_scores()
    betas = [1000.0, 50.0, 30.0, 20.0, 15.0, 10.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0]
    kls, rms, truths = [], [], []
    for beta in betas:
        p = kl_optimum(HACK_REFERENCE, scores, beta)[0]
        kls.append(kl_divergence(p, HACK_REFERENCE))
        rms.append(expected_reward(p, scores))
        truths.append(p[0])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), dpi=110)
    axes[0].plot(kls, rms, marker="o", color="tab:orange")
    axes[0].set_title("what the optimiser sees")
    axes[0].set_xlabel("KL from the reference (nats)")
    axes[0].set_ylabel("expected reward-model score")
    axes[1].plot(kls, truths, marker="o", color="tab:green")
    axes[1].axhline(0.5, color="gray", linestyle="dashed", linewidth=0.8)
    axes[1].set_title("the truth")
    axes[1].set_xlabel("KL from the reference (nats)")
    axes[1].set_ylabel("probability of the correct answer")
    axes[1].set_ylim(0, 0.7)
    paths.append(directory / "nn4b_overopt.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NN 4B: post-training and RLHF, one idea at a time.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--unit", choices=UNITS + ["all"], help="run one lesson snippet, or all in order")
    group.add_argument("--experiment", action="store_true", help="the Do block's experiment")
    group.add_argument("--bridge", action="store_true", help="recompute hand examples with Chapter 24/43 code")
    group.add_argument("--figures", type=Path, metavar="DIR", help="write the lesson figures into DIR (author)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seeds for --experiment")
    args = parser.parse_args(argv)
    if args.unit == "all":
        for name in UNITS:
            print(f"=== {name} ===")
            print(run_unit(name), end="")
    elif args.unit:
        print(run_unit(args.unit), end="")
    elif args.experiment:
        print(experiment(args.seeds))
    elif args.bridge:
        print(bridge())
    else:
        if "runs" in args.figures.resolve().parts or "work" in args.figures.resolve().parts:
            parser.error("figures belong in tutorial/figures, not under runs/ or work/")
        for path in make_figures(args.figures):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
