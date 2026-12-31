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
# # Notebook 1: A first taste you can poke at
#
# Companion to [Chapter 1: The big picture](../tutorial/01_the_big_picture.md), section 1.3 and its 🔬 experiment.
# The functions come from the chapter's script `code/01_first_taste.py` (`toy_qkv`, `run_attention`,
# `load_gpt2`, `gpt2_generate`, `repeated_ngram_fraction`), from `code/01_attention_numpy.py` (the attention
# function) and from the small GPT in `code/lab_gpt/` that the script trains. This notebook copies none of them.
#
# **Two paths, chosen by the notebook.** Part of the chapter uses GPT-2, a pretrained model whose weights file
# must be downloaded once. This notebook never downloads. Its first cell checks whether GPT-2 is already on
# your disk and prints which path runs:
#
# - **from-scratch path (always runs):** attention on four hand-made tokens, a small GPT trained from random
#   numbers inside the notebook, and the repetition experiment on that small model;
# - **GPT-2 path (runs only if the weights are already cached):** the same two questions asked of GPT-2.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the queries and keys of the four toy tokens: who looks at whom
# - the small GPT: its size and the number of training steps; the prompt it continues
# - the temperature, and how it changes the next-character probabilities
# - the repetition experiment: temperatures, prompts, the window length `n`
#
# **Run time:** about 30 seconds on a 4-thread laptop CPU when GPT-2 is cached, about 10 seconds when it is
# not (the last cell prints the measured time). Everything stays on the CPU, as in the chapter: these models
# are small enough.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result. You do not
# need to understand every line of code yet; read the text, change the marked numbers, and watch what happens.

# %% [markdown]
# ## 0. Set up, and find out which path will run
#
# This cell loads the chapter's script as the object `ft` ("first taste"). Then it *tries* to load GPT-2 from
# the local disk only. `HF_HUB_OFFLINE=1` tells the library not to use the network. If the weights are there,
# `HAVE_GPT2` becomes `True`; if not, the attempt fails, we catch the failure, and `HAVE_GPT2` is `False`.
# Either way the notebook continues.
#
# *Say it aloud:* "Try to load GPT-2 from disk; if that fails, remember that we do not have it."

# %%
import os
os.environ["HF_HUB_OFFLINE"] = "1"                         # never download: use only what is already on disk
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from nbhelpers import load_module

ft = load_module("01_first_taste.py")                      # the chapter's script
att = load_module("01_attention_numpy.py")                 # the attention function it uses
from my_gpt import GPT, GPTConfig, generate                # the small GPT of code/lab_gpt/
from train_gpt import CharTokenizer, DEFAULT_TXT, get_batch, load_text, lr_at, make_optimizer, split_data

torch.set_num_threads(4)
torch.manual_seed(0)
np.set_printoptions(precision=2, suppress=True)
T_START = time.time()
# %matplotlib inline

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # keep library chatter out of the notebook
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        gpt2_tok, gpt2 = ft.load_gpt2()
    HAVE_GPT2 = True
except Exception as err:                                   # noqa: BLE001  (not cached, or library missing)
    gpt2_tok = gpt2 = None
    HAVE_GPT2 = False
    print("GPT-2 could not be loaded from the local cache:", type(err).__name__)

print("=" * 70)
if HAVE_GPT2:
    print("PATH: GPT-2 weights found on this machine. The from-scratch sections run,")
    print("      and the GPT-2 sections (2 and 5b) run too.")
else:
    print("PATH: GPT-2 weights are NOT on this machine. Only the from-scratch sections run;")
    print("      sections 2 and 5b print the chapter's recorded result instead of computing it.")
print("=" * 70)

# %% [markdown]
# **What to notice.** Read the `PATH` line: it says what the rest of this notebook did when its outputs were
# stored. If you run the notebook on another machine, that line may differ, and the two GPT-2 sections follow it.

# %% [markdown]
# ## 1. Attention on four tokens: who looks at whom? (§1.3 a)
#
# The script hand-makes four tokens: `the`, `cat`, `sat`, `down`. Each token gets two short lists of numbers.
#
# - Its **key** says what the token *is*. First number: "I am a thing". Second number: "I am an action".
# - Its **query** says what the token is *looking for*, in the same two slots.
#
# A token pays attention to another token when its query matches that token's key. "Match" is measured by
# multiplying the two lists slot by slot and adding up (a *dot product*).
#
# *Say it aloud:* "The score of `sat` looking at `cat` is the query of `sat` dotted with the key of `cat`."
#
# *Predict first:* `sat` looks for a thing. Which of the four tokens is most strongly "a thing"?

# %%
Q, K, V = ft.toy_qkv()                                     # the script's hand-made numbers
tokens = ft.TOY_TOKENS
print("token   query [thing, action]   key [thing, action]")
for t, q, k in zip(tokens, Q, K):
    print(f"{t:6s}  {q}                 {k}")

i, j = tokens.index("sat"), tokens.index("cat")            # <- edit me: which pair to work out by hand
by_hand = Q[i][0] * K[j][0] + Q[i][1] * K[j][1]
print(f"\nscore of '{tokens[i]}' looking at '{tokens[j]}':")
print(f"  {Q[i][0]} * {K[j][0]} + {Q[i][1]} * {K[j][1]} = {by_hand}")
print("all scores of 'sat' (one per token):", Q[i] @ K.T)

# %% [markdown]
# **What to notice.** The score with `cat` is the largest: the query of `sat` asks for a thing and the key
# of `cat` says "I am a thing". The other tokens score low.
#
# Scores are turned into a *budget*: positive numbers that add up to 1, larger for larger scores. That is
# what the attention function does. The script's `run_attention()` prints the whole table.
#
# *Predict first:* will `the` and `sat` have the same row of the table? (Compare their queries above.)

# %%
weights = ft.run_attention()

fig, ax = plt.subplots(figsize=(3.8, 3.2))
ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(4)); ax.set_xticklabels(tokens)
ax.set_yticks(range(4)); ax.set_yticklabels(tokens)
ax.set(xlabel="looked at (key)", ylabel="looking (query)", title="attention weights: each row sums to 1")
for r in range(4):
    for c in range(4):
        ax.text(c, r, f"{weights[r, c]:.2f}", ha="center", va="center", color="white" if weights[r, c] > 0.5 else "black")
plt.show()

# %% [markdown]
# **What to notice.** This is the table printed in §1.3 (a). Each row is one token's budget. `sat` spends
# most of its budget on `cat`. `the` has the same query as `sat`, so it has the same row. In a real model
# nobody writes the queries and keys by hand: the model learns the numbers that produce them.

# %% [markdown]
# ## 2. A real language model: one probability for every possible next token (§1.3 b)
#
# A language model reads some text and outputs, for *every* token in its vocabulary, the probability that
# this token comes next. To write text it picks one token, appends it, and asks again.
#
# Two ways to pick:
#
# - **greedy:** always take the most probable token;
# - **sampling:** draw a token at random, with the model's probabilities as the odds.
#
# This section needs GPT-2. If it is not on your disk, the cell prints the chapter's recorded result and the
# same idea is shown with our own small model in sections 3 and 4.
#
# *Say it aloud:* "The model's output is a probability for each possible next token."
#
# *Predict first:* greedy always picks the most likely word. Do you expect its text to be better or stranger
# than sampled text?

# %%
PROMPT = "The meaning of life is"                          # <- edit me
N_NEW = 30                                                 # <- edit me: how many tokens to generate

if HAVE_GPT2:
    print("[this cell ran the GPT-2 path]\n")
    ids = gpt2_tok.encode(PROMPT)
    print(f"GPT-2 small: {sum(p.numel() for p in gpt2.parameters()):,} parameters, vocabulary {gpt2_tok.vocab_size:,} tokens")
    print(f"prompt {PROMPT!r} -> {len(ids)} token ids {ids}")
    print("as text pieces:", [gpt2_tok.decode([t]) for t in ids])
    with torch.no_grad():
        probs = torch.softmax(gpt2(input_ids=torch.tensor([ids])).logits[0, -1], dim=-1)
    print(f"\nthe output is {probs.numel():,} probabilities that sum to {float(probs.sum()):.3f}. The top 5:")
    top = torch.topk(probs, 5)
    for p, t in zip(top.values, top.indices):
        print(f"  {gpt2_tok.decode([int(t)])!r:>10}  {float(p):.3f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # the library announces a future rename; not our concern here
        greedy = ft.gpt2_generate(gpt2, ids, N_NEW, temperature=0)
        sampled = ft.gpt2_generate(gpt2, ids, N_NEW, temperature=1.0, seed=0)
    print(f"\nGREEDY, {N_NEW} new tokens:\n  {PROMPT + gpt2_tok.decode(greedy)!r}")
    print(f"SAMPLED (temperature 1.0, seed 0):\n  {PROMPT + gpt2_tok.decode(sampled)!r}")
else:
    print("[this cell ran the from-scratch path: GPT-2 is not cached, nothing was computed here]\n")
    print("The chapter's recorded run of `code/01_first_taste.py generate` (section 1.3 b) shows:")
    print("  - the prompt becomes 5 token ids;")
    print("  - the model outputs one probability per vocabulary token; the top candidate is ' not';")
    print("  - greedy decoding repeats one sentence over and over; sampled text does not repeat.")
    print("Sections 3 and 4 below show the same behaviour with a model trained in this notebook.")

# %% [markdown]
# **What to notice.** Look at the first line of the output to see which path ran. On the GPT-2 path: the
# prompt became a handful of whole numbers (token ids), the output is one probability per vocabulary entry,
# and the greedy text starts to repeat itself while the sampled text wanders. Section 5 measures that
# repetition instead of eyeballing it.

# %% [markdown]
# ## 3. Train a small GPT from random numbers (§1.3 c)
#
# GPT-2 arrived already trained. Now we watch training happen. The model is the small GPT from
# `code/lab_gpt/` (the one you build in Chapter 19). The script trains it for about a minute; we use a
# smaller model and fewer steps so that it takes seconds.
#
# - The **data** is the text of the paper "Attention Is All You Need".
# - A **token** here is one character, so the vocabulary is just the set of characters in the text.
# - The model starts with random numbers. The **loss** measures how surprised it is by the true next
#   character: lower is better. A model that knows nothing scores `ln(vocabulary size)`.
#
# First the data.
#
# *Say it aloud:* "The target is the input shifted by one character: at every position, predict the next one."
#
# *Predict first:* the input window below starts at some character. Where does the target window start?

# %%
text = load_text(DEFAULT_TXT)
tok = CharTokenizer(sorted(set(text)))
train_data, val_data = split_data(tok.encode(text))
print(f"{len(text):,} characters, {tok.vocab_size} different ones")
print("first 60 characters:", repr(text[:60]))
print("as token ids       :", tok.encode(text[:12]), "...")
print(f"a model that knows nothing scores loss ln({tok.vocab_size}) = {np.log(tok.vocab_size):.2f}")

xb, yb = get_batch(train_data, 24, 1, generator=torch.Generator().manual_seed(0))
print("\none training example")
print("  input :", repr(tok.decode(xb[0].tolist())))
print("  target:", repr(tok.decode(yb[0].tolist())))

# %% [markdown]
# **What to notice.** The target is the input moved one character to the left. At every position the model
# must say which character comes next. Nobody labelled anything: the text is its own answer key.
#
# Now the training loop. Each step does the same six things: take a batch, let the model predict, measure
# the loss, work out how each of the model's numbers should change (`backward`), limit the size of that
# change (`clip`), and change the numbers (`step`). We print the loss as we go and let the model write a
# sample at the start, in the middle and at the end.
#
# *Predict first:* what will the model's very first sample look like, before any training?

# %%
D_MODEL, N_LAYERS, STEPS = 96, 3, 300                      # <- edit me (the chapter's script: 128, 4 and 600)
SAMPLE_PROMPT = "The Transformer "                         # <- edit me
SEQ, BATCH = 64, 32

torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=tok.vocab_size, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=4, n_kv_heads=2,
                      d_ff=256, max_seq_len=SEQ))
opt = make_optimizer(model, lr=2e-3, weight_decay=0.1)
print(f"model: {model.num_params():,} parameters, {N_LAYERS} layers; batch {BATCH} x {SEQ} characters\n")


def write_sample(n=100, temperature=0.8, top_k=10, seed=0, prompt=None):
    torch.manual_seed(seed)                                # the same random draws every time
    start = torch.tensor([tok.encode(prompt or SAMPLE_PROMPT)])
    out = generate(model, start, n, temperature=temperature, top_k=top_k)
    model.train()
    return tok.decode(out[0].tolist())


gen = torch.Generator().manual_seed(0)
history, t0 = [], time.time()
print(f"--- sample at step 0 (random weights) ---\n{write_sample()!r}\n")
model.train()
for step in range(STEPS):
    for group in opt.param_groups:
        group["lr"] = lr_at(step, 2e-3, 2e-4, 30, STEPS)   # the learning rate: up for 30 steps, then slowly down
    x, y = get_batch(train_data, SEQ, BATCH, generator=gen)   # 1. a batch: inputs and targets
    logits = model(x)                                         # 2. predict: a score for every character, everywhere
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) # 3. measure the surprise
    loss.backward()                                           # 4. how should each number change?
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 5. limit the size of the change
    opt.step()                                                # 6. change the numbers
    opt.zero_grad(set_to_none=True)
    history.append(loss.item())
    if (step + 1) % 50 == 0:
        print(f"step {step + 1:4d}  loss {loss.item():.3f}  ({time.time() - t0:.0f} s)")
    if step + 1 in (STEPS // 4, STEPS):
        print(f"--- sample at step {step + 1} ---\n{write_sample()!r}\n")
model.eval()
print(f"loss: first step {history[0]:.2f}, last step {history[-1]:.2f}; trained {STEPS} steps in {time.time() - t0:.0f} s")

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.plot(range(1, STEPS + 1), history)
ax.axhline(np.log(tok.vocab_size), color="gray", ls="--", lw=0.8, label="ln(vocabulary): knows nothing")
ax.set(xlabel="training step", ylabel="loss", title="the loss falls as the model learns")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Compare the three samples. At step 0 the output is random characters. A quarter of
# the way in, spaces and common short words appear. At the end there are word-like pieces and the rhythm of
# English, though no sense. The loss starts near the "knows nothing" line and falls well below it. Nobody
# told the model what a word is; it found the patterns by predicting the next character, many times.
#
# The chapter's own one-minute run (a larger model, more steps) is in §1.3 (c); its samples are more
# readable for the same reason these improved.

# %% [markdown]
# ## 4. The next-character probabilities, and what temperature does
#
# Our small model gives a probability to each possible next character, as GPT-2 does for each token. The
# **temperature** reshapes those probabilities before a character is drawn:
#
# - temperature below 1 makes the likely characters even more likely (safer, more repetitive);
# - temperature 1 leaves them as they are;
# - temperature above 1 flattens them (more surprising, more mistakes);
# - temperature 0 is greedy: always the top one.
#
# The rule: divide the model's raw scores (*logits*) by the temperature, then turn them into probabilities.
#
# *Say it aloud:* "Probabilities equal softmax of the logits divided by the temperature."
#
# *Predict first:* after the text `"The Transformer mode"`, which character should be most likely?

# %%
CONTEXT = "The Transformer mode"                           # <- edit me
TEMPS = (0.5, 1.0, 2.0)                                    # <- edit me

with torch.no_grad():
    logits = model(torch.tensor([tok.encode(CONTEXT)]))[0, -1]      # one score per character, for the next position
top = torch.topk(torch.softmax(logits, dim=-1), 5)
print(f"after {CONTEXT!r}, the model's top 5 next characters (temperature 1):")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:>5}  {float(p):.3f}")

fig, ax = plt.subplots(1, len(TEMPS), figsize=(3.3 * len(TEMPS), 2.6), sharey=True)
order = torch.argsort(logits, descending=True)[:10]
labels = [repr(tok.decode([int(i)])) for i in order]
print()
for a, T in zip(ax, TEMPS):
    probs = torch.softmax(logits / T, dim=-1)
    a.bar(range(10), probs[order].numpy())
    a.set_xticks(range(10)); a.set_xticklabels(labels, fontsize=7)
    a.set_title(f"temperature {T}", fontsize=9)
    print(f"temperature {T}: probability of the top character = {float(probs.max()):.3f}")
ax[0].set_ylabel("probability")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The order of the bars never changes; only their heights do. A low temperature piles
# the probability onto the first bar; a high one spreads it out. The printed top probability shrinks as the
# temperature grows.

# %% [markdown]
# ## 5. The experiment: does greedy decoding repeat itself more than sampling? (§1.3 🔬)
#
# One repetitive sample is a story. A measurement needs a number. The chapter's number is the **repeated
# 4-gram fraction**: slide a window of 4 tokens along the output; count the windows that already appeared
# earlier in the same output; divide by the number of windows. 0 means nothing repeats; 0.5 means half of
# the windows are repeats.
#
# First on a list short enough to check by eye.
#
# *Say it aloud:* "Of all windows of four tokens, the fraction that I have seen before."
#
# *Predict first:* the list `[1, 2, 3, 4, 1, 2, 3, 4, 5]` has six windows of four. How many are repeats?

# %%
example = [1, 2, 3, 4, 1, 2, 3, 4, 5]                      # <- edit me
windows = [tuple(example[i:i + 4]) for i in range(len(example) - 3)]
seen = set()
for w in windows:
    print(w, "repeat" if w in seen else "new")
    seen.add(w)
print("ft.repeated_ngram_fraction(example, 4) =", round(ft.repeated_ngram_fraction(example, 4), 3))

# %% [markdown]
# **What to notice.** Only the window that appears a second time counts as a repeat, and the function
# returns "repeats divided by windows".
#
# ### 5a. On the small model we trained (always runs)
#
# The design is the chapter's, scaled down: the same model and prompts for every setting; only the
# temperature changes. Greedy is deterministic, so it runs once per prompt. Sampled settings run with
# several seeds, because one random run could be luck.
#
# *Predict first:* write down a repeated-4-gram fraction for greedy and one for temperature 1.0.

# %%
EXP_TEMPS = (0.0, 0.7, 1.0)                                # <- edit me (0 = greedy)
EXP_PROMPTS = ["The Transformer ", "We propose a ", "In this work "]     # <- edit me
EXP_SEEDS = (0, 1, 2)
N_CHARS = 200                                              # <- edit me: new characters per run


def tiny_run(prompt, temperature, seed):
    torch.manual_seed(seed)
    start = torch.tensor([tok.encode(prompt)])
    out = generate(model, start, N_CHARS, temperature=temperature)[0].tolist()
    return out[start.size(1):]                             # only the new characters


rows, examples = [], {}
for T in EXP_TEMPS:
    for pi, prompt in enumerate(EXP_PROMPTS):
        for seed in (EXP_SEEDS[:1] if T == 0 else EXP_SEEDS):
            new = tiny_run(prompt, T, seed)
            rows.append((T, pi, seed, ft.repeated_ngram_fraction(new, 4)))
            if pi == 0 and seed == EXP_SEEDS[0]:
                examples[T] = prompt + tok.decode(new)

print("[from-scratch path: the small GPT trained in section 3]")
print(f"{len(EXP_PROMPTS)} prompts x {N_CHARS} new characters; sampled settings use seeds {list(EXP_SEEDS)}\n")
print("prompt   " + "".join(f"{'greedy' if T == 0 else 'T=' + str(T):>9}" for T in EXP_TEMPS))
for pi in range(len(EXP_PROMPTS)):
    print(f"{pi + 1:6d}   " + "".join(f"{np.mean([r[3] for r in rows if r[0] == T and r[1] == pi]):9.2f}" for T in EXP_TEMPS))
tiny_means = {T: float(np.mean([r[3] for r in rows if r[0] == T])) for T in EXP_TEMPS}
print("  mean   " + "".join(f"{tiny_means[T]:9.2f}" for T in EXP_TEMPS))
for T in EXP_TEMPS[1:]:
    vals = [r[3] for r in rows if r[0] == T]
    print(f"T={T}: {len(vals)} runs, lowest {min(vals):.3f}, highest {max(vals):.3f}")
print()
for T, s in examples.items():
    print(f"--- {'greedy' if T == 0 else 'T=' + str(T)} ---\n{s[:150]!r}\n")

# %% [markdown]
# **What to notice.** Greedy output is almost entirely repeats: once the model has written a likely
# fragment, writing it again is the likeliest continuation, and greedy never takes any other. Sampling breaks
# the loop, and the higher the temperature, the fewer repeats. Read the three example lines: the greedy one
# is a loop; the `T=1.0` one does not repeat but makes more spelling mistakes. Less repetition is not the
# same as better text. The lowest and highest runs show how much the sampled numbers move from seed to seed.
#
# ### 5b. The same experiment on GPT-2 (only if it is cached)
#
# The chapter runs this on GPT-2 with 5 prompts, 100 tokens and 3 seeds, which takes about 90 seconds. Here
# we use fewer prompts and tokens to stay within seconds, so the numbers are a smaller sample than the
# chapter's table, not a reproduction of it.

# %%
G_PROMPTS, G_TOKENS, G_SEEDS = ft.PROMPTS[:2], 60, (0, 1)  # <- edit me (the chapter: 5 prompts, 100 tokens, 3 seeds)

if HAVE_GPT2:
    print("[this cell ran the GPT-2 path]")
    g_rows, t0 = [], time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for T in EXP_TEMPS:
            for pi, prompt in enumerate(G_PROMPTS):
                for seed in (G_SEEDS[:1] if T == 0 else G_SEEDS):
                    new = ft.gpt2_generate(gpt2, gpt2_tok.encode(prompt), G_TOKENS, temperature=T, seed=seed)
                    g_rows.append((T, pi, seed, ft.repeated_ngram_fraction(new, 4)))
    print(f"{len(G_PROMPTS)} prompts x {G_TOKENS} new tokens; sampled settings use seeds {list(G_SEEDS)}\n")
    print("prompt   " + "".join(f"{'greedy' if T == 0 else 'T=' + str(T):>9}" for T in EXP_TEMPS))
    for pi in range(len(G_PROMPTS)):
        print(f"{pi + 1:6d}   " + "".join(f"{np.mean([r[3] for r in g_rows if r[0] == T and r[1] == pi]):9.2f}" for T in EXP_TEMPS))
    print("  mean   " + "".join(f"{np.mean([r[3] for r in g_rows if r[0] == T]):9.2f}" for T in EXP_TEMPS))
    print(f"[{time.time() - t0:.0f} s on CPU]")
else:
    print("[this cell ran the from-scratch path: GPT-2 is not cached, nothing was computed here]")
    print("The chapter's recorded table (section 1.3, the 🔬 block) shows the same ordering on GPT-2:")
    print("greedy repeats most, temperature 0.7 far less, temperature 1.0 least.")

# %% [markdown]
# **What to notice.** On the GPT-2 path the ordering is the same as for our small model: greedy repeats
# most. With fewer tokens per run than the chapter's 100, the greedy fractions are smaller than in the chapter's table,
# because a loop needs room to show itself: a longer output has more windows that fall inside the loop.
# Two very different models (one trained for seconds on one paper, one trained on a large slice of the web)
# show the same effect, which suggests it comes from the decoding rule and not from one model's quirks.

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** In the attention toy, `down` is "a little bit action-like": its key is `[0, 0.5]`. Change
# its key to `[3, 0]`, which says "I am very much a thing". Predict: which tokens change where they look?

# %%
Q2, K2, V2 = ft.toy_qkv()
K2[3] = [3.0, 0.0]                                         # <- edit me: the key of 'down'
_, w2 = att.scaled_dot_product_attention(Q2, K2, V2)
print("looking \\ looked at " + "".join(f"{t:>7}" for t in tokens))
for t, before, after in zip(tokens, weights, w2):
    print(f"{t:>8} before     " + "".join(f"{v:7.2f}" for v in before))
    print(f"{'':>8} after      " + "".join(f"{v:7.2f}" for v in after))

# %% [markdown]
# *Answer.* The tokens that look for a thing (`the` and `sat`) now give most of their budget to `down`,
# because its key matches their query better than the key of `cat` does. The tokens that look for an action
# (`cat` and `down`) lose their small share on `down` and concentrate on `sat`. Changing what one token *is*
# changes where the others look.
#
# **Try it 2.** More temperatures. Predict the repeated-4-gram fraction of the small model at temperature
# 0.3 and at 1.5, relative to the three you have seen.

# %%
for T in (0.0, 0.3, 0.7, 1.0, 1.5):
    vals = [ft.repeated_ngram_fraction(tiny_run(EXP_PROMPTS[0], T, seed), 4) for seed in (EXP_SEEDS[:1] if T == 0 else EXP_SEEDS)]
    print(f"temperature {T}: repeated 4-gram fraction {np.mean(vals):.2f}   sample: {tok.decode(tiny_run(EXP_PROMPTS[0], T, 0))[:60]!r}")

# %% [markdown]
# *Answer.* The fraction falls steadily as the temperature rises. A low temperature behaves almost like
# greedy; a very high one gives no repeats and no words either. Useful settings lie in between, which is why
# real systems expose temperature as a dial.
#
# **Try it 3.** Change the window length `n`. For the greedy output of the small model, predict whether the
# repeated fraction for `n = 2` is higher or lower than for `n = 8`. Then do the same for a sampled output.

# %%
greedy_out = tiny_run(EXP_PROMPTS[0], 0.0, 0)
sampled_out = tiny_run(EXP_PROMPTS[0], 1.0, 0)
print(f"{'n':>3} {'greedy':>8} {'T=1.0':>8}")
for n in (1, 2, 4, 8, 16):
    print(f"{n:3d} {ft.repeated_ngram_fraction(greedy_out, n):8.2f} {ft.repeated_ngram_fraction(sampled_out, n):8.2f}")

# %% [markdown]
# *Answer.* Short windows repeat in any text: with `n = 1` the question is only "have I seen this character
# before", and the alphabet is small. Long windows repeat only when the text is truly looping. Greedy output
# stays high even for long windows; sampled output drops to nothing. This is why the chapter fixes `n = 4`
# before running: the metric must be chosen in advance, not after seeing which `n` makes the nicest table.

# %%
print("path that ran:", "GPT-2 found (sections 2 and 5b computed)" if HAVE_GPT2 else "from-scratch only (GPT-2 not cached)")
print(f"total notebook run time: {time.time() - T_START:.1f} s")
