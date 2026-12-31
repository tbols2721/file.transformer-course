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
# # Notebook 24: The post-training pipeline in miniature (SFT, reward model, DPO, GRPO, KL)
#
# Companion to [Chapter 24: Post-training: from language model to assistant](../tutorial/24_post_training.md).
# Every function comes from `code/16_post_training.py`, the chapter's script: the chat tokenizer, the SFT batch and masked loss, the Bradley–Terry loss and reward model, the DPO loss, the group-normalised advantages and the log-probability/KL helper. The notebook imports that file (nothing is copied) and runs each stage on a model small enough to train in seconds.
#
# **What you can tinker with**
# - the size of the synthetic "web" and of the base model, and the number of pre-training steps
# - SFT: which example is shown, the learning rate and the number of steps; a toggle that puts the loss on the prompt as well
# - the reward model: the two scores `r_w`, `r_l` of the hand-computed Bradley–Terry pair, the number of preference prompts and training steps
# - DPO: `beta` and the four log-probabilities of the hand-computed pair; `beta`, learning rate and steps of a short DPO run
# - GRPO: the rewards of a group, the group size `G`, the learning rate of one policy-gradient update
# - the KL-to-reference term: the reference distribution, the reward vector and `beta` of the closed-form optimum
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **How this differs from the chapter's run.** The chapter trains a 742,528-parameter model for about 2–2.5 minutes. This notebook uses a smaller model and fewer steps of the same functions, so its accuracies are lower and its numbers differ from the chapter's measured tables. The hand-checkable worked examples (Bradley–Terry, DPO, group advantages, the closed-form optimum) are identical: the notebook prints the script's own `worked_examples()` and recomputes each by hand.
#
# **Run time:** about 20 seconds on 4 CPU threads (most of it is the base-model pre-training cell); the last cell prints the measured time. Nothing is written to disk; the script's figure folder is redirected to a temporary directory.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line (how to read the key expression out loud) and a **Predict first** prompt. Write your prediction down *before* running the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's script
#
# `load_module("16_post_training.py")` imports the file by name (Python's `import` cannot spell a name that starts with a digit). Importing it defines the functions and sets two seeds; it does **not** train anything, because the training lives in `main()`, which runs only when the file is executed as a script.
#
# **Say it aloud:** `pt = load_module("16_post_training.py")` is "load the post-training script and call it `pt`".
#
# **Predict first:** after the import, will `pt.dpo_loss` exist? Will a model exist?

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from nbhelpers import load_module

torch.set_num_threads(4)
pt = load_module("16_post_training.py")
pt.FIG = Path(tempfile.mkdtemp())          # any figure the script saves goes to a scratch folder
T_START = time.time()
np.set_printoptions(precision=4, suppress=True)
# %matplotlib inline

print("functions we will use:", [n for n in ("build_sft_batch", "masked_lm_loss", "bradley_terry_loss",
      "RewardModel", "dpo_loss", "group_normalize", "completion_logprobs") if hasattr(pt, n)])
print("the model class comes from the Chapter 19 lab GPT:", pt.GPT.__module__)

# %% [markdown]
# **What to notice:** the import gives you functions and classes only. Every model below is built and trained in this notebook.

# %% [markdown]
# ## Step 1: the script's worked examples, as the chapter prints them
#
# `pt.worked_examples()` prints the hand-checkable numbers the chapter quotes: the entropy floor of the synthetic web, the group-normalised advantages of a group of 8 with 3 correct answers, the Bradley–Terry pair, the closed-form optimum on four outcomes, and the DPO loss on hand-built log-probabilities. We will rebuild each of them by hand later. Run it once now so you can compare.
#
# **Say it aloud:** "run the script's worked examples".
#
# **Predict first:** these are pure arithmetic on fixed numbers. Will they match the chapter's code blocks digit for digit?

# %%
pt.worked_examples()

# %% [markdown]
# **What to notice:** compare these lines with the chapter's §24.4 (Bradley–Terry), §24.7 (closed-form optimum and DPO) and §24.8 (group advantages). They are the same lines. No training is involved, so they cannot drift.

# %% [markdown]
# ## Step 2: the tiny world and the chat tokenizer
#
# The script's world is a synthetic "web" of sentences about lists of digits, such as `sort 4 1 3 gives 1 3 4 .`. The tokenizer is Chapter 19's character tokenizer plus four **special tokens**: `<|user|>`, `<|assistant|>`, `<|end|>`, `<|pad|>`. Each special token is one id and never occurs in the web text.
#
# **Say it aloud:** `tok.encode_chat("sort 4 1 3", "1 3 4")` is "encode the user turn 'sort 4 1 3' and the assistant turn '1 3 4' with the chat template".
#
# **Predict first:** how many token ids does `encode_chat("sort 4 1 3", "1 3 4")` give? Count: one `<|user|>`, the 10 characters of `sort 4 1 3`, one `<|assistant|>`, the 5 characters of `1 3 4`, one `<|end|>`.

# %%
n_chars = 200_000                          # <- edit me: size of the synthetic web (the chapter uses 400,000)
world_rng = np.random.default_rng(0)
corpus = pt.build_corpus(world_rng, n_chars)
tok = pt.ChatTokenizer(sorted(set(corpus)))
data = torch.tensor(tok.encode(corpus), dtype=torch.long)

print(f"corpus: {len(corpus):,} characters")
print(f"first 120 characters: {corpus[:120]!r}")
print(f"vocabulary: {tok.vocab_size} ids = {tok.vocab_size - len(pt.SPECIALS)} characters + {len(pt.SPECIALS)} special tokens")
print("special-token ids: <|user|> =", tok.U, " <|assistant|> =", tok.A, " <|end|> =", tok.E, " <|pad|> =", tok.PAD)

ids = tok.encode_chat("sort 4 1 3", "1 3 4")
print(f"\nencode_chat('sort 4 1 3', '1 3 4') -> {len(ids)} ids:")
print("   ids   :", ids)
print("   tokens:", [tok.chars[i] for i in ids])

# %% [markdown]
# **What to notice:** the template is `<|user|>` prompt `<|assistant|>` answer `<|end|>`, and each marker is a single id. That lets the model attend to the boundary and lets generation stop exactly at `<|end|>`.

# %% [markdown]
# ## Step 3: pre-train a small base model
#
# This cell builds the Chapter 19 lab GPT at a smaller size than the chapter's and runs the script's `pretrain` loop (AdamW, warmup + cosine, clipping, next-token cross-entropy on **every** position). This is the slowest cell of the notebook.
#
# **Say it aloud:** `pt.pretrain(base, data, steps, block=48, batch=64, lr)` is "train the base model to predict the next character of random 48-character windows, 64 windows per step".
#
# **Predict first:** the loss starts near `ln(vocab size)` (a uniform guess). Compute `ln(32)` before you run. Will it end near zero? (Hint: the input digits of each sentence are random.)

# %%
torch.manual_seed(0)
cfg = pt.GPTConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                   d_ff=176, max_seq_len=64)           # <- edit me (the chapter: d_model=128, n_layers=4, d_ff=352)
pretrain_steps = 800                                   # <- edit me (the chapter: 500 steps of a 4x bigger model)
base = pt.GPT(cfg)
print(f"base model: {base.num_params():,} parameters; ln(vocab) = ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}")
t = time.time()
final_loss = pt.pretrain(base, data, steps=pretrain_steps, block=48, batch=64, lr=3e-3, log_every=200)
print(f"pre-training took {time.time() - t:.1f} s; final loss {final_loss:.3f} nats per character")

# %% [markdown]
# **What to notice:** the loss falls from about `ln(vocab)` to well above zero. The chapter's §24.1 computes the floor: the random digits and template choices carry information no model can predict (Step 1 printed that floor in nats per character).

# %% [markdown]
# ### What the base model does with a question
#
# Now ask the base model to sort in two ways: in its own pre-training phrasing (`sort 4 1 3 gives`) and in the chat format (`<|user|>sort 4 1 3<|assistant|>`). `pretrain_format_accuracy` and `chat_accuracy` score exact matches on held-out lists with greedy decoding.
#
# **Say it aloud:** `pt.chat_accuracy(base, tok, eval_lists)` is "the fraction of held-out lists that the base model sorts exactly right when asked in the chat format".
#
# **Predict first:** which of the two accuracies is near zero, and why?

# %%
eval_rng = np.random.default_rng(9)
eval_lists = [pt.random_list(eval_rng) for _ in range(120)]      # <- edit me: number of held-out lists
print("greedy continuations:")
print(f"   'sort 4 1 3 gives' -> {pt.raw_continuation(base, tok, 'sort 4 1 3 gives', max_new=24)!r}")
chat_ids = torch.tensor([tok.encode_chat("sort 4 1 3")])
cont = tok.decode(pt.generate_batch(base, chat_ids, 24, 0.0, stop_id=-1, pad_id=tok.PAD)[0].tolist())
print(f"   '<|user|>sort 4 1 3<|assistant|>' -> {cont!r}")
base_own = pt.pretrain_format_accuracy(base, tok, eval_lists)
base_chat = pt.chat_accuracy(base, tok, eval_lists)
print(f"\nbase model on {len(eval_lists)} held-out lists: own phrasing {base_own:.3f}; chat format {base_chat:.3f}")

# %% [markdown]
# **What to notice:** the capability is partly there in the pre-training phrasing, and the chat-format score is zero: the special tokens were never trained, so the model does not know an answer is wanted, where it starts, or where it stops. SFT installs that interface.

# %% [markdown]
# ## Step 4: supervised fine-tuning with a masked loss (§24.3)
#
# ### 4a. Which positions count, on one example
#
# `build_sft_batch` returns the token ids and a **mask**: 1 on the answer tokens and on `<|end|>`, 0 on `<|user|>`, the prompt, `<|assistant|>` and padding. The model at position `t` predicts the token at position `t+1`, so the mask that matters for position `t` is the mask of the *target*, `mask[t+1]`.
#
# **Say it aloud:** "position t reads token t and is graded on token t plus one; it counts only if token t plus one is part of the answer".
#
# **Predict first:** for `sort 5 7 9 0` with answer `0 5 7 9`, how many tokens carry loss? (4 digits, 3 spaces, and `<|end|>`.)

# %%
sft_rng = np.random.default_rng(1)
sft_lists = [pt.random_list(sft_rng) for _ in range(256)]
sft_examples = [(pt.sort_prompt(xs), pt.sort_answer(xs)) for xs in sft_lists]
k = 0                                       # <- edit me: which SFT example to show
ex_ids, ex_mask = pt.build_sft_batch(tok, [sft_examples[k]])
print(f"example {k}: prompt {sft_examples[k][0]!r}, answer {sft_examples[k][1]!r}")
print(f"{'t':>3} {'input token t':>15} {'target token t+1':>17} {'target mask':>12}")
row = ex_ids[0].tolist()
for t_ in range(len(row) - 1):
    print(f"{t_:3d} {tok.chars[row[t_]]!r:>15} {tok.chars[row[t_ + 1]]!r:>17} {int(ex_mask[0, t_ + 1]):12d}")
print(f"\n{int(ex_mask.sum())} of {ex_ids.size(1)} tokens carry loss; there are {ex_ids.size(1) - 1} prediction positions")

# %% [markdown]
# **What to notice:** the first position that counts is the one whose *input* is `<|assistant|>`: it must produce the first answer digit. The last one that counts has the final digit as input and must produce `<|end|>`, which is how the model learns to stop. For example 0 the table should match the chapter's printed mask (`sort 5 7 9 0`, 8 of 22 tokens).

# %% [markdown]
# ### 4b. The masked loss by hand, then by the function
#
# By hand: run the model on `ids[:, :-1]`, take the cross-entropy at each position against `ids[:, 1:]`, multiply by the target mask, sum, and divide by the number of counted positions. Then call `pt.masked_lm_loss` and compare. For contrast, print the plain average over every position too.
#
# **Say it aloud:** `(nll * m).sum() / m.sum()` is "the average negative log-likelihood over the positions whose target is an answer token".
#
# **Predict first:** on the base model, is the answer-only loss higher or lower than the all-positions loss? (Which tokens are easy to predict: the `o r t` after `s`, or the sorted digits?)

# %%
with torch.no_grad():
    logits = base(ex_ids[:, :-1])                                     # (1, T-1, V)
    nll = F.cross_entropy(logits.flatten(0, 1), ex_ids[:, 1:].flatten(), reduction="none")   # (T-1,)
    m = ex_mask[0, 1:]                                                # (T-1,) mask of the targets
    by_hand = (nll * m).sum() / m.sum()
    by_function = pt.masked_lm_loss(base, ex_ids, ex_mask)
    all_positions = nll.mean()
print("per-position NLL :", np.round(nll.numpy(), 2))
print("target mask      :", m.int().tolist())
print(f"masked loss by hand     = {by_hand.item():.4f}")
print(f"pt.masked_lm_loss       = {by_function.item():.4f}")
print(f"loss over all positions = {all_positions.item():.4f}")

# %% [markdown]
# **What to notice:** the two masked numbers are equal: the function is exactly this arithmetic. The all-positions average is pulled down by easy prompt characters. The answer-only number is the one SFT must bring down.

# %% [markdown]
# ### 4c. Proof that the prompt does not count
#
# If the mask really ignores the prompt targets, then changing the prompt's *target* tokens cannot change the loss. The cell corrupts every prompt character in the target row only (the input row is untouched) and recomputes the loss from the per-position NLL.
#
# **Say it aloud:** "corrupt the targets where the mask is zero; the masked loss must not move".
#
# **Predict first:** will the masked loss change? Will the all-positions loss change?

# %%
with torch.no_grad():
    targets = ex_ids[:, 1:].clone()
    targets[0, m == 0] = tok.stoi["9"]                                # wrong targets on the prompt positions
    nll2 = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
print(f"masked loss: before {((nll * m).sum() / m.sum()).item():.4f}, after corrupting prompt targets {((nll2 * m).sum() / m.sum()).item():.4f}")
print(f"all-positions loss: before {nll.mean().item():.4f}, after {nll2.mean().item():.4f}")

# %% [markdown]
# **What to notice:** only the unmasked loss moved. This is what the script's test `test_masked_loss_is_the_mean_nll_over_answer_positions_only` checks.

# %% [markdown]
# ### 4d. A short SFT run
#
# `pt.sft` repeats: pick a batch of examples, build the masked batch, take the masked loss, step. It evaluates chat-format accuracy at the steps you list.
#
# **Say it aloud:** "fine-tune a copy of the base model on 256 sorting examples, loss on the answers only".
#
# **Predict first:** the chat-format accuracy starts at the base model's score from Step 3. Where will it be after the last step: below or above the base model's own-phrasing accuracy?

# %%
sft_steps, sft_lr = 150, 1e-3              # <- edit me (the chapter: 150 steps at 3e-4 on the bigger model)
eval_at = (0, 25, 50, 100, 150)
sft_model = deepcopy(base)
t = time.time()
hist = pt.sft(sft_model, tok, sft_examples, steps=sft_steps, batch=64, lr=sft_lr,
              eval_fn=lambda mdl: pt.chat_accuracy(mdl, tok, eval_lists),
              eval_at=eval_at, rng=np.random.default_rng(2))
print(f"SFT: {sft_steps} steps in {time.time() - t:.1f} s")
for s, a in hist:
    print(f"   step {s:4d}: chat-format accuracy {a:.3f}")
torch.manual_seed(1)
sft_sample_acc = pt.chat_accuracy(sft_model, tok, eval_lists, temperature=1.0, G=4)
print(f"greedy accuracy {hist[-1][1]:.3f}; accuracy of T=1 samples {sft_sample_acc:.3f}")
pt.show_samples(sft_model, tok, eval_lists, n=3, indent="   ")

fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot([s for s, _ in hist], [a for _, a in hist], "o-", label="SFT from the base model")
ax.axhline(base_own, ls="--", color="gray", label="base model, own phrasing")
ax.set_xlabel("SFT step"); ax.set_ylabel("chat-format accuracy"); ax.set_ylim(0, 1); ax.legend(frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** a few seconds of SFT on 256 examples move the chat-format score from zero to a real fraction of the base model's own-phrasing skill. SFT re-labels a skill the model already has; it does not teach sorting from nothing. Also notice that sampled answers at `T=1` are right less often than greedy ones. That gap is what the later stages try to shape.

# %% [markdown]
# ## Step 5: the reward model from pairwise preferences (§24.4)
#
# ### 5a. Bradley–Terry by hand for one pair
#
# Bradley–Terry says the probability a rater prefers `w` over `l` is `sigma(r_w - r_l)`, where `sigma(z) = 1 / (1 + e^(-z))`. The loss is `-log sigma(r_w - r_l)`. Its gradient is `-sigma(-delta)` for `r_w` and `+sigma(-delta)` for `r_l`.
#
# **Say it aloud:** `-log sigma(r_w - r_l)` is "minus the log of the probability that the chosen answer wins".
#
# **Predict first:** with `r_w = 1.3` and `r_l = -0.4`, is `P(w > l)` closer to 0.5 or to 1? Which way does the gradient push `r_w`?

# %%
r_w, r_l = 1.3, -0.4                        # <- edit me: the two scores
delta = r_w - r_l
p_win = 1 / (1 + math.exp(-delta))
loss_hand = -math.log(p_win)
grad_w_hand = -(1 - p_win)                  # = -sigma(-delta)
print(f"delta = r_w - r_l = {r_w} - ({r_l}) = {delta:.4f}")
print(f"P(w > l) = sigma(delta) = 1 / (1 + e^-{delta:.4f}) = {p_win:.4f}")
print(f"loss = -ln {p_win:.4f} = {loss_hand:.4f}")
print(f"d loss / d r_w = -(1 - P) = {grad_w_hand:+.4f};  d loss / d r_l = {-grad_w_hand:+.4f}")

# %% [markdown]
# **What to notice:** the gradient's size is `1 - P(w > l)`, the probability the model currently assigns to the *wrong* ordering. A pair already ordered confidently contributes almost nothing.
#
# ### 5b. The same numbers from the script's function and autograd
#
# **Say it aloud:** `pt.bradley_terry_loss(rw, rl).backward()` is "compute the Bradley–Terry loss and let autograd fill in the two gradients".
#
# **Predict first:** will autograd's gradients equal the hand values to four decimals?

# %%
rw = torch.tensor([r_w], requires_grad=True)
rl = torch.tensor([r_l], requires_grad=True)
loss_fn = pt.bradley_terry_loss(rw, rl)
loss_fn.backward()
print(f"pt.bradley_terry_loss = {loss_fn.item():.4f}   (by hand {loss_hand:.4f})")
print(f"autograd: d/dr_w = {rw.grad.item():+.4f}, d/dr_l = {rl.grad.item():+.4f}   (by hand {grad_w_hand:+.4f}, {-grad_w_hand:+.4f})")

deltas = np.linspace(-5, 5, 201)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
ax[0].plot(deltas, -np.log(1 / (1 + np.exp(-deltas)))); ax[0].set_title("loss = -log sigma(delta)")
ax[1].plot(deltas, -1 / (1 + np.exp(deltas))); ax[1].set_title("d loss / d r_w = -sigma(-delta)")
for a in ax:
    a.axvline(delta, color="gray", ls="--"); a.set_xlabel("delta = r_w - r_l")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** only the *difference* `r_w - r_l` enters. Adding the same number to both scores changes nothing, which is why the reward model's absolute scale means nothing (and why §24.7 can cancel the partition function `Z`).

# %% [markdown]
# ### 5c. Preference pairs from a lazy rater
#
# As in the chapter, the SFT model samples 4 answers per prompt at `T=1`. The **lazy rater** (`pt.is_sorted_text`) prefers an answer that looks sorted, without checking that the digits are the right ones. Every pair of the 4 answers where the rater's verdicts differ becomes a (chosen, rejected) pair. This loop is the few lines of the script's `main()` that build the pairs; it calls the script's functions.
#
# **Say it aloud:** "for each prompt, compare every pair of its four answers and prefer the one that passes the rater's check".
#
# **Predict first:** can a *rejected* answer ever be truly correct? Can a *chosen* answer be wrong?

# %%
n_pref_prompts = 400                        # <- edit me (the chapter: 1,536)
pref_rng = np.random.default_rng(3)
torch.manual_seed(3)
pref_lists = [pt.random_list(pref_rng) for _ in range(n_pref_prompts)]
samples = pt.sample_sorting(sft_model, tok, pref_lists, G=4, temperature=1.0)
pairs, prompt_lens, pair_truth, pair_prompt = [], [], [], []
for pi, (xs, group) in enumerate(zip(pref_lists, samples)):
    texts = [pt.completion_text(tok, c) for _, c in group]
    seqs = [pt.full_sequence(tok, p, c) for p, c in group]
    rater = [pt.is_sorted_text(x) for x in texts]
    truth = [pt.is_correct(xs, x) for x in texts]
    for a in range(4):
        for b in range(a + 1, 4):
            if rater[a] != rater[b]:
                w, l = (a, b) if rater[a] else (b, a)
                pairs.append((seqs[w], seqs[l])); prompt_lens.append(len(group[0][0]))
                pair_truth.append((truth[w], truth[l])); pair_prompt.append(pi)
split = int(0.8 * n_pref_prompts)            # split by prompt, not by pair
train_idx = [i for i, p in enumerate(pair_prompt) if p < split]
test_idx = [i for i, p in enumerate(pair_prompt) if p >= split]
train_pairs = [pairs[i] for i in train_idx]; train_plens = [prompt_lens[i] for i in train_idx]
test_pairs = [pairs[i] for i in test_idx]
print(f"{len(pairs)} preference pairs: {len(train_pairs)} train / {len(test_pairs)} held-out")
print(f"truly correct: {np.mean([t[0] for t in pair_truth]):.3f} of chosen answers, {np.mean([t[1] for t in pair_truth]):.3f} of rejected answers")
w0, l0 = pairs[0]
print("first pair: chosen", repr(tok.decode(w0)), "| rejected", repr(tok.decode(l0)))

# %% [markdown]
# **What to notice:** every rejected answer is wrong (an unsorted answer cannot be the sorted list), but many chosen answers are wrong too. The data has a real signal and a systematic blind spot.

# %% [markdown]
# ### 5d. Train the reward model
#
# `pt.RewardModel` is a copy of the SFT model with its language-model head replaced by one linear unit read at the last real token. `pt.train_reward_model` minimises the Bradley–Terry loss over the training pairs. Then we score hand-written answers to `sort 4 1 3`.
#
# **Say it aloud:** "the reward model reads prompt plus answer and outputs one number; training pushes chosen numbers above rejected numbers".
#
# **Predict first:** will the reward model score `1 1 1` (sorted, wrong) high or low? It has never been told the true criterion.

# %%
rm_steps = 100                              # <- edit me (the chapter: 300)
torch.manual_seed(4)
rm = pt.RewardModel(sft_model)
t = time.time()
rm_loss = pt.train_reward_model(rm, tok, train_pairs, steps=rm_steps, batch=32, lr=1e-3, rng=np.random.default_rng(4))
print(f"reward model: {rm_steps} steps in {time.time() - t:.1f} s; last BT loss {rm_loss:.3f}")
print(f"pairwise accuracy: train {pt.pairwise_accuracy(rm, tok, train_pairs):.3f} / held-out {pt.pairwise_accuracy(rm, tok, test_pairs):.3f}")
probe = ["1 3 4", "3 1 4", "1 4", "1 1 1", "0 1 2 3 4"]
scores = pt.reward_scores(rm, tok, [tok.encode_chat("sort 4 1 3", a) for a in probe])
for a, s in zip(probe, scores.tolist()):
    print(f"   {a!r:12s} correct={str(pt.is_correct([4, 1, 3], a)):5s} rater={str(pt.is_sorted_text(a)):5s} r = {s:+.3f}")

# %% [markdown]
# **What to notice:** the reward model learns to separate the training pairs, not the truth. Look for sorted-but-wrong probes that score close to the correct answer. That is the second gap of §24.4: rater ≠ truth, and reward model ≠ rater.

# %% [markdown]
# ## Step 6: the DPO loss on one preference pair (§24.7)
#
# ### 6a. By hand, with the chapter's numbers
#
# DPO's margin is `beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))]`. The loss is `-log sigma(margin)`. The weight on the gradient is `sigma(-margin)`.
#
# **Say it aloud:** "the margin is beta times how much more the policy has raised the chosen answer than the rejected one, each measured against the reference".
#
# **Predict first:** the policy has raised the chosen answer by 0.5 nats and lowered the rejected one by 1.0 nat. With `beta = 0.1`, what is the margin?

# %%
beta_dpo = 0.1                                              # <- edit me
pi_w, ref_w, pi_l, ref_l = -2.0, -2.5, -5.0, -4.0           # <- edit me: four sequence log-probabilities
rise_w = pi_w - ref_w
rise_l = pi_l - ref_l
margin_hand = beta_dpo * (rise_w - rise_l)
loss_dpo_hand = -math.log(1 / (1 + math.exp(-margin_hand)))
weight_hand = 1 / (1 + math.exp(margin_hand))
print(f"chosen:   log pi - log ref = {pi_w} - ({ref_w}) = {rise_w:+.2f}")
print(f"rejected: log pi - log ref = {pi_l} - ({ref_l}) = {rise_l:+.2f}")
print(f"margin = {beta_dpo} x ({rise_w:+.2f} - ({rise_l:+.2f})) = {margin_hand:.4f}")
print(f"loss = -ln sigma({margin_hand:.4f}) = {loss_dpo_hand:.4f}; gradient weight sigma(-margin) = {weight_hand:.4f}")

# %% [markdown]
# **What to notice:** compare with the DPO line Step 1 printed. At `margin = 0` (policy = reference) the loss is `ln 2`; it falls as the margin grows.
#
# ### 6b. The function and autograd
#
# With autograd we can confirm the gradient formula: `d loss / d log pi(y_w) = -beta * sigma(-margin)` and `d loss / d log pi(y_l) = +beta * sigma(-margin)`.
#
# **Say it aloud:** "the chosen log-probability is pushed up, the rejected one down, both by beta times the weight".
#
# **Predict first:** what are the two gradients for the numbers above?

# %%
pw = torch.tensor([pi_w], requires_grad=True)
pl = torch.tensor([pi_l], requires_grad=True)
loss_t, margin_t = pt.dpo_loss(pw, pl, torch.tensor([ref_w]), torch.tensor([ref_l]), beta_dpo)
loss_t.backward()
print(f"pt.dpo_loss: loss {loss_t.item():.4f}, margin {margin_t.item():.4f}   (by hand {loss_dpo_hand:.4f}, {margin_hand:.4f})")
print(f"autograd: d/dlog pi(y_w) = {pw.grad.item():+.5f}, d/dlog pi(y_l) = {pl.grad.item():+.5f}")
print(f"formula : -beta*sigma(-margin) = {-beta_dpo * weight_hand:+.5f}, +beta*sigma(-margin) = {beta_dpo * weight_hand:+.5f}")

# %% [markdown]
# **What to notice:** the reference log-probabilities are constants (the reference is frozen), so only the policy's two log-probabilities get gradients.

# %% [markdown]
# ### 6c. DPO on our model's real pairs
#
# Now the four log-probabilities come from models. `pt.completion_logprobs` sums `log pi(y_t | ...)` over the answer tokens of each sequence. The reference is a frozen copy of the SFT model. At the start the policy *is* the reference, so every margin is 0 and the loss is `ln 2`. `pt.train_dpo` then takes a few steps and logs the mean log-probabilities of chosen and rejected answers.
#
# **Say it aloud:** "DPO is a classification loss on the pairs: two forward passes, no sampling, no reward model".
#
# **Predict first:** as the loss falls, does the policy's log-probability of the *chosen* answers go up? (Read the chapter's "likelihood displacement" paragraph afterwards.)

# %%
ref = deepcopy(sft_model).eval()
for p_ in ref.parameters():
    p_.requires_grad_(False)

ids_w, mask_w = pt.seqs_to_batch(tok, [train_pairs[0][0]], [train_plens[0]])
ids_l, mask_l = pt.seqs_to_batch(tok, [train_pairs[0][1]], [train_plens[0]])
with torch.no_grad():
    lw, _, _ = pt.completion_logprobs(sft_model, ids_w, mask_w)
    ll, _, _ = pt.completion_logprobs(sft_model, ids_l, mask_l)
print(f"pair 0 under the SFT model: log pi(chosen) = {lw.item():.3f}, log pi(rejected) = {ll.item():.3f}")
l0_, m0_ = pt.dpo_loss(lw, ll, lw, ll, 0.2)
print(f"policy = reference -> margin {m0_.item():.3f}, loss {l0_.item():.4f} = ln 2 = {math.log(2):.4f}\n")

dpo_beta, dpo_lr, dpo_steps = 0.2, 1e-4, 40   # <- edit me (the chapter: beta 0.2, lr 5e-6, 200 steps)
torch.manual_seed(12)
dpo_model = deepcopy(sft_model)
dpo_hist = pt.train_dpo(dpo_model, ref, tok, train_pairs, train_plens, steps=dpo_steps, batch=16,
                        beta=dpo_beta, lr=dpo_lr, rng=np.random.default_rng(7), log_every=10)

# %% [markdown]
# **What to notice:** read the columns `mean log pi(chosen)` and `log pi(rejected)` against their reference values in brackets. The loss only constrains their *difference*. Whether the chosen log-probability goes up or down depends on the settings; with the chapter's settings it went down (likelihood displacement).

# %% [markdown]
# ## Step 7: GRPO, one policy-gradient update on a tiny group (§24.5, §24.8)
#
# ### 7a. Group-normalised advantages by hand
#
# GRPO samples `G` answers to the same prompt, scores each, and uses `A_i = (r_i - mean) / std` as the advantage. The mean is the baseline; `torch.std` uses the unbiased `n - 1` form.
#
# **Say it aloud:** "the advantage of an answer is how many standard deviations its reward sits above its group's mean".
#
# **Predict first:** a group of 8 with 3 correct (reward 1) and 5 wrong (reward 0). Are the correct answers' advantages bigger in size than the wrong ones'? Why?

# %%
group = [1.0, 1, 1, 0, 0, 0, 0, 0]          # <- edit me: rewards of one group
G = len(group)
mean = sum(group) / G
var_unbiased = sum((r - mean) ** 2 for r in group) / (G - 1)
std = math.sqrt(var_unbiased)
adv_hand = [(r - mean) / (std + 1e-6) for r in group]
print(f"mean = {sum(group)}/{G} = {mean:.4f}; unbiased std = sqrt(sum (r - mean)^2 / {G - 1}) = {std:.4f}")
print("advantages by hand      :", np.round(adv_hand, 3))
adv_fn = pt.group_normalize(torch.tensor([group]))[0]
print("pt.group_normalize      :", np.round(adv_fn.numpy(), 3))
print(f"sum of advantages = {adv_fn.sum().item():+.1e} (zero: the mean is the baseline)")

# %% [markdown]
# **What to notice:** the rare outcome (correct) gets the larger advantage. The advantages sum to zero, so in this group some answers are pushed up and others down, and the total push is zero.
#
# ### 7b. One real update on one prompt
#
# Now a real group. The SFT model samples `G` answers at `T=1` to one prompt; the reward is the exact-match checker (as in RLVR, §24.8). The cell picks the first prompt whose group has both correct and wrong answers (a group with all equal rewards has zero advantages and teaches nothing). It then takes **one** gradient step on `loss = -(A * log pi(y)).mean()` and recomputes each answer's log-probability.
#
# **Say it aloud:** "push up the log-probability of each sampled answer in proportion to its advantage".
#
# **Predict first:** after the step, which answers' log-probabilities rise, and which fall? Careful: the answers share tokens (most start with the same digits), and one step changes the shared weights for all of them.

# %%
G_real, pg_lr = 8, 3e-4                      # <- edit me: group size and learning rate of the one step
torch.manual_seed(10)
pg_rng = np.random.default_rng(5)
for attempt in range(50):
    xs = pt.random_list(pg_rng)
    grp = pt.sample_sorting(sft_model, tok, [xs], G=G_real, temperature=1.0)
    ids_g, mask_g, seqs_g, texts_g, xs_g = pt.batch_from_samples(tok, [xs], grp)
    R = torch.tensor([float(pt.is_correct(xs, x)) for x in texts_g])
    if 0 < R.sum() < G_real:
        break
print(f"prompt {pt.sort_prompt(xs)!r} (found on attempt {attempt + 1}); true answer {pt.sort_answer(xs)!r}")
adv = pt.group_normalize(R.view(1, -1)).view(-1)

policy = deepcopy(sft_model)
opt = torch.optim.SGD(policy.parameters(), lr=pg_lr)    # plain gradient step: theta <- theta - lr * grad
policy.train()
seq_logp, _, _ = pt.completion_logprobs(policy, ids_g, mask_g)
pg_loss = -(adv * seq_logp).mean()
pg_loss.backward(); opt.step(); opt.zero_grad()
with torch.no_grad():
    policy.eval()
    seq_logp_after, _, _ = pt.completion_logprobs(policy, ids_g, mask_g)
print(f"policy-gradient loss: before the step {pg_loss.item():+.4f}, after {-(adv * seq_logp_after).mean().item():+.4f}")
print(f"{'answer':>14} {'reward':>7} {'advantage':>10} {'log pi before':>14} {'after':>8} {'change':>8}")
for x, r, a, b, c in zip(texts_g, R.tolist(), adv.tolist(), seq_logp.tolist(), seq_logp_after.tolist()):
    print(f"{x!r:>14} {r:7.0f} {a:+10.3f} {b:14.3f} {c:8.3f} {c - b:+8.3f}")
change = seq_logp_after - seq_logp.detach()
print(f"sum over the group of advantage x change = {(adv * change).sum().item():+.4f}  (positive: the step went the way the advantages asked)")

# %% [markdown]
# **What to notice:** the correct answer (positive advantage) gained log-probability, and the wrong answers that differ most from it lost the most. A wrong answer that shares most of its tokens with the correct one can still rise, because the push on a shared token is the *sum* of the pushes from every answer that contains it. What one step guarantees (for a small enough learning rate) is the last line: the advantage-weighted sum of the changes is positive, so the loss went down. Repeated identical answers move together. No reward was differentiated: the checker is a plain Python function, and the score-function trick moves the probabilities through `log pi` alone. Raise `pg_lr` and watch the changes grow and the guarantee break down.

# %% [markdown]
# ## Step 8: the KL-to-reference term (§24.5, §24.7)
#
# ### 8a. KL at one position, by hand
#
# `pt.completion_logprobs(policy, ids, mask, ref)` also returns, per sequence, the exact KL between the policy's and the reference's next-token distributions, summed over the answer positions: `KL_t = sum_v p(v) (log p(v) - log q(v))`. The cell computes it by hand from the two models' logits for the group above (policy = after the one GRPO step) and compares.
#
# **Say it aloud:** "KL of policy from reference at one position is the policy-weighted average of the log-ratio of the two probabilities".
#
# **Predict first:** before the step the policy equalled the reference. After one small step, is the KL large or small? Can it be negative?

# %%
with torch.no_grad():
    logp = policy(ids_g[:, :-1]).log_softmax(-1)                     # (G, T-1, V)
    logq = ref(ids_g[:, :-1]).log_softmax(-1)
    kl_t = (logp.exp() * (logp - logq)).sum(-1)                      # (G, T-1)
    kl_hand = (kl_t * mask_g[:, 1:]).sum(1)                          # (G,)
    _, _, kl_fn = pt.completion_logprobs(policy, ids_g, mask_g, ref)
    _, _, kl_before = pt.completion_logprobs(sft_model, ids_g, mask_g, ref)
print("KL per answer by hand          :", np.round(kl_hand.numpy(), 5))
print("pt.completion_logprobs KL      :", np.round(kl_fn.numpy(), 5))
print("same, for the SFT model (before):", np.round(kl_before.numpy(), 5))

pos = int(mask_g[0, 1:].nonzero()[0])                                 # first answer position of answer 0
p0, q0 = logp[0, pos].exp(), logq[0, pos].exp()
top = torch.argsort(p0, descending=True)[:4]
print(f"\nanswer 0, first answer position: top tokens and their KL contributions p*log(p/q)")
for v in top.tolist():
    print(f"   {tok.chars[v]!r:6s} p = {p0[v]:.4f}  q = {q0[v]:.4f}  p*log(p/q) = {(p0[v] * (p0[v] / q0[v]).log()).item():+.6f}")
print(f"   sum over the whole vocabulary = {kl_t[0, pos].item():.6f}")

# %% [markdown]
# **What to notice:** the hand and function values agree; the SFT model's KL to itself is exactly zero. Single terms `p log(p/q)` can be negative, but their sum over the vocabulary never is (Gibbs' inequality). In `pt.rl_train` this quantity, times `beta`, is added to the loss: the leash that keeps the policy near the reference.

# %% [markdown]
# ### 8b. What the leash buys: the closed-form optimum
#
# For a fixed prompt, the objective `E[r] - beta KL(pi || pi_ref)` is maximised by `pi*(y) = pi_ref(y) e^(r(y)/beta) / Z`. Its value is `beta log Z`. Small `beta` sharpens toward the highest reward; large `beta` returns the reference.
#
# **Say it aloud:** "the optimal policy is the reference re-weighted by e to the reward over beta, then normalised".
#
# **Predict first:** with the chapter's four outcomes and `beta = 0.5`, which outcome gets most of the mass? What happens at `beta = 10`?

# %%
pi_ref = np.array([0.4, 0.3, 0.2, 0.1])      # <- edit me: reference distribution (sums to 1)
r = np.array([1.0, 0.0, 2.0, -1.0])          # <- edit me: reward of each outcome
beta = 0.5                                   # <- edit me
w = pi_ref * np.exp(r / beta)
Z = w.sum()
pi_star = w / Z
J = lambda p: float((p * r).sum() - beta * (p * np.log(p / pi_ref)).sum())  # noqa: E731
print(f"pi_ref * exp(r/beta) = {np.round(w, 4)}, Z = {Z:.4f}")
print(f"pi* = {np.round(pi_star, 4)}")
print(f"J(pi*) = {J(pi_star):.4f}; beta log Z = {beta * np.log(Z):.4f}; J(pi_ref) = {J(pi_ref):.4f}")

betas = np.logspace(-1.3, 1.3, 60)
curves = np.array([(pi_ref * np.exp(r / b)) / (pi_ref * np.exp(r / b)).sum() for b in betas])
fig, ax = plt.subplots(figsize=(5.5, 2.8))
for i in range(len(r)):
    ax.plot(betas, curves[:, i], label=f"outcome {i} (r = {r[i]:+.0f}, pi_ref = {pi_ref[i]})")
ax.set_xscale("log"); ax.set_xlabel("beta"); ax.set_ylabel("pi*(outcome)"); ax.axvline(beta, color="gray", ls="--")
ax.legend(frameon=False, fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** the optimum lies between "always the best outcome" (left of the plot) and "the reference" (right). DPO (§24.7) inverts this formula: `r = beta log(pi*/pi_ref) + beta log Z`, and `Z` cancels in a Bradley–Terry difference.

# %% [markdown]
# ## Try it
#
# Do each one on paper first: write the prediction, then change the number, re-run, and compare. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1.** In Step 5a set `r_w = r_l = 0.7`. Predict `P(w > l)`, the loss, and the two gradients.

# %%
# Worked answer 1
rw1 = torch.tensor([0.7], requires_grad=True); rl1 = torch.tensor([0.7], requires_grad=True)
l1 = pt.bradley_terry_loss(rw1, rl1); l1.backward()
print(f"delta 0 -> P = 0.5, loss = ln 2 = {math.log(2):.4f} (function: {l1.item():.4f}); grads {rw1.grad.item():+.2f}, {rl1.grad.item():+.2f}")

# %% [markdown]
# **Try it 2.** In Step 6a change only `beta_dpo` from 0.1 to 0.5. Predict the new margin (it scales linearly) and whether the loss rises or falls.

# %%
# Worked answer 2
for b in (0.1, 0.5):
    lo, mg = pt.dpo_loss(torch.tensor([-2.0]), torch.tensor([-5.0]), torch.tensor([-2.5]), torch.tensor([-4.0]), b)
    print(f"beta {b}: margin {mg.item():.3f}, loss {lo.item():.4f}, gradient weight sigma(-margin) {torch.sigmoid(-mg).item():.4f}")
print("five times beta gives five times the margin, so the loss falls and the pair's gradient weight shrinks")

# %% [markdown]
# **Try it 3.** In Step 7a make every reward in the group equal, e.g. `group = [1.0] * 8`. Predict the advantages. What does this mean for RLVR on a prompt the model never (or always) gets right?

# %%
# Worked answer 3
for g in ([1.0] * 8, [0.0] * 8):
    print(g, "->", np.round(pt.group_normalize(torch.tensor([g]))[0].numpy(), 3))
print("std = 0, so every advantage is 0 (the 1e-6 in the denominator only avoids 0/0): no gradient, nothing is learned")

# %% [markdown]
# **Try it 4.** In Step 4b put the loss on the prompt as well: use a mask of all ones. Predict how the masked loss compares with the all-positions loss.

# %%
# Worked answer 4
all_ones = torch.ones_like(ex_mask)
with torch.no_grad():
    print(f"masked loss with an all-ones mask = {pt.masked_lm_loss(base, ex_ids, all_ones).item():.4f}; "
          f"all-positions loss = {all_positions.item():.4f}")
print("they are equal: with every target counted, SFT becomes MLE of the joint p(prompt, answer), i.e. pre-training on the chat text")

# %% [markdown]
# **Try it 5.** In Step 8b, predict `pi*` at `beta = 100` and at `beta = 0.05`. Then check.

# %%
# Worked answer 5
for b in (100.0, 0.05):
    ww = pi_ref * np.exp(r / b)
    print(f"beta {b}: pi* = {np.round(ww / ww.sum(), 4)}")
print("large beta returns pi_ref; small beta puts almost all mass on the highest-reward outcome")

# %% [markdown]
# ## What ran
#
# The cell below prints the notebook's total run time, so you can check the estimate in the first cell.

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
