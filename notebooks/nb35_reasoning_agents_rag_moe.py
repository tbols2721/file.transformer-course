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
# # Notebook 35: Mixture-of-experts, retrieval, reasoning and agents — each mechanism small enough to check by hand
#
# Companion to [Chapter 35: After the paper II: reasoning, agents, retrieval, and mixture-of-experts](../tutorial/35_reasoning_agents_rag_moe.md).
# The functions and classes come from the chapter's script `code/19_moe_rag_agents.py` (imported here as `m`):
# `m.MoEFFN`, `m.balance_loss`, `m.make_model`, `m.train_lm`, `m.routing_fractions`, `m.chunk_words`, `m.BM25`,
# `m.Retriever`, `m.extract_number`, `m.majority_vote`, `m.calculator`, `m.react`, `m.ScriptedLLM`, `m.scratchpad`,
# `m.add_reward`, `m.mutual_knn`. Nothing is copied. Each mechanism is first worked by hand in plain Python and then
# compared with the chapter's function.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the router's scores for one token, and how many experts it may use (§35.2)
# - the size of a mixture-of-experts layer and a batch of tokens sent through it (§35.2)
# - the router scores of a small batch, to see the load-balancing loss rise and fall; the capacity factor (§35.3)
# - the seed and the number of training steps of a balanced and an unbalanced model (§35.4 / 🔬)
# - a small library of passages, the chunk size and overlap, the query, and BM25's two constants (§35.8)
# - a list of sampled answers and the accuracy of a simulated solver, for self-consistency (§35.9)
# - the scripted steps of a ReAct agent and its question (§35.10)
# - the two numbers of an addition with a scratchpad, and the response the reward checker reads (§35.12)
# - how much noise separates two "models" whose representations are compared (§35.15)
# - `FORCE_STAND_IN`, which makes the notebook behave as on a machine without the embedding model
#
# **Run time:** about 10 seconds on a laptop CPU with 4 threads. No network, no GPU, nothing written to disk.
#
# **Which path runs here.** The chapter's full script takes about eight minutes, builds an index of 113 papers and
# uses two downloaded models (a sentence embedder and the 0.6-billion-parameter Qwen3). This notebook does **not**
# rerun that. For every part it runs **the chapter's own functions on small inputs built here**:
#
# - **Mixture-of-experts:** the real `m.MoEFFN` and the real training loop, on the paper's text, for 100 steps
#   (the chapter's 🔬 design). The chapter's larger table is shown as a recorded transcript.
# - **Retrieval:** the real `m.BM25` and `m.Retriever` over eight short passages written in this notebook. The
#   dense embedder is the chapter's MiniLM when its files are in the local cache; otherwise a letter-trigram
#   embedding built here stands in. The chapter's recall table over the full library is shown as recorded.
# - **Reasoning and agents:** the real answer parser, majority vote, calculator and `m.react` loop, driven by
#   **scripted** model outputs and a simulated solver, not by a language model. The chapter's Qwen3 transcripts are
#   shown as recorded.
#
# Every cell prints which path it took, and every recorded transcript is labelled RECORDED.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the chapter's script
#
# The script's file name starts with a digit, so `load_module` (from `nbhelpers.py`) imports it by file name. Three
# details:
#
# 1. The script tells matplotlib to draw into files only; `%matplotlib inline` after the import switches drawing
#    back to the notebook. We never call the script's figure functions, so no figure file is written.
# 2. Two environment variables keep Hugging Face offline.
# 3. `cached(name)` asks whether a model's files are in the local cache, without downloading.
#
# **Say it aloud:** "`m = load_module('19_moe_rag_agents.py')` binds `m` to the chapter's module; `m.MoEFFN` is the
# chapter's mixture-of-experts layer."
#
# **Predict first:** the chapter has four lines of work in its title. Name them.

# %%
import contextlib
import io
import math
import os
import sys
import time
import warnings
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, ".")
from nbhelpers import CODE, load_module

import numpy as np
import torch
import torch.nn.functional as F

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m = load_module("19_moe_rag_agents.py", "moe_rag_agents")
import matplotlib.pyplot as plt

# %matplotlib inline
torch.set_num_threads(4)
np.set_printoptions(precision=4, suppress=True)
T_START = time.perf_counter()
ROOT = CODE.parent

FORCE_STAND_IN = False                           # <- edit me: True = pretend the embedding model is not cached


@contextlib.contextmanager
def quiet():
    """Run library code without its warnings and progress messages (they go to stderr)."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def cached(name):
    """True when this model's config file is in the local Hugging Face cache. Never downloads."""
    if FORCE_STAND_IN:
        return False
    try:
        with quiet():
            from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(name, "config.json"), str)
    except Exception:
        return False


print("chapter script:", os.path.relpath(m.__file__, ROOT))
print("embedding model:", m.EMBED_MODEL, "->", "cached" if cached(m.EMBED_MODEL) else "not cached: a stand-in embedding will be used")
print("language model :", m.LLM_MODEL, "-> never loaded in this notebook; scripted outputs and recorded transcripts instead")
print("the chapter's stages:", "moe, upcycle, rag, react, r1, platonic, timeline")

# %% [markdown]
# **What to notice.** Mixture-of-experts, retrieval, reasoning by prompting and acting with tools, and
# reinforcement learning for reasoning. The notebook follows the same order.

# %% [markdown]
# ## 35.2 Mixture-of-experts: route one token by hand
#
# A Transformer block has a feed-forward network (FFN). A **mixture-of-experts** (MoE) layer replaces it by `E`
# FFNs, the **experts**, and a small **router**. For each token the router computes one score per expert (the
# **logits**), a softmax turns the scores into probabilities, and the token is sent only to the best `k` experts.
#
# - **top-1** (Switch Transformer): the token goes to the single best expert; its output is multiplied by that
#   expert's probability (the **gate**).
# - **top-2** (Mixtral): the token goes to the two best experts; a softmax over *those two scores only* gives two
#   weights that sum to 1.
#
# **Say it aloud:** "p equals softmax of the router logits. Top-one: gate equals p max. Top-two: softmax over the
# two largest logits."
#
# **Predict first:** logits `[1.0, 0.2, -0.5, 0.3]`. Which expert wins? Which two are chosen for top-2, and which of
# them gets more weight?

# %%
router_logits = [1.0, 0.2, -0.5, 0.3]            # <- edit me: one score per expert, for one token
K = 2                                            # <- edit me: how many experts the token may use

exps = [math.exp(v) for v in router_logits]
p = [e / sum(exps) for e in exps]
print("exp of each logit:", [round(e, 4) for e in exps], " sum:", round(sum(exps), 4))
print("p = softmax      :", [round(v, 4) for v in p], " sum:", round(sum(p), 4))
best = max(range(len(p)), key=lambda i: p[i])
print(f"top-1: expert {best}, gate = p_max = {p[best]:.4f}; output = {p[best]:.4f} * FFN_{best}(x)")

chosen = sorted(range(len(p)), key=lambda i: -router_logits[i])[:K]
chosen_exps = [math.exp(router_logits[i]) for i in chosen]
weights = [e / sum(chosen_exps) for e in chosen_exps]
print(f"top-{K}: experts {chosen}, weights softmax({[router_logits[i] for i in chosen]}) = {[round(w, 4) for w in weights]}"
      f" (sum {sum(weights):.4f}); the other {len(p) - K} experts are not computed")

print("\nthe chapter's function m.worked_examples() prints:")
m.worked_examples()

# %% [markdown]
# **What to notice.** Only the chosen experts run; the others cost nothing for this token. That is the whole idea:
# the layer holds `E` experts' worth of parameters while each token pays for `k`. The first three lines of the
# chapter's own output agree with the hand calculation; its remaining lines belong to §35.3 below.

# %% [markdown]
# ### The chapter's layer on a small batch
#
# `m.MoEFFN(d_model, d_ff, n_experts, top_k)` is the chapter's layer. Its method `route(h)` takes the tokens as a
# table of shape `(N, D)` (N tokens, D numbers each) and returns the router logits, the probabilities, the chosen
# experts and their weights. Calling the layer itself runs the chosen experts and records, in `last_fraction`, the
# share of tokens each expert received.
#
# **Say it aloud:** "`idx` has shape N by k: for every token, the indices of its k experts. `w` has the same shape:
# their weights."
#
# **Predict first:** 4 experts, top-1, 12 tokens, untrained router. Will the 12 tokens be shared out exactly 3 to
# each expert?

# %%
D_MODEL, D_FF, N_EXPERTS, TOP_K = 16, 32, 4, 1   # <- edit me
N_TOKENS, MOE_SEED = 12, 0                       # <- edit me

torch.manual_seed(MOE_SEED)
layer = m.MoEFFN(D_MODEL, D_FF, N_EXPERTS, top_k=TOP_K)
tokens = torch.randn(1, N_TOKENS, D_MODEL)       # (B=1, T=N_TOKENS, D)
with torch.no_grad():
    logits, probs, idx, w = layer.route(tokens.reshape(-1, D_MODEL))
    output = layer(tokens)
print("logits", tuple(logits.shape), " probs", tuple(probs.shape), " chosen experts idx", tuple(idx.shape), " weights w", tuple(w.shape))
for t in range(min(4, N_TOKENS)):
    print(f"  token {t}: probabilities {[round(v, 3) for v in probs[t].tolist()]} -> experts {idx[t].tolist()}, weights {[round(v, 3) for v in w[t].tolist()]}")
counts = Counter(idx[:, 0].tolist())
print("first choices per expert:", [counts.get(e, 0) for e in range(N_EXPERTS)], "of", N_TOKENS, "tokens")
print("layer.last_fraction     :", [round(v, 3) for v in layer.last_fraction.tolist()])
print("output shape:", tuple(output.shape), "(the same shape as the input: a drop-in replacement for the FFN)")

per_expert = sum(q.numel() for q in layer.experts[0].parameters())
print(f"\nparameters: one expert {per_expert:,}; router {layer.router.weight.numel()}; whole layer {sum(q.numel() for q in layer.parameters()):,}")
print(f"parameters one token uses: router + {TOP_K} expert(s) = {layer.router.weight.numel() + TOP_K * per_expert:,}")

# %% [markdown]
# **What to notice.** An untrained router splits the tokens unevenly, by chance. Nothing so far asks it to be
# fair. The layer stores four experts and each token uses one of them: that gap between **total** and **active**
# parameters is what the next cell counts for a whole model.

# %% [markdown]
# ### Total parameters, active parameters, and compute per token
#
# `m.make_model(vocab_size, d_ff, moe=...)` builds the Chapter 19 lab GPT and, if `moe` is given, swaps every
# block's FFN for an `m.MoEFFN`. `m.count_params(model, active=True)` counts only what one token uses, and
# `m.ffn_flops_per_token` counts the FFN arithmetic per token.
#
# **Say it aloud:** "active parameters are total parameters minus the experts a token does not visit."
#
# **Predict first:** a dense model with FFN width 352, and an MoE with 4 experts of width 352 each, top-1. Which has
# more total parameters? How do their active parameters compare?

# %%
VOCAB = 95                                       # the chapter's character vocabulary size
CONFIGS = [("dense (d_ff=352)", 352, None),
           ("MoE E=4 top-1, d_ff=352", 352, dict(E=4, k=1, d_ff=352)),
           ("MoE E=4 top-2, d_ff=176", 352, dict(E=4, k=2, d_ff=176)),
           ("MoE E=4 top-1, d_ff=88", 352, dict(E=4, k=1, d_ff=88))]      # <- edit me

print(f"{'model':<26} {'total':>10} {'active':>10} {'FFN FLOPs/token':>16}")
table = []
for name, d_ff, moe in CONFIGS:
    torch.manual_seed(0)
    model = m.make_model(VOCAB, d_ff=d_ff, moe=moe)
    table.append((name, m.count_params(model), m.count_params(model, active=True), m.ffn_flops_per_token(model)))
    print(f"{name:<26} {table[-1][1]:>10,} {table[-1][2]:>10,} {table[-1][3]:>16,}")

fig, ax = plt.subplots(figsize=(8, 3))
where = np.arange(len(table))
ax.bar(where - 0.2, [row[1] for row in table], width=0.4, label="total parameters")
ax.bar(where + 0.2, [row[2] for row in table], width=0.4, label="active parameters (one token)")
ax.set_xticks(where); ax.set_xticklabels([row[0].replace(", ", "\n") for row in table], fontsize=8)
ax.set_ylabel("parameters"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The top-1 model with full-width experts has about three times the dense model's parameters
# and almost exactly its active parameters and compute per token (the small difference is the router). An MoE buys
# memory, not compute. These counts are the ones in the chapter's §35.4 table.

# %% [markdown]
# ## 35.3 Load balancing: the Switch auxiliary loss by hand
#
# Left alone, a router tends to send most tokens to a few experts ("routing collapse"). The Switch Transformer adds
# a penalty per MoE layer: `alpha * E * sum_i f_i * P_i`, where
#
# - `f_i` = the fraction of tokens whose **first choice** is expert `i` (a count; no gradient flows through it),
# - `P_i` = the **mean probability** the router gives expert `i` (gradient flows through this).
#
# **Say it aloud:** "E times the sum over experts of, fraction routed to i, times mean probability of i."
#
# **Predict first:** four tokens, four experts. If each token confidently picks a different expert, the value is 1.
# If all four pick expert 0, is the value smaller or larger than 1?

# %%
BATCH_LOGITS = [[6.0, 0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0, 0.0],
                [0.0, 6.0, 0.0, 0.0]]            # <- edit me: one row of router scores per token


def softmax_row(row):
    e = [math.exp(v) for v in row]
    return [v / sum(e) for v in e]


rows = [softmax_row(r) for r in BATCH_LOGITS]
E = len(rows[0])
first_choice = [max(range(E), key=lambda i: r[i]) for r in rows]
f = [first_choice.count(i) / len(rows) for i in range(E)]
P = [sum(r[i] for r in rows) / len(rows) for i in range(E)]
value = E * sum(fi * Pi for fi, Pi in zip(f, P))
print("first choices:", first_choice)
print("f (fraction of tokens per expert):", [round(v, 3) for v in f])
print("P (mean router probability)      :", [round(v, 3) for v in P])
print("E * sum f_i * P_i =", E, "* (" + " + ".join(f"{fi:.3f}*{Pi:.3f}" for fi, Pi in zip(f, P)) + f") = {value:.4f}")
print("m.balance_loss (alpha = 1):", round(float(m.balance_loss(torch.tensor(BATCH_LOGITS))), 4))
print("m.M_balance(f, P)         :", round(m.M_balance(torch.tensor(f), torch.tensor(P)), 4))
imbalance = sum((fi - 1 / E) ** 2 for fi in f)
print(f"for a confident router the value is about 1 + E * squared imbalance = 1 + {E} * {imbalance:.4f} = {1 + E * imbalance:.4f}")

uniform = [[2.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
all_to_zero = [[2.0, 0.0, 0.0, 0.0]] * 4
print("\neach token to a different expert:", round(float(m.balance_loss(torch.tensor(uniform))), 4))
print("all four tokens to expert 0     :", round(float(m.balance_loss(torch.tensor(all_to_zero))), 4))

# %% [markdown]
# **What to notice.** The penalty is 1 when the tokens are shared evenly and grows as one expert takes more. Its
# gradient reaches the router only through `P`: the probability of a crowded expert is pushed down in proportion
# to how crowded it is. With the default rows these are the lines of the chapter's worked example.

# %% [markdown]
# ### Capacity: a buffer per expert, and dropped tokens
#
# A second fix is a hard limit: each expert accepts at most `ceil(capacity_factor * tokens / experts)` tokens per
# batch. Tokens over the limit are **dropped**: their FFN output is zero and they continue unchanged through the
# residual connection.
#
# **Say it aloud:** "capacity equals tokens over experts, times the capacity factor, rounded up."
#
# **Predict first:** 64 tokens, 4 experts, factor 1.25. What is the capacity? If one expert is sent 24 tokens, how
# many are dropped?

# %%
TOKENS_IN_BATCH, EXPERTS, CAPACITY_FACTOR, SENT_TO_ONE = 64, 4, 1.25, 24   # <- edit me

capacity = math.ceil(TOKENS_IN_BATCH / EXPERTS * CAPACITY_FACTOR)
print(f"capacity = ceil({TOKENS_IN_BATCH} / {EXPERTS} * {CAPACITY_FACTOR}) = {capacity} tokens per expert")
print(f"an expert that is sent {SENT_TO_ONE} tokens drops {max(0, SENT_TO_ONE - capacity)} of them")

torch.manual_seed(0)
capped = m.MoEFFN(16, 32, EXPERTS, top_k=1, capacity_factor=CAPACITY_FACTOR)
with torch.no_grad():
    capped.router.weight.zero_(); capped.router.weight[0].fill_(1.0)        # a router that prefers expert 0
    batch_tokens = torch.randn(1, TOKENS_IN_BATCH, 16).abs()                # positive inputs -> expert 0 always wins
    out = capped(batch_tokens)
print("m.MoEFFN with that capacity, every token sent to expert 0:")
print("  share of tokens routed per expert:", [round(v, 3) for v in capped.last_fraction.tolist()])
print("  fraction dropped:", capped.last_dropped, f"= ({TOKENS_IN_BATCH} - {capacity}) / {TOKENS_IN_BATCH}")
print("  tokens whose FFN output is exactly zero:", int((out[0].abs().sum(-1) == 0).sum()))

# %% [markdown]
# **What to notice.** The limit keeps any one expert (in a real system: any one device) from being overloaded, at
# the price of tokens that skip the FFN in that layer. Dropping is a safety valve, not a fix for a bad router.

# %% [markdown]
# ## 35.4 Measured: does the balance loss stop collapse?
#
# The chapter's 🔬 experiment, one seed of it, with the chapter's own functions: build the lab GPT with four top-1
# experts per layer (`m.make_model`), train it on the text of the paper for 100 steps (`m.train_lm`), and measure
# each expert's share of tokens in every layer on validation text (`m.routing_fractions`). Two runs that differ in
# one number only: the coefficient `alpha` of the balance loss, 0 or 0.01.
#
# **Say it aloud:** "max share is the largest fraction of tokens any one expert receives in any layer; one quarter
# is perfect balance for four experts, one is total collapse."
#
# **Predict first:** without the loss, how large will the busiest expert's share be: about 0.3, 0.6 or above 0.9?
# With the loss? Will the balanced model have the better validation loss?

# %%
BALANCE_SEED = 0                                 # <- edit me (the chapter uses 0, 1 and 2)
BALANCE_STEPS = 100                              # <- edit me (the chapter uses 100)

paper_text = m.load_text(str(ROOT / "paper" / "attention_is_all_you_need.txt"))
char_tok = m.CharTokenizer(sorted(set(paper_text)))
train_ids, val_ids = m.split_data(char_tok.encode(paper_text))
BLOCK, BATCH = 32, 8
balance_runs = {}
for alpha in (0.0, 0.01):
    torch.manual_seed(BALANCE_SEED)
    moe_model = m.make_model(char_tok.vocab_size, d_ff=88, max_seq_len=BLOCK, moe=dict(E=4, k=1, d_ff=88, alpha=alpha))
    result = m.train_lm(moe_model, train_ids, val_ids, BALANCE_STEPS, block=BLOCK, batch=BATCH, eval_every=BALANCE_STEPS, log=False)
    fractions = m.routing_fractions(moe_model, val_ids, BLOCK, BATCH, n_batches=4)
    balance_runs[alpha] = dict(val=result["val"], fractions=fractions, max_share=max(max(layer_f) for layer_f in fractions))

print("path: the chapter's functions, run now on the CPU (one seed of the chapter's three)")
print(f"paper text: {len(paper_text):,} characters, vocabulary {char_tok.vocab_size}; {BALANCE_STEPS} steps of {BATCH} x {BLOCK} characters")
print("seed alpha val_nats max_routed_share")
for alpha, run in balance_runs.items():
    print(f"{BALANCE_SEED} {alpha:.2f} {run['val']:.6f} {run['max_share']:.4f}")
    for layer_index, layer_f in enumerate(run["fractions"]):
        print(f"      layer {layer_index}: share per expert {[round(v, 3) for v in layer_f]}")
print(f"validation loss, balanced minus unbalanced: {balance_runs[0.01]['val'] - balance_runs[0.0]['val']:+.6f} nats")

reference = ROOT / "runs" / "research" / "reference" / "ch35" / "reference" / "raw.txt"
if reference.exists():
    print("\nRECORDED reference of the chapter (read from runs/research/reference/ch35/reference/raw.txt; made on another machine):")
    print(reference.read_text().rstrip())

fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, (alpha, run) in zip(axs, balance_runs.items()):
    bottom = np.zeros(len(run["fractions"]))
    for expert in range(4):
        share = np.array([layer_f[expert] for layer_f in run["fractions"]])
        ax.bar(range(len(share)), share, bottom=bottom, label=f"expert {expert}")
        bottom += share
    ax.set_xticks(range(len(run["fractions"]))); ax.set_xticklabels([f"layer {i}" for i in range(len(run["fractions"]))])
    ax.set_title(f"alpha = {alpha}: busiest expert takes {run['max_share']:.2f}", fontsize=9)
axs[0].set_ylabel("share of tokens"); axs[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Without the loss, at least one layer hands nearly all its tokens to a single expert: one band
# fills the bar. With `alpha = 0.01` the busiest expert's share is clearly smaller, though after only 100 steps it
# is not yet an even quarter each (read the printed `max_routed_share`). Now look at the validation loss: the
# difference between the two runs is a few hundredths of a nat, and its sign changes from seed to seed in the
# recorded rows (their mean, printed on the last recorded line, says the balanced runs were slightly *worse*).
# Balancing is a systems requirement (no device may do all the work); at this budget it is not a quality
# improvement. Your two rows and the recorded rows for the same seed need not agree to the last digit: the
# reference was made on another machine, and small numerical differences grow during training.
#
# The chapter's larger comparison (300 steps on 3 million characters, seven models) is not rerun here. Its recorded
# table:

# %%
RECORDED_MOE_TABLE = """   model                                                          total    active FFN FLOPs/tok    val max frac  wall
   dense (d_ff=352)                                             750,592   750,592     1,081,344  1.968      nan   14s
   MoE E=4 top-1, d_ff=352  [= active]                        2,374,656   752,640     1,085,440  2.090     0.35   16s
   MoE E=4 top-2, d_ff=176  [= active]                        1,293,312   752,640     1,085,440  2.002     0.37   16s
   MoE E=4 top-1, d_ff=88   [= total]                           752,640   347,136       274,432  2.247     0.31   10s
   MoE E=4 top-2, d_ff=88   [= total]                           752,640   482,304       544,768  2.049     0.32   12s
   MoE E=4 top-1, d_ff=352, alpha=0 (no balance loss)         2,374,656   752,640     1,085,440  2.069     0.80   16s
   MoE E=4 top-1, d_ff=352, alpha=0 + bias (aux-loss-free)    2,374,656   752,640     1,085,440  2.076     0.28   16s"""
print("RECORDED transcript from the chapter's section 35.4 (not run here):\n")
print(RECORDED_MOE_TABLE)
print("\nparameter counts computed above in this notebook, for comparison:")
for name, total, active, flops in table:
    print(f"   {name:<26} total {total:>10,}  active {active:>10,}  FFN FLOPs/token {flops:>10,}")

# %% [markdown]
# **What to notice.** The `total`, `active` and `FLOPs` columns of the recorded table are the numbers this notebook
# computed in §35.2. The `val` and `max frac` columns come from training runs that the notebook does not repeat.

# %% [markdown]
# ## 35.8 Retrieval: a memory you can read
#
# A language model's knowledge is frozen in its weights. **Retrieval-augmented generation** (RAG) looks up
# relevant text first and puts it in the prompt. The lookup has three steps: cut documents into **chunks**, score
# every chunk against the question, return the best few.
#
# ### Step 1: chunks
#
# `m.chunk_words(text, size, overlap)` cuts a text into windows of `size` words; each window starts
# `size - overlap` words after the previous one, so neighbours share `overlap` words.
#
# **Say it aloud:** "each chunk starts size minus overlap words after the one before."
#
# **Predict first:** 20 words, size 8, overlap 2. Where does each chunk start, and how many chunks are there?

# %%
CHUNK_SIZE, CHUNK_OVERLAP = 8, 2                 # <- edit me (the chapter uses 120 and 24)
numbered = " ".join(f"w{i}" for i in range(20))  # twenty "words": w0 ... w19

pieces = m.chunk_words(numbered, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
for i, piece in enumerate(pieces):
    print(f"chunk {i}: starts at word {i * (CHUNK_SIZE - CHUNK_OVERLAP):>2}: {piece}")
print("number of chunks:", len(pieces), " step between starts:", CHUNK_SIZE - CHUNK_OVERLAP)

# %% [markdown]
# **What to notice.** The overlap means a sentence that straddles a boundary still appears whole in one chunk. A
# chunk is the unit that gets scored and returned, so its size is a trade: too small loses context, too large blurs
# what the chunk is about.

# %% [markdown]
# ### Step 2: a small library, and lexical scoring with BM25
#
# The chapter indexes 113 papers. Here the library is eight short passages written for this notebook (the facts in
# them are ones the chapter states). **BM25** scores a passage by the query words it contains. A word counts more
# when it is **rare** in the library (`idf`) and counts less and less each further time it appears (`tf`
# saturates); long passages are penalized slightly.
#
# For one query word `t` in a passage `d`:
# `idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / average_len))`, with
# `idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))`, `N` passages, `n_t` of them containing `t`.
#
# **Say it aloud:** "idf is large for a word that few passages contain; the term-frequency fraction grows with tf
# and levels off."
#
# **Predict first:** query "how many TPU chips was PaLM trained on". Which words of the query do you expect to
# contribute most to the score of the PaLM passage, and which nothing at all?

# %%
LIBRARY = [
    ("palm", "PaLM is a 540 billion parameter language model. It was trained on 6144 TPU v4 chips across two pods, and reached a model FLOPs utilization of 46.2 percent."),
    ("switch", "The Switch Transformer routes each token to a single expert, top-1 routing. A capacity factor sets how many tokens each expert may accept; tokens over the limit are dropped."),
    ("mixtral", "Mixtral 8x7B is a sparse mixture of experts. Every token is sent to two of eight experts, and a softmax over the two selected scores gives their weights."),
    ("rope", "Rotary position embeddings, RoPE, rotate the query and key vectors by an angle that depends on the position, so attention scores depend on relative position."),
    ("lora", "LoRA, low-rank adaptation, freezes the pretrained weights and trains two small low-rank matrices whose product is added to each adapted weight matrix."),
    ("rag", "Retrieval-augmented generation combines a dense passage retriever with a sequence-to-sequence generator, so the model can read passages that it did not memorize."),
    ("react", "ReAct interleaves reasoning traces and actions. The model writes a thought, calls a tool such as a search API, reads the observation, and continues."),
    ("yarn", "YaRN extends the context window of models that use rotary position embeddings. Rotary embeddings are rescaled so that rotary models trained on short sequences handle long ones."),
]                                                # <- edit me: (name, passage) pairs
QUERY = "how many TPU chips was PaLM trained on"  # <- edit me
K1, B_LENGTH = 1.5, 0.75                         # <- edit me: BM25's two constants

names = [name for name, _ in LIBRARY]
passages = [text for _, text in LIBRARY]
bm25 = m.BM25(passages, k1=K1, b=B_LENGTH)
N = len(passages)
lengths = [len(m.tokenize_bm25(text)) for text in passages]
average_length = sum(lengths) / N
print("passages:", N, " word counts:", lengths, " average:", average_length)
print("query words:", m.tokenize_bm25(QUERY))

target = names.index("palm") if "palm" in names else 0
hand_total = 0.0
print(f"\nscore of passage '{names[target]}' by hand, one query word at a time:")
for term in sorted(set(m.tokenize_bm25(QUERY))):
    n_t = sum(term in m.tokenize_bm25(text) for text in passages)
    tf = m.tokenize_bm25(passages[target]).count(term)
    if n_t == 0 or tf == 0:
        print(f"  {term:<8} in {n_t} passages, {tf} times in this one -> contributes 0")
        continue
    idf = math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))
    part = idf * tf * (K1 + 1) / (tf + K1 * (1 - B_LENGTH + B_LENGTH * lengths[target] / average_length))
    hand_total += part
    print(f"  {term:<8} in {n_t} passages (idf {idf:.3f}), {tf} times in this one -> contributes {part:.3f}")
scores = bm25.scores(QUERY)
print(f"sum by hand: {hand_total:.4f}    m.BM25: {scores[target]:.4f}")
print("\nall passages, best first:")
for i in np.argsort(-scores):
    print(f"  {scores[i]:6.3f}  {names[i]}")

# %% [markdown]
# **What to notice.** A query word that is not in the passage contributes nothing. A word found in few passages
# has a large `idf` and contributes most; "on", found in several, contributes least. BM25 knows nothing about
# meaning: in this tiny library "was" happens to occur in one passage only, so it counts exactly as much as "tpu".
# In a large library common words occur everywhere and their `idf` falls toward zero. BM25 also needs the *same
# word* to appear in the passage: ask for "processors" instead of "chips" and that word contributes nothing. That
# is the weakness dense retrieval addresses.

# %% [markdown]
# ### Step 3: dense retrieval, cosine similarity, and the hybrid
#
# An **embedding** model turns a text into a vector so that texts with similar meaning get vectors pointing in
# similar directions. The score is the **cosine similarity**: the dot product of the two vectors after each is
# scaled to length 1.
#
# `m.Retriever(chunks, sources, embed_fn)` holds both indexes. `dense`, `sparse` and `hybrid` each return the best
# `k` passages. The hybrid uses **reciprocal rank fusion**: a passage's score is the sum over the two ranked lists
# of `1 / (60 + rank)`.
#
# **Say it aloud:** "cosine similarity is a dot b, over length of a times length of b."
#
# **Predict first:** the query "Which paper introduced rotary position embeddings?" Two passages talk about rotary
# embeddings: the one that introduced them and one that builds on them. Can a retriever know which one
# *introduced* the idea?

# %%
QUESTIONS = [("how many TPU chips was PaLM trained on", "palm"),
             ("Which paper introduced rotary position embeddings?", "rope"),
             ("a model that sends each token to two experts", "mixtral"),
             ("training small low-rank matrices instead of all the weights", "lora"),
             ("an agent that calls tools and reads what they return", "react")]   # <- edit me: (question, expected passage)


def trigram_embed(texts, size=512):
    """Stand-in embedding: counts of letter trigrams, hashed into `size` slots, scaled to length 1."""
    out = np.zeros((len(texts), size))
    for row, text in enumerate(texts):
        clean = " " + " ".join(m.tokenize_bm25(text)) + " "
        for i in range(len(clean) - 2):
            out[row, sum(ord(c) * 31 ** j for j, c in enumerate(clean[i:i + 3])) % size] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


if cached(m.EMBED_MODEL):
    with quiet():
        embed_fn = m.MiniLMEmbedder()
    print("path: the chapter's MiniLMEmbedder (cached", m.EMBED_MODEL + ")")
else:
    embed_fn = trigram_embed
    print("path: stand-in letter-trigram embedding built in this notebook (it matches spelling, not meaning)")

with quiet():
    retriever = m.Retriever(passages, names, embed_fn=embed_fn)
    query_vectors = np.asarray(embed_fn([q for q, _ in QUESTIONS]))
print("embedding matrix:", retriever.emb.shape, "= (passages, dimensions); length of the first vector:",
      round(float(np.linalg.norm(retriever.emb[0])), 4))

a, b = query_vectors[0], retriever.emb[target]
cosine_by_hand = float(sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))))
with quiet():
    top_dense = retriever.dense(QUESTIONS[0][0], k=1)[0]
print(f"cosine(question 0, passage '{names[target]}') by hand: {cosine_by_hand:.4f};  m.Retriever.dense top hit: {names[top_dense[0]]} {top_dense[1]:.4f}")

print(f"\n{'question':<60} {'BM25':>8} {'dense':>8} {'hybrid':>8}  expected")
hits = Counter()
for question, expected in QUESTIONS:
    with quiet():
        found = {method: names[getattr(retriever, method)(question, 1)[0][0]] for method in ("sparse", "dense", "hybrid")}
    for method, name in found.items():
        hits[method] += name == expected
    print(f"{question[:58]:<60} {found['sparse']:>8} {found['dense']:>8} {found['hybrid']:>8}  {expected}")
print("recall@1 on these", len(QUESTIONS), "questions:", {method: round(hits[method] / len(QUESTIONS), 2) for method in ("sparse", "dense", "hybrid")})

similarity = query_vectors @ retriever.emb.T
fig, ax = plt.subplots(figsize=(8, 3.4))
image = ax.imshow(similarity, cmap="Blues", aspect="auto")
ax.set_xticks(range(N)); ax.set_xticklabels(names, fontsize=8)
ax.set_yticks(range(len(QUESTIONS))); ax.set_yticklabels([q[:38] + ("…" if len(q) > 38 else "") for q, _ in QUESTIONS], fontsize=7)
for i in range(similarity.shape[0]):
    for j in range(similarity.shape[1]):
        ax.text(j, i, f"{similarity[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if similarity[i, j] > 0.6 * similarity.max() else "black")
ax.set_title("cosine similarity: question (row) against passage (column)", fontsize=9)
fig.colorbar(image, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Each row of the picture has one or two dark cells: the passages nearest in meaning. Look at
# the rotary question: both `rope` and `yarn` score high, and nothing in a passage says "I am the origin of this
# idea". The chapter's full index makes exactly that mistake on real papers (it returns the paper that *talks
# about* an idea the most). The table above the picture shows, per question, the first passage each method
# returns; a wrong first hit shows as a name that differs from the `expected` column.
#
# ### Reciprocal rank fusion by hand, and the chapter's recorded recall
#
# **Predict first:** a passage ranked first in both lists scores `1/61 + 1/61`. What does a passage score that is
# first in one list and third in the other?

# %%
FUSE_QUESTION = QUESTIONS[1][0]                  # <- edit me

with quiet():
    dense_ranked = [names[i] for i, _ in retriever.dense(FUSE_QUESTION, N)]
    sparse_ranked = [names[i] for i, _ in retriever.sparse(FUSE_QUESTION, N)]
    hybrid_top = retriever.hybrid(FUSE_QUESTION, k=3)
print("question:", FUSE_QUESTION)
print("dense ranking :", dense_ranked)
print("BM25 ranking  :", sparse_ranked)
fused = Counter()
for ranking in (dense_ranked, sparse_ranked):
    for rank, name in enumerate(ranking, start=1):
        fused[name] += 1 / (60 + rank)
for name, score in fused.most_common(3):
    print(f"  {name:<8} dense rank {dense_ranked.index(name) + 1}, BM25 rank {sparse_ranked.index(name) + 1}:"
          f" 1/{60 + dense_ranked.index(name) + 1} + 1/{60 + sparse_ranked.index(name) + 1} = {score:.5f}")
print("m.Retriever.hybrid:", [(names[i], round(score, 5)) for i, score in hybrid_top])

RECORDED_RECALL = """   method            recall@1  recall@5
   BM25                  0.80      1.00
   MiniLM cosine         0.75      0.95
   hybrid (RRF)          0.80      0.95"""
print("\nRECORDED from the chapter's section 35.8: 20 questions over 15,457 chunks of 113 papers (not run here):")
print(RECORDED_RECALL)

# %% [markdown]
# **What to notice.** Fusion uses only ranks, never the raw scores, so it can combine a cosine (between −1 and 1)
# with a BM25 score (any positive number) without rescaling either. The recorded table is the real library's
# result: all three methods are similar and none is perfect.

# %% [markdown]
# ### What "generation with retrieval" means: the prompt changes, the model does not
#
# No language model runs in this notebook. The cell builds the prompt the chapter gives its generator (the
# retrieved passages, then the instruction and the question) and prints the chapter's recorded answers with and
# without retrieval.
#
# **Predict first:** a small model is asked a factual question with no passages. What kind of answer do you expect?

# %%
RAG_QUESTION = "How many TPU v4 chips was PaLM trained on?"   # <- edit me
TOP_PASSAGES = 2                                 # <- edit me

with quiet():
    retrieved = retriever.hybrid(RAG_QUESTION, k=TOP_PASSAGES)
prompt = "Answer the question using only the passages below. Cite the passage number.\n\n"
prompt += "\n".join(f"[{rank}] ({names[i]}) {passages[i]}" for rank, (i, _) in enumerate(retrieved, start=1))
prompt += f"\n\nQuestion: {RAG_QUESTION}"
print("the prompt a generator would receive:\n")
print(prompt)

RECORDED_RAG = """   Q: How many TPU v4 chips was PaLM trained on, and what model FLOPs utilization did it reach?
   retrieved (hybrid): chowdhery_palm_2204.02311, chowdhery_palm_2204.02311, chowdhery_palm_2204.02311
   no retrieval      (51 tokens, 5s): 'PaLM (Proximal Language Model) v4 is trained on **1000 TPU v4 chips**. It achieves **around 1200 million FLOPs** (Floating Point Operations per second) in total.'
   with retrieval    (45 tokens, 7s): 'The PaLM model was trained on 6144 TPU v4 chips, and it achieved a model FLOPs utilization of 57.8%. These numbers are derived from the passage [2].'"""
print("\nRECORDED from the chapter's section 35.8, generator Qwen3-0.6B (not run here):")
print(RECORDED_RAG)

# %% [markdown]
# **What to notice.** Without passages the small model invents a name and a number. With passages it gets the chip
# count right, and then reports a different percentage from the one asked for: the chapter explains that the
# passage contains two utilization figures and the model picked the wrong one. Retrieval removes invention; it
# does not make the model read carefully.

# %% [markdown]
# ## 35.9 Reasoning by prompting: read the answer, then vote
#
# **Chain of thought** means asking the model to write its steps before its answer. The checker then needs the
# final answer out of a paragraph of text: `m.extract_number(text)` takes the **last number** in the response.
# **Self-consistency** samples several chains and keeps the most common answer: `m.majority_vote(answers)`.
#
# **Say it aloud:** "extract the last number of each response; the answer is the one that appears most often."
#
# **Predict first:** five responses end in 61, 61, 70, 61 and no number at all. What does the vote return?

# %%
RESPONSES = ["7 boxes of 12 is 84. 84 minus 23 is 61.",
             "She has 84 pencils and gives away 23, leaving 61",
             "12 + 7 = 19, 19 + 23 + 28 = 70",
             "Total 7 x 12 = 84, then 84 - 23 = 61.",
             "I am not sure."]                   # <- edit me: sampled responses to one question

answers = [m.extract_number(text) for text in RESPONSES]
for text, answer in zip(RESPONSES, answers):
    print(f"  {answer!s:>5} <- {text!r}")
print("counts:", Counter(a for a in answers if a is not None).most_common())
print("m.majority_vote:", m.majority_vote(answers))
print("a trap of 'last number':", repr("The answer is 61, as shown in step 2."), "->", m.extract_number("The answer is 61, as shown in step 2."))

# %% [markdown]
# **What to notice.** Responses without a number are ignored by the vote. The parser is crude on purpose: it takes
# the last number, so a response that mentions "step 2" after its answer is read as 2. How you extract the answer
# is part of the experiment, and a model can lose points to the parser.

# %% [markdown]
# ### When does voting help? A simulated solver
#
# This is a **simulation**, not a language model. A solver returns the right answer with probability `P_CORRECT`,
# and otherwise one of `N_WRONG` wrong answers, chosen at random. We sample `n` responses, vote with
# `m.majority_vote`, and repeat many times to estimate the accuracy of the vote.
#
# **Say it aloud:** "voting helps when the right answer is the single most likely answer, even if it is right less
# than half the time."
#
# **Predict first:** the solver is right 40 % of the time and its mistakes are spread over four different wrong
# answers. Does voting over 15 samples do better than 40 %? What if every mistake is the *same* wrong answer?

# %%
P_CORRECT = 0.4                                  # <- edit me
SAMPLE_COUNTS = [1, 3, 5, 9, 15, 25]             # <- edit me
TRIALS = 2000


def vote_accuracy(p_correct, n_wrong, n_samples, trials, seed=0):
    rng = np.random.default_rng(seed)
    probabilities = [p_correct] + [(1 - p_correct) / n_wrong] * n_wrong
    right = 0
    for _ in range(trials):
        draws = rng.choice(n_wrong + 1, size=n_samples, p=probabilities)       # 0 is the correct answer
        right += m.majority_vote([str(d) for d in draws]) == "0"
    return right / trials


fig, ax = plt.subplots(figsize=(6.5, 3.2))
for n_wrong, style in [(4, "o-"), (1, "s--")]:
    curve = [vote_accuracy(P_CORRECT, n_wrong, n, TRIALS) for n in SAMPLE_COUNTS]
    print(f"mistakes spread over {n_wrong} wrong answer(s): " + "  ".join(f"n={n}: {v:.3f}" for n, v in zip(SAMPLE_COUNTS, curve)))
    ax.plot(SAMPLE_COUNTS, curve, style, label=f"mistakes spread over {n_wrong} wrong answer(s)")
ax.axhline(P_CORRECT, color="gray", ls=":", label="one sample")
ax.set_xlabel("number of sampled responses"); ax.set_ylabel("accuracy of the vote"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

RECORDED_COT = """   direct         : 0/3 correct, 24 tokens per answer on average, 5s
   zero-shot CoT  : 2/3 correct, 138 tokens per answer on average, 30s
   Qwen3 thinking : 0/3 correct, 224 tokens per answer on average, 52s"""
print("\nRECORDED from the chapter's section 35.9, Qwen3-0.6B on three word problems (not run here):")
print(RECORDED_COT)

# %% [markdown]
# **What to notice.** When mistakes scatter, the right answer is the most common one and the vote climbs well above
# a single sample. When all mistakes agree on one wrong answer that is more likely than the right one, voting
# makes things *worse*: it converges on the popular mistake. Self-consistency amplifies whatever answer is most
# likely. The recorded lines are the chapter's real, tiny sample: three problems are a demonstration, not a
# benchmark.

# %% [markdown]
# ## 35.10 Acting: a ReAct agent with a scripted model
#
# **ReAct** lets a model use tools. The model writes a `Thought` and an `Action: tool[argument]`; the program runs
# the tool and appends `Observation: result`; the model continues, until it writes `Action: finish[answer]`.
#
# First the tool. `m.calculator(expr)` evaluates arithmetic by walking the expression's syntax tree; it never calls
# Python's `eval`, so it cannot be tricked into running code.
#
# **Say it aloud:** "the calculator accepts numbers and the arithmetic operators, and returns an error string for
# anything else."
#
# **Predict first:** what does the calculator return for `6144 * 4`? For `2 ** 10`? For `__import__('os')`?

# %%
EXPRESSIONS = ["6144 * 4", "2 ** 10", "7 / 2", "(3 + 4) * 5", "__import__('os').getcwd()", "six times four"]   # <- edit me

for expression in EXPRESSIONS:
    print(f"  calculator[{expression}] -> {m.calculator(expression)[:70]}")

# %% [markdown]
# **What to notice.** Arithmetic works; anything that is not a number or an operator comes back as a string that
# starts with `error:`. The tool returns the error as an observation instead of crashing, so the agent can read it
# and try again.

# %% [markdown]
# ### The loop
#
# `m.react(question, step_fn, tools)` is the chapter's loop. `step_fn(transcript)` must return the model's next
# piece of text. Here `step_fn` is an `m.ScriptedLLM`: a stub that replays a fixed list of steps. It is **not a
# language model**; it shows the control flow. The `lookup` tool is `m.make_lookup(retriever)` over the eight
# passages above.
#
# **Say it aloud:** "ask for the next step, find the action, run the tool, append the observation, repeat until
# finish."
#
# **Predict first:** the script has three steps: look up, calculate, finish. How many times is a tool run?

# %%
AGENT_QUESTION = "How many TPU v4 chips was PaLM trained on, and what is that number times 4?"
SCRIPT = [
    "Thought: I need the chip count from the PaLM paper.\nAction: lookup[how many TPU v4 chips was PaLM trained on]",
    "Thought: PaLM used 6144 TPU v4 chips. Multiply by 4.\nAction: calculator[6144 * 4]",
    "Thought: Done.\nAction: finish[6144 chips; 6144 * 4 = 24576]",
]                                                # <- edit me: the stub's steps

tool_calls = []


def logged(name, tool):
    def call(argument):
        tool_calls.append(name)
        with quiet():
            return tool(argument)
    return call


tools = {"calculator": logged("calculator", m.calculator), "lookup": logged("lookup", m.make_lookup(retriever))}
print("path: the chapter's m.react loop driven by a SCRIPTED stub (not a language model)")
print("   Question:", AGENT_QUESTION)
answer, steps_used, transcript = m.react(AGENT_QUESTION, m.ScriptedLLM(SCRIPT), tools)
print(f"   -> answer after {steps_used} steps: {answer}")
print("tools run:", tool_calls)
print("\nthe transcript the 'model' would see before its next step:\n")
print(transcript)

# %% [markdown]
# **What to notice.** The model never runs anything. It writes text; a regular expression finds
# `Action: tool[argument]`; the *program* runs the tool and writes the observation into the transcript. `finish`
# is not a tool: it ends the loop. Everything the agent "knows" at each step is in that growing transcript.
#
# ### When the model does not follow the format
#
# **Predict first:** the first scripted step has no `Action:` line at all. What does the loop do?

# %%
BAD_SCRIPT = ["I think the answer is probably 24576.",
              "Thought: I must use the format.\nAction: calculator[6144 * 4]",
              "Thought: Done.\nAction: finish[24576]"]                    # <- edit me

answer, steps_used, transcript = m.react("What is 6144 times 4?", m.ScriptedLLM(BAD_SCRIPT), tools)
print(f"   -> answer after {steps_used} steps: {answer}\n")
print(transcript)

answer, steps_used, _ = m.react("What is 6144 times 4?", m.ScriptedLLM(["Thought: hmm.\nAction: calculator[1 + 1]"]), tools,
                                max_steps=3, log=lambda line: None)
print("a script that never finishes, max_steps = 3 -> answer:", answer, " steps used:", steps_used)

RECORDED_REACT = """   Question: How many TPU v4 chips was PaLM trained on, and what is that number times 4?
   [step 1] Thought: I need to find the number of TPU v4 chips PaLM was trained on and then multiply it by 4.
              Action: lookup[TPU v4 chips in PaLM training]
              Observation: (chowdhery_palm_2204.02311) based on JAX (Bradbury et al., 2018) and T5X (Roberts et al., 2022) and all models are trained on TPU v4 Pods (Jouppi et al., 2020). PaLM 540B is trained over two TPU v4 Pods connected over data center network (DCN) using a combination of model and data parallelism (Xu et
   [step 2] Thought:Action: calculator[3072 * 4]
              Observation: 12288
   [step 3] Thought:Action: finish[TPU v4 chips: 3072; 3072 * 4 = 12288]
   -> answer after 3 steps (11s): TPU v4 chips: 3072; 3072 * 4 = 12288"""
print("\nRECORDED from the chapter's section 35.10, the same loop driven by Qwen3-0.6B (not run here):")
print(RECORDED_REACT)

# %% [markdown]
# **What to notice.** A step without a parsable action costs one turn: the loop writes an error observation and
# asks again. A model that never finishes is stopped by `max_steps` and the answer is `None`. In the recorded run
# the real small model followed the format perfectly and still answered wrongly: the passage it retrieved did not
# contain the chip count, and it supplied a number from memory. Following the syntax of an agent is easy; getting
# the content right is the hard part.

# %% [markdown]
# ## 35.12 A reward that can be checked: addition with a scratchpad
#
# To train reasoning with reinforcement learning you need a reward a program can compute. The chapter's task is
# two-number addition. `m.scratchpad(a, b)` writes the column-by-column working, least significant digit first,
# with carries. `m.final_answer(text)` reads what comes after the last `=`. `m.add_reward(a, b, text)` gives 1 for
# a correct answer plus 0.1 if the answer is a well-formed integer.
#
# **Say it aloud:** "seven plus five is twelve: write two, carry one. Two plus five plus the carry is eight."
#
# **Predict first:** the scratchpad for 27 + 55. Then the reward of a response that ends `= 83`, and of the response
# `"lots"`.

# %%
A, B = 27, 55                                    # <- edit me
RESPONSES_TO_SCORE = ["7+5=12 2+5+1=8 = 82", "82", "7+5=12 2+5=7 = 72", "= 83", "lots"]   # <- edit me

digits_a, digits_b = [int(c) for c in str(A)[::-1]], [int(c) for c in str(B)[::-1]]      # least significant first
width = max(len(digits_a), len(digits_b))
digits_a += [0] * (width - len(digits_a)); digits_b += [0] * (width - len(digits_b))
carry, parts = 0, []
for da, db in zip(digits_a, digits_b):
    total = da + db + carry
    parts.append(f"{da}+{db}" + (f"+{carry}" if carry else "") + f"={total}")
    carry = total // 10
print("by hand     :", " ".join(parts), "=", A + B)
print("m.scratchpad:", m.scratchpad(A, B))
print()
for response in RESPONSES_TO_SCORE:
    print(f"  reward {m.add_reward(A, B, response):.1f}  answer read: {m.final_answer(response)!r:<8} response: {response!r}")

RECORDED_R1 = """   SFT (15s): greedy acc 0.355, scratchpad used 0.55, mean length 11.0 chars; T=1 samples acc 0.120, scratchpad 0.46
   RLVR (300 steps, 29s): greedy acc 0.665 (SFT 0.355), T=1 acc 0.245 (SFT 0.120); scratchpad used 1.00 (SFT 0.55); mean length 18.4 chars (SFT 11.0); final KL 1.93 nats
   self-consistency on the RL policy (T=1): single sample acc 0.260 -> majority of 8 0.430"""
print("\nRECORDED from the chapter's section 35.12, the small model trained with this reward (not run here):")
print(RECORDED_R1)

# %% [markdown]
# **What to notice.** The reward never looks at the working, only at the final answer: a response with a wrong
# scratchpad and the right answer would score the same as a perfect one. Yet in the recorded run the share of
# responses that use the scratchpad went from about half to all of them. Nobody rewarded the scratchpad; responses
# that used it were right more often, and the reward found that out. A wrong but well-formed answer earns 0.1, so
# the training signal can still tell "wrong number" from "not a number".

# %% [markdown]
# ## 35.15 Do two models see the same structure? Mutual nearest neighbours
#
# The Platonic Representation Hypothesis says that good models' internal representations converge. The metric:
# give the same inputs to two models; for each input, list its `k` nearest neighbours in model A's space and in
# model B's space; the **alignment** is the average overlap of the two lists, divided by `k`. `m.mutual_knn` is
# the chapter's function. The two "models" here are synthetic: both are noisy views of the same hidden points.
#
# **Say it aloud:** "for each point: how many of its k neighbours in space A are also its neighbours in space B."
#
# **Predict first:** two unrelated random spaces of 300 points with `k = 10`: about what alignment would chance
# give? (Each list of 10 is drawn from 299 other points.)

# %%
N_POINTS, K_NEIGHBOURS = 300, 10                 # <- edit me
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]   # <- edit me

generator = torch.Generator().manual_seed(0)
hidden = torch.randn(N_POINTS, 8, generator=generator)                         # the shared "world"
view_a = hidden @ torch.randn(8, 32, generator=generator)                      # model A: a linear view, 32 dimensions
mix_b = torch.randn(8, 64, generator=generator)
alignments = []
for noise in NOISE_LEVELS:
    view_b = torch.tanh(hidden @ mix_b) + noise * torch.randn(N_POINTS, 64, generator=generator)   # model B: nonlinear + noise
    alignments.append(m.mutual_knn(view_a, view_b, k=K_NEIGHBOURS))
    print(f"noise {noise:>4}: alignment {alignments[-1]:.3f}")
unrelated = m.mutual_knn(torch.randn(N_POINTS, 32, generator=generator), torch.randn(N_POINTS, 64, generator=generator), k=K_NEIGHBOURS)
print(f"two unrelated random spaces: {unrelated:.3f}   chance level k / (n - 1) = {K_NEIGHBOURS / (N_POINTS - 1):.3f}")
print(f"a space compared with itself: {m.mutual_knn(view_a, view_a, k=K_NEIGHBOURS):.3f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(NOISE_LEVELS, alignments, "o-", label="two views of the same hidden points")
ax.axhline(K_NEIGHBOURS / (N_POINTS - 1), color="gray", ls=":", label="chance")
ax.set_xlabel("noise added to the second view"); ax.set_ylabel(f"mutual {K_NEIGHBOURS}-NN alignment"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The two views have different sizes (32 and 64 numbers) and one is nonlinear, yet their
# neighbour lists overlap far above chance, because both come from the same hidden points. Noise erodes the
# overlap toward chance. The metric compares only *who is near whom*, so it needs no mapping between the two
# spaces. The chapter measures it between a ViT and a CNN during training (its §35.15 table).

# %% [markdown]
# ## Try it
#
# Four exercises. Predict, run the answer cell, then change it.
#
# 1. **Balance loss.** Eight tokens, four experts, confident router. Compute the loss when the tokens split
#    2-2-2-2, 4-2-1-1, 5-3-0-0 and 8-0-0-0. Predict the order, and the value for 8-0-0-0.
# 2. **A word that is not there.** Replace "chips" by "processors" in the PaLM query. Predict what happens to the
#    BM25 score of the `palm` passage, and whether it is still ranked first.
# 3. **A tool error.** Script an agent whose first action is `calculator[6144 x 4]`. Predict the observation, and
#    how many steps the episode takes if the second step fixes the expression.
# 4. **Carries.** Predict `m.scratchpad(95, 75)` and `m.scratchpad(999, 1)`. How many digits does each answer have?

# %% [markdown]
# **Answer 1.** For a confident router the value is close to `1 + E * squared imbalance`. An even split gives 1;
# total collapse gives close to `E`.

# %%
for split in [(2, 2, 2, 2), (4, 2, 1, 1), (5, 3, 0, 0), (8, 0, 0, 0)]:
    rows_logits = [[8.0 if j == expert else 0.0 for j in range(4)] for expert, count in enumerate(split) for _ in range(count)]
    fractions = [count / sum(split) for count in split]
    approx = 1 + 4 * sum((v - 0.25) ** 2 for v in fractions)
    print(f"split {split}: m.balance_loss = {float(m.balance_loss(torch.tensor(rows_logits))):.4f}   1 + E * imbalance = {approx:.4f}")

# %% [markdown]
# **Answer 2.** The word "processors" is in no passage, so it contributes nothing; the score falls by exactly the
# contribution "chips" made. The passage stays first as long as its other rare words ("tpu", "palm") remain.

# %%
for query in ["how many TPU chips was PaLM trained on", "how many TPU processors was PaLM trained on", "how many processors was the big model trained on"]:
    query_scores = bm25.scores(query)
    order = np.argsort(-query_scores)
    print(f"{query!r}\n   palm score {query_scores[names.index('palm')]:.3f}; ranked first: {names[order[0]]} ({query_scores[order[0]]:.3f})")
with quiet():
    print("dense retriever on the last query ->", names[retriever.dense("how many processors was the big model trained on", 1)[0][0]])

# %% [markdown]
# **Answer 3.** `x` is not an operator, so the calculator returns an error string as the observation. The loop
# continues; the fix takes a second step and `finish` a third.

# %%
repair = ["Thought: multiply.\nAction: calculator[6144 x 4]",
          "Thought: the calculator needs * for multiplication.\nAction: calculator[6144 * 4]",
          "Thought: Done.\nAction: finish[24576]"]
answer, steps_used, transcript = m.react("What is 6144 times 4?", m.ScriptedLLM(repair), tools, log=lambda line: None)
print(transcript)
print("answer:", answer, " steps:", steps_used)

# %% [markdown]
# **Answer 4.** Every column that reaches 10 or more passes a carry of 1 to the next column. The chapter's function
# writes one step per column of the longer number; look at what it does with a carry out of the last column.

# %%
for first, second in [(95, 75), (999, 1), (5, 5), (40, 2)]:
    line = m.scratchpad(first, second)
    print(f"{first} + {second}: {line}   reward of this line: {m.add_reward(first, second, line)}")
print(f"\ntotal run time: {time.perf_counter() - T_START:.1f} s")
