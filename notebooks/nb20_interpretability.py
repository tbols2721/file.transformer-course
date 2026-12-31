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
# # Notebook 20: Inside GPT-2, with your own sentences
#
# Companion to [Chapter 20: Inside a trained Transformer](../tutorial/20_inside_a_trained_transformer.md).
# The tools (`get_attentions`, the head detectors, `residual_stream`, `logit_lens`, `ablate_heads`, `sequence_loss`, ...) are imported from `code/13_interpretability.py`; GPT-2 small is loaded from the local Hugging Face cache (downloaded once by Chapter 11 or 17).
#
# **What you can tinker with**
# - §20.2 attention heatmaps for **any sentence**, for any `(layer, head)` pairs
# - §20.3 head detectors: previous-token, first-token (sink) and positional (shuffle-test) scores for all 144 heads
# - §20.5 the logit lens on **any prompt**, with the probability of a target token at every depth
# - §20.8 the repeated-random-tokens test (induction heads): period and seed
# - §20.9 ablation: **any list of heads**, zero or mean mode, on the repeated sequence and on natural text
#
# GPT-2 small runs comfortably on the CPU for these short inputs (each cell takes a few seconds); the notebook keeps the model on the CPU so that the imported helpers, which build their inputs on the CPU, work unchanged.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # no download/loading bars in the outputs
import warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm's notebook-widget warning
import torch
import matplotlib.pyplot as plt
from nbhelpers import load_module, hf_local_first, PAPER_TXT

interp = load_module("13_interpretability.py")
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
tok = hf_local_first(AutoTokenizer, "gpt2")
# "eager" attention returns the (T, T) weight matrices; fused kernels never materialise them
model = hf_local_first(AutoModelForCausalLM, "gpt2", attn_implementation="eager").eval()
L, H, V = model.config.n_layer, model.config.n_head, model.config.vocab_size
print(f"GPT-2 small: {L} layers x {H} heads, d_model {model.config.n_embd}, vocab {V}")
# %matplotlib inline

# %% [markdown]
# ## 20.2 Attention patterns on a sentence of your choice
#
# Rows are query tokens, columns are key tokens, each row sums to 1. Edit the sentence and the list of heads. The chapter's named heads: `L4H11` previous-token, `L5H5` / `L5H1` / `L6H9` induction, and many sink heads that dump weight on the first token.

# %%
sentence = ("Attention is all you need. The Transformer is a model that relies entirely on "
            "attention, and the Transformer trains faster.")            # <- edit me
heads_to_show = [(4, 11), (5, 5), (0, 3)]                                 # <- edit me: (layer, head)

ids = tok(sentence, return_tensors="pt").input_ids                        # (1, T)
strs = [s.replace("Ġ", " ") for s in tok.convert_ids_to_tokens(ids[0])]
A = interp.get_attentions(model, ids)                                     # (L, H, T, T)
print(f"{ids.shape[1]} tokens; attention tensor {tuple(A.shape)}")
fig, ax = plt.subplots(1, len(heads_to_show), figsize=(4.2 * len(heads_to_show), 4.2))
for a, (l, h) in zip(ax, heads_to_show):
    interp.heat(a, A[l, h], f"L{l}H{h}  prev={interp.prev_token_score(A[l, h]):.2f}  "
                            f"first={interp.first_token_score(A[l, h]):.2f}", strs, strs)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 20.3 Head detectors over all 144 heads
#
# - **previous-token score**: mean weight from position `i` to `i-1` (1.0 = always one back)
# - **first-token score**: mean weight on position 0 (the "attention sink")
# - **positional score**: correlation of the pattern with the pattern on a token-shuffled copy of the sentence (1 = depends on position only; 0 = depends on content)

# %%
prev = interp.prev_token_score(A)                                         # (L, H)
first = interp.first_token_score(A)                                       # (L, H)
posc = interp.positional_score(model, ids, n_shuffles=3)                  # (L, H), three extra forward passes
print("top previous-token heads:", [f"L{i // H}H{i % H} {v:.2f}" for v, i in zip(*prev.flatten().topk(5))])
print(f"uniform-causal baseline for this length: {interp.uniform_prev_baseline(ids.shape[1]):.3f}")
print("top sink heads:          ", [f"L{i // H}H{i % H} {v:.2f}" for v, i in zip(*first.flatten().topk(5))])
print("most positional heads:   ", [f"L{i // H}H{i % H} {v:.2f}" for v, i in zip(*posc.flatten().topk(5))])
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
interp.grid(ax[0], prev, "previous-token score", annotate=True)
interp.grid(ax[1], first, "first-token (sink) score", annotate=True)
interp.grid(ax[2], posc.clamp(min=0), "positional score (shuffle test)", annotate=True)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 20.5 The logit lens on a prompt of your choice
#
# Apply the model's final LayerNorm and unembedding to the residual stream after every block. Row 0 is the embeddings, row `d` is after block `d-1`, row 12 is the model's real output. The last column tracks the probability of `target` at the final position.

# %%
prompt = "The Eiffel Tower is in the city of"                            # <- edit me
target = " Paris"                                                         # <- edit me (one GPT-2 token, with the leading space)

pids = tok(prompt, return_tensors="pt").input_ids
pstrs = [s.replace("Ġ", " ") for s in tok.convert_ids_to_tokens(pids[0])]
resid = interp.residual_stream(model, pids)                               # (L+1) x (T, D)
ll = interp.logit_lens(model, resid)                                      # (L+1, T, V)
tid = tok(target).input_ids
assert len(tid) == 1, f"{target!r} is {len(tid)} tokens; pick a single-token target"
with torch.no_grad():
    print("row 12 equals the model's logits:", torch.allclose(ll[-1], model(pids).logits[0], atol=1e-4))
print("depth  " + " ".join(f"{s.strip()[:9]:>10s}" for s in pstrs) + f"   P({target!r})")
for d in range(ll.shape[0]):
    toks_ = [tok.decode(ll[d, c].argmax()).replace("\n", "\\n") for c in range(len(pstrs))]
    print(f"{d:>5d}  " + " ".join(f"{t.strip()[:9]:>10s}" for t in toks_) + f"   {ll[d, -1].softmax(-1)[tid[0]]:.3f}")
print("residual-stream norm at the last position, by depth:", [round(r[-1].norm().item(), 1) for r in resid])

# %% [markdown]
# ## 20.8 Induction heads: random tokens, repeated
#
# A random sequence `R` cannot be predicted (loss near `ln 50257 = 10.8` for the first copy), but when it repeats the model copies it: the loss on the second copy collapses. The heads that do it attend from each token to the token that *followed* its earlier occurrence (induction score). Edit `period` and `seed`.

# %%
period, seed = 50, 0                                                      # <- edit me

seq = interp.repeated_random_tokens(V, period, seed=seed, bos=tok.bos_token_id)   # (1, 2*period + 1)
nll = interp.sequence_loss(model, seq)                                    # (2*period,)
first_half, second_half = nll[:period].mean().item(), nll[period:].mean().item()
print(f"mean loss: first copy {first_half:.3f} nats, second copy {second_half:.3f} nats (uniform guess {math.log(V):.3f})")
Ar = interp.get_attentions(model, seq)
ind = interp.induction_score(Ar, period)                                  # (L, H)
top = ind.flatten().topk(8)
top_heads = [(int(i) // H, int(i) % H) for i in top.indices]
print("top induction heads:", [f"L{l}H{h} {v:.2f}" for (l, h), v in zip(top_heads, top.values)],
      f" median over all heads {ind.median():.3f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
interp.grid(ax[0], ind, f"induction score (period {period})", annotate=True)
ax[1].plot(range(1, 2 * period + 1), nll.tolist(), color="#2a78d6", lw=1.2)
ax[1].axvline(period + 0.5, color="#898781", lw=0.8, ls="--")
ax[1].set(xlabel="position", ylabel="loss (nats)", title="per-token loss: R then R again")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 20.9 Ablate heads of your choice
#
# `mode="zero"` removes the head's output; `mode="mean"` replaces it by its average over positions (keeps the head's constant contribution, removes its position-specific information). Edit the list. The control is five random heads with a low induction score: ablating them barely changes anything.

# %%
heads = top_heads[:5]                                                     # <- edit me, e.g. [(5, 5), (5, 1), (6, 9)]
mode = "mean"                                                             # <- "zero" or "mean"

def losses(model_):
    n_ = interp.sequence_loss(model_, seq)
    return n_[:period].mean().item(), n_[period:].mean().item()

g = torch.Generator().manual_seed(0)
low = (ind < 0.05).nonzero()
control = [tuple(low[i].tolist()) for i in torch.randperm(len(low), generator=g)[:5]]
print(f"{'ablated':<36s} {'first copy':>10s} {'second copy':>11s}")
print(f"{'nothing':<36s} {first_half:>10.3f} {second_half:>11.3f}")
with interp.ablate_heads(model, heads, mode):
    a, b = losses(model)
print(f"{str([f'L{l}H{h}' for l, h in heads]) + ' (' + mode + ')':<36s} {a:>10.3f} {b:>11.3f}")
with interp.ablate_heads(model, control, mode):
    a, b = losses(model)
print(f"{'5 control heads (' + mode + ')':<36s} {a:>10.3f} {b:>11.3f}   control = {[f'L{l}H{h}' for l, h in control]}")
print("-- one at a time:")
for l, h in heads:
    with interp.ablate_heads(model, [(l, h)], mode):
        a, b = losses(model)
    print(f"{f'   L{l}H{h} alone':<36s} {a:>10.3f} {b:>11.3f}")

# %% [markdown]
# Does removing them hurt ordinary English? 128 tokens of the paper's text, intact vs ablated:

# %%
text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
nat = torch.tensor([tok(text).input_ids[200:328]])
base = interp.nll_sentence(model, nat)
with interp.ablate_heads(model, heads, mode):
    abl = interp.nll_sentence(model, nat)
with interp.ablate_heads(model, control, mode):
    ctl = interp.nll_sentence(model, nat)
print(f"mean loss on natural text: intact {base:.3f}, your heads ablated {abl:.3f}, control heads ablated {ctl:.3f}")
