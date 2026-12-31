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
# # Notebook 45: Reading real code with Python as your flashlight
#
# Companion to [Chapter 45: Reading real code](../tutorial/45_reading_real_code.md).
# The code comes from the chapter's folder `code/reading/`: `hf_llama_tour.py` (a tiny Llama built from a
# configuration, traced with hooks), `load_gpt2_into_lab.py` (a GPT-2 checkpoint mapped onto the lab's names, and
# the MFU arithmetic) and `gguf_reader.py` (a reader for the file format llama.cpp loads). Nothing is copied.
#
# **Which path runs.** Everything is on the CPU and offline (`HF_HUB_OFFLINE=1` is set in the first cell).
# - The Llama is the chapter's own stand-in: `tiny_model()` builds Hugging Face's real `LlamaForCausalLM` class
#   from a small configuration with random weights. The *code path* is the library's; no weights are downloaded.
# - The GPT-2 mapping runs first on a tiny random GPT-2 built the same way. Then, **only if** the 124-million
#   parameter `gpt2` checkpoint is already in this machine's Hugging Face cache, the chapter's own check runs on
#   it too; the cell prints which of the two happened.
# - The GGUF file is the chapter's fixture, written into a `tempfile` folder (printed as `$TMP`). No llama.cpp
#   binary is needed.
# - The nanoGPT training run and the C++ reading of §45.2 and §45.4 are not repeated here; they need a clone of
#   other people's repositories.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the token ids fed to the tiny Llama and which module you hang a hook on
# - the number of key/value heads in the configuration (and what that does to the shapes)
# - how many tokens to generate when comparing "with cache" and "without cache"
# - the size of the tiny GPT-2 and which mapping mistake to plant
# - which byte of the GGUF file to damage
# - the inputs of the MFU estimate
#
# **Run time:** about 10 seconds.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. The remarks describe the default values.

# %% [markdown]
# ## 0. Setup
#
# The cell imports the chapter's three scripts as modules. Importing runs none of their experiments, because each
# keeps its work inside functions and behind `if __name__ == '__main__':` (that line means "only when this file
# is run as a program, not when it is imported").
#
# One helper, `quiet()`, needs a word. The installed `transformers` library prints deprecation notices and
# progress bars on **stderr** (the second output channel every program has, meant for diagnostics). They would
# bury the lines this notebook is about, so `quiet()` discards stderr and Python warnings for the block of code
# inside it, and `set_verbosity_error()` tells the library's own logger to report errors only. Nothing printed
# with `print` is hidden.
#
# **Say it aloud:** "`with quiet():` runs the indented block with the library's notices switched off."
#
# **Predict first:** the tiny Llama has a vocabulary of 32 tokens and a hidden width of 16. How many numbers are in
# its token-embedding table?

# %%
import contextlib
import inspect
import io
import math
import os
import shutil
import struct
import sys
import tempfile
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"                       # never reach for the network
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from nbhelpers import CODE



@contextlib.contextmanager
def quiet():
    """Discard stderr and Python warnings inside the block (library notices and progress bars)."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


sys.path.insert(0, str(CODE / "reading"))
with quiet():                                            # importing transformers prints a progress-bar notice
    import gguf_reader
    import hf_llama_tour as tour
    import load_gpt2_into_lab as g2
    import transformers
transformers.utils.logging.set_verbosity_error()         # the library's own log: errors only

# %matplotlib inline
ROOT = CODE.parent
TMP = Path(tempfile.mkdtemp(prefix="nb45_"))
torch.manual_seed(0)


def relative(path):
    """A path shown relative to the repository, the installed packages or the scratch folder; never absolute."""
    text = str(path).replace(str(TMP), "$TMP").replace(str(ROOT) + os.sep, "")
    marker = "site-packages" + os.sep
    return text[text.index(marker):] if marker in text else text


with quiet():
    model = tour.tiny_model()
    model.set_attn_implementation("eager")
embedding = model.model.embed_tokens.weight
print("class of the model:", type(model).__name__)
print("token-embedding table shape:", tuple(embedding.shape), "->", embedding.numel(), "numbers")
print("total parameters:", sum(p.numel() for p in model.parameters()))
print("scratch folder: $TMP")

# %% [markdown]
# **What to notice.** 32 rows (one per token) of 16 numbers each. The model is tiny on purpose: every shape below
# is small enough to check in your head, and the *class* is the same one that runs a full-size Llama.

# %% [markdown]
# ## 1. First reading move: ask Python where the code is
#
# You do not have to hunt for a file. Every Python object can tell you where it was defined. `inspect.getsourcefile`
# returns the file, `inspect.getsourcelines` the source lines and the line number they start at.
#
# The cell asks three questions about the model's attention module: which class is it, which file defines it, and
# how long is its `forward` method (the method that runs when you call the module).
#
# **Say it aloud:** "`type(obj)` is the class; `inspect.getsourcefile(type(obj))` is the file that class lives in."
#
# **Predict first:** will the file be inside this repository or inside the installed `transformers` package?

# %%
attention_module = model.model.layers[0].self_attn
lines, first_line = inspect.getsourcelines(type(attention_module).forward)
print("object:", "model.model.layers[0].self_attn")
print("class: ", type(attention_module).__name__)
print("file:  ", relative(inspect.getsourcefile(type(attention_module))))
print(f"forward: {len(lines)} lines, starting at line {first_line}")
print("\nits signature (the inputs it accepts):")
print("  forward" + str(inspect.signature(type(attention_module).forward)))
print("\nthe lines of forward that mention a projection or the attention call:")
for offset, line in enumerate(lines):
    if any(word in line for word in ("q_proj", "k_proj", "v_proj", "o_proj", "attention_interface")):
        print(f"  {first_line + offset}: {line.rstrip()}")

# %% [markdown]
# **What to notice.** The file is in the installed package (`site-packages/transformers/models/llama/`), not in
# this repository: you are reading the library everyone uses. Filtering the method for four names already gives
# the outline of §45.3: project to queries, keys and values, call an attention function, project the output.
# This is how to read a large file: decide what you are looking for, then search for it.

# %% [markdown]
# ## 2. The module tree: names, classes, parameter counts
#
# A PyTorch model is a tree of modules. `named_modules()` walks the tree and gives each node's dotted name (for
# example `model.layers.0.self_attn.q_proj`). The cell prints the nodes of the first block with their class and
# number of parameters, then adds the parameters up by role.
#
# **Say it aloud:** "`q_proj` is a Linear from 16 to 16, so it holds 16 times 16 weights."
#
# **Predict first:** `q_proj` maps 16 numbers to 16. The configuration has 4 query heads and 2 key/value heads.
# How many outputs will `k_proj` have?

# %%
for name, module in model.named_modules():
    if name.startswith("model.layers.0") and not list(module.children()):
        detail = f"{module.in_features} -> {module.out_features}" if hasattr(module, "in_features") else ""
        count = sum(p.numel() for p in module.parameters())
        print(f"{name:42s} {type(module).__name__:14s} {detail:10s} {count:5d} parameters")

roles = {"token embedding": 0, "attention q, k, v, o": 0, "MLP gate, up, down": 0, "norms": 0, "output head": 0}
for name, p in model.named_parameters():
    if "embed_tokens" in name:
        roles["token embedding"] += p.numel()
    elif "self_attn" in name:
        roles["attention q, k, v, o"] += p.numel()
    elif ".mlp." in name:
        roles["MLP gate, up, down"] += p.numel()
    elif "norm" in name:
        roles["norms"] += p.numel()
    else:
        roles["output head"] += p.numel()
print()
for role, count in roles.items():
    print(f"{role:22s} {count:5d}")
print(f"{'sum':22s} {sum(roles.values()):5d}")
print("head shares the embedding's memory:", model.lm_head.weight is model.model.embed_tokens.weight,
      "| config.tie_word_embeddings =", model.config.tie_word_embeddings)

fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.barh(list(roles), list(roles.values()), color="#4878a8")
for i, count in enumerate(roles.values()):
    ax.text(count + 20, i, str(count), va="center")
ax.invert_yaxis()
ax.set_xlim(0, max(roles.values()) * 1.15)
ax.set_xlabel("parameters")
ax.set_title("Where the tiny Llama's parameters are (2 blocks, width 16)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** `k_proj` and `v_proj` map 16 to 8, half of `q_proj`. That is **grouped-query attention**:
# 4 query heads share 2 key/value heads, and each head is 4 wide, so keys need `2 * 4 = 8` numbers. The names
# differ from the lab's (`gate_proj`/`up_proj`/`down_proj` here; the lab's SwiGLU has the same three matrices), and
# the output head here is a separate matrix the same size as the embedding: this configuration does not tie
# them (`tie_word_embeddings` is False), whereas the lab's GPT does. That is a difference you find in the
# configuration, not in the forward code.

# %% [markdown]
# ## 3. Second reading move: a forward hook prints what flows through
#
# Reading tells you what the code says. A **forward hook** tells you what it does: it is a function PyTorch calls
# every time a module finishes its `forward`, with the module, its inputs and its output. The chapter's script
# hangs one on every leaf module. First do it for a single module by hand.
#
# **Say it aloud:** "`module.register_forward_hook(fn)` asks PyTorch to call `fn(module, inputs, output)` after
# each forward pass of that module. The handle it returns has `.remove()`."
#
# **Predict first:** the input is 4 token ids in one batch. What is the shape of `q_proj`'s output? Of `k_proj`'s?

# %%
ids = torch.tensor([[1, 4, 7, 9]])                       # <- edit me: token ids below 32, shape (batch=1, T=4)
WATCH = ["model.embed_tokens",                           # <- edit me: dotted names from the tree above
         "model.layers.0.self_attn.q_proj",
         "model.layers.0.self_attn.k_proj",
         "model.layers.0.mlp.gate_proj",
         "lm_head"]

handles = []
for name in WATCH:
    module = model.get_submodule(name)
    handles.append(module.register_forward_hook(
        lambda m, inputs, output, n=name: print(f"{n:36s} in {tuple(inputs[0].shape)!s:12s} out {tuple(output.shape)}")))
with torch.no_grad(), quiet():
    logits = model(ids).logits
for handle in handles:
    handle.remove()
print("\nlogits:", tuple(logits.shape), "= (batch, tokens, vocabulary)")

# %% [markdown]
# **What to notice.** Token ids `(1, 4)` become vectors `(1, 4, 16)`; queries stay 16 wide, keys are 8 wide, the
# MLP widens to 32, and the head produces 32 scores per position, one per vocabulary entry. Always remove hooks
# when you are done: a hook left on a model keeps firing on every later call.

# %% [markdown]
# ### The chapter's full trace
#
# `hf_llama_tour.main(folder)` does the same for every leaf module, prints the shapes that reach the attention
# function, checks the cache, generates with and without it, and saves and reloads the model. The folder it saves
# to is a parameter; here it is `$TMP/tiny-llama`. The cell captures everything the function prints, shows the
# attention lines and the tail, and compares the whole trace with the lesson's recorded one.
#
# **Say it aloud:** "Q is batch, query heads, tokens, head width. K has the key/value head count in the second
# place."
#
# **Predict first:** fill in the four numbers of `K (?, ?, ?, ?)` for 1 batch, 2 key/value heads, 4 tokens, head
# width 4.

# %%
captured = io.StringIO()
with contextlib.redirect_stdout(captured), quiet():
    tour.main(TMP / "tiny-llama")
trace = captured.getvalue().rstrip().splitlines()

print(f"{len(trace)} lines printed by hf_llama_tour.main. The attention lines:")
for line in trace:
    if line.startswith("attention layer"):
        print("  " + line)
print("\nthe last eight lines:")
for line in trace[-8:]:
    print("  " + line)

recorded = (ROOT / "runs" / "45" / "llama-tour-final.log").read_text().rstrip().splitlines()
print("\nidentical to the lesson's recorded trace (runs/45/llama-tour-final.log):", trace == recorded)
print("files saved:", sorted(p.name for p in (TMP / "tiny-llama").iterdir()))

# %% [markdown]
# **What to notice.** The attention function receives 4 query heads and 2 key/value heads. The trace printed here
# is line for line the one stored with the lesson. The last lines are the evidence the chapter's opening question
# asks for, and the next section rebuilds them one step at a time.

# %% [markdown]
# ## 4. The configuration is the contract: change one field, watch the shapes
#
# The chapter says to open the configuration first, because it decides which tensors can exist. The cell builds
# the same tiny Llama three times, changing only `num_key_value_heads`, and reads the key projection's shape and
# the model's size. A fourth value that does not divide the 4 query heads is tried too.
#
# **Say it aloud:** "Keys need key/value heads times head width numbers. Head width is hidden width divided by
# query heads: 16 over 4 is 4."
#
# **Predict first:** with 1 key/value head, how many outputs does `k_proj` have? With 4?

# %%
from transformers import LlamaConfig, LlamaForCausalLM

KV_HEADS = [1, 2, 4, 3]                                   # <- edit me: key/value head counts to try
base = model.config.to_dict()
for kv in KV_HEADS:
    config = LlamaConfig(**{**base, "num_key_value_heads": kv})
    try:
        with quiet():
            torch.manual_seed(0)
            candidate = LlamaForCausalLM(config).eval()
            out = candidate(ids, use_cache=True)
        k_proj = candidate.model.layers[0].self_attn.k_proj
        cache_keys = tuple(out.past_key_values.layers[0].keys.shape)
        print(f"kv heads {kv}: k_proj {k_proj.in_features} -> {k_proj.out_features}, cached keys {cache_keys}, "
              f"parameters {sum(p.numel() for p in candidate.parameters())}")
    except Exception as error:                            # noqa: BLE001  (show whatever the library raises)
        print(f"kv heads {kv}: {type(error).__name__}: {str(error).splitlines()[0][:90]}")

# %% [markdown]
# **What to notice.** Fewer key/value heads means a narrower key projection, a smaller cache (its second dimension
# is the key/value head count) and fewer parameters. With 4 it is ordinary multi-head attention. With 3 the model
# cannot run: 4 query heads cannot be shared evenly among 3 key/value heads, and the failure appears when the
# tensors are reshaped. One number in a configuration file decided all of this, which is why you read it first.

# %% [markdown]
# ## 5. The cache: prove that history is reused and predictions do not change
#
# Generating text means running the model once per new token. Without a **cache**, each run re-reads the whole
# sequence so far. With a key/value cache, the model keeps each layer's keys and values for the tokens it has
# already seen and is given only the newest token.
#
# Two things must both be true, and they need different evidence:
# 1. *history is reused*: the model really receives shorter inputs (count them with a hook on the embedding);
# 2. *predictions do not change*: the generated ids are the same either way.
#
# **Say it aloud:** "With the cache the model is fed the prompt once, then one token at a time. Without it, the
# input grows by one each step."
#
# **Predict first:** the prompt has 4 tokens and 6 new tokens are generated. Write the list of input lengths with
# the cache, and without. How many token positions does each way process in total?

# %%
NEW_TOKENS = 6                                            # <- edit me

lengths, generated = {}, {}
seen = []
hook = model.model.embed_tokens.register_forward_hook(lambda m, inputs, output: seen.append(inputs[0].shape[1]))
for use_cache in (True, False):
    seen.clear()
    with torch.no_grad(), quiet():
        result = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False, use_cache=use_cache)
    lengths[use_cache], generated[use_cache] = list(seen), result[0].tolist()
hook.remove()

for use_cache in (True, False):
    print(f"cache {use_cache!s:5s}: input lengths {lengths[use_cache]}  total positions {sum(lengths[use_cache])}")
    print(f"             generated ids {generated[use_cache]}")
print("same ids either way:", generated[True] == generated[False])
T0 = ids.shape[1]
print(f"arithmetic check, no cache: {T0} + {T0 + 1} + ... + {T0 + NEW_TOKENS - 1} =",
      sum(range(T0, T0 + NEW_TOKENS)), "| with cache:", T0, "+", NEW_TOKENS - 1, "=", T0 + NEW_TOKENS - 1)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
steps = np.arange(1, NEW_TOKENS + 1)
ax.bar(steps - 0.2, lengths[False], width=0.4, color="#c0392b", label=f"no cache (total {sum(lengths[False])})")
ax.bar(steps + 0.2, lengths[True], width=0.4, color="#2a9d3a", label=f"with cache (total {sum(lengths[True])})")
ax.set_xlabel("generation step (which new token is being produced)")
ax.set_ylabel("token positions fed to the model")
ax.set_title("Same generated ids, very different amounts of work", fontsize=10)
ax.set_xticks(steps); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the cache the lengths are the prompt and then ones; without it they climb. The ids are
# identical. The totals show the cost: without a cache the work grows roughly with the *square* of the length
# (a sum `4 + 5 + 6 + ...`), with it the work grows in a straight line.

# %% [markdown]
# ### The numbers behind "predictions do not change"
#
# Equal ids could hide small differences (the largest score only has to stay the largest). The stricter check
# compares the scores themselves: feed 4 tokens and keep the cache, then feed 1 more token with that cache, and
# compare with the last position of a single 5-token run.
#
# **Say it aloud:** "Cached call on one token versus the last position of the full call: the largest absolute
# difference should be at the level of floating-point rounding."
#
# **Predict first:** will the difference be exactly 0, around 1e-7, or around 1e-2?

# %%
NEXT = 3                                                  # <- edit me: the fifth token id
with torch.no_grad(), quiet():
    first = model(ids, use_cache=True)
    cached = model(torch.tensor([[NEXT]]), past_key_values=first.past_key_values).logits
    full = model(torch.cat([ids, torch.tensor([[NEXT]])], dim=1), use_cache=False).logits[:, -1:]
difference = (cached - full).abs().max().item()
print("cached keys of layer 0 after 5 tokens:", tuple(first.past_key_values.layers[0].keys.shape),
      "= (batch, kv heads, tokens so far, head width)")
print(f"largest |cached - full| over the {cached.numel()} scores: {difference:.9f}")
print(f"largest |score|: {full.abs().max().item():.4f}   float32 spacing near 1: {np.finfo(np.float32).eps:.1e}")
print("lesson's recorded line:", next(line for line in recorded if line.startswith("incremental")))

# %% [markdown]
# **What to notice.** Not exactly zero, and tiny: a few units of float32 rounding. The two calls do the same
# arithmetic in a different order (one concatenates stored keys, one computes them all at once), and floating-point
# addition is not exactly order-independent. The cache holds 5 tokens after the second call because the model
# appended the new token's keys to it.

# %% [markdown]
# ## 6. Loading someone else's weights: names, layouts, and the mistake `strict=True` cannot see
#
# A **checkpoint** is a dictionary from names to tensors (a `state_dict`). To load GPT-2's into a class with the
# lab's names, `map_gpt2_keys` does three kinds of work: rename keys, **split** the packed query/key/value matrix
# into three, and **transpose** weights, because GPT-2's `Conv1D` layer stores a weight as `(inputs, outputs)`
# while `nn.Linear` stores `(outputs, inputs)`.
#
# The cell builds a tiny GPT-2 from Hugging Face's real class (random weights, no download), prints a few of its
# tensors next to the mapped ones, loads them with the chapter's `load_into_lab`, and compares the two models'
# outputs on the same ids.
#
# **Say it aloud:** "`c_attn.weight` is 16 by 48: 16 inputs, and 48 outputs that are query, key and value packed
# side by side. Split the 48 into three 16s, then transpose each."
#
# **Predict first:** after the split and the transpose, what shape is `blocks.0.attn.wq.weight`?

# %%
from transformers import GPT2Config, GPT2LMHeadModel

D_MODEL, N_LAYER, N_HEAD, VOCAB = 16, 2, 2, 50            # <- edit me: the tiny GPT-2's size
torch.manual_seed(0)
with quiet():
    hf_gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB, n_positions=16, n_embd=D_MODEL, n_layer=N_LAYER,
                                         n_head=N_HEAD, bos_token_id=0, eos_token_id=0)).eval()
for p in hf_gpt2.parameters():                            # larger random weights than the default initialisation,
    if p.dim() == 2:                                      # so that every difference below is easy to see
        torch.nn.init.normal_(p, std=0.3)

state = hf_gpt2.state_dict()
mapped = g2.map_gpt2_keys(state, N_LAYER)
print("Hugging Face name and shape                         ->  lab name and shape")
for hf_name, lab_name in [("transformer.wte.weight", "embed.weight"),
                          ("transformer.h.0.attn.c_attn.weight", "blocks.0.attn.wq.weight"),
                          ("transformer.h.0.attn.c_attn.bias", "blocks.0.attn.wq.bias"),
                          ("transformer.h.0.attn.c_proj.weight", "blocks.0.attn.wo.weight"),
                          ("transformer.h.0.mlp.c_fc.weight", "blocks.0.ffn.w1.weight")]:
    print(f"{hf_name:36s} {tuple(state[hf_name].shape)!s:10s} ->  {lab_name:26s} {tuple(mapped[lab_name].shape)}")
print("keys in the HF checkpoint:", len(state), "| keys after mapping:", len(mapped))

gpt2_ids = torch.tensor([[1, 5, 9, 3, 7]])                # <- edit me: ids below VOCAB
lab_model = g2.load_into_lab(hf_gpt2)
with torch.no_grad():
    reference = hf_gpt2(gpt2_ids).logits
    error_correct = (reference - lab_model(gpt2_ids)).abs().max().item()
print(f"\nlargest |HF logits - lab logits|: {error_correct:.2e}   (largest |logit|: {reference.abs().max().item():.2f})")

# %% [markdown]
# **What to notice.** `(16, 48)` became `(16, 16)` for the query weight; the bias `(48,)` became `(16,)` with no
# transpose (a bias has one axis). `c_fc.weight` is `(16, 64)` in GPT-2's layout and `(64, 16)` in `nn.Linear`'s.
# Two separately written forward passes agree to rounding error: that agreement, not the successful load, is the
# evidence that the mapping is right.

# %% [markdown]
# ### Plant the mistakes
#
# `load_state_dict(strict=True)` checks that every key is present and every **shape** matches. The chapter warns
# that this "cannot detect an accidental transpose of a square matrix or a wrong activation". The cell plants
# three mistakes, one at a time, and measures the output error of each:
#
# - **forgot a transpose, non-square**: `c_fc.weight` copied without `.T`;
# - **forgot a transpose, square**: the attention output projection `c_proj.weight` (16 by 16) copied without `.T`;
# - **wrong activation**: the exact GELU in place of GPT-2's tanh approximation (weights all correct).
#
# **Say it aloud:** "Strict loading compares names and shapes. A 16-by-16 matrix transposed is still 16 by 16."
#
# **Predict first:** which of the three mistakes will `load_state_dict` refuse?

# %%
def error_of(candidate):
    with torch.no_grad():
        return (reference - candidate(gpt2_ids)).abs().max().item()


results = {"correct mapping": ("loads", error_correct)}

for label, hf_name, lab_name in [("forgot .T on c_fc (non-square)", "transformer.h.0.mlp.c_fc.weight", "blocks.0.ffn.w1.weight"),
                                 ("forgot .T on c_proj (square)", "transformer.h.0.attn.c_proj.weight", "blocks.0.attn.wo.weight")]:
    wrong = dict(mapped)
    wrong[lab_name] = state[hf_name]                      # the planted mistake: no transpose
    candidate = g2.GPT2CompatibleLab(hf_gpt2.config).eval()
    try:
        candidate.load_state_dict(wrong, strict=True)
        results[label] = ("loads", error_of(candidate))
    except RuntimeError as error:
        results[label] = ("REFUSED: " + str(error).splitlines()[1].strip()[:70], None)

wrong_activation = g2.load_into_lab(hf_gpt2)
for block in wrong_activation.blocks:                     # replace the tanh-approximate GELU by the exact one
    block.ffn.forward = lambda x, ffn=block.ffn: ffn.w2(F.gelu(ffn.w1(x)))
results["exact GELU, weights correct"] = ("loads", error_of(wrong_activation))

for label, (status, error) in results.items():
    if error is None:
        print(f"{label:32s} {status[:7]}  no model to run")
        print(f"{'':32s} message: {status[9:]}...")
    else:
        print(f"{label:32s} {status:7s}  largest logit error {error:.2e}")

runnable = {label: error for label, (status, error) in results.items() if error is not None}
fig, ax = plt.subplots(figsize=(6.8, 2.8))
colors = ["#2a9d3a"] + ["#c0392b"] * (len(runnable) - 1)
ax.barh(list(runnable), list(runnable.values()), color=colors)
ax.set_xscale("log")
for i, error in enumerate(runnable.values()):
    ax.text(error * 1.3, i, f"{error:.1e}", va="center")
ax.invert_yaxis()
ax.set_xlim(min(runnable.values()) / 3, max(runnable.values()) * 30)
ax.set_xlabel("largest |HF logits - lab logits| (log scale)")
ax.set_title("Mistakes that load without complaint, measured by a forward comparison", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Only the non-square transpose is refused, with a "size mismatch" message. The square one
# loads silently and the outputs are badly wrong. The wrong activation also loads (there is nothing to load: an
# activation has no weights) and gives an error far above rounding and far below the transpose: the kind of bug
# that makes a model "a little worse" and survives for months. Only running both models on the same input and
# comparing numbers exposes either.

# %% [markdown]
# ### The same check on the real GPT-2, if it is on this machine
#
# The chapter's command runs this comparison on the pretrained 124-million-parameter `gpt2`. The cell tries to
# load it **from the local cache only**. If it is there, the chapter's functions run on it; if not, the cell says
# so and shows the lesson's recorded output. Either way no network is used.
#
# **Predict first:** GPT-2 has 12 blocks. The mapping makes 3 global tensors, 2 for the final norm and some number
# per block. With 16 keys per block, how many keys in total?

# %%
try:
    with quiet():
        pretrained = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True, attn_implementation="eager").eval()
except Exception as error:                                # noqa: BLE001  (not cached, or a different cache layout)
    pretrained = None
    print(f"PATH: recorded evidence. `gpt2` is not in the local cache ({type(error).__name__}).")
    print("The lesson's recorded output (runs/45/gpt2-clean.log):")
    print((ROOT / "runs" / "45" / "gpt2-clean.log").read_text().rstrip())

if pretrained is not None:
    print("PATH: live. `gpt2` was found in the local Hugging Face cache; nothing was downloaded.")
    big = g2.load_into_lab(pretrained)
    hello = torch.tensor([[15496, 11, 616, 1438, 318]])   # the chapter's five ids ("Hello, my name is")
    with torch.no_grad():
        ref, got = pretrained(hello).logits, big(hello)
    keys = g2.map_gpt2_keys(pretrained.state_dict(), pretrained.config.n_layer)
    print("parameters:", big.num_params())
    print("mapped keys:", len(keys), "=", "3 + 2 +", pretrained.config.n_layer, "*",
          (len(keys) - 5) // pretrained.config.n_layer)
    print("logits:", tuple(got.shape), f"largest absolute error {(ref - got).abs().max().item():.9f}")
    print("same most-likely token at every position:", torch.equal(ref.argmax(-1), got.argmax(-1)))
    for block in big.blocks:
        block.ffn.forward = lambda x, ffn=block.ffn: ffn.w2(F.gelu(ffn.w1(x)))
    with torch.no_grad():
        got_exact = big(hello)
    exact_error = (ref - got_exact).abs().max().item()
    print(f"with the exact GELU instead: largest error {exact_error:.4f} "
          f"({exact_error / (ref - got).abs().max().item():.0f} times the correct mapping's), "
          f"same most-likely tokens: {torch.equal(ref.argmax(-1), got_exact.argmax(-1))}")
    del pretrained, big

# %% [markdown]
# **What to notice.** On the live path the numbers to compare with the lesson's `[run here]` block in §45.6 are the
# parameter count, the number of mapped keys and the largest absolute error (the lesson records `0.000045776`;
# the last digits can differ between CPUs and library versions, the order of magnitude should not). The exact-GELU
# line is this notebook's addition: on trained weights the "small" activation difference is far above rounding
# error (the ratio is printed), yet here it leaves the most likely tokens unchanged, so a test that compared only
# the predicted tokens would not notice it.

# %% [markdown]
# ## 7. GGUF: a file format read byte by byte
#
# llama.cpp loads models from **GGUF** files. The chapter's point is that such a file is a *container* before it
# is a model: a fixed header, a list of key/value metadata, a directory of tensors (name, shape, type, offset),
# padding, then the raw numbers. `gguf_reader.make_fixture(path)` writes the lab's tiny GPT into that layout;
# `read_gguf(path)` reads it back.
#
# First read the 24-byte header by hand with `struct.unpack`. The format string `'<4sIQQ'` means: `<` little-endian
# (least significant byte first), `4s` four raw bytes, `I` an unsigned 4-byte integer, `Q` an unsigned 8-byte
# integer, twice.
#
# **Say it aloud:** "Four bytes of magic, a 4-byte version, an 8-byte tensor count, an 8-byte metadata count:
# 4 + 4 + 8 + 8 is 24 bytes."
#
# **Predict first:** what four characters are the magic?

# %%
gguf_path = TMP / "lab-weights.gguf"
lab_gpt = gguf_reader.make_fixture(gguf_path)
raw = gguf_path.read_bytes()

print("file:", relative(gguf_path), "|", len(raw), "bytes")
print("first 24 bytes:", raw[:24].hex(" "))
magic, version, tensor_count, metadata_count = struct.unpack("<4sIQQ", raw[:24])
print("magic", magic, "| version", version, "| tensors", tensor_count, "| metadata entries", metadata_count)

# the first metadata entry, by hand: a string is an 8-byte length followed by that many bytes
(key_length,) = struct.unpack("<Q", raw[24:32])
key = raw[32:32 + key_length].decode()
(value_type,) = struct.unpack("<I", raw[32 + key_length:36 + key_length])
print(f"first metadata key: length {key_length}, text {key!r}, value type {value_type} (8 means string)")

# %% [markdown]
# **What to notice.** The magic is the four ASCII letters `GGUF`. The version bytes `03 00 00 00` are the number 3
# written least-significant byte first: that is what little-endian looks like. Every later field is found the
# same way: you know the type of the next field, so you know how many bytes to take.

# %% [markdown]
# ### The directory, and one number followed all the way to the model
#
# `read_gguf` returns the metadata dictionary, the tensor directory and the position where tensor data starts.
# The cell prints the first directory rows, then takes the first tensor's first number straight from the file
# bytes and compares it with the model's parameter.
#
# **Say it aloud:** "A directory row is name, dimensions, type, offset. The number lives at data start plus
# offset."
#
# **Predict first:** the embedding is 32 tokens by 16 numbers in PyTorch, shape `(32, 16)`. The file writes
# dimensions fastest-changing first. What dimensions does the directory show?

# %%
metadata, directory, data_start = gguf_reader.read_gguf(gguf_path)
print("metadata:", metadata)
print("tensors:", len(directory), "| data starts at byte", data_start, "| file bytes", len(raw))
print(f"\n{'name':34s} {'dims':10s} type {'offset':>6s} {'bytes':>6s}")
sizes = []
for name, dims, kind, offset in directory:
    sizes.append(4 * math.prod(dims))
for (name, dims, kind, offset), size in list(zip(directory, sizes))[:6]:
    print(f"{name:34s} {dims!s:10s} {kind:4d} {offset:6d} {size:6d}")
print("...")

name, dims, kind, offset = directory[0]
(first_number,) = struct.unpack("<f", raw[data_start + offset:data_start + offset + 4])
parameter = dict(lab_gpt.named_parameters())[name]
print(f"\nfirst float of {name!r} read from the file: {first_number:.9f}")
print(f"the model's {name}[0, 0]:                 {parameter[0, 0].item():.9f}")
print("PyTorch shape", tuple(parameter.shape), "-> directory dims", dims)
print("header + metadata + directory + padding:", data_start, "bytes | tensor data:", len(raw) - data_start, "bytes |",
      f"numbers stored: {sum(sizes) // 4} | model parameters: {lab_gpt.num_params()}")
print("lesson's recorded reader output (runs/45/gguf-final.log):")
print("  " + (ROOT / "runs" / "45" / "gguf-final.log").read_text().rstrip().replace("\n", "\n  "))

fig, ax = plt.subplots(figsize=(7.4, 2.4))
ax.barh(0, data_start, left=0, color="black", label="header, metadata, directory")
palette = plt.cm.tab20(np.arange(len(directory)) % 20)
for (name, dims, kind, offset), size, color in zip(directory, sizes, palette):
    ax.barh(0, size, left=data_start + offset, color=color, edgecolor="white", linewidth=0.5)
largest = int(np.argmax(sizes))
for index in sorted({0, largest}):
    name, dims, kind, offset = directory[index]
    ax.text(data_start + offset + sizes[index] / 2, 0.55, name, ha="center", fontsize=8)
ax.set_yticks([]); ax.set_ylim(-0.6, 0.9)
ax.set_xlabel("byte position in the file")
ax.set_title(f"Layout of the GGUF fixture: {len(directory)} tensors after {data_start} bytes of description", fontsize=10)
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The number read from raw bytes equals the model's parameter, and the reader's summary equals
# the lesson's recorded one. The dimensions are reversed, `(16, 32)`, because the file's convention lists the
# fastest-changing axis first; a reader that forgot this would load a transposed embedding with no error whenever
# the matrix happened to be square. The picture shows what "container" means: a short description, then tensors
# laid end to end. Almost all of the file is numbers.

# %% [markdown]
# ### Damage the file: a reader must refuse, not guess
#
# The cell makes three damaged copies in `$TMP` and gives each to `read_gguf`: a wrong magic, a file cut short,
# and a tensor rank changed to an impossible value.
#
# **Say it aloud:** "A parser of untrusted bytes checks every length and count before it uses it."
#
# **Predict first:** if the last 100 bytes are cut off, which check notices: the header check or a tensor check?

# %%
rank_position = raw.index(b"embed.weight") + len(b"embed.weight")       # the 4-byte rank follows the first tensor name
DAMAGE = {                                                # <- edit me: add your own damaged copy
    "magic GGUF -> GGUX": raw[:3] + b"X" + raw[4:],
    "version 3 -> 2": raw[:4] + struct.pack("<I", 2) + raw[8:],
    "last 100 bytes cut off": raw[:-100],
    "first tensor's rank set to 9": raw[:rank_position] + struct.pack("<I", 9) + raw[rank_position + 4:],
    "undamaged": raw,
}
for label, data in DAMAGE.items():
    damaged = TMP / "damaged.gguf"
    damaged.write_bytes(data)
    try:
        _, entries, _ = gguf_reader.read_gguf(damaged)
        print(f"{label:30s} -> read {len(entries)} tensors")
    except ValueError as error:
        print(f"{label:30s} -> ValueError: {error}")

# %% [markdown]
# **What to notice.** Each kind of damage is caught by a different check with its own message, and the undamaged
# bytes still read. The truncated file passes the header and the directory (they are intact) and fails when the
# reader verifies that the last tensor's bytes actually exist.

# %% [markdown]
# ## 8. MFU: an estimate you can redo by hand
#
# nanoGPT reports **MFU**, model FLOPs utilisation: estimated arithmetic done per second divided by the peak the
# hardware could do. The chapter ports that estimate as `estimate_mfu(model, sequences, seconds, peak_flops)`.
# The cell does the arithmetic term by term and then calls the function.
#
# **Say it aloud:** "FLOPs per token is six times the parameter count plus twelve times layers times width times
# context length. Multiply by tokens processed, divide by seconds and by the peak rate."
#
# **Predict first:** if the same work takes 2 seconds instead of 1, what happens to the MFU?

# %%
SEQUENCES, SECONDS, PEAK = 2, 1.0, 1_000_000             # <- edit me: illustrative inputs, not measurements

c = lab_gpt.cfg
N = lab_gpt.num_params()
per_token = 6 * N + 12 * c.n_layers * c.d_model * c.max_seq_len
print(f"parameters N = {N}, layers L = {c.n_layers}, width D = {c.d_model}, context T = {c.max_seq_len}")
print(f"FLOPs per token = 6*{N} + 12*{c.n_layers}*{c.d_model}*{c.max_seq_len} = {6 * N} + "
      f"{12 * c.n_layers * c.d_model * c.max_seq_len} = {per_token}")
print(f"tokens processed = T * sequences = {c.max_seq_len} * {SEQUENCES} = {c.max_seq_len * SEQUENCES}")
by_hand = per_token * c.max_seq_len * SEQUENCES / SECONDS / PEAK
print(f"MFU by hand        = {by_hand:.6f}")
print(f"estimate_mfu(...)  = {g2.estimate_mfu(lab_gpt, SEQUENCES, SECONDS, PEAK):.6f}")
print(f"with twice the time: {g2.estimate_mfu(lab_gpt, SEQUENCES, 2 * SECONDS, PEAK):.6f}")
try:
    g2.estimate_mfu(lab_gpt, SEQUENCES, 0, PEAK)
except ValueError as error:
    print("with seconds = 0   : ValueError:", error)

# %% [markdown]
# **What to notice.** The hand calculation and the function agree, and both match the lesson's printed
# `estimated FLOPs` and `illustrative MFU`. Doubling the time halves the MFU. The peak is an *argument*: the
# one-million figure is a made-up denominator to show the units, not a property of any machine, and zero seconds
# is refused instead of dividing by zero.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change the thing, **write your prediction down**, run, compare. A worked answer cell
# follows each and runs for real.
#
# ### Try it 1: find the RoPE code without scrolling
#
# §45.3 asks you to locate the rotary position (RoPE) frequency calculation. Use `inspect` to find which class of
# the Llama model owns a buffer called `inv_freq`, the file and line where its class is defined, and the buffer's
# values. Predict the buffer's length from the head width (4): RoPE rotates pairs of coordinates.

# %%
for name, module in model.named_modules():
    if hasattr(module, "inv_freq"):
        _, line_number = inspect.getsourcelines(type(module))
        print("module:", name, "| class:", type(module).__name__)
        print("defined at:", relative(inspect.getsourcefile(type(module))) + f":{line_number}")
        print("inv_freq:", [round(value, 6) for value in module.inv_freq.tolist()], "| length", len(module.inv_freq))
        head_width = model.config.hidden_size // model.config.num_attention_heads
        by_formula = [10000.0 ** (-2 * i / head_width) for i in range(head_width // 2)]
        print("formula 10000^(-2i/d) for d =", head_width, ":", [round(value, 6) for value in by_formula])

# %% [markdown]
# One frequency per *pair* of coordinates: a head width of 4 gives 2 frequencies, `1` and `1/100`, the same
# formula as the sinusoidal positions of the original paper and the lab's `rope_cache`.

# %% [markdown]
# ### Try it 2: how much does the cache save for a longer generation?
#
# Predict the total positions processed with and without a cache for a 4-token prompt and 20 new tokens, using
# the two formulas from section 5. Then measure with the hook.

# %%
LONG = 20
seen.clear()
hook = model.model.embed_tokens.register_forward_hook(lambda m, inputs, output: seen.append(inputs[0].shape[1]))
totals = {}
for use_cache in (True, False):
    seen.clear()
    with torch.no_grad(), quiet():
        model.generate(ids, max_new_tokens=LONG, do_sample=False, use_cache=use_cache)
    totals[use_cache] = sum(seen)
hook.remove()
print("measured, with cache:", totals[True], "| formula T0 + n - 1 =", T0 + LONG - 1)
print("measured, no cache:  ", totals[False], "| formula sum of T0 .. T0+n-1 =", sum(range(T0, T0 + LONG)))
print(f"ratio: {totals[False] / totals[True]:.1f} times more positions without the cache")

# %% [markdown]
# The ratio grows with the length generated: this is why every serving stack in Part V keeps a key/value cache,
# and why the cache's memory (it grows by one row of keys and values per token, per layer) becomes the limit.

# %% [markdown]
# ### Try it 3: swap the query and key slices
#
# Plant a different mapping mistake: give the lab's `wq` the *key* slice and `wk` the *query* slice in block 0
# (weights and biases). Predict: does strict loading accept it? Is the output error zero, since attention scores
# are a dot product of a query and a key?

# %%
swapped = dict(mapped)
for suffix in ("weight", "bias"):
    swapped[f"blocks.0.attn.wq.{suffix}"], swapped[f"blocks.0.attn.wk.{suffix}"] = (
        mapped[f"blocks.0.attn.wk.{suffix}"], mapped[f"blocks.0.attn.wq.{suffix}"])
candidate = g2.GPT2CompatibleLab(hf_gpt2.config).eval()
candidate.load_state_dict(swapped, strict=True)
print("strict load accepted the swap; largest logit error:", f"{error_of(candidate):.2e}")
with torch.no_grad():
    one_token = gpt2_ids[:, :1]
    print("error on a ONE-token input:", f"{(hf_gpt2(one_token).logits - candidate(one_token)).abs().max().item():.2e}")

# %% [markdown]
# It loads, and the output is wrong. A dot product is symmetric, `q·k = k·q`, but the swap makes token *i*'s score
# for token *j* equal to the old score of *j* for *i*: the score matrix is transposed, and the causal mask then
# keeps a different half of it. On a one-token input there is only one score, the softmax of a single number is
# 1 whatever it is, and the error vanishes: a test with a single token would have passed this bug.

# %% [markdown]
# ### Try it 4: write a tensor's bytes back out and check the round trip
#
# Using only the directory, read the *last two-dimensional* tensor of the GGUF file into a NumPy array, undo the
# reversed dimension order, and compare all of its values with the model's parameter. Predict its PyTorch shape
# from the directory dimensions before you run the cell.

# %%
name, dims, kind, offset = [entry for entry in directory if len(entry[1]) == 2][-1]
count = math.prod(dims)
values = np.frombuffer(raw, dtype="<f4", count=count, offset=data_start + offset).reshape(tuple(reversed(dims)))
parameter = dict(lab_gpt.named_parameters())[name].detach().numpy()
print("last 2-D tensor:", name, "| directory dims", dims, "| PyTorch shape", parameter.shape)
print("values read from the file:", np.round(values.flatten()[:4], 6).tolist(), "...")
print("every value equal to the model's:", bool(np.array_equal(values, parameter)))
print("its offset", offset, "is a multiple of the declared alignment", metadata["general.alignment"], ":",
      offset % metadata["general.alignment"] == 0)

# %% [markdown]
# `np.frombuffer` reads the numbers in place with the dtype `'<f4'` (little-endian 4-byte float), the same meaning
# as `struct`'s `'<f'`. The reshape uses the reversed dimensions to get back PyTorch's order. Every tensor starts
# at a multiple of the alignment the metadata declared, which lets a loader map the file into memory and use the
# numbers where they lie.

# %% [markdown]
# ## Clean up

# %%
shutil.rmtree(TMP)
print("scratch folder removed:", not TMP.exists())
