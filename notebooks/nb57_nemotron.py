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
# # Notebook 57: Nemotron 3.5 Lightning, read from its recorded evidence
#
# Companion to [Chapter 57: Nemotron](../tutorial/57_nemotron.md).
# The code comes from the chapter's folder `code/nemotron/`: `summarize.py` (derives the chapter's tables from
# the preserved raw responses and power telemetry; its functions `summarize`, `power`, `power_zone`, `metrics` and
# `main` are used here) and `inspect_checkpoint.py` (its `arithmetic` function, which turns a model configuration
# into parameter and cache counts). Nothing is copied.
#
# **Which path runs: recorded evidence.** The chapter runs a 30-billion-parameter model on a DGX Spark GPU under
# vLLM. None of that can run on a laptop CPU, so this notebook does not start a server, load weights or touch a
# GPU. It works **read-only** on what the chapter's runs left behind in `runs/57/`:
# - `checkpoint.json`: what the inspector read from the checkpoint's file headers (configuration, tensor groups);
# - the run folders `none-01`, `dspark-01` and `dspark-followup`: benchmark results, validation results, server
#   counters and one-second power samples;
# - `summary.json`: the chapter's derived summary, which this notebook regenerates into a scratch folder and
#   compares.
#
# One part is a **simulation**, and is labelled so: a few lines of NumPy that imitate the accept/reject rule of
# speculative decoding, to show how the recorded counters relate to each other. It imitates the mechanism, not
# the model.
#
# **What you can tinker with** (look for `# <- edit me`)
# - which configuration numbers go into the parameter arithmetic (experts, experts per token, widths)
# - the context lengths in the cache comparison
# - the timezone given to the power-log reader (the script's `--power-timezone` option)
# - the per-token acceptance probability and draft length in the speculative-decoding simulation
# - which run and which validation check to look at
#
# **Run time:** a few seconds.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. The remarks describe the default values.

# %% [markdown]
# ## 0. Setup
#
# The cell imports the two scripts as modules and makes a scratch folder (printed as `$TMP`) for the one file this
# notebook writes: a regenerated summary. `runs/57/` is only ever opened for reading.
#
# **Say it aloud:** "Raw evidence in, derived table out; the derived table goes to a scratch folder, never back
# into the evidence."
#
# **Predict first:** the chapter compares two ways of serving the same model. From the folder names `none-01` and
# `dspark-01`, guess what differs between them.

# %%
import collections
import contextlib
import csv
import datetime
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ["HF_HUB_OFFLINE"] = "1"                         # nothing here downloads anything

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "nemotron"))
import inspect_checkpoint
import summarize

# %matplotlib inline
ROOT = CODE.parent
RUNS = ROOT / "runs" / "57"                                # recorded evidence: read, never written
TMP = Path(tempfile.mkdtemp(prefix="nb57_"))


def relative(text):
    """Show paths relative to the repository or as $TMP; never absolute."""
    return str(text).replace(str(TMP), "$TMP").replace(str(ROOT) + os.sep, "")


print("PATH: recorded evidence under", RUNS.relative_to(ROOT), "(read-only); no server, no weights, no GPU")
for folder in sorted(p for p in RUNS.iterdir() if p.is_dir() and (p / "lifecycle.txt").exists()):
    files = sorted(p.name for p in folder.iterdir() if p.is_file())
    print(f"  {folder.name:16s} {len(files):2d} files, e.g. {', '.join(files[:4])}")
print("scratch folder: $TMP")

# %% [markdown]
# **What to notice.** `none` and `dspark` are the two **speculation modes**: without speculative decoding, and
# with NVIDIA's DSpark draft model proposing tokens for the main model to verify. Everything else (model, machine,
# prompts) is held fixed, which is what makes the comparison in section 5 an experiment.

# %% [markdown]
# ## 1. Regenerate the chapter's summary from the raw files
#
# `summarize.main([...])` reads the run folders and writes one JSON summary. Its default output is a reader's
# folder under `work/`; here `--out` points into `$TMP`. The labels are given in the order the chapter documents
# for reproducing the committed file. The cell then compares the result with the committed `runs/57/summary.json`.
#
# **Say it aloud:** "If I can regenerate the summary from the raw files and get the same numbers, the summary is
# evidence. If I cannot, it is a claim."
#
# **Predict first:** the summary contains floating-point numbers computed from the raw files. Will the regenerated
# file be *exactly* equal to the committed one?

# %%
with contextlib.redirect_stdout(io.StringIO()):            # main() also prints the whole summary; shown in parts below
    summary = summarize.main(["--out", str(TMP / "summary.json"), "--labels", "dspark-followup,none-01,dspark-01"])
committed = json.loads((RUNS / "summary.json").read_text())

print("regenerated summary written to", relative(TMP / "summary.json"))
print("top-level keys:", list(summary))
print("equal to the committed runs/57/summary.json:", summary == committed)
print("\nheadline numbers:")
for mode in ("none", "dspark"):
    row = summary[mode]
    print(f"  {mode:7s} overall {row['overall_delivered_tps']:.2f} tok/s | median time to first token "
          f"{row['median_ttft_s']:.3f} s | checks passed {sum(c['passed'] for c in row['checks'])} of {len(row['checks'])}")
print(f"  speed-up of dspark over none: {summary['dspark_speedup']:.4f}")
print(f"  GPU time owned by the three runs: {summary['lifecycle_seconds']} = {summary['total_gpu_owned_minutes']:.1f} minutes")

# %% [markdown]
# **What to notice.** The regenerated summary is equal to the committed one, key for key and digit for digit: the
# same arithmetic on the same stored inputs. The whole study cost a few GPU-minutes, and everything in the rest
# of this notebook is derived from files those minutes produced.

# %% [markdown]
# ## 2. The architecture, read from the configuration
#
# `checkpoint.json` holds what the inspector read from the checkpoint **without loading any weights**: the model's
# `config.json` and the names, shapes and sizes in the weight files' headers. The configuration lists the type of
# each of the model's layers. Lightning is a **hybrid**: most sequence-mixing layers are **Mamba** blocks (a
# state-space layer that carries a fixed-size state forward instead of attending over all earlier tokens), a few
# are **attention** blocks, and they alternate with **MoE** blocks (mixture of experts: many feed-forward
# "experts", of which each token uses only a few).
#
# **Say it aloud:** "`layers_block_type` is a list with one word per layer: mamba, moe or attention."
#
# **Predict first:** of 52 layers, guess how many are attention.

# %%
checkpoint = json.loads((RUNS / "checkpoint.json").read_text())
target = checkpoint["target"]
config = target["config"]
layer_types = config["layers_block_type"]
counts = collections.Counter(layer_types)

print("model type:", config["model_type"], "| layers:", len(layer_types), "| hidden width:", config["hidden_size"])
print("layer counts:", dict(counts))
print("one letter per layer (m = mamba, o = moe, A = attention):")
print("  " + "".join({"mamba": "m", "moe": "o", "attention": "A"}[t] for t in layer_types))
print("attention layers are at positions:", [i for i, t in enumerate(layer_types) if t == "attention"])
print("experts per MoE layer:", config["n_routed_experts"], "| experts used per token:", config["num_experts_per_tok"])
print("attention heads:", config["num_attention_heads"], "| key/value heads:", config["num_key_value_heads"],
      "| head width:", config["head_dim"])

colors = {"mamba": "#4878a8", "moe": "#e08a2e", "attention": "#c0392b"}
fig, ax = plt.subplots(figsize=(9.6, 1.6))
for index, kind in enumerate(layer_types):
    ax.bar(index, 1, width=0.9, color=colors[kind])
for kind, color in colors.items():
    ax.bar(0, 0, color=color, label=f"{kind} ({counts[kind]})")
ax.set_yticks([]); ax.set_xlabel("layer index"); ax.set_xlim(-1, len(layer_types))
ax.set_title("Nemotron 3.5 Lightning: the type of each layer", fontsize=10)
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.45))
plt.show()

# %% [markdown]
# **What to notice.** Only 6 of the 52 layers are attention; 23 are Mamba and 23 are MoE. Sequence layers and MoE
# layers alternate, and an attention layer appears every few blocks. The attention layers have 32 query heads and
# only 2 key/value heads (grouped-query attention, as in Notebook 45). Both facts matter for memory in section 4.

# %% [markdown]
# ## 3. "30B total, 3B active": the arithmetic
#
# The model's name says about 30 billion parameters, of which about 3 billion are used per token. The chapter
# reconstructs both numbers. An expert here is two matrices (up: `d` by `f`, down: `f` by `d`), so `2 * d * f`
# numbers. Then:
#
# - **stored** routed experts = MoE layers x experts per layer x `2 d f`;
# - **used per token** = MoE layers x experts *selected* per token x `2 d f`.
#
# `inspect_checkpoint.arithmetic(config)` does this from the configuration. The cell redoes the two products by
# hand with editable inputs and compares.
#
# **Say it aloud:** "Twenty-three layers times one hundred twenty-eight experts times two d f, stored. Replace one
# hundred twenty-eight by six for what one token uses."
#
# **Predict first:** what fraction of the routed experts does one token use? (6 of 128.)

# %%
D = config["hidden_size"]                                  # <- edit me: 2688
F = config["moe_intermediate_size"]                        # <- edit me: 1856
EXPERTS = config["n_routed_experts"]                       # <- edit me: 128
PER_TOKEN = config["num_experts_per_tok"]                  # <- edit me: 6
MOE_LAYERS = counts["moe"]

routed = MOE_LAYERS * EXPERTS * 2 * D * F
selected = MOE_LAYERS * PER_TOKEN * 2 * D * F
by_script = inspect_checkpoint.arithmetic(config)
print(f"one expert: 2 * {D} * {F} = {2 * D * F:,} numbers")
print(f"stored routed experts: {MOE_LAYERS} * {EXPERTS} * {2 * D * F:,} = {routed:,}   (script: {by_script['routed']:,})")
print(f"used per token:        {MOE_LAYERS} * {PER_TOKEN} * {2 * D * F:,} = {selected:,}   (script: {by_script['selected_routed']:,})")
print(f"fraction of routed experts one token uses: {PER_TOKEN}/{EXPERTS} = {PER_TOKEN / EXPERTS:.4f}")

groups = target["logical_parameters_by_group"]             # counted from the weight files' headers
total_without_mtp = sum(groups.values()) - groups["mtp"]
always_used = sum(groups[k] for k in ("shared_experts", "mamba", "attention", "moe", "head", "other"))
active = by_script["selected_routed"] + always_used
print(f"\nheader count, all groups: {sum(groups.values()):,}; without the extra MTP tensors: {total_without_mtp:,}"
      f" = {total_without_mtp / 1e9:.1f}B")
print(f"per token: selected routed {by_script['selected_routed']:,} + everything always used {always_used:,} = {active:,}"
      f" = {active / 1e9:.1f}B")
print(f"active share of the stored total: {100 * active / total_without_mtp:.1f}%")
print("the script's formula for routed experts equals the header count:", by_script["routed"] == groups["routed_experts"])

labels = ["routed experts\n(stored)", "routed experts\n(used per token)", "shared experts", "mamba", "attention",
          "embedding", "head"]
values = [groups["routed_experts"], by_script["selected_routed"], groups["shared_experts"], groups["mamba"],
          groups["attention"], groups["embedding"], groups["head"]]
fig, ax = plt.subplots(figsize=(8.6, 3.2))
ax.bar(labels, [v / 1e9 for v in values], color=["#bbbbbb", "#e08a2e", "#e08a2e", "#4878a8", "#c0392b", "#888888", "#888888"])
for i, v in enumerate(values):
    ax.text(i, v / 1e9, f"{v / 1e9:.2f}B", ha="center", va="bottom", fontsize=8)
ax.set_yscale("log"); ax.set_ylabel("parameters (billions, log scale)")
ax.set_ylim(0.05, 100)
ax.set_title("Almost all stored parameters are routed experts; one token uses a small slice of them", fontsize=10)
plt.xticks(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The two hand products equal the script's, and the script's formula for the routed experts
# equals the count taken independently from the weight-file headers. The printed totals are the chapter's "≈31.6B"
# and "≈3.2B". The name's "30B" and "3B" are rounded labels under one accounting convention; the chapter is
# explicit that this counts matrices, not memory traffic or compute, and that all experts stay in memory even
# though one token touches few of them.

# %% [markdown]
# ## 4. Memory that grows with context, and memory that does not
#
# An attention layer keeps keys and values for every earlier token (the key/value cache): its memory grows with
# the context length. A Mamba layer keeps a **fixed-size state** however long the context is. Lightning has only
# 6 attention layers with 2 key/value heads each, so its cache per token is small:
#
# `bytes per token = 2 (keys and values) * attention layers * key/value heads * head width * bytes per number`
#
# with 1 byte per number for the 8-bit cache the chapter's deployment uses.
#
# **Say it aloud:** "Two times six layers times two heads times one hundred twenty-eight wide: that many bytes per
# token at one byte each."
#
# **Predict first:** compute `2 * 6 * 2 * 128`. Compare with Notebook 56's illustrative all-attention model
# (131072 bytes per token).

# %%
CONTEXTS = [2**k for k in range(12, 19)]                   # <- edit me: context lengths in tokens

kv_per_token = 2 * counts["attention"] * config["num_key_value_heads"] * config["head_dim"] * 1
print(f"key/value bytes per token: 2 * {counts['attention']} * {config['num_key_value_heads']} * {config['head_dim']} * 1 "
      f"= {kv_per_token}   (script: {by_script['fp8_kv_bytes_per_token']})")
mamba_state = by_script["single_sequence_ssm_bytes"] + by_script["single_sequence_conv_bytes"]
print(f"Mamba state for one sequence: {mamba_state:,} bytes = {mamba_state / 2**20:.1f} MiB at ANY context length")
for context in (32768, 262144):
    print(f"context {context:6d}: key/value cache {kv_per_token * context / 2**20:6.1f} MiB "
          f"+ Mamba state {mamba_state / 2**20:.1f} MiB")
print("summary's figures: kv32_MiB =", summary["arithmetic_extra"]["kv32_MiB"], "| kv256_MiB =", summary["arithmetic_extra"]["kv256_MiB"])
ALL_ATTENTION = 2 * 32 * 8 * 128 * 2                       # Notebook 56's illustrative 32-layer model, 16-bit cache
print(f"an all-attention model of Chapter 56's example needs {ALL_ATTENTION} bytes per token: "
      f"{ALL_ATTENTION / kv_per_token:.0f} times more")

fig, ax = plt.subplots(figsize=(6.6, 3.3))
ax.plot(CONTEXTS, [kv_per_token * c / 2**20 for c in CONTEXTS], marker="o", color="#c0392b", label="Lightning: key/value cache (6 attention layers)")
ax.plot(CONTEXTS, [mamba_state / 2**20] * len(CONTEXTS), marker="s", color="#4878a8", label="Lightning: Mamba state (23 layers)")
ax.plot(CONTEXTS, [ALL_ATTENTION * c / 2**20 for c in CONTEXTS], marker="^", color="0.5", linestyle="--", label="Chapter 56's all-attention example")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(CONTEXTS); ax.set_xticklabels([f"{c // 1024}K" for c in CONTEXTS])
ax.set_xlabel("context length (tokens)"); ax.set_ylabel("memory for one sequence (MiB, log scale)")
ax.set_title("What grows with the conversation and what does not", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The Mamba line is flat: its state does not depend on the context length. The key/value line
# grows, and it is small because there are few attention layers and few key/value heads. This is the chapter's
# reason a very long context is *plausible* on this machine. The script's own caveat applies: these are logical
# cache sizes for the base model only, without alignment, the draft model or allocator overhead.

# %% [markdown]
# ## 5. The benchmark: with and without speculation
#
# Each run folder has a `benchmark.json` from the same streaming benchmark as Chapter 56: three prompts, a fixed
# token budget, delivered tokens per second measured over the whole request. `summary["none"]` and
# `summary["dspark"]` hold the per-prompt medians.
#
# **Say it aloud:** "Speed-up is the delivered rate with speculation over the delivered rate without."
#
# **Predict first:** without speculation, should the three prompts run at different speeds? With speculation?

# %%
prompts = list(summary["none"]["summary"])
print(f"{'prompt':12s} {'none tok/s':>10s} {'dspark tok/s':>12s} {'ratio':>6s}")
for p in prompts:
    a, b = summary["none"]["summary"][p], summary["dspark"]["summary"][p]
    print(f"{p:12s} {a:10.2f} {b:12.2f} {b / a:6.2f}")
a, b = summary["none"]["overall_delivered_tps"], summary["dspark"]["overall_delivered_tps"]
print(f"{'overall':12s} {a:10.2f} {b:12.2f} {b / a:6.2f}   (summary's dspark_speedup: {summary['dspark_speedup']:.4f})")
spread = {mode: max(summary[mode]["summary"].values()) - min(summary[mode]["summary"].values()) for mode in ("none", "dspark")}
print(f"spread between the fastest and slowest prompt: none {spread['none']:.3f} tok/s, dspark {spread['dspark']:.2f} tok/s")

fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = np.arange(len(prompts))
ax.bar(x - 0.19, [summary["none"]["summary"][p] for p in prompts], 0.38, color="#888888", label="none (no speculation)")
ax.bar(x + 0.19, [summary["dspark"]["summary"][p] for p in prompts], 0.38, color="#2a9d3a", label="dspark (speculation)")
for i, p in enumerate(prompts):
    ax.text(i - 0.19, summary["none"]["summary"][p], f"{summary['none']['summary'][p]:.0f}", ha="center", va="bottom", fontsize=8)
    ax.text(i + 0.19, summary["dspark"]["summary"][p], f"{summary['dspark']['summary'][p]:.0f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(prompts); ax.set_ylabel("delivered tokens per second (median)")
ax.set_title("Recorded on the DGX Spark: the same model, two speculation modes", fontsize=10)
ax.set_ylim(0, max(summary["dspark"]["summary"].values()) * 1.3)
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Without speculation the three prompts run at almost exactly the same rate: one token per
# pass, whatever the text. With speculation the rate depends on the prompt, most for code and least for planning:
# the gain comes from how often the draft's guesses are accepted, and that depends on how predictable the text is.
# "Speculation makes it faster" is therefore a statement about a *workload*, not only about a model.

# %% [markdown]
# ### The acceptance counters, and what each ratio means
#
# The server counts speculative-decoding events. The summary stores the change in three counters across the
# benchmark (the chapter notes that this interval includes the warm-up request):
#
# - **draft rounds**: how many times the draft model proposed;
# - **draft tokens**: how many tokens it proposed in total;
# - **accepted tokens**: how many of those the main model accepted.
#
# Each round also yields one token from the main model itself (the "bonus" token), accepted or not.
#
# **Say it aloud:** "Acceptance fraction is accepted over proposed. Tokens per round is one plus accepted over
# rounds."
#
# **Predict first:** 1962 proposed tokens in 654 rounds: how many tokens does the draft propose per round?

# %%
deltas = summary["dspark"]["speculative_counter_deltas_including_warmup"]
rounds = deltas["vllm:spec_decode_num_drafts_total"]
proposed = deltas["vllm:spec_decode_num_draft_tokens_total"]
accepted = deltas["vllm:spec_decode_num_accepted_tokens_total"]
K = proposed / rounds
print(f"rounds {rounds:.0f} | proposed {proposed:.0f} | accepted {accepted:.0f}")
print(f"proposed per round: {proposed:.0f} / {rounds:.0f} = {K:.0f}")
print(f"acceptance fraction: {accepted:.0f} / {proposed:.0f} = {accepted / proposed:.4f}   "
      f"(summary: {summary['dspark']['draft_acceptance_fraction']:.4f})")
print(f"tokens per round: 1 + {accepted:.0f} / {rounds:.0f} = {1 + accepted / rounds:.4f}   "
      f"(summary: {summary['dspark']['mean_accepted_plus_bonus']:.4f})")
print(f"measured speed-up: {summary['dspark_speedup']:.4f}")
print(f"tokens per round / speed-up = {(1 + accepted / rounds) / summary['dspark_speedup']:.2f}")

# %% [markdown]
# **What to notice.** Three tokens are proposed per round, under half are accepted, and each round delivers about
# 2.35 tokens. Yet the measured speed-up is far smaller than 2.35. The last line is the ratio of the two: if both
# numbers described exactly the same requests, it would be how much longer a speculative round takes than a plain
# pass. Hold that loosely, for two stated reasons: the counters include the warm-up while the speed table does not,
# and a round also runs the draft model and a wider verification. The safe reading is the qualitative one: **more
# tokens per round is not the same as proportionally more tokens per second**, because rounds are not free.

# %% [markdown]
# ### A simulation of the accept/reject rule (a demonstration, not the model)
#
# To see why "45% accepted" and "2.35 tokens per round" belong together, imitate the rule: the draft proposes `K`
# tokens; the main model accepts them **in order until the first one it rejects**, and everything after a
# rejection is thrown away. Suppose, as a simplification, that each proposed token is accepted with the same
# probability `P` given that all before it were. This is a toy model with one made-up parameter, run with a fixed
# random seed. The cell finds the `P` that reproduces the recorded tokens per round.
#
# **Say it aloud:** "Accepted tokens in a round is the number of successes before the first failure, at most K."
#
# **Predict first:** if `P` were 0.45 (the acceptance *fraction*), the expected accepted tokens per round would be
# `P + P^2 + P^3`. Compute it. Is it as large as the recorded 1.35?

# %%
DRAFT_LENGTH = int(K)                                      # <- edit me: tokens proposed per round
recorded_per_round = accepted / rounds


def expected_accepted(p, k=DRAFT_LENGTH):
    return sum(p**j for j in range(1, k + 1))              # P(first j all accepted), summed over j


low, high = 0.0, 1.0
for _ in range(60):                                        # bisection: find P with expected_accepted(P) = recorded
    middle = (low + high) / 2
    low, high = (middle, high) if expected_accepted(middle) < recorded_per_round else (low, middle)
P = (low + high) / 2                                       # <- edit me: replace by your own value to explore

rng = np.random.default_rng(0)
ROUNDS = 100_000
successes = rng.random((ROUNDS, DRAFT_LENGTH)) < P
accepted_sim = np.where(successes.all(axis=1), DRAFT_LENGTH, (~successes).argmax(axis=1))
print("PATH: simulation of the accept-until-first-rejection rule (NumPy, seed 0); not a model run")
print(f"recorded accepted per round: {recorded_per_round:.4f}")
print(f"with P = acceptance fraction {accepted / proposed:.4f}: expected {expected_accepted(accepted / proposed):.4f} per round (too few)")
print(f"P that reproduces the record: {P:.4f} -> expected {expected_accepted(P):.4f}, simulated {accepted_sim.mean():.4f}")
print(f"simulated acceptance fraction: {accepted_sim.sum() / (ROUNDS * DRAFT_LENGTH):.4f} | tokens per round {1 + accepted_sim.mean():.4f}")
histogram = np.bincount(accepted_sim, minlength=DRAFT_LENGTH + 1) / ROUNDS
print("share of rounds accepting 0, 1, ... tokens:", [round(float(h), 3) for h in histogram])

fig, ax = plt.subplots(figsize=(5.6, 3.0))
ax.bar(range(DRAFT_LENGTH + 1), histogram, color="#2a9d3a")
for j, h in enumerate(histogram):
    ax.text(j, h, f"{100 * h:.0f}%", ha="center", va="bottom")
ax.set_xticks(range(DRAFT_LENGTH + 1))
ax.set_xlabel("draft tokens accepted in a round"); ax.set_ylabel("share of rounds (simulated)")
ax.set_ylim(0, max(histogram) * 1.2)
ax.set_title(f"Simulation: accept until the first rejection, P = {P:.2f}", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The acceptance *fraction* (accepted over proposed) is lower than the chance that any single
# guess is right, because every token after a rejection counts as "proposed, not accepted" even though it was
# never checked on its merits. In this toy model the fitted per-token probability `P` (printed above) is well
# above the recorded acceptance fraction it reproduces. The real per-position chances are not constant (the server also keeps a per-position counter);
# the simulation only shows how the rule ties the numbers together.

# %% [markdown]
# ## 6. Power, and why the reader needs a timezone
#
# During each run a logger sampled the GPU's power draw once per second into `power.csv`, stamping each row with
# the **wall-clock time of the machine that recorded it**, with no timezone written. The benchmark's start and
# end, in `bench-window.json`, are **epoch seconds** (seconds since 1970 in UTC, the same everywhere). To pick the
# power samples that fall inside the benchmark, the reader must turn wall-clock text into epoch seconds, and that
# needs to know which timezone the text was written in. That is the script's `--power-timezone` option; the
# archive was recorded in `America/Chicago`.
#
# The cell calls `summarize.power(...)` with the right zone and then with a wrong one.
#
# **Say it aloud:** "A wall-clock time without a zone is not a moment. Epoch seconds are."
#
# **Predict first:** read with `UTC` instead of `America/Chicago`, the samples shift by the zone's offset (hours).
# The benchmark lasted about 16 seconds. How many samples will fall inside the window?

# %%
RUN = "dspark-01"                                          # <- edit me: "dspark-01" or "none-01"
ZONE = "America/Chicago"                                   # <- edit me: the zone the power log was recorded in

window = json.loads((RUNS / RUN / "bench-window.json").read_text())
print(f"benchmark window: {window['end_epoch'] - window['start_epoch']:.1f} seconds, "
      f"starting at epoch {window['start_epoch']:.0f}")
print("first rows of power.csv:")
for line in (RUNS / RUN / "power.csv").read_text().splitlines()[:3]:
    print("  " + line)

samples = summarize.power(RUNS / RUN / "power.csv", window["start_epoch"], window["end_epoch"],
                          tolerant=True, timezone=summarize.power_zone(ZONE))
print(f"\nread as {ZONE}: {len(samples)} samples inside the window, mean {np.mean(samples):.2f} W, max {max(samples):.2f} W")
print("summary's figures:", {k: summary[RUN.split('-')[0]]["benchmark_power"][k] for k in ("samples", "mean_W", "max_W")})

try:
    summarize.power(RUNS / RUN / "power.csv", window["start_epoch"], window["end_epoch"],
                    tolerant=True, timezone=summarize.power_zone("UTC"))
except SystemExit as stop:
    print("\nread as UTC: the script stops with this message:")
    print("  " + relative(stop))
for name in ("EST", "localtime", "posix/America/Chicago"):
    try:
        summarize.power_zone(name)
    except ValueError:
        print(f"power_zone({name!r}) is refused")

# %% [markdown]
# **What to notice.** With the recording machine's zone, the sample count and the mean equal the summary's. With
# the wrong zone **no** sample falls in the window, and the script stops with a message that names the zone it
# used and the span the file covers when read that way. It does not return an empty list or a zero: an empty
# window is the signature of a wrong zone, not a measurement. Short names like `EST` are refused because their
# meaning depends on the analysis machine's own time database.

# %% [markdown]
# ### The power trace, with the benchmark window marked
#
# The cell reads both runs' power logs with `csv.DictReader`, converts each timestamp to seconds relative to the
# start of that run's benchmark, and plots them.
#
# **Say it aloud:** "Parse the text, attach the zone, take the timestamp: now it is epoch seconds and can be
# compared with the window."
#
# **Predict first:** before the model is loaded, the GPU idles. Roughly what does the first row of the log say it
# draws?

# %%
def trace(run, zone):
    """(seconds relative to the benchmark's start, watts) for every row of the run's power log."""
    info = json.loads((RUNS / run / "bench-window.json").read_text())
    seconds, watts = [], []
    with (RUNS / run / "power.csv").open() as handle:
        for row in csv.DictReader(handle):
            moment = datetime.datetime.strptime(row["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)
            try:
                watts.append(float(row[" power.draw [W]"].strip().split()[0]))
            except ValueError:
                continue                                   # a row the logger could not fill
            seconds.append(moment.timestamp() - info["start_epoch"])
    return np.array(seconds), np.array(watts), info["end_epoch"] - info["start_epoch"]


zone = ZoneInfo(ZONE)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2), sharey=True)
for ax, run in zip(axes, ("none-01", "dspark-01")):
    seconds, watts, length = trace(run, zone)
    inside = (seconds >= 0) & (seconds <= length)
    ax.plot(seconds, watts, color="#4878a8", linewidth=1)
    ax.axvspan(0, length, color="#f2c94c", alpha=0.4, label=f"benchmark window ({length:.0f} s)")
    ax.set_title(f"{run}: {inside.sum()} samples in the window, mean {watts[inside].mean():.1f} W", fontsize=10)
    ax.set_xlabel("seconds relative to the benchmark's start"); ax.legend(fontsize=8, loc="lower center")
    print(f"{run}: {len(watts)} samples over {seconds[-1] - seconds[0]:.0f} s | idle at the start {watts[0]:.2f} W | "
          f"in the window: {inside.sum()} samples, mean {watts[inside].mean():.2f} W")
axes[0].set_ylabel("GPU power draw (W)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Each run is a couple of minutes long; the benchmark is the short shaded part near the end,
# after loading and the validation checks. The GPU's idle draw at the start of each log (printed above) is far
# below what it draws while generating. The in-window counts and means are the ones `summarize.power` returned. The scope note in the
# summary is part of the result: this is GPU telemetry sampled once per second across the whole benchmark
# including warm-up and prefill, not wall power and not isolated decoding.

# %% [markdown]
# ### From watts to joules per token
#
# The follow-up run measured one long generation and kept the power samples **after the first token** until the
# stream finished. Energy is power times time, so the energy per generated token is
# `mean watts * decoding seconds / tokens`.
#
# **Say it aloud:** "Watts are joules per second. Times seconds gives joules. Divide by tokens."
#
# **Predict first:** about 39 W for about 5 seconds, 512 tokens. Roughly how many joules per token?

# %%
follow = summary["decode_power_followup"]
decoding_seconds = follow["elapsed_s"] - follow["ttft_s"]
joules = follow["mean_W"] * decoding_seconds
print(f"{follow['samples']} power samples, mean {follow['mean_W']:.2f} W | {follow['completion_tokens']} tokens")
print(f"decoding time: {follow['elapsed_s']:.3f} - {follow['ttft_s']:.3f} = {decoding_seconds:.3f} s "
      f"-> {follow['completion_tokens'] / decoding_seconds:.1f} tok/s after the first token")
print(f"energy: {follow['mean_W']:.2f} W * {decoding_seconds:.3f} s = {joules:.1f} J -> {joules / follow['completion_tokens']:.3f} J per token")
print(f"a million tokens at this rate: {joules / follow['completion_tokens'] * 1e6 / 3.6e6:.3f} kWh of GPU energy")
print("scope:", follow["scope"])

# %% [markdown]
# **What to notice.** The estimate rests on only a handful of one-second samples, and it is GPU telemetry, not
# the energy drawn from the wall socket (the rest of the machine also draws power). It is good for an order of
# magnitude and for comparing two configurations measured the same way, and the summary carries that scope with
# the number.

# %% [markdown]
# ## 7. The validation checks: a deployment is qualified, not admired
#
# Before trusting speed numbers the chapter runs functional checks against the live server: an exact answer, a
# JSON-schema-constrained answer, three tool-calling round trips, a "thinking" request, a long-context recall
# test, and one check that is **expected to fail** (a diagnostic that documents a known limitation instead of
# hiding it). The summary keeps each check's name, verdict and duration for both modes.
#
# **Say it aloud:** "Seven supported checks should pass in both modes. The diagnostic should fail in both."
#
# **Predict first:** which checks should get *faster* with speculation: the ones that generate many tokens, or the
# one that reads a 20-thousand-token prompt?

# %%
checks = {mode: {c["name"]: c for c in summary[mode]["checks"]} for mode in ("none", "dspark")}
names = list(checks["none"])
print(f"{'check':34s} {'none':>12s} {'dspark':>12s} {'time ratio':>10s}")
for name in names:
    a, b = checks["none"][name], checks["dspark"][name]
    verdict = lambda c: ("pass" if c["passed"] else "FAIL") + f" {c['seconds']:5.2f}s"
    print(f"{name:34s} {verdict(a):>12s} {verdict(b):>12s} {b['seconds'] / a['seconds']:10.2f}")
print("failed in both modes:", [n for n in names if not checks["none"][n]["passed"] and not checks["dspark"][n]["passed"]])

recall = {mode: summary[mode]["recall"] for mode in ("none", "dspark")}
for mode, r in recall.items():
    prefill = r["metrics"]["vllm:request_prefill_time_seconds_sum"]
    decode = r["metrics"]["vllm:request_decode_time_seconds_sum"]
    print(f"long-context recall, {mode:6s}: {r['prompt_tokens']} prompt tokens | prefill {prefill:.2f} s "
          f"({r['prompt_tokens'] / prefill:.0f} tokens/s read) | decode {decode:.2f} s")

fig, ax = plt.subplots(figsize=(8.4, 3.4))
y = np.arange(len(names))
ax.barh(y - 0.19, [checks["none"][n]["seconds"] for n in names], 0.38, color="#888888", label="none")
ax.barh(y + 0.19, [checks["dspark"][n]["seconds"] for n in names], 0.38, color="#2a9d3a", label="dspark")
ax.set_yticks(y); ax.set_yticklabels([n + ("" if checks["none"][n]["passed"] else "  (fails by design)") for n in names], fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("seconds"); ax.legend(fontsize=8)
ax.set_title("Duration of each validation check, by speculation mode", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The same check fails in both modes and the other seven pass in both: speculation changed
# speed, not behaviour, on these checks. The generation-heavy checks (thinking, the tool round trips) get clearly
# faster. The long-context recall barely changes: nearly all of its time is **prefill**, reading the 20-thousand
# token prompt, which speculation does not touch; only its short decode part shrinks. A single "tokens per
# second" figure would have hidden that the two phases respond differently.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change the thing, **write your prediction down**, run, compare. A worked answer cell
# follows each and runs for real.
#
# ### Try it 1: a different timezone name for the same offset
#
# On the day of the runs, Chicago was 5 hours behind UTC. The IANA database has fixed-offset zones named
# `Etc/GMT+5` and `Etc/GMT-5`. Predict which one reproduces the `America/Chicago` sample count, and what happens
# with `America/New_York`.

# %%
for name in ("America/Chicago", "Etc/GMT+5", "Etc/GMT-5", "America/New_York"):
    try:
        found = summarize.power(RUNS / RUN / "power.csv", window["start_epoch"], window["end_epoch"],
                                tolerant=True, timezone=summarize.power_zone(name))
        offset = datetime.datetime.fromtimestamp(window["start_epoch"], ZoneInfo(name)).utcoffset()
        print(f"{name:18s} offset {offset.total_seconds() / 3600:+.0f} h -> {len(found)} samples, mean {np.mean(found):.2f} W")
    except SystemExit as stop:
        print(f"{name:18s} -> stops: {relative(stop).split(': ', 1)[1][:75]}...")

# %% [markdown]
# `Etc/GMT+5` is the one that works, and its name is a trap: in the `Etc/` zones the sign is reversed, so
# `Etc/GMT+5` means five hours *behind* UTC. A zone one hour off (`America/New_York`) is enough to move every
# sample out of a 16-second window. Record the collection machine's zone with the data; do not reconstruct it.

# %% [markdown]
# ### Try it 2: a model with more experts per token
#
# Keep everything else and select 12 experts per token instead of 6. Predict the new "active" parameter count and
# whether the stored total changes.

# %%
more = MOE_LAYERS * 12 * 2 * D * F
print(f"selected routed with 12 experts per token: {more:,} (was {selected:,})")
print(f"active per token: {more + always_used:,} = {(more + always_used) / 1e9:.2f}B (was {active / 1e9:.2f}B)")
print(f"stored total without MTP: unchanged at {total_without_mtp:,}")
print(f"active share: {100 * (more + always_used) / total_without_mtp:.1f}% (was {100 * active / total_without_mtp:.1f}%)")

# %% [markdown]
# Only the selected-expert term doubles; the shared experts, Mamba, attention and head are used by every token
# whatever the router picks. The stored total does not move: "active" is a property of how the weights are used,
# not of the file.

# %% [markdown]
# ### Try it 3: longer drafts in the simulation
#
# With the fitted per-token probability, predict the expected tokens per round for drafts of 1, 3, 5 and 8 tokens.
# Does doubling the draft length double the tokens per round?

# %%
for k in (1, 3, 5, 8, 50):
    print(f"draft length {k:2d}: expected tokens per round {1 + expected_accepted(P, k):.3f}, "
          f"acceptance fraction {expected_accepted(P, k) / k:.3f}")
print(f"limit for very long drafts: 1 + P / (1 - P) = {1 + P / (1 - P):.3f}")

# %% [markdown]
# The gain flattens quickly: a long draft is only useful if everything before its end was accepted, and that
# becomes unlikely. The tokens per round can never exceed `1 + P / (1 - P)`, while every extra proposed token
# costs draft time and lowers the acceptance fraction. That is why deployments propose a few tokens, not fifty.
# (Toy model, constant `P`.)

# %% [markdown]
# ### Try it 4: summarise only one run
#
# Call `summarize.summarize` for the labels `none-01` alone, writing nothing. Predict which top-level keys will be
# missing compared with the full summary.

# %%
arguments = summarize.parse_args(["--labels", "none-01", "--out", str(TMP / "unused.json")])
partial = summarize.summarize(arguments)                   # summarize() computes; only main() writes a file
print("keys with one run:    ", list(partial))
print("keys in the full file:", list(summary))
print("missing:", [key for key in summary if key not in partial])
print("GPU minutes owned by this run alone:", round(partial["total_gpu_owned_minutes"], 2))
print("files written to $TMP by this cell:", [p.name for p in TMP.iterdir() if p.name == "unused.json"])

# %% [markdown]
# With only the `none` run there is no `dspark` row, so no speed-up can be computed, and no follow-up power
# window. The function does not invent the missing comparison; it leaves the keys out. A summary's *shape* tells
# you which experiments were actually run.

# %% [markdown]
# ## Clean up

# %%
shutil.rmtree(TMP)
print("scratch folder removed:", not TMP.exists())
