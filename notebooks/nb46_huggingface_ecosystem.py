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
# # Notebook 46: The Hugging Face libraries, opened up one object at a time
#
# Companion to [Chapter 46: The Hugging Face ecosystem end to end](../tutorial/46_huggingface_ecosystem.md).
# The code comes from the chapter's folder `code/hf/`: `build_sft_dataset.py` (the sorting dataset),
# `train_tokenizer_hf.py` (a byte-level BPE tokenizer with a chat template), `trainer_sft.py` (the tiny GPT-2, the
# label mask `encode_row`, the padding `CompletionCollator`, the `accuracy` check and the `arguments` given to
# `Trainer`), `inspect_hf.py` (the chapter's worked arithmetic) and `safetensors_reader.py`. Nothing is copied.
#
# **Which path runs.** Everything is on the CPU and offline (`HF_HUB_OFFLINE=1` is set in the first cell).
# - The model is the chapter's own small stand-in, `load_model(tiny=True)`: Hugging Face's real GPT-2 class built
#   from a configuration, with random weights and a tokenizer trained on the spot. No download.
# - The chapter also uses three libraries that are optional on a laptop: `accelerate` (which `Trainer` needs),
#   `peft` and `trl`. The first cell **detects** each. Where one is missing, the notebook runs the same mechanism
#   in plain PyTorch (the training loop `Trainer` would run with the chapter's settings; a LoRA adapter written
#   out by hand; the DPO and GRPO arithmetic) and shows the lesson's recorded result from `runs/46/` (read-only).
#   Where it is present, the library runs too and the two are compared. Each such cell prints which path ran.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the dataset size and seed, and the filter applied to it
# - the sentence and the chat messages given to the tokenizer
# - the prompt/completion pair whose label mask is drawn
# - the number of training steps and the learning rate of the fine-tuning loop
# - the LoRA rank `r` and scale `alpha`
# - the four log-probabilities of the DPO example and the rewards of the GRPO example
# - the tensors written into a safetensors file
#
# **Run time:** about 15 seconds.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. The remarks describe the default values.

# %% [markdown]
# ## 0. Setup: which libraries are here?
#
# The cell imports the chapter's scripts and asks Python which of the libraries are installed, without importing
# them: `importlib.util.find_spec(name)` returns `None` when a package is absent.
#
# The Hugging Face libraries print progress bars and notices on **stderr** (a program's second output channel,
# for diagnostics). They are switched off here so that the lines this notebook is about stay readable:
# `datasets.disable_progress_bars()`, `transformers.utils.logging.set_verbosity_error()`, and a small `quiet()`
# helper that discards stderr and Python warnings for the block inside it. Nothing printed with `print` is hidden.
#
# **Say it aloud:** "`find_spec('peft') is not None` is True when the package can be imported."
#
# **Predict first:** which of the seven libraries does a plain `pip install transformers` bring with it?

# %%
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"                        # never reach for the network
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""                   # the chapter's CPU commands set this too
os.environ["TOKENIZERS_PARALLELISM"] = "false"
TMP = Path(tempfile.mkdtemp(prefix="nb46_"))
os.environ["HF_DATASETS_CACHE"] = str(TMP / "datasets-cache")

import matplotlib.pyplot as plt
import numpy as np


@contextlib.contextmanager
def quiet():
    """Discard stderr and Python warnings inside the block (library notices and progress bars)."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "hf"))
with quiet():
    import datasets
    import torch
    import transformers
    import build_sft_dataset as build
    import inspect_hf
    import safetensors_reader
    import train_tokenizer_hf as tokenizer_script
    import trainer_sft as sft
datasets.disable_progress_bars()
transformers.utils.logging.set_verbosity_error()

# %matplotlib inline
ROOT = CODE.parent
HAVE = {name: importlib.util.find_spec(name) is not None
        for name in ("datasets", "tokenizers", "transformers", "safetensors", "accelerate", "peft", "trl")}
for name, present in HAVE.items():
    version = importlib.metadata.version(name) if present else "-"
    print(f"{name:13s} {'installed' if present else 'NOT installed':14s} {version}")
print("\nTrainer path:", "live (accelerate present)" if HAVE["accelerate"] else "plain-PyTorch loop + recorded runs/46 result")
print("PEFT path:   ", "live (peft present)" if HAVE["peft"] else "LoRA written by hand + recorded runs/46 result")
print("TRL path:    ", "arithmetic by hand (the chapter's inspect_hf.py objectives); TRL itself is not run here")


def subplots(*args, **kwargs):
    """plt.subplots, after re-selecting the notebook's inline plotting backend.

    The chapter's dataset builder imports code/16_post_training.py, which selects matplotlib's file-only "Agg"
    backend every time it is loaded. Without this, figures made afterwards would not appear in the notebook."""
    plt.switch_backend("module://matplotlib_inline.backend_inline")
    return plt.subplots(*args, **kwargs)


def recorded(name):
    """Lines of a recorded log under runs/46, without the PyTorch notices some of them start with."""
    return [line for line in (ROOT / "runs" / "46" / name).read_text().splitlines()
            if line and not line.startswith(("W1", "Saving", "Creating", "Map", "Filter"))]


def chapter_mode(mode):
    """Run `python code/hf/inspect_hf.py <mode>` in this process and return the lines it prints."""
    captured, argv = io.StringIO(), sys.argv
    sys.argv = ["inspect_hf.py", mode]
    try:
        with contextlib.redirect_stdout(captured), quiet():
            inspect_hf.main()
    finally:
        sys.argv = argv
    return captured.getvalue().rstrip().splitlines()

# %% [markdown]
# **What to notice.** `transformers` pulls in `tokenizers`, `safetensors` and `huggingface_hub`; `datasets`,
# `accelerate`, `peft` and `trl` are separate installs. The table is the first lesson of the chapter in miniature:
# "Hugging Face" is several libraries with different jobs, and a script can need some and not others.

# %% [markdown]
# ## 1. `datasets`: a table of records
#
# `build_sft(n, seed)` makes the chapter's supervised fine-tuning (SFT) data: prompts like `sort 5 7 9 0` with the
# sorted answer as the completion. It returns a `datasets.Dataset`: a table with named columns, stored in Apache
# Arrow format (a column-by-column layout that can be read straight from disk without loading it all).
#
# The cell builds it and uses the four operations the chapter demonstrates. Each returns a *new* dataset:
# `map` adds or changes columns, `filter` keeps rows, `shard` takes every k-th row, and indexing returns a row as a
# dictionary.
#
# **Say it aloud:** "`ds.map(f)` calls `f` on every row and merges the returned dictionary into the row.
# `ds.filter(f)` keeps the rows where `f` returns True."
#
# **Predict first:** the dataset has 256 rows. How many rows does `ds.shard(num_shards=4, index=0)` have?

# %%
N_ROWS, SEED = 256, 1                                     # <- edit me (the chapter uses 256 and 1)
KEEP_LENGTH = 3                                           # <- edit me: keep the lists of this length

ds = build.build_sft(N_ROWS, SEED)
print(ds)
print("row 0:", ds[0])
print("column types:", {name: str(feature) for name, feature in ds.features.items()})

with_length = ds.map(lambda row: {"n_digits": len(row["digits"])})
kept = with_length.filter(lambda row: row["n_digits"] == KEEP_LENGTH)
shard = ds.shard(num_shards=4, index=0)
print(f"\nmap added a column: {with_length.column_names}")
print(f"filter length={KEEP_LENGTH}: {len(kept)} rows | shard 0 of 4: {len(shard)} rows")
print("first three kept prompts:", kept["prompt"][:3])

ds.save_to_disk(str(TMP / "sft"))
restored = datasets.load_from_disk(str(TMP / "sft"))
print("\nsaved to $TMP/sft:", sorted(p.name for p in (TMP / "sft").iterdir()))
print("reloaded table type:", type(restored.data).__name__, "| same first row:", restored[0] == ds[0])
print("lesson's recorded lines (runs/46/datasets.log):")
for line in recorded("datasets.log")[1:4]:
    print("  " + line)

lengths = np.array(with_length["n_digits"])
values, counts = np.unique(lengths, return_counts=True)
fig, ax = subplots(figsize=(5.6, 2.8))
ax.bar(values, counts, color=["#c0392b" if v == KEEP_LENGTH else "#4878a8" for v in values])
for v, c in zip(values, counts):
    ax.text(v, c + 1, str(c), ha="center")
ax.set_xticks(values)
ax.set_xlabel("how many digits the prompt asks to sort"); ax.set_ylabel("rows")
ax.set_title(f"{len(ds)} prompts by list length (red = kept by the filter)", fontsize=10)
ax.set_ylim(0, counts.max() * 1.15)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** A row is an ordinary dictionary; the table knows each column's type. The counts for the
# filter and the shard are the same as the lesson's recorded `filter length=3 ... shard ...` line. After
# `save_to_disk` and `load_from_disk` the table is a `MemoryMappedTable`: the operating system maps the Arrow file
# into memory and reads pages only when they are touched, which is why the same code works for a dataset larger
# than RAM.

# %% [markdown]
# ## 2. `tokenizers`: text in, integer ids out, and a chat template
#
# `load_model(tiny=True)` trains a small byte-level BPE tokenizer on the dataset's text (in Rust, through the
# `tokenizers` library), wraps it as a `PreTrainedTokenizerFast`, and builds a 2-layer GPT-2 whose vocabulary size
# matches. The cell looks at the tokenizer half.
#
# Three things to see: how a string is split, which ids are **special** tokens (single ids that mark roles and
# the end of an answer), and what the **chat template** produces. A chat template is a small program stored
# with the tokenizer that turns a list of `{"role", "content"}` messages into one string.
#
# **Say it aloud:** "`tok.encode(text)` gives ids; `tok.convert_ids_to_tokens(ids)` shows the pieces;
# `tok.decode(ids)` gives the text back."
#
# **Predict first:** the leading `Ġ` in a token stands for a space *before* the piece. How will `sort 4 1 3` be
# split?

# %%
with quiet():
    transformers.set_seed(0)
    model, tok = sft.load_model(tiny=True)

SENTENCE = "sort 4 1 3"                                   # <- edit me
ids = tok.encode(SENTENCE, add_special_tokens=False)
print("text:  ", repr(SENTENCE))
print("ids:   ", ids)
print("tokens:", tok.convert_ids_to_tokens(ids))
print("decode:", repr(tok.decode(ids)), "| round trip exact:", tok.decode(ids) == SENTENCE)
print("\nvocabulary size:", len(tok))
print("special tokens and their ids:", {token: tok.convert_tokens_to_ids(token) for token in tokenizer_script.SPECIAL})
print("pad id:", tok.pad_token_id, "| end id:", tok.eos_token_id)

MESSAGES = [{"role": "user", "content": "sort 4 1 3"},    # <- edit me
            {"role": "assistant", "content": "1 3 4"}]
print("\nchat template applied to both messages:")
print("  " + tok.apply_chat_template(MESSAGES, tokenize=False))
print("only the user message, with add_generation_prompt=True:")
print("  " + tok.apply_chat_template(MESSAGES[:1], tokenize=False, add_generation_prompt=True))
probe = "héllo 🦊\n  indentation"
print("\nan unseen string with an accent, an emoji and a newline round-trips:", tok.decode(tok.encode(probe)) == probe)
print("lesson's recorded lines (runs/46/tokenizer.log):")
for line in recorded("tokenizer.log")[-3:]:
    print("  " + line)

# %% [markdown]
# **What to notice.** The split is `sort`, `Ġ4`, `Ġ1`, `Ġ3`: the space travels with the digit that follows it.
# The role markers and `<|end|>` are single ids. `add_generation_prompt=True` ends the string with
# `<|assistant|>`: that is the text the model sees at *inference*, and the training text must begin with exactly
# the same characters and then continue with the answer and `<|end|>`. The round trip works on text the tokenizer
# never saw because byte-level BPE starts from all 256 byte values, so nothing is ever "unknown".

# %% [markdown]
# ## 3. The label mask: which tokens the model is graded on
#
# This is the part of fine-tuning the chapter says is most often wrong. The model reads the whole sequence
# (prompt and answer). It should be **graded** only on the answer: we do not want to teach it to produce the
# user's prompt. The grading is controlled by a second list, `labels`, the same length as the ids: a position's
# label is either the token id to be predicted there or the special value `-100`, which PyTorch's cross-entropy
# skips.
#
# `encode_row(row, tok)` builds both lists. The cell prints them side by side.
#
# **Say it aloud:** "Label minus one hundred means: do not grade this position."
#
# **Predict first:** the prompt is `sort 4 1 3`, the completion `1 3 4`. Which positions get a real label? Is the
# final `<|end|>` graded?

# %%
ROW = {"prompt": "sort 4 1 3", "completion": "1 3 4"}     # <- edit me

prompt_text, completion_text = sft.rendered(ROW, tok)
encoded = sft.encode_row(ROW, tok)
print("prompt part:    ", repr(prompt_text))
print("completion part:", repr(completion_text))
print(f"\n{'pos':>3s} {'token':16s} {'id':>4s} {'label':>6s}  graded?")
for position, (token_id, label) in enumerate(zip(encoded["input_ids"], encoded["labels"])):
    token = tok.convert_ids_to_tokens(token_id)
    print(f"{position:3d} {token:16s} {token_id:4d} {label:6d}  {'yes' if label != -100 else 'no'}")
graded = sum(label != -100 for label in encoded["labels"])
print(f"\ngraded positions: {graded} of {len(encoded['labels'])}")
print("lesson's recorded lines (runs/46/mask.log):")
for line in recorded("mask.log")[:2]:
    print("  " + line)

# %% [markdown]
# **What to notice.** Every prompt position, including `<|assistant|>`, has label `-100`. The answer tokens and
# the closing `<|end|>` carry their own ids as labels. Grading `<|end|>` matters: it is how the model learns to
# *stop*. The tokens and labels are the same as the lesson's recorded `inspect_hf.py mask` output.

# %% [markdown]
# ### A batch: padding, the attention mask, and the picture
#
# Sequences in a batch must have the same length, so the shorter ones are **padded**. `CompletionCollator` pads
# three things consistently: ids with the pad id, the **attention mask** with 0 (it tells the model which
# positions are real) and labels with `-100` (padding is never graded).
#
# **Say it aloud:** "Three aligned tables, each batch by length: ids, attention mask, labels."
#
# **Predict first:** the second row is `ds[0]`, a four-digit prompt. Which row gets padded, and by how much?

# %%
collator = sft.CompletionCollator(tok)
batch = collator([encoded, sft.encode_row(ds[0], tok)])
for key, value in batch.items():
    print(f"{key:14s} shape {tuple(value.shape)}")
    print(value.numpy())
print("supervised positions in the batch:", int((batch["labels"] != -100).sum()),
      "| lesson's recorded line:", recorded("mask.log")[2])

kind = np.where(batch["attention_mask"].numpy() == 0, 2, np.where(batch["labels"].numpy() == -100, 0, 1))
fig, ax = subplots(figsize=(8.4, 2.3))
ax.imshow(kind, cmap=plt.matplotlib.colors.ListedColormap(["#c9d6e6", "#2a9d3a", "#dddddd"]), vmin=0, vmax=2, aspect="auto")
for i in range(kind.shape[0]):
    for j in range(kind.shape[1]):
        token = tok.convert_ids_to_tokens(int(batch["input_ids"][i, j]))
        ax.text(j, i, token.replace("<|", "<").replace("|>", ">"), ha="center", va="center", fontsize=7,
                color="white" if kind[i, j] == 1 else "black")
ax.set_yticks(range(kind.shape[0])); ax.set_yticklabels([f"row {i}" for i in range(kind.shape[0])])
ax.set_xticks(range(kind.shape[1])); ax.set_xlabel("position")
ax.set_title("blue = read but not graded (label -100), green = graded, grey = padding", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The shorter row is padded on the right; its extra positions have attention 0 and label
# `-100`. In the picture the green cells are the only ones that contribute to the loss: the answers and their
# `<end>`.

# %% [markdown]
# ## 4. The loss the library returns, recomputed by hand
#
# When a batch contains `labels`, a Hugging Face causal language model returns `.loss`. To trust it you should be
# able to reproduce it. Two facts are hidden inside:
#
# 1. **The shift.** The score vector at position `t` predicts the token at position `t + 1`. So scores
#    `[:, :-1]` are compared with labels `[:, 1:]`.
# 2. **The denominator.** The loss is the *mean* over graded positions only (`-100` positions are left out of
#    both the sum and the count).
#
# **Say it aloud:** "Cross-entropy of the scores at positions zero to T minus two against the labels at one to
# T minus one, averaged over the labels that are not minus one hundred."
#
# **Predict first:** the model is untrained and the vocabulary has 320 tokens. Roughly what loss do you expect?
# (An untrained model is close to guessing uniformly; the loss of a uniform guess is `ln(vocabulary size)`.)

# %%
model.eval()
with torch.no_grad():
    output = model(**batch)
logits = output.logits                                     # (batch, T, vocabulary)
shifted_logits = logits[:, :-1]                            # predictions for positions 1 .. T-1
shifted_labels = batch["labels"][:, 1:]                    # the tokens actually at positions 1 .. T-1
graded_mask = shifted_labels != -100
log_probs = shifted_logits.log_softmax(-1)
picked = log_probs.gather(-1, shifted_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)   # log p(correct token)
by_hand = -(picked * graded_mask).sum() / graded_mask.sum()

print("logits shape:", tuple(logits.shape))
print("graded positions after the shift:", int(graded_mask.sum()))
print(f"loss returned by the model: {output.loss.item():.6f}")
print(f"loss recomputed by hand:    {by_hand.item():.6f}")
print(f"ln(vocabulary size) = ln({len(tok)}) = {math.log(len(tok)):.6f}")

everything = batch["input_ids"].clone()
everything[batch["attention_mask"] == 0] = -100           # the common mistake: grade the prompt too
with torch.no_grad():
    unmasked = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=everything)
print(f"\nloss if the prompt were graded too: {unmasked.loss.item():.6f} over "
      f"{int((everything[:, 1:] != -100).sum())} positions instead of {int(graded_mask.sum())}")
toy = torch.tensor([0.5, 0.25])                            # the chapter's two-token example
print(f"chapter's toy: mean of -ln(0.5) and -ln(0.25) = {(-toy.log()).mean().item():.6f} | recorded:",
      recorded("mask.log")[4])

# %% [markdown]
# **What to notice.** The hand computation equals the model's `.loss` to the printed digits, and both sit near
# `ln(320)`, as an untrained model should. Grading the prompt changes the number *and* the denominator: more
# positions share the average. With trained models the two losses differ a great deal, because prompts are easy
# to predict in some places and impossible in others; a loss curve from the unmasked version is not comparable
# with one from the masked version.

# %% [markdown]
# ## 5. What `Trainer` does: the loop written out
#
# `Trainer` is the library's training loop. The chapter configures it in `trainer_sft.arguments(...)`: batch size
# 4, **gradient accumulation** 2 (add up the gradients of two batches before each update, so the effective batch
# is 8), AdamW with learning rate `5e-4` and weight decay `0.01`, a cosine schedule with 2 warm-up steps, and
# gradient clipping at norm 1.
#
# `Trainer` needs the `accelerate` package. The cell below always runs the *same recipe as a plain PyTorch loop*,
# using the chapter's model, dataset rows and collator, so you can see every step `Trainer` performs. If
# `accelerate` is installed it then runs the chapter's real `Trainer` with the same step count; if not, it prints
# the lesson's recorded `Trainer` result. The printed `PATH` line says which.
#
# **Say it aloud:** "For each update: two batches, loss divided by two, backward on each; clip; optimizer step;
# scheduler step; zero the gradients."
#
# **Predict first:** the loss starts near `ln(320)`. After 300 updates of a 40-thousand-parameter model, will the
# loss be near 0, or still well above it? Will the model sort lists yet?

# %%
STEPS = 300                                                # <- edit me (the chapter's smoke run uses 2 to 40)
LEARNING_RATE = 5e-4                                       # <- edit me (the chapter's value)
BATCH, ACCUMULATE = 4, 2


def hand_loop(steps, learning_rate, seed=0):
    """The recipe of trainer_sft.arguments() as explicit PyTorch. Returns (model, losses per update)."""
    with quiet():
        transformers.set_seed(seed)
        net, _ = sft.load_model(tiny=True)
    rows = [sft.encode_row(row, tok) for row in ds]
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.01)
    schedule = transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=2, num_training_steps=steps)
    generator = torch.Generator().manual_seed(seed)
    order, cursor, losses = torch.randperm(len(rows), generator=generator).tolist(), 0, []
    net.train()
    for _ in range(steps):
        total = 0.0
        for _ in range(ACCUMULATE):
            if cursor + BATCH > len(order):                # an epoch ended: reshuffle
                order, cursor = torch.randperm(len(rows), generator=generator).tolist(), 0
            micro = collator([rows[i] for i in order[cursor:cursor + BATCH]])
            cursor += BATCH
            loss = net(**micro).loss / ACCUMULATE          # divide so the accumulated gradient is an average
            loss.backward()                                # gradients ADD across the two backward calls
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(total)
    return net, losses


with quiet():
    before = sft.accuracy(model, tok)
trained, losses = hand_loop(STEPS, LEARNING_RATE)
with quiet():
    after = sft.accuracy(trained, tok)
print("PATH: plain-PyTorch loop with the chapter's model, rows, collator and Trainer settings")
print(f"updates {STEPS}, examples per update {BATCH * ACCUMULATE}, parameters {sum(p.numel() for p in trained.parameters())}")
print(f"loss: first update {losses[0]:.4f}, last update {losses[-1]:.4f}   (ln {len(tok)} = {math.log(len(tok)):.4f})")
print(f"exact-match accuracy on {after['total']} held-out prompts: before {before['correct']}, after {after['correct']}")
print("one held-out example after training:", after["first"])

if HAVE["accelerate"]:
    from datasets import Dataset
    from transformers import Trainer
    with quiet():
        transformers.set_seed(0)
        live_model, _ = sft.load_model(tiny=True)
        trainer = Trainer(model=live_model, args=sft.arguments(str(TMP / "trainer"), STEPS, "cpu"),
                          train_dataset=Dataset.from_list([sft.encode_row(row, tok) for row in ds]),
                          data_collator=collator, processing_class=tok)
        result = trainer.train()
    print(f"\nPATH: live Trainer (accelerate is installed). training_loss {result.training_loss:.4f} "
          f"| mean of the hand loop's losses {np.mean(losses):.4f}")
else:
    metrics = json.loads((ROOT / "runs" / "46" / "trainer" / "metrics.json").read_text())
    print("\nPATH: recorded evidence. accelerate is not installed, so Trainer cannot run on this machine.")
    print("The lesson's recorded Trainer run (runs/46/trainer/metrics.json; pretrained GPT-2 on a GPU, a different model):")
    print("  ", {key: metrics[key] for key in ("steps", "base_params", "before_loss", "after_loss", "correct", "total")})

fig, ax = subplots(figsize=(6.4, 3.2))
ax.plot(range(1, STEPS + 1), losses, color="#4878a8", linewidth=1)
ax.axhline(math.log(len(tok)), color="0.5", linestyle=":", linewidth=1)
ax.text(STEPS, math.log(len(tok)), f"ln({len(tok)}): uniform guessing ", ha="right", va="bottom", fontsize=9, color="0.3")
ax.set_xlabel("update (8 examples each)"); ax.set_ylabel("masked cross-entropy")
ax.set_title(f"Fine-tuning loss, learning rate {LEARNING_RATE}", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The loss starts at the uniform-guess level and falls steadily, yet it is still far from zero
# and the model sorts none of the held-out prompts: a falling loss is not a finished model. That is what the
# chapter's tiny CPU run is for (a *smoke test*: does the pipeline run and does the loss move?), not a result.
# `Trainer` adds logging, checkpoints, evaluation, mixed precision and multi-GPU launching around exactly this
# loop; none of that changes the six lines in the middle. Try it 1 below changes the learning rate.

# %% [markdown]
# ## 6. LoRA: freeze the base, train a small delta
#
# **LoRA** (low-rank adaptation) leaves a weight matrix `W` frozen and learns a correction made of two small
# matrices: `B` (outputs by `r`) and `A` (`r` by inputs). The layer computes `W x + (alpha / r) * B A x`. Only
# `A` and `B` are trained. `B` starts at zero, so at the start the adapted model is exactly the base model.
#
# The chapter applies it, with `peft`, to GPT-2's `c_attn` layer (the one that produces queries, keys and values).
# In the tiny model that layer maps 32 inputs to 96 outputs. The cell writes the adapter by hand as a small
# module, attaches it to both blocks, counts what is trainable, and compares with the chapter's formula
# `2 * r * (32 + 96)`. If `peft` is installed, the library's count is printed too.
#
# **Say it aloud:** "A is r by 32, B is 96 by r. Together r times 128 numbers per layer, instead of 32 times 96."
#
# **Predict first:** with `r = 4`, how many trainable numbers per layer, and for the two layers together?

# %%
R, ALPHA = 4, 8                                            # <- edit me (the chapter uses r=4, alpha=8)


class LoRAConv1D(torch.nn.Module):
    """A frozen GPT-2 Conv1D layer plus a trainable low-rank delta: base(x) + (alpha/r) * x A^T B^T."""

    def __init__(self, base, r, alpha):
        super().__init__()
        d_in, d_out = base.weight.shape                    # Conv1D stores its weight as (inputs, outputs)
        self.base, self.scale = base, alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, d_in) / math.sqrt(d_in))
        self.B = torch.nn.Parameter(torch.zeros(d_out, r))  # zero: the adapter starts as "no change"
        for p in base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def merge(self):
        """Fold the delta into the frozen weight and return the plain layer."""
        with torch.no_grad():
            self.base.weight += self.scale * (self.B @ self.A).T
        return self.base


with quiet():
    transformers.set_seed(0)
    lora_model, _ = sft.load_model(tiny=True)
lora_model.eval()                                          # evaluation mode: dropout off, so outputs are repeatable
base_count = sum(p.numel() for p in lora_model.parameters())
with torch.no_grad():
    base_logits = lora_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits

for p in lora_model.parameters():
    p.requires_grad_(False)                                # freeze everything ...
torch.manual_seed(0)
for block in lora_model.transformer.h:                     # ... then add a trainable delta to each c_attn
    block.attn.c_attn = LoRAConv1D(block.attn.c_attn, R, ALPHA)

trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
d_in, d_out = lora_model.transformer.h[0].attn.c_attn.base.weight.shape
print(f"c_attn maps {d_in} -> {d_out}; full matrix {d_in * d_out} numbers; LoRA r={R}: {R * (d_in + d_out)} per layer")
print(f"base parameters {base_count} | trainable with LoRA {trainable} | formula 2*{R}*({d_in}+{d_out}) = {2 * R * (d_in + d_out)}")
print(f"trainable share: {100 * trainable / (base_count + trainable):.2f}%   scale alpha/r = {ALPHA / R}")
with torch.no_grad():
    start_logits = lora_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
print("adapter attached, B = 0: largest change in the logits =", (start_logits - base_logits).abs().max().item())
print("lesson's recorded line (runs/46/lora.log):", recorded("lora.log")[0])

if HAVE["peft"]:
    from peft import LoraConfig, get_peft_model
    with quiet():
        peft_base, _ = sft.load_model(tiny=True)
        peft_model = get_peft_model(peft_base, LoraConfig(r=R, lora_alpha=ALPHA, target_modules=["c_attn"],
                                                          fan_in_fan_out=True, task_type="CAUSAL_LM"))
    print("PATH: live peft. Its trainable count:", sum(p.numel() for p in peft_model.parameters() if p.requires_grad))
else:
    print("PATH: LoRA by hand (peft is not installed); the count above is the one the lesson records for peft.")

# %% [markdown]
# **What to notice.** The by-hand count equals the formula and the lesson's recorded `LoRA trainable` number. With
# `B = 0` the logits are unchanged to the last bit: attaching an adapter does nothing until it is trained.

# %% [markdown]
# ### Train only the delta, then merge it
#
# The cell trains the adapter for a few updates (only `A` and `B` receive gradients), checks that the base weights
# did not move, then **merges**: adds `(alpha / r) * B A` into `W` so that the model is again a plain GPT-2 with no
# extra modules. The merged model must give the same logits as the adapted one.
#
# **Say it aloud:** "Merging replaces W by W plus the scaled product. Same function, one matrix."
#
# **Predict first:** after the merge, will the logits match exactly or to rounding error? Why?

# %%
LORA_STEPS = 30                                            # <- edit me
frozen_before = lora_model.transformer.h[0].attn.c_attn.base.weight.clone()
rows = [sft.encode_row(row, tok) for row in ds]
optimizer = torch.optim.AdamW([p for p in lora_model.parameters() if p.requires_grad], lr=5e-3)
lora_model.train()
lora_losses = []
for step in range(LORA_STEPS):
    micro = collator(rows[step * 8 % len(rows):step * 8 % len(rows) + 8])
    loss = lora_model(**micro).loss
    loss.backward()
    optimizer.step(); optimizer.zero_grad()
    lora_losses.append(loss.item())
lora_model.eval()
layer = lora_model.transformer.h[0].attn.c_attn
print(f"LoRA-only training: loss {lora_losses[0]:.4f} -> {lora_losses[-1]:.4f} in {LORA_STEPS} updates")
print("frozen base weight moved by:", (layer.base.weight - frozen_before).abs().max().item())
print(f"largest |B| after training: {layer.B.abs().max().item():.4f} (was 0)")
delta = layer.scale * (layer.B @ layer.A)
print("the delta B A has shape", tuple(delta.shape), "and rank", int(torch.linalg.matrix_rank(delta)), f"(r = {R})")

with torch.no_grad():
    adapted = lora_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    for block in lora_model.transformer.h:
        block.attn.c_attn = block.attn.c_attn.merge()
    merged = lora_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
print("\nafter merging: module type", type(lora_model.transformer.h[0].attn.c_attn).__name__,
      "| parameters", sum(p.numel() for p in lora_model.parameters()))
print(f"largest |adapted logits - merged logits|: {(adapted - merged).abs().max().item():.2e}")
print(f"largest |merged logits - original base logits|: {(merged - base_logits).abs().max().item():.4f}")

print(f"rank at which LoRA holds as many numbers as the full matrix: {d_in}*{d_out}/({d_in}+{d_out}) = "
      f"{d_in * d_out / (d_in + d_out):.0f}")
ranks = [1, 2, 4, 8, 16, 32]
counts = [2 * r * (d_in + d_out) for r in ranks]
fig, ax = subplots(figsize=(6.0, 3.0))
ax.plot(ranks, counts, marker="o", color="#4878a8", label="LoRA on both c_attn layers")
ax.axhline(2 * d_in * d_out, color="#c0392b", linestyle="--", linewidth=1, label=f"both full matrices ({2 * d_in * d_out})")
ax.scatter([R], [2 * R * (d_in + d_out)], color="#2a9d3a", zorder=3, s=70, label=f"this notebook: r = {R}")
ax.set_xticks(ranks)
ax.set_xlabel("rank r"); ax.set_ylabel("trainable numbers")
ax.set_title("LoRA's size grows in a straight line with r", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The frozen weight moved by exactly 0; only the adapter learned. The delta is a 96-by-32
# matrix (in `nn.Linear` layout) whose rank is at most `r`: that is the "low-rank" in the name. After merging the
# model has its original parameter count and ordinary layers, and its logits match the adapted model to rounding
# error (not exactly: `W x + s B A x` and `(W + s B A) x` add the same terms in a different order). The plot
# shows the trade: the printed break-even rank is where LoRA on this layer would hold as many numbers as the
# matrix itself, so LoRA only saves memory when `r` is small compared with the layer's width.

# %% [markdown]
# ## 7. TRL's objectives, as arithmetic
#
# The chapter's point about `trl` is that it changes the *objective*, the thing being minimised, and that you
# should be able to compute each objective for one example by hand. `inspect_hf.py objectives` does that for two
# of them; the cell runs that mode and then redoes both with editable numbers.
#
# **DPO** (direct preference optimisation) takes a prompt with a chosen answer `w` and a rejected answer `l`. It
# needs four log-probabilities: the policy's (the model being trained) and the reference's (a frozen copy) for
# each answer. The **margin** is `beta * ((policy_w - ref_w) - (policy_l - ref_l))`: how much more the policy has
# moved toward the chosen answer than toward the rejected one, relative to the reference. The loss is
# `ln(1 + e^(-margin))`.
#
# **Say it aloud:** "Margin is beta times, policy minus reference on the winner, minus, policy minus reference on
# the loser. Loss is log of one plus e to the minus margin."
#
# **Predict first:** if the policy equals the reference, the margin is 0. What is the loss then?

# %%
print("the chapter's script, `inspect_hf.py objectives`:")
for line in chapter_mode("objectives"):
    print("  " + line)
print("identical to the recorded runs/46/objectives.log:", chapter_mode("objectives") == recorded("objectives.log"))

POLICY_W, REF_W, POLICY_L, REF_L, BETA = -2.0, -2.5, -5.0, -4.0, 0.1     # <- edit me: log-probabilities and beta


def dpo_loss(margin):
    return math.log1p(math.exp(-margin))


margin = BETA * ((POLICY_W - REF_W) - (POLICY_L - REF_L))
print(f"\nwinner: policy - reference = {POLICY_W} - ({REF_W}) = {POLICY_W - REF_W}")
print(f"loser:  policy - reference = {POLICY_L} - ({REF_L}) = {POLICY_L - REF_L}")
print(f"margin = {BETA} * ({POLICY_W - REF_W} - ({POLICY_L - REF_L})) = {margin:.4f}")
print(f"loss = ln(1 + e^(-margin)) = {dpo_loss(margin):.6f}   | at margin 0: ln 2 = {dpo_loss(0.0):.6f}")

grid = np.linspace(-6, 6, 200)
fig, ax = subplots(figsize=(6.0, 3.0))
ax.plot(grid, np.log1p(np.exp(-grid)), color="#4878a8")
ax.scatter([margin], [dpo_loss(margin)], color="#c0392b", zorder=3, s=60, label=f"this example: margin {margin:.2f}")
ax.scatter([0], [dpo_loss(0.0)], color="0.3", zorder=3, s=30, label="policy = reference: ln 2")
ax.set_xlabel("margin (positive = policy prefers the chosen answer more than the reference does)")
ax.set_ylabel("DPO loss")
ax.set_title("DPO loss: ln(1 + e^(-margin))", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The by-hand margin and loss equal the script's first line, and the script's output equals
# the recorded log. At margin 0 the loss is `ln 2`, the loss of a coin flip between the two answers: DPO is a
# two-way classification "which answer is preferred?" whose score is the margin. With `beta = 0.1` a difference
# of 1.5 in log-probability moves the margin only a little, so the loss is still close to `ln 2`.

# %% [markdown]
# ### GRPO: rewards turned into advantages inside a group
#
# **GRPO** samples a *group* of answers to one prompt, scores each with a reward function (here 1 if the list is
# sorted, 0 if not), and turns the rewards into **advantages** by standardising within the group: subtract the
# group mean, divide by the group standard deviation. Answers better than the group average get a positive
# advantage and are made more likely; worse ones negative.
#
# **Say it aloud:** "Advantage is reward minus the group mean, over the group standard deviation."
#
# **Predict first:** if every answer in a group gets the same reward, what are the advantages? What does the model
# learn from that group?

# %%
REWARDS = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]         # <- edit me: one group's rewards

reward = torch.tensor(REWARDS)
mean, std = reward.mean(), reward.std()                    # torch's std divides by (n - 1)
advantage = (reward - mean) / (std + 1e-6)
print(f"group mean {mean.item():.4f} | group std {std.item():.6f}")
print("advantages:", [round(a, 4) for a in advantage.tolist()])
print(f"sum of the advantages: {advantage.sum().item():.6f}")
same = torch.zeros(4)
print("a group where every reward is 0:", ((same - same.mean()) / (same.std() + 1e-6)).tolist())

# %% [markdown]
# **What to notice.** Three sorted answers out of eight: each gets a positive advantage, each unsorted one a
# smaller negative one, and they sum to zero (standardising always centres the group). When all rewards are
# equal, every advantage is 0 and the group teaches nothing; the small `1e-6` only prevents a division by zero.
# This is why a reward function that almost never (or almost always) fires gives GRPO no signal.

# %% [markdown]
# ## 8. `safetensors`: a weight file you can read with `struct` and `json`
#
# Models are saved as `.safetensors` files. The format is simple enough to read by hand, which is the point:
# unlike Python's pickle format, loading one cannot run code. The layout is
#
# 1. 8 bytes: the length `N` of the header, as a little-endian unsigned integer;
# 2. `N` bytes: a JSON text describing each tensor (its dtype, shape, and where its bytes are);
# 3. the tensors' raw bytes.
#
# The cell writes a file with `safetensors.torch.save_file` into `$TMP`, reads the header with the chapter's
# `safetensors_reader.read_header`, and then reads the numbers back using nothing but slicing.
#
# **Say it aloud:** "Eight bytes of length, then that many bytes of JSON, then the numbers."
#
# **Predict first:** a 2-by-3 tensor of 32-bit floats needs how many bytes of payload?

# %%
from safetensors.torch import save_file

TENSORS = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}   # <- edit me: add or change tensors
path = TMP / "toy.safetensors"
save_file(TENSORS, str(path))
raw = path.read_bytes()

size, header = safetensors_reader.read_header(path)
print("file bytes:", len(raw), "| first 8 bytes:", raw[:8].hex(" "), "-> header length", struct.unpack("<Q", raw[:8])[0])
print("header (JSON):", raw[8:8 + size].decode().rstrip())
print("payload bytes:", len(raw) - 8 - size)
for name, entry in header.items():
    if name == "__metadata__":
        continue
    start, end = entry["data_offsets"]
    values = np.frombuffer(raw[8 + size + start:8 + size + end], dtype="<f4").reshape(entry["shape"])
    print(f"tensor {name!r}: dtype {entry['dtype']}, shape {entry['shape']}, bytes {start}..{end}")
    print(values)
    print("equal to what was saved:", bool(np.array_equal(values, TENSORS[name].numpy())))
print("lesson's recorded lines (runs/46/offline.log, runs/46/header.log):")
print("  " + recorded("offline.log")[-1])
for line in recorded("header.log"):
    print("  " + line)

# %% [markdown]
# **What to notice.** With the default tensor, the sizes agree with the lesson's recorded `toy bytes`,
# `payload bytes` and `header bytes`. The numbers were recovered with a slice and `np.frombuffer`: no library
# code ran to interpret them. `read_header` never touches the payload, which is how tools can list the tensors of
# a multi-gigabyte checkpoint instantly.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change the thing, **write your prediction down**, run, compare. A worked answer cell
# follows each and runs for real.
#
# ### Try it 1: a larger learning rate
#
# Section 5 used the chapter's `5e-4`. Predict what a learning rate six times larger does to the final loss of
# the same 300 updates, then to the number of held-out prompts sorted correctly.

# %%
FASTER = 3e-3
faster_model, faster_losses = hand_loop(STEPS, FASTER)
with quiet():
    faster_accuracy = sft.accuracy(faster_model, tok)
print(f"learning rate {LEARNING_RATE}: last loss {losses[-1]:.4f}, sorted {after['correct']} of {after['total']}")
print(f"learning rate {FASTER}: last loss {faster_losses[-1]:.4f}, sorted {faster_accuracy['correct']} of {faster_accuracy['total']}")
print("one held-out example:", faster_accuracy["first"])

fig, ax = subplots(figsize=(6.4, 3.0))
ax.plot(losses, label=f"lr {LEARNING_RATE}", color="#4878a8", linewidth=1)
ax.plot(faster_losses, label=f"lr {FASTER}", color="#c0392b", linewidth=1)
ax.set_xlabel("update"); ax.set_ylabel("masked cross-entropy"); ax.legend()
ax.set_title("Same model, data and step count; only the learning rate differs", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# The printed numbers are the answer: the larger rate reaches a much lower loss in the same number of updates.
# Whether the exact-match count moves is a separate question from the loss, because an answer counts only when
# *every* token including the stop is right. The learning rate is a setting of the experiment, not of the
# library: `Trainer` would run whichever value you hand it without comment.

# %% [markdown]
# ### Try it 2: break the template contract
#
# `rendered(row, tok)` insists that the training text *starts with* the inference prompt. Give the tokenizer a
# chat template that puts a newline after the assistant marker only when `add_generation_prompt` is true, and
# predict what `encode_row` does.

# %%
import copy

broken = copy.deepcopy(tok)
broken.chat_template = tokenizer_script.TEMPLATE.replace("{{ '<|assistant|>' }}", "{{ '<|assistant|>\\n' }}")
user = [{"role": "user", "content": ROW["prompt"]}]
print("inference prompt:", repr(broken.apply_chat_template(user, tokenize=False, add_generation_prompt=True)))
print("training text:   ", repr(broken.apply_chat_template(user + [{"role": "assistant", "content": ROW["completion"]}],
                                                           tokenize=False)))
try:
    sft.encode_row(ROW, broken)
    print("encode_row accepted it")
except ValueError as error:
    print("encode_row raised ValueError:", error)

# %% [markdown]
# The two strings disagree after `<|assistant|>`: at inference the model would see a newline it never saw in
# training. `rendered` refuses with a clear message. Without that check, training would run and the loss would
# fall, and the model would be asked at inference to continue a prefix that never occurred in its training data.

# %% [markdown]
# ### Try it 3: how many graded tokens does the whole dataset have?
#
# Use `Dataset.map` to add the columns from `encode_row`, then count the graded positions and the total positions
# over all rows. Predict the graded share first: an answer has as many digits as the prompt, plus the `<|end|>`.

# %%
encoded_ds = ds.map(lambda row: sft.encode_row(row, tok))
graded_total = sum(sum(label != -100 for label in labels) for labels in encoded_ds["labels"])
position_total = sum(len(labels) for labels in encoded_ds["labels"])
print("columns after map:", encoded_ds.column_names)
print(f"graded positions {graded_total} of {position_total} = {100 * graded_total / position_total:.1f}%")
print("by formula: sum over rows of (digits + 1) =", sum(len(d) + 1 for d in ds["digits"]))
print("            sum over rows of (2 * digits + 4) =", sum(2 * len(d) + 4 for d in ds["digits"]))

# %% [markdown]
# Each row has one token per digit in the answer plus `<|end|>` graded, out of `<|user|>`, `sort`, the digits,
# `<|assistant|>`, the digits again and `<|end|>`. A little under half of what the model reads is graded; the
# share falls as prompts get longer relative to answers, which is one reason to know the denominator of your loss.

# %% [markdown]
# ### Try it 4: a safetensors file with two tensors, and a damaged one
#
# Save two tensors of different dtypes, read the header, and predict the two `data_offsets`. Then cut the file to
# its first 4 bytes and predict what `read_header` does.

# %%
two = TMP / "two.safetensors"
save_file({"a": torch.ones(3, dtype=torch.float32), "b": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)}, str(two))
size_two, header_two = safetensors_reader.read_header(two)
for name, entry in header_two.items():
    if name != "__metadata__":
        print(name, entry)
print("payload bytes:", two.stat().st_size - 8 - size_two, "= 3*4 + 4*8 =", 3 * 4 + 4 * 8)

cut = TMP / "cut.safetensors"
cut.write_bytes(two.read_bytes()[:4])
for label, candidate in (("4-byte file", cut),):
    try:
        safetensors_reader.read_header(candidate)
    except ValueError as error:
        print(f"{label}: ValueError: {error}")
lying = TMP / "lying.safetensors"
lying.write_bytes(struct.pack("<Q", 10**9) + two.read_bytes()[8:])
try:
    safetensors_reader.read_header(lying)
except ValueError as error:
    print("header length claims a billion bytes: ValueError:", error)

# %% [markdown]
# The offsets are consecutive byte ranges in the payload, one per tensor, and the dtype decides the bytes per
# number (4 for `F32`, 8 for `I64`). The file put `b` before `a`: the writer chooses the order (wider number
# types first, which keeps every tensor aligned), so always take positions from the header and never from the
# order in which you saved. A file too short to hold the 8-byte length is refused, and so is a length
# larger than the file: the reader checks the claim before it allocates or parses anything.

# %% [markdown]
# ## Clean up

# %%
shutil.rmtree(TMP)
print("scratch folder removed:", not TMP.exists())
