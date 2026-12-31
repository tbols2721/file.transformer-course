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
# # Notebook T0: The Transformer, line by line — the map and how to read
#
# Companion to [The Transformer, line by line 0: The map and how to read](../tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md).
# Everything comes from `code/transformer_lbl/part0.py`, `code/transformer_lbl/common.py` and `code/transformer.py`; this notebook only feeds them values you can change. It copies no model code and writes no files.
#
# **What you can tinker with**
# - the batch: your own source and target token ids, and so your own S and T
# - the depth `n_layers` (watch the call trace grow)
# - which import line to delete, to see when the file breaks
# - any line number of `code/transformer.py`, to see which lesson owns it
#
# Run time: a few seconds on a laptop CPU. Values marked `# <- edit me` are the ones to change.

# %% [markdown]
# ## 0. Setup
#
# This cell puts the lesson's code on the import path and loads it. **Say it aloud:** "sys dot path dot insert zero" means "look in this folder first when importing".

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")

import torch
import common
import part0
import transformer

print("lesson file:", part0.LESSON.name)
print("items part0 can print:", ", ".join(part0.ITEMS))

# %% [markdown]
# **What to notice.** The names in the last line are the transcripts of the lesson. `part0.render("letters")` returns the same text that `python code/transformer_lbl/part0.py letters` prints.

# %% [markdown]
# ## 1. The shape letters on a batch you choose
#
# The cell builds the shared tiny model and a batch. Token id 0 is padding, id 1 is `<bos>` (beginning of sequence), and id 2 is `<eos>` (end of sequence); the cell prints the largest id you may use. Keep both sequences nonempty and at most 16 tokens long, the tiny model's position limit.
#
# **Predict first:** before you run it, write the shape of `src`, of `tgt_in` and of the logits in letters and in numbers.
#
# **Say it aloud:** `model(src, tgt_in)` is "model of source and target-in"; its result has shape "B by T by V".

# %%
src_ids = [3, 5, 4, 0]      # <- edit me: source token ids (0..7)
tgt_ids = [1, 6, 7]         # <- edit me: target input ids, starting with 1

model = common.tiny_model()
src = torch.tensor([src_ids])
tgt_in = torch.tensor([tgt_ids])
with torch.no_grad():
    logits = model(src, tgt_in)

print("token ids you may use: 0 to", model.cfg.src_vocab - 1)
L = part0.letter_values(src, tgt_in, model.cfg)
for letter, value in L.items():
    print(f"{letter:<2} = {value}")
print("src.shape    =", tuple(src.shape), " = (B, S)")
print("tgt_in.shape =", tuple(tgt_in.shape), " = (B, T)")
print("logits.shape =", tuple(logits.shape), " = (B, T, V)")
print("numbers in the logits: B x T x V =", L["B"] * L["T"] * L["V"], "and logits.numel() =", logits.numel())

# %% [markdown]
# **What to notice.** Only S and T follow your batch. D, H, Dk and V belong to the model. The count of numbers is the product of the axis lengths.

# %% [markdown]
# ## 2. Look at real tensors and index them one axis at a time
#
# The cell prints the embedded source and then peels one axis off the logits at a time.
#
# **Predict first:** how many rows and columns will the embedded source show?
#
# **Say it aloud:** `logits[0, -1]` is "logits at zero, minus one": the first sentence, the last target position.

# %%
with torch.no_grad():
    emb = model.src_embed(src)
print("model.src_embed(src) has shape", tuple(emb.shape), "= (B, S, D)")
print(part0.fmt(emb))
print()
print("logits[0].shape     =", tuple(logits[0].shape))
print("logits[0, -1].shape =", tuple(logits[0, -1].shape))
print("logits[0, -1]       =", part0.fmt(logits[0, -1]))
print("highest-scoring token id at the last position:", logits[0, -1].argmax().item(), "(the model is untrained)")

# %% [markdown]
# **What to notice.** Each index removes one axis. The embedded source has one row per source position and one column per model dimension.

# %% [markdown]
# ## 3. Read tensor code aloud
#
# The cell evaluates one expression on a small tensor. Change the expression and say it aloud before you run it.
#
# **Predict first:** the shape of the result.

# %%
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
expression = "x.transpose(0, 1)"      # <- edit me: try "x.view(3, 2)", "x[:, 1]", "x @ x.transpose(0, 1)", "x.sum(dim=-1)"

value = eval(expression, {"x": x, "torch": torch})
print(expression, "->")
print(value)
print("shape:", tuple(value.shape))

# %% [markdown]
# **What to notice.** `x.transpose(0, 1)` and `x.view(3, 2)` give the same shape and different contents. A matching shape does not prove that the values are in the right places.

# %% [markdown]
# ## 4. The docstring is a value you can inspect
#
# Lines 1 to 12 of `code/transformer.py` become the string `transformer.__doc__`.
#
# **Say it aloud:** "transformer dot dunder doc".
#
# **Predict first:** what is the first character of that string?

# %%
doc = transformer.__doc__
print("type:", type(doc).__name__, "| first character:", repr(doc[0]), "| pieces when split on line breaks:", len(doc.split("\n")))
print(doc)
D, H = model.cfg.d_model, model.cfg.n_heads
print("D / H  =", D / H, " (a float)")
print("D // H =", D // H, " (an int; the model stores", model.encoder.layers[0].self_attn.d_k, ")")

# %% [markdown]
# **What to notice.** The docstring writes `Dk = D / H` as mathematics. The code needs a whole number, so it uses `//`.

# %% [markdown]
# ## 5. Shallow copy, deep copy
#
# `import copy` (line 14) is in the file for `copy.deepcopy`. The cell changes an inner list and shows which copies see the change.
#
# **Predict first:** which of `shallow` and `deep` will show the new value?

# %%
import copy

a = [[1, 2], [3, 4]]
shallow = copy.copy(a)
deep = copy.deepcopy(a)
a[0][0] = 99                # <- edit me: change another entry, or replace a whole row with a[1] = [0, 0]
print("a       =", a)
print("shallow =", shallow, "| shares inner lists with a:", shallow[0] is a[0])
print("deep    =", deep, "| shares inner lists with a:", deep[0] is a[0])

# %% [markdown]
# **What to notice.** The shallow copy is a new outer list that points at the same inner lists. Here the deep copy creates new outer and inner lists. Deep copying follows each object's copying rules; functions and classes can remain shared.

# %% [markdown]
# ## 6. Delete one import line and see when the file breaks
#
# `part0.run_without(n)` runs `code/transformer.py` in memory with line `n` blanked, then builds the tiny model, then runs one forward pass. Nothing on disk changes.
#
# **Predict first:** at which of the three stages does your chosen line fail, and on which line of the file?

# %%
line_to_remove = 20         # <- edit me: one of 14, 15, 16, 18, 19, 20 (or None for the control)

source_lines = common.read_lines("code/transformer.py")
stage, message, where = part0.run_without(line_to_remove)
print("removed:", None if line_to_remove is None else source_lines[line_to_remove - 1])
print("stage  :", stage)
print("message:", message)
if where is not None:
    print(f"line {where}: {source_lines[where - 1].strip()}")

# %% [markdown]
# **What to notice.** A decorator or a class statement needs its names while the file loads. A name used inside a method is needed only when that method runs, so a missing `F` hides until data flows through the model.

# %% [markdown]
# ## 7. Where is each imported name used?
#
# The cell asks Python's `ast` module for every use of one imported name.
#
# **Predict first:** how many different things does the file take from that name?

# %%
name = "math"               # <- edit me: one of "copy", "math", "dataclass", "torch", "nn", "F"

sites = part0.use_sites()[name]
for dotted, lines in sorted(sites.items(), key=lambda kv: min(kv[1])):
    owners = sorted({part0.owner_of(part0.SRC, n) for n in lines})
    print(f"{dotted:<36} lines {sorted(lines)}  lessons {owners}")
print("total uses:", sum(len(v) for v in sites.values()))

# %% [markdown]
# **What to notice.** The list comes from the code's syntax tree, so comments and docstrings are not counted.

# %% [markdown]
# ## 8. Which lesson owns a line?
#
# **Predict first:** pick a line, look at it in the file, and name its lesson from the component table.

# %%
line_number = 250           # <- edit me: any line of code/transformer.py

k = part0.owner_of(part0.SRC, line_number)
print(f"line {line_number}: {source_lines[line_number - 1]!r}")
print(f"owned by lesson {k}: 00_transformer_line_by_line_{part0.LESSON_SLUGS[k]}.md")
total = sum(b - a + 1 for a, b, _ in part0.OWNERSHIP[part0.SRC])
print("lines owned in total:", total, "| lines in the file:", len(source_lines) - (source_lines[-1] == ""))

# %% [markdown]
# **What to notice.** Every line has exactly one owner, and the owned counts add up to the length of the file.

# %% [markdown]
# ## 9. The call trace, for a depth you choose
#
# The cell builds a model with your `n_layers`, traces one forward pass on your batch, and prints every call in order with its shapes and source lines.
#
# **Predict first:** the total number of calls, and the first five calls.
#
# **Say it aloud:** a row such as `(1, 4, 4) -> (1, 2, 4, 2)` is "B by S by D goes to B by H by S by D-k".

# %%
n_layers = 1                # <- edit me: 1, 2, 3, ...
show_rows = 24              # <- edit me: how many rows of the trace to print

cfg = common.tiny_config()
cfg.n_layers = n_layers
torch.manual_seed(0)
deep_model = transformer.Transformer(cfg).eval()
rows = part0.trace_forward(deep_model, src, tgt_in)
text = part0.format_trace(rows).split("\n")
print("\n".join(text[:show_rows + 1]))
print("...")
print(text[-1])

# %% [markdown]
# **What to notice.** The masks are built first. The encoder finishes before the decoder starts. Inside each attention the order is always query, key, value, attention, output projection.

# %% [markdown]
# ## 10. How the number of calls grows with depth
#
# **Predict first:** if you double `n_layers`, does the number of calls double?

# %%
depths = [1, 2, 3, 4]       # <- edit me
counts = {n: sum(part0.count_calls(n, seed=0)) for n in depths}
for n in depths:
    print(f"n_layers = {n}: {counts[n]} calls")
steps = [counts[b] - counts[a] for a, b in zip(depths, depths[1:])]
print("increase per step:", steps)
if len(set(steps)) == 1 and depths == list(range(depths[0], depths[0] + len(depths))):
    print("fixed part (calls that do not repeat):", counts[depths[0]] - steps[0] * depths[0])

# %% [markdown]
# **What to notice.** The increase per layer is constant, so the count is a fixed part plus a per-layer part. It does not double, because the fixed part does not repeat.

# %% [markdown]
# ## 11. Your shape ledger
#
# The cell prints the ledger for your batch from section 1: name, shape in letters, shape in numbers, source lines.
#
# **Predict first:** cover the output and write the `numbers` column yourself from the letters.

# %%
print(f"{'name':<19} {'letters':<14} {'numbers':<13} lines")
for name_, how, lines, letters, tensor in part0.ledger(model, src, tgt_in):
    span = "-" if lines is None else f"{lines[0]}-{lines[1]}"
    print(f"{name_:<19} {'(' + letters + ')':<14} {str(tuple(tensor.shape)):<13} {span}")

# %% [markdown]
# **What to notice.** Only one row mixes T and S: the cross-attention weights. That is the one place where the target reads the source.

# %% [markdown]
# ## Try it
#
# 1. In section 1, set `src_ids = [3, 5, 4, 6, 2, 0]` and `tgt_ids = [1, 6]`. Predict the shape of the cross-attention weights, then run the answer cell.
# 2. Predict the stage at which each of the six import lines fails. The answer cell runs all six.
# 3. Predict the number of calls for six layers from the rule you found in section 10. The answer cell measures it.
# 4. `x.view(3, 2)` and `x.transpose(0, 1)` have the same shape. In how many of the six places do they hold the same number?

# %% [markdown]
# **Answer 1.** The cross-attention weights have shape (B, H, T, S). The cell builds that batch and reads the shape from the ledger.

# %%
src1 = torch.tensor([[3, 5, 4, 6, 2, 0]])
tgt1 = torch.tensor([[1, 6]])
shape1 = {n: tuple(t.shape) for n, _, _, _, t in part0.ledger(model, src1, tgt1)}
print("S =", src1.size(1), " T =", tgt1.size(1))
print("cross_attn_weights:", shape1["cross_attn_weights"], "= (B, H, T, S)")

# %% [markdown]
# **Answer 2.** Decorators and class statements fail while the file loads; uses inside `__init__` fail when the model is built; a use inside `forward` fails in the forward pass.

# %%
for n, imported in part0.IMPORT_LINES.items():
    stage, message, where = part0.run_without(n)
    print(f"line {n} ({imported:<9}) fails at stage {stage:<18} on line {where}")

# %% [markdown]
# **Answer 3.** Use fixed part + per-layer part × 6, then measure.

# %%
c1, c2 = sum(part0.count_calls(1, 0)), sum(part0.count_calls(2, 0))
per_layer = c2 - c1
fixed = c1 - per_layer
print("rule:", fixed, "+", per_layer, "x 6 =", fixed + per_layer * 6)
print("measured at n_layers = 6:", sum(part0.count_calls(6, 0)))

# %% [markdown]
# **Answer 4.** Compare the two tensors entry by entry.

# %%
same = (x.view(3, 2) == x.transpose(0, 1))
print(x.view(3, 2))
print(x.transpose(0, 1))
print("places that agree:", int(same.sum()), "of", same.numel())
