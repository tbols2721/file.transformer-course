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
# # Notebook T7: greedy decoding and beam search, one step per cell
#
# Companion to [The Transformer, line by line 7: greedy and beam decoding](../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md).
# Nothing is copied: `greedy_decode` and `beam_search` come from `code/transformer.py`, and the helpers
# (`toy`, `record`, `Counter`, `step_logps`, `lp`) come from `code/transformer_lbl/part7.py`.
#
# **What you can tinker with**
# - the source tokens and `max_len` of the tiny untrained model (the section's shared model)
# - the dropout probability in the train-mode / eval-mode demonstration
# - the digits the trained toy model must reverse, for the greedy trace with top-3 probabilities
# - `beam_size` and `alpha` of the traced beam search, and the lengths in the length-penalty table and plot
# - the source used to count decoder calls and recomputed positions
#
# **Run time:** well under a minute on a laptop CPU (one cell trains a small model; it prints its own numbers).
# Every number in the "What to notice" cells is printed by a code cell; edit a value marked `# <- edit me` and re-run from that cell.

# %%
import math
import sys

sys.path.insert(0, "../code")
sys.path.insert(0, "../code/transformer_lbl")

import matplotlib.pyplot as plt
import torch

import common
import part7 as P
import transformer as T
from transformer import beam_search, greedy_decode

# %matplotlib inline
PAD, BOS, EOS = 0, 1, 2
print("torch", torch.__version__, "| items in part7:", len(P.ITEMS))

# %% [markdown]
# ## 1. One greedy step, written out by you
#
# The cell below performs **one** pass of the loop on lines 366-369 with the tiny model, piece by piece.
#
# **Say it aloud:** "next tok equals model dot generator of out, all rows, last position; arg max over the last axis."
#
# **Predict first:** the source has 4 positions and `ys` holds only `<bos>`. What are the shapes of `memory`, `out`, `out[:, -1]` and the logits?

# %%
model = common.tiny_model()
src = torch.tensor([[3, 5, 4, 0]])          # <- edit me (ids 3..7 are ordinary tokens, 0 is <pad>)

with torch.no_grad():
    src_mask = T.make_pad_mask(src, PAD)                                   # line 361
    memory = model.encode(src, src_mask)                                   # line 362, once
    ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)               # line 363
    out = model.decode(ys, memory, src_mask, T.make_tgt_mask(ys, PAD))     # line 366
    last = out[:, -1]
    logits = model.generator(last)
    next_tok = logits.argmax(-1)                                           # line 367
    ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)                     # line 369

print("memory", tuple(memory.shape), "| out", tuple(out.shape), "| out[:, -1]", tuple(last.shape), "| logits", tuple(logits.shape))
print("logits:", P.r4(logits))
print("probabilities:", P.r4(logits.softmax(-1)))
print("next_tok:", next_tok.tolist(), "-> ys:", ys.tolist())

# %% [markdown]
# **What to notice.** The memory has one vector per source position and never changes. `out` has one vector per
# written token, and only the last one is used. The largest logit and the largest probability sit at the same index,
# which is why the code never computes the softmax for greedy decoding.

# %% [markdown]
# ## 2. The whole greedy loop, watched from outside
#
# `P.record` runs the unchanged `greedy_decode` and copies its local variables before every line.
#
# **Predict first:** with `max_len = 5`, how many times does the loop body run if the model never writes `<eos>`?

# %%
max_len = 5                                   # <- edit me (integer >= 1, counting <bos>)
ys, events = P.record(greedy_decode, model, src, max_len, BOS, EOS)
cat_line = P.line_of("ys = torch.cat", 356, 372)
for i, snap in enumerate(P.after(events, cat_line), 1):
    print(f"after iteration {i}: ys = {snap['ys'].tolist()}  done = {snap['done'].tolist()}")
print("returned", ys.tolist(), "shape", tuple(ys.shape), "| loop iterations:", len(P.after(events, cat_line)), "| max_len - 1 =", max_len - 1)

# %% [markdown]
# **What to notice.** `ys` gains one column per iteration, and `max_len` counts the leading `<bos>`.
# Supply an integer `max_len >= 1`. The function does not validate it: even a nonpositive limit returns `<bos>`.

# %% [markdown]
# ## 3. `model.eval()` and `torch.no_grad()` are two different switches
#
# **Say it aloud:** "model dot eval puts the model in evaluation mode; dropout becomes the identity."
#
# **Predict first:** a dropout layer with `p = 0.5` receives six ones in train mode. Which two values can come out?

# %%
p_drop = 0.5                                  # <- edit me (0 <= p < 1)
torch.manual_seed(0)
drop = torch.nn.Dropout(p=p_drop)
ones = torch.ones(6)
drop.train()
print("train mode:", drop(ones).tolist(), "| survivors are scaled by 1/(1-p) =", round(1 / (1 - p_drop), 4))
drop.eval()
print("eval mode :", drop(ones).tolist())

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
with torch.no_grad():
    z = (x * 2).sum()
print("inside no_grad: value", z.item(), "| requires_grad", z.requires_grad)
print("eval mode without no_grad still records gradients:", (drop(x) * 2).sum().requires_grad)

# %% [markdown]
# **What to notice.** `eval()` changed what dropout computes; `no_grad()` changed only whether the result is recorded for
# `backward()`. Neither does the other's job, so `greedy_decode` uses both.

# %% [markdown]
# ## 4. Train the toy model (digit reversal)
#
# `P.toy()` trains a small Transformer with the pieces of `code/02_train_reverse_task.py`. Token id = digit + 3.
#
# **Predict first:** after this short training run, will the model reverse every fresh input correctly?

# %%
toy, last_loss = P.toy()                      # seed 0, P.TOY_STEPS updates; a few seconds
print("updates:", P.TOY_STEPS)
rev = P.reverse_task()
src_eval, tgt_eval = P.eval_batch(256, 123)
pred = greedy_decode(toy, src_eval, rev.MAX_LEN + 2, BOS, EOS)
exact = sum(P.strip(p.tolist()) == P.strip(t.tolist()) for p, t in zip(pred, tgt_eval))
print(f"parameters: {T.count_parameters(toy):,} | last training loss {last_loss:.3f} | greedy exact match {exact}/256")
print("model.training after greedy_decode:", toy.training)

# %% [markdown]
# **What to notice.** The model is right on most inputs and wrong on some. Those failures make the difference between
# decoders visible. `greedy_decode` left the model in evaluation mode.

# %% [markdown]
# ## 5. A greedy trace with the top-3 probabilities at every step
#
# **Say it aloud:** "the probability of a sequence is the product of its step probabilities; its log is the sum of the step logs."
#
# **Predict first:** how many decoder calls will a 5-digit source need?

# %%
digits = [3, 1, 4, 1, 5]                      # <- edit me (3 to 10 digits, each 0..9)
src_d = P.digits_to_src(digits, 10)
with P.Counter(toy) as c:
    ys_d = greedy_decode(toy, src_d, 12, BOS, EOS)
total = 0.0
for i, logits_i in enumerate(c.gen_out):
    p = logits_i[0].softmax(-1)
    top_p, top_i = p.topk(3)
    chosen = int(ys_d[0, i + 1])
    total += math.log(p[chosen].item())
    tops = "  ".join(f"{P.name(int(t)):>5} ({q:.4f})" for q, t in zip(top_p.tolist(), top_i.tolist()))
    print(f"step {i + 1}: input [{P.names(ys_d[0, :i + 1])}]  top-3: {tops}  chosen {P.name(chosen)}  running log P {total:.4f}")
steps = P.step_logps(toy, src_d, ys_d[0].tolist())
print("output:", P.names(ys_d[0]), "| decoder calls:", c.dec_calls, "| encoder calls:", c.enc_calls)
print(f"product of step probabilities {math.prod(math.exp(v) for v in steps):.6f} | exp(sum of logs) {math.exp(sum(steps)):.6f}")

# %% [markdown]
# **What to notice.** Each chosen token becomes input for the next step. This single-source greedy loop makes one decoder call per generated token, one encoder
# call in total. The product and the exponential of the log-sum are the same number.

# %% [markdown]
# ## 6. Beam search, the beam after every step
#
# **Say it aloud:** "total equals the parent scores as a column, plus log p; top v, top i equals total viewed flat, top k of beam size."
#
# **Predict first:** with `beam_size = 2`, how many rows does the decoder process in the first step, and in the second?

# %%
beam_digits = [9, 0, 4]                       # <- edit me
beam_size = 2                                 # <- edit me (1 .. 13)
alpha = 0.6                                   # <- edit me (0.0 = no length penalty)
src_b = P.digits_to_src(beam_digits, 10)
with P.Counter(toy) as c:
    best, events = P.record(beam_search, toy, src_b, 12, BOS, EOS, beam_size=beam_size, alpha=alpha)
ends = P.at(events, P._bl("if not beams or len(finished)"))
for i, e in enumerate(ends, 1):
    print(f"after step {i}:")
    for seq, sc in e["beams"]:
        print(f"   open      {P.names(seq):<28} raw score {sc:8.4f}")
    for seq, sc in e["finished"]:
        n = len(seq) - 1
        print(f"   finished  {P.names(seq):<28} raw score {sc * P.lp(n, alpha):8.4f}  |Y| = {n}  lp = {P.lp(n, alpha):.4f}  ranked by {sc:8.4f}")
print("returned:", P.names(best), "| rows per decoder call:", [r for r, _ in c.dec_shapes])

# %% [markdown]
# **What to notice.** Open hypotheses carry raw scores; a hypothesis that writes `<eos>` moves to the finished list with
# its score divided by `lp(|Y|)`. The first step has one row; later steps have up to `beam_size` rows, fewer once
# hypotheses finish. A search step can run after the hypothesis eventually returned has already finished.

# %% [markdown]
# ## 7. The length penalty
#
# **Say it aloud:** "l-p of n is five plus n, over six, to the power alpha."
#
# **Predict first:** at a constant per-token probability, does dividing by `lp` with `alpha = 0.6` make a 20-token
# sequence score better than a 1-token sequence, or only less badly?

# %%
p_token = 0.9                                 # <- edit me (per-token probability)
lengths = [1, 5, 10, 20]                      # <- edit me
alphas = [0.0, 0.6, 1.0]                      # <- edit me
print("n    raw score  " + "  ".join(f"/lp a={a}" for a in alphas))
for n in lengths:
    raw = n * math.log(p_token)
    print(f"{n:<4} {raw:9.4f}  " + "  ".join(f"{raw / P.lp(n, a):8.4f}" for a in alphas))
print("code's form vs GNMT's form at n = 7, alpha = 0.6:", round(P.lp(7, 0.6), 6), round((5 + 7) ** 0.6 / (5 + 1) ** 0.6, 6))

ns = list(range(1, 51))
fig, ax = plt.subplots(figsize=(6, 3.2))
for a in alphas:
    ax.plot(ns, [n * math.log(p_token) / P.lp(n, a) for n in ns], label=f"alpha = {a}")
ax.set_xlabel("sequence length n (tokens)")
ax.set_ylabel("score = n ln(p) / lp(n)")
ax.set_title("Longer sequences score lower; the penalty softens it")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Every curve falls with length. A larger `alpha` flattens the fall; it does not reverse it at a
# constant per-token probability. The two ways of writing the penalty give the same number.

# %% [markdown]
# ## 8. The cost: decoder calls and recomputed positions
#
# **Predict first:** for an output of n tokens, greedy decoding computes 1 + 2 + ... + n positions. How many of them are new?

# %%
cost_digits = [1, 2, 3, 4, 5, 6]              # <- edit me
src_c = P.digits_to_src(cost_digits, 10)
with P.Counter(toy) as c:
    greedy_decode(toy, src_c, 12, BOS, EOS)
n_calls = c.dec_calls
print(f"greedy: {c.enc_calls} encoder call, {n_calls} decoder calls, positions per call {[t for _, t in c.dec_shapes]}")
print(f"positions computed {c.positions} = n(n+1)/2 = {n_calls * (n_calls + 1) // 2}; new {n_calls}; recomputed {c.positions - n_calls}")
worst = max((a - b[:, :a.size(1)]).abs().max().item() for a, b in zip(c.dec_out, c.dec_out[1:]))
print(f"largest change of an earlier position's output between calls: {worst:.2e}")
for k in (1, 2, 4):
    with P.Counter(toy) as cb:
        beam_search(toy, src_c, 12, BOS, EOS, beam_size=k)
    print(f"beam_size {k}: {cb.dec_calls} decoder calls, rows per call {[r for r, _ in cb.dec_shapes]}, (row, position) pairs {cb.positions}")

# %% [markdown]
# **What to notice.** Earlier positions are recomputed at every step. Causality keeps their mathematical values
# unchanged; the printed difference measures rounding between uncached calls. A correct key-value cache preserves
# that mathematical computation, but cached and uncached floating-point logits can differ. Near a tie, rounding
# can change `argmax`; check token equality on the actual cached implementation. This cell does not measure one.
# Beam search processes several rows per call and can continue after its eventual winner finishes.

# %% [markdown]
# ## Try it
#
# 1. **Beam size 1.** Predict: on 50 fresh inputs, on how many does `beam_search(beam_size=1)` equal `greedy_decode`? Run the answer cell.
# 2. **Does greedy find the most probable sequence?** On the tiny model every sequence can be scored. Predict where greedy's sequence ranks, then run the answer cell.
# 3. **No causal mask.** Predict what happens to the exact-match count if `make_tgt_mask` returned all `True`. Run the answer cell.
# 4. **Your own source.** Go back to cell 6, set `beam_size = 4` and a 6-digit source containing a repeated digit pair, and compare the returned sequence with cell 5's greedy output for the same digits.

# %%
# Answer 1: beam size 1 against greedy
src_all, _ = P.eval_batch(50, 11)             # <- edit me (number of inputs, seed)
same = sum(greedy_decode(toy, src_all[i:i + 1], 12, BOS, EOS)[0].tolist()
           == beam_search(toy, src_all[i:i + 1], 12, BOS, EOS, beam_size=1).tolist() for i in range(len(src_all)))
print(f"identical on {same}/{len(src_all)} inputs")

# %% [markdown]
# With one hypothesis, `topk(1)` picks the largest total, which sits where the largest logit sits: greedy's `argmax`.

# %%
# Answer 2: exhaustive search on the tiny model (at most 4 tokens after <bos>)
tiny, tiny_src, complete = P._exhaustive()
g = greedy_decode(tiny, tiny_src, 5, BOS, EOS)[0].tolist()
lg = P.seq_logp(tiny, tiny_src, g)
best_seq, best_lp = max(complete, key=lambda x: x[1])
rank = 1 + sum(1 for _, s in complete if s > lg + 1e-9)
print(f"complete sequences: {len(complete)}; their probabilities sum to {sum(math.exp(s) for _, s in complete):.6f}")
print(f"greedy {g[1:]} log P {lg:.4f}, rank {rank}")
print(f"most probable sequence {list(best_seq)} log P {best_lp:.4f}")
for n in (1, 2, 3, 4):
    s, sc = max((c for c in complete if len(c[0]) == n), key=lambda x: x[1])
    print(f"   best of length {n}: {list(s)}  log P {sc:.4f}  / lp(n, 0.6) = {sc / P.lp(n, 0.6):.4f}")

# %% [markdown]
# Greedy is not the most probable sequence, and on this untrained model the most probable sequence of all is the
# shortest one. Each extra
# token adds a negative term, which is why finished hypotheses of different lengths are divided by `lp`.

# %%
# Answer 3: decode with an all-True target mask (the function is put back afterwards)
original = T.make_tgt_mask
T.make_tgt_mask = lambda tgt, pad_idx=0: torch.ones(1, 1, tgt.size(1), tgt.size(1), dtype=torch.bool)
try:
    pred_nomask = greedy_decode(toy, src_eval, rev.MAX_LEN + 2, BOS, EOS)
finally:
    T.make_tgt_mask = original
exact_nomask = sum(P.strip(p.tolist()) == P.strip(t.tolist()) for p, t in zip(pred_nomask, tgt_eval))
print(f"with the causal mask: {exact}/256 exact | without it: {exact_nomask}/256 exact")

# %% [markdown]
# The model was trained with each position blind to later ones. Without the mask at inference, earlier positions
# compute vectors they never produced in training, and the later positions read them.
#
# Back to the lesson: [The Transformer, line by line 7](../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md).
