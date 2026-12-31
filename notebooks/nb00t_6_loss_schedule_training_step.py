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
# # Notebook 00t-6: The loss, the learning-rate schedule and one training step
#
# Companion to [The Transformer, line by line 6](../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md).
# The code under study is `noam_lr`, `make_optimizer_and_scheduler` and `label_smoothed_loss` in `code/transformer.py`
# (lines 315 to 351) and the training script `code/02_train_reverse_task.py`. The hand calculations come from
# `code/transformer_lbl/part6.py` and the shared tiny model from `code/transformer_lbl/common.py`. Nothing is copied.
#
# **What you can tinker with**
# - `POS`: which target position the softmax and loss calculations follow
# - `EPS`: the label-smoothing value (the paper uses 0.1)
# - `D_MODEL`, `WARMUP`: the two numbers of the learning-rate schedule
# - `GRADS`, `BETA1`, `BETA2`: the gradients and the Adam constants of the three hand steps
# - `BATCH`: how many reverse-task examples `make_batch` prints
# - `STEPS`: how long the short training run at the end lasts
#
# **Run time:** about 15 seconds on a laptop CPU. No file is written.

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")
sys.path.insert(0, "../code")

import math
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import common
import part6
from transformer import (Transformer, TransformerConfig, label_smoothed_loss,
                         make_optimizer_and_scheduler, noam_lr)

torch.set_printoptions(precision=6, sci_mode=False, linewidth=120)
# %matplotlib inline
print("torch", torch.__version__)

# %% [markdown]
# ## 1. The fixture: the logits of the tiny model
#
# The next cell runs the shared tiny model on the shared batch. The result is the tensor that every loss starts from.
#
# **Say it aloud:** "logits has shape one, three, eight: one sequence, three target positions, eight scores per position."
#
# **Predict first:** the model is untrained. Will one of the eight scores at a position stand far above the others?

# %%
model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)                 # (B, T, V)
print("tgt_in  =", tgt_in.tolist(), " (decoder input, starts with <bos> = 1)")
print("tgt_out =", tgt_out.tolist(), " (what to predict, ends with <eos> = 2)")
print("logits shape", tuple(logits.shape))
print(logits[0])

# %% [markdown]
# **What to notice.** The scores are all of similar size. `tgt_in` is `tgt_out` moved one place to the right.

# %% [markdown]
# ## 2. Softmax by hand for one position
#
# The cell takes the eight logits of position `POS`, computes one exponential per logit, adds them, and divides.
#
# **Say it aloud:** "p sub k equals e to the z sub k, divided by the sum of e to the z sub j."
#
# **Predict first:** a uniform guess gives each token one eighth. Is the probability of the correct token above or
# below one eighth?

# %%
POS = 0                                          # <- edit me: 0, 1 or 2
z = logits[0, POS].tolist()
y = tgt_out[0, POS].item()
exps = [math.exp(v) for v in z]
total = sum(exps)
for k, (v, e) in enumerate(zip(z, exps)):
    mark = "  <- correct token" if k == y else ""
    print(f"token {k}: exp({v:9.6f}) = {e:.6f}   p = {e / total:.6f}{mark}")
print(f"sum of exponentials = {total:.6f};  one eighth = {1 / 8:.6f}")
print("torch agrees:", torch.allclose(torch.tensor([e / total for e in exps]), logits[0, POS].softmax(-1), atol=1e-6))

# %% [markdown]
# **What to notice.** The probabilities are positive and add up to 1. PyTorch's `softmax(-1)` gives the same numbers.

# %% [markdown]
# ## 3. Why `log_softmax` and not `softmax` followed by `log`
#
# The cell uses two logits, one of them very large (`BIG`).
#
# **Say it aloud:** "log p sub k equals z sub k minus log-sum-exp of z."
#
# **Predict first:** what is the logarithm of a probability that the computer rounded to exactly zero?

# %%
BIG = 1000.0                                     # <- edit me: try 10.0, 100.0, 1000.0
t = torch.tensor([BIG, 0.0], dtype=torch.float64)
print("softmax then log:", t.softmax(-1).log().tolist())
print("log_softmax     :", t.log_softmax(-1).tolist())
print("by hand         :", part6.log_softmax_by_hand([BIG, 0.0]))

# %% [markdown]
# **What to notice.** With a large logit the two-step route gives minus infinity. `log_softmax` subtracts the largest
# logit first and avoids this underflow. It still rounds; float32 or float64 storage precision does not guarantee
# the accuracy of a whole computation. With a small `BIG` both routes agree to the printed precision.

# %% [markdown]
# ## 4. Cross-entropy: one position, then the mean
#
# The loss of one position is minus the log-probability of the correct token. The batch loss is the mean over real
# (non-padding) positions.
#
# **Say it aloud:** "the loss is minus the natural log of the probability of the correct token."
#
# **Predict first:** which of the three positions has the largest loss? (Look at the logits of its correct token.)

# %%
logp = logits.log_softmax(-1)
losses = [-logp[0, t_, y_].item() for t_, y_ in enumerate(tgt_out[0].tolist())]
for t_, (y_, l_) in enumerate(zip(tgt_out[0].tolist(), losses)):
    print(f"position {t_}: correct token {y_}, loss {l_:.6f}")
print(f"mean by hand    = {sum(losses) / len(losses):.6f}")
print(f"F.cross_entropy = {F.cross_entropy(logits.view(-1, 8), tgt_out.view(-1), ignore_index=0).item():.6f}")
print(f"uniform guess   = ln 8 = {math.log(8):.6f}")

# %% [markdown]
# **What to notice.** The hand mean equals `F.cross_entropy`. The untrained model is close to the uniform guess.

# %% [markdown]
# ## 5. The smoothed target and the smoothed loss, by hand
#
# `label_smoothed_loss` builds a target row: `1 - EPS` on the correct token and `EPS / (V - 1)` on every other
# token. The loss is the cross-entropy against that row.
#
# **Say it aloud:** "true dist dot scatter underscore: along dimension one, at the target column, write one minus eps."
#
# **Predict first:** is the smoothed loss of position `POS` larger or smaller than its plain loss from section 4?

# %%
EPS = 0.1                                        # <- edit me: 0.0, 0.1, 0.3
V = logits.size(-1)
q = part6.smoothed_target(V, y, EPS)
lp = logits[0, POS].double().log_softmax(-1).tolist()
print("target row:", [round(v, 6) for v in q], " sum =", round(sum(q), 6))
total = 0.0
for k in range(V):
    total += q[k] * lp[k]
    print(f"k={k}: q = {q[k]:.6f}  ln p = {lp[k]:9.6f}  product = {q[k] * lp[k]:9.6f}")
by_hand = -total
by_code = label_smoothed_loss(logits[:, POS:POS + 1].double(), tgt_out[:, POS:POS + 1], eps=EPS).item()
print(f"smoothed loss by hand = {by_hand:.6f};  by label_smoothed_loss = {by_code:.6f};  plain = {losses[POS]:.6f}")

# %% [markdown]
# **What to notice.** Hand and code agree. The padding column (token 0) gets the same share as every other wrong
# token. With `EPS = 0.0` the smoothed loss equals the plain loss. The mean requires at least one non-padding
# target. An all-padding batch returns `nan`; reject or skip it. The reverse-task targets always contain digits and EOS.

# %% [markdown]
# ## 6. Two conventions that both say "0.1"
#
# PyTorch's built-in `label_smoothing` spreads the value over all `V` tokens, the correct one included. The cell
# prints both targets and both losses, then the built-in loss with the value changed to `EPS * V / (V - 1)`.
#
# **Say it aloud:** "epsilon prime over V equals epsilon over V minus one."
#
# **Predict first:** will the two losses with the same `EPS` be equal?

# %%
flat, tgt = logits.double().view(-1, V), tgt_out.view(-1)
ours = label_smoothed_loss(logits.double(), tgt_out, eps=EPS).item()
builtin = F.cross_entropy(flat, tgt, label_smoothing=EPS, ignore_index=0).item()
matched = F.cross_entropy(flat, tgt, label_smoothing=min(1.0, EPS * V / (V - 1)), ignore_index=0).item()
print("this code target:", [round(v, 4) for v in part6.smoothed_target(V, y, EPS)])
print("PyTorch target  :", [round(v, 4) for v in part6.pytorch_smoothed_target(V, y, EPS)])
print(f"label_smoothed_loss              = {ours:.9f}")
print(f"F.cross_entropy(label_smoothing) = {builtin:.9f}   difference {ours - builtin:+.9f}")
print(f"with EPS * V / (V - 1)           = {matched:.9f}   difference {ours - matched:+.2e}")

# %% [markdown]
# **What to notice.** The same number names two different targets. After the change of value the losses agree.

# %% [markdown]
# ## 7. The floor of the smoothed loss
#
# The smoothed loss equals the entropy of the target plus a divergence that is never negative. The cell plots the
# smoothed and the plain loss against the model's probability of the correct token, for the script's vocabulary.
# For positive probabilities that sum to one, `softmax(log(p)) = p / sum(p) = p`; this is why `p.log()` can serve as logits.
# The floor is an exact-arithmetic bound. Rounding can produce a tiny numerical undershoot.
#
# **Say it aloud:** "the loss is at least H of q, with equality when p equals q."
#
# **Predict first:** at which probability of the correct token is the smoothed loss smallest?

# %%
V_SCRIPT = 13                                    # <- edit me: 8, 13, 37000
floor = part6.smoothing_floor(V_SCRIPT, EPS)
ps = [i / 1000 for i in range(300, 1000)]
smooth = []
for p_c in ps:
    p = torch.full((V_SCRIPT,), (1 - p_c) / (V_SCRIPT - 1), dtype=torch.float64)
    p[1] = p_c
    smooth.append(label_smoothed_loss(p.log().view(1, 1, -1), torch.tensor([[1]]), eps=EPS).item())
best = ps[smooth.index(min(smooth))]
print(f"floor = {floor:.6f};  smallest smoothed loss on the grid = {min(smooth):.6f} at p(correct) = {best}")
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(ps, smooth, label="smoothed loss")
ax.plot(ps, [-math.log(p_c) for p_c in ps], label="plain loss")
ax.axhline(floor, color="gray", ls="--", label="floor = entropy of the target")
ax.set_xlabel("model's probability of the correct token"); ax.set_ylabel("loss (nats)"); ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The smoothed loss is smallest where the model's probability equals `1 - EPS`, and it touches
# the floor there. The plain loss keeps falling. More confidence than the target is penalised.

# %% [markdown]
# ## 8. The learning-rate schedule
#
# `noam_lr` multiplies `d_model ** -0.5` by the smaller of two branches: `step ** -0.5` (falling) and
# `step * warmup ** -1.5` (rising).
#
# **Say it aloud:** "l rate equals d model to the minus one half, times the minimum of step to the minus one half and
# step times warmup to the minus three halves."
#
# **Predict first:** at which step is the learning rate largest, and what is `1 / sqrt(D_MODEL * WARMUP)`?

# %%
D_MODEL, WARMUP = 64, 400                        # <- edit me: the paper uses 512, 4000
last = WARMUP * 6
steps = list(range(1, last + 1))
lrs = [noam_lr(s, D_MODEL, WARMUP) for s in steps]
peak_step = steps[lrs.index(max(lrs))]
print(f"largest lr = {max(lrs):.8f} at step {peak_step};  1/sqrt(d*w) = {1 / math.sqrt(D_MODEL * WARMUP):.8f}")
for s in (1, WARMUP - 1, WARMUP, WARMUP + 1):
    print(f"step {s:>5}: branch 1 = {s ** -0.5:.8f}  branch 2 = {s * WARMUP ** -1.5:.8f}  lr = {noam_lr(s, D_MODEL, WARMUP):.8f}")
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(steps, lrs, lw=2, label="Eq. 3")
ax.plot(steps, [D_MODEL ** -0.5 * s * WARMUP ** -1.5 for s in steps], "--", color="gray", lw=1, label="rising branch")
ax.plot(steps, [D_MODEL ** -0.5 * s ** -0.5 for s in steps], ":", color="gray", lw=1, label="falling branch")
ax.set_ylim(0, max(lrs) * 1.6); ax.set_xlabel("step"); ax.set_ylabel("learning rate"); ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The two branches cross at step = warmup, and the peak equals `1 / sqrt(d_model * warmup)`.

# %% [markdown]
# ## 9. Adam: three steps by hand, then PyTorch
#
# The cell follows one scalar parameter. It keeps an average `m` of the gradients and an average `v` of the squared
# gradients, corrects both for their start at zero, and moves the parameter.
#
# **Say it aloud:** "m equals beta one times m, plus one minus beta one times g. m hat equals m divided by one minus
# beta one to the t."
#
# **Predict first:** the first gradient is `GRADS[0]`. How far does the parameter move at step 1?

# %%
GRADS = [0.5, -0.2, 0.3]                         # <- edit me
BETA1, BETA2, LR = 0.9, 0.98, 0.001              # <- edit me
hand = part6.adam_by_hand(1.0, GRADS, [LR] * len(GRADS), beta1=BETA1, beta2=BETA2)
real = part6.adam_torch(1.0, GRADS, lr=LR, beta1=BETA1, beta2=BETA2)
for h, r in zip(hand, real):
    print(f"step {h['t']}: g = {h['g']:+.3f}  m = {h['m']:.6f}  v = {h['v']:.6f}  m_hat = {h['m_hat']:.6f}  "
          f"v_hat = {h['v_hat']:.6f}  update = {h['update']:.9f}")
    print(f"        theta by hand = {h['after']:.15f}   by torch = {r:.15f}   same digits: {f'{h['after']:.15f}' == f'{r:.15f}'}")

# %% [markdown]
# **What to notice.** At step 1, `m_hat` is the gradient and `v_hat` is its square, so the update is the learning
# rate times `abs(g) / (abs(g) + eps)`. This is close to the learning rate only for gradient magnitudes much larger
# than epsilon. A zero gradient gives no first-step movement. At step 2 the negative gradient and positive `m_hat`
# make the update oppose the current gradient's descent direction. Later updates need not lower the current loss
# and can exceed the learning rate. Hand and PyTorch print the same digits.

# %% [markdown]
# ## 10. `LambdaLR` multiplies the base learning rate
#
# `make_optimizer_and_scheduler` builds Adam with a base learning rate of 1.0 and a `LambdaLR` whose function is
# `noam_lr(s + 1)`. The learning rate in use is the base times that function. A parameter group is a collection of
# parameter tensors that share optimizer settings. Here there is one group, stored in `opt.param_groups[0]`.
#
# **Say it aloud:** "the learning rate equals the base, one point zero, times noam l r of the counter plus one."
#
# **Predict first:** what would the first learning rate be with a base of 0.001?

# %%
import warnings

m10 = common.tiny_model()
opt, sched = make_optimizer_and_scheduler(m10, d_model=4, warmup=400)
print("base lr:", opt.param_groups[0]["initial_lr"], " betas:", opt.param_groups[0]["betas"], " eps:", opt.param_groups[0]["eps"])
for k in range(3):
    print(f"after {k} sched.step(): lr = {opt.param_groups[0]['lr']:.6e}   noam_lr({k + 1}, 4, 400) = {noam_lr(k + 1, 4, 400):.6e}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # the demo steps the scheduler without opt.step()
        sched.step()
wrong = torch.optim.Adam(m10.parameters(), lr=1e-3)
torch.optim.lr_scheduler.LambdaLR(wrong, lambda s: noam_lr(s + 1, 4, 400))
print(f"with a base of 0.001 the first lr would be {wrong.param_groups[0]['lr']:.6e}")

# %% [markdown]
# **What to notice.** The optimizer's learning rate equals `noam_lr` exactly because the base is 1.0. Any other
# base scales the whole schedule, silently.

# %% [markdown]
# ## 11. The reverse task: what `make_batch` returns
#
# The training script makes its own data. The cell loads the script as a module (its `main()` does not run) and
# prints a small batch.
#
# **Say it aloud:** "t g t in is BOS followed by the reversed digits. t g t out is the reversed digits followed by EOS."
#
# **Predict first:** how many columns does `src` have, and how many do the two targets have?

# %%
BATCH = 3                                        # <- edit me
rev = part6.load_reverse_script()
torch.manual_seed(0)
b_src, b_in, b_out = rev.make_batch(BATCH)
print("shapes:", tuple(b_src.shape), tuple(b_in.shape), tuple(b_out.shape))
for b in range(BATCH):
    print(f"row {b}: src     = {b_src[b].tolist()}   digits: {rev.show(b_src[b].tolist())}")
    print(f"       tgt_in  = {b_in[b].tolist()}")
    print(f"       tgt_out = {b_out[b].tolist()}   digits: {rev.show(b_out[b].tolist())}")

# %% [markdown]
# **What to notice.** Token 0 is padding, 1 is BOS, 2 is EOS, and a digit `d` is token `d + 3`. Each `tgt_in` row is
# its `tgt_out` row moved one column to the right. New random batches can repeat earlier input sequences.
# `show` compares displayed digit strings: it ignores PAD and BOS, stops at EOS, and does not require EOS.

# %% [markdown]
# ## 12. One training step, every number, for one parameter
#
# `part6.trace_training_steps` runs the real loop body (forward, loss, `zero_grad`, `backward`, `opt.step`,
# `sched.step`) on a 64-bit copy of the tiny model and records one weight. The cell then repeats step 1 with plain
# arithmetic.
#
# **Say it aloud:** "value after equals value before minus learning rate times m hat over root v hat plus epsilon."
#
# **Predict first:** at Adam's first step the gradient's sign decides the direction. If the gradient is positive, does the weight rise or
# fall? By how much?

# %%
rows = part6.trace_training_steps(2)
r = rows[0]
print("parameter:", part6.TRACE_PARAM, list(part6.TRACE_INDEX))
print(f"loss = {r['loss']:.9f}   value before = {r['before']:.12f}   gradient = {r['grad']:.12f}")
lr1 = 4 ** -0.5 * min(1 ** -0.5, 1 * 400 ** -1.5)
m1 = 0.1 * r["grad"]
v1 = 0.02 * r["grad"] ** 2
m_hat, v_hat = m1 / (1 - 0.9), v1 / (1 - 0.98)
update = lr1 * m_hat / (math.sqrt(v_hat) + 1e-9)
print(f"lr = {lr1:.9f}   m = {m1:.9e}   v = {v1:.9e}   m_hat = {m_hat:.9e}   v_hat = {v_hat:.9e}")
print(f"update = {update:.12e}   update / lr = {update / lr1:.9f}")
print(f"value after by hand = {r['before'] - update:.12f}   by PyTorch = {r['after']:.12f}")
print(f"step 2: loss = {rows[1]['loss']:.9f}   lr = {rows[1]['lr']:.9f}   hand = {rows[1]['hand_after']:.12f}   PyTorch = {rows[1]['after']:.12f}")

# %% [markdown]
# **What to notice.** At this first step the weight moves against its gradient by almost exactly the learning rate. The
# hand value equals PyTorch's. At step 2 the loss is lower and the learning rate has grown.

# %% [markdown]
# ## 13. What `opt.zero_grad()` prevents
#
# `backward` adds to the stored gradient. The cell calls it twice, with and without `zero_grad` in between.
#
# **Say it aloud:** "backward accumulates: it adds the new gradient to the old one."
#
# **Predict first:** without `zero_grad`, what is the stored gradient after the second call, compared with the first?

# %%
zg = part6.ablation_zero_grad()
print(f"with zero_grad   : {zg['with'][0]:.9f} then {zg['with'][1]:.9f}")
print(f"without zero_grad: {zg['without'][0]:.9f} then {zg['without'][1]:.9f}   ratio {zg['without'][1] / zg['without'][0]:.6f}")

# %% [markdown]
# **What to notice.** Without the call the gradient doubles: the optimizer would use a sum of old and new gradients.

# %% [markdown]
# ## 14. A short training run against the floor
#
# The cell trains the script's model for `STEPS` steps with the script's own loop body and plots the smoothed loss,
# the plain loss of the same logits, and the floor from section 7.
#
# **Say it aloud:** "forward, loss, zero grad, backward, optimizer step, scheduler step."
#
# **Predict first:** which curve can cross the dashed floor line, the smoothed loss or the plain loss?

# %%
STEPS = 400                                      # <- edit me (the script uses 2500; 400 takes about 8 seconds)
torch.manual_seed(0)
cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64, n_layers=2, n_heads=4,
                        d_ff=256, dropout=0.1, max_len=64)
net = Transformer(cfg)
opt, sched = make_optimizer_and_scheduler(net, cfg.d_model, warmup=400)
floor13 = part6.smoothing_floor(rev.VOCAB, 0.1)
hist_s, hist_p, hist_lr = [], [], []
for step in range(1, STEPS + 1):
    net.train()
    s_, ti_, to_ = rev.make_batch(64)
    out = net(s_, ti_)
    loss = label_smoothed_loss(out, to_, eps=0.1, pad_idx=rev.PAD)
    hist_lr.append(opt.param_groups[0]["lr"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    hist_s.append(loss.item())
    hist_p.append(F.cross_entropy(out.detach().view(-1, rev.VOCAB), to_.view(-1), ignore_index=rev.PAD).item())
print(f"floor = {floor13:.6f}")
FLOOR_ATOL = 1e-6  # absolute nats; practical tolerance for V=13, eps=0.1, float32 only
print(f"smallest smoothed loss = {min(hist_s):.6f}  (floor respected within {FLOOR_ATOL:g}: {min(hist_s) >= floor13 - FLOOR_ATOL})")
print(f"smallest plain loss    = {min(hist_p):.6f}  (below the floor: {min(hist_p) < floor13})")
print(f"lr at step 1 = {hist_lr[0]:.3e}, at step {STEPS} = {hist_lr[-1]:.3e}")
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(hist_s, label="smoothed loss"); ax.plot(hist_p, label="plain loss, same logits")
ax.axhline(floor13, color="gray", ls="--", label="floor (V = 13)")
ax.set_xlabel("step"); ax.set_ylabel("loss (nats)"); ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** In this run the smoothed loss stays above the floor. The numerical check allows equality
# and a small rounding error; its tolerance is not a bound for every vocabulary or dtype. The plain loss is
# free to go below it. A printed training loss near the floor does not mean the model is wrong half the time.

# %% [markdown]
# ## Try it
#
# **1.** Set `EPS = 0.0` in section 5 and rerun sections 5 to 7. Predict the floor first. The next cell works the answer.

# %%
print("floor with eps = 0:", part6.smoothing_floor(13, 0.0))
print("smoothed loss with eps = 0 equals plain loss:",
      math.isclose(label_smoothed_loss(logits.double(), tgt_out, eps=0.0).item(),
                   F.cross_entropy(logits.double().view(-1, 8), tgt_out.view(-1), ignore_index=0).item()))

# %% [markdown]
# *Answer.* With no smoothing the target is one-hot. Its entropy is 0, so the floor is 0, and the function returns
# the ordinary cross-entropy.
#
# **2.** Double the warmup in section 8. Predict the new peak before you run. The next cell works the answer.

# %%
for w in (400, 800, 1600):
    print(f"warmup {w:>4}: peak = {noam_lr(w, 64, w):.8f}   ratio to warmup 400 = {noam_lr(w, 64, w) / noam_lr(400, 64, 400):.6f}"
          f"   1/sqrt({w // 400}) = {1 / math.sqrt(w / 400):.6f}")

# %% [markdown]
# *Answer.* The peak is `1 / sqrt(d_model * warmup)`. Doubling the warmup divides the peak by the square root of 2.
#
# **3.** In section 9, what would the first update be without bias correction, for the paper's `BETA2` and for
# PyTorch's default 0.999? Predict which is larger than the learning rate. The next cell works the answer.

# %%
g = 0.5
for b2 in (0.98, 0.999):
    m_raw, v_raw = (1 - 0.9) * g, (1 - b2) * g * g
    print(f"beta2 = {b2}: uncorrected first update / lr = {m_raw / math.sqrt(v_raw):.6f}"
          f"   = (1 - beta1) / sqrt(1 - beta2) = {0.1 / math.sqrt(1 - b2):.6f}")

# %% [markdown]
# *Answer.* Without correction the first step is `(1 - beta1) / sqrt(1 - beta2)` times the learning rate: too small
# for one setting and too large for the other. These ratios neglect epsilon. With correction the magnitude is
# `LR * abs(g) / (abs(g) + eps)`, approximately the learning rate for this gradient.
#
# **4.** Replace the last target of the tiny batch with padding (token 0). Predict: does the loss become the mean of
# two positions or of three? The next cell works the answer.

# %%
pad = part6.ablation_padding()
per = pad["per_position_padded"]
print("per-position losses:", [round(v, 6) for v in per])
print(f"label_smoothed_loss       = {pad['padded']:.6f}")
print(f"mean of the first two     = {(per[0] + per[1]) / 2:.6f}")
print(f"mean of all three (wrong) = {pad['mean_including_pad']:.6f}")

# %% [markdown]
# *Answer.* The function computes a loss for the padding position and then drops it: the result is the mean of the
# two real positions.
