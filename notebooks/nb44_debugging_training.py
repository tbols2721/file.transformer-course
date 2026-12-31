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
# # Notebook 44: Debugging training runs, one bug at a time
#
# Companion to [Chapter 44: Debugging training runs](../tutorial/44_debugging_training_runs.md).
# Every model, batch, training loop and measurement comes from the chapter's own files, `code/debug/bug_gallery.py`
# and `code/debug/diagnostics.py`; this notebook imports them and copies nothing. Each section follows the chapter's
# four moves for one bug: **reproduce** it on a small model in about a second, **plot the symptom**, run the
# **diagnostic** that reveals the cause, apply the **fix**, and plot the curve again.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the three learning rates of the "too high / too low / fixed" comparison
# - whether the target is the next token or (the bug) the current token
# - how many positions the masked loss supervises
# - whether gradients are cleared between steps
# - the broken and the repaired learning-rate schedule
# - the warmup length and peak rate on the post-LayerNorm variant
# - the weight-decay strength and learning rate of the decay demonstration
# - the clipping threshold and the vector being clipped
#
# **Run time:** about 20 seconds on a 4-thread laptop CPU. Everything runs on the CPU on purpose: the chapter's
# gallery is "CPU-compatible as well", and a bug you can reproduce in one second on a laptop is a bug you can study.
# Because the chapter's printed numbers were recorded on the DGX Spark, small differences in the later digits are
# expected here (different processor, different rounding order); every section prints the chapter's recorded lines
# next to this machine's so you can compare.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result.

# %% [markdown]
# ## 0. Set up
#
# This cell imports PyTorch and matplotlib, then imports the chapter's gallery as the module `bg`. Three details:
#
# - `sys.path.insert(0, "../code/debug")` tells Python where to find `bug_gallery.py`. The gallery itself then finds
#   the Chapter 19 lab model (`code/lab_gpt/my_gpt.py`) that it trains.
# - The gallery normally writes receipts under `runs/44`. We point its two output variables at a temporary folder,
#   which is what its own `--out` option does, so this notebook writes nothing into the repository.
# - `lesson_block(marker)` finds, in the chapter's text, the recorded output block that contains `marker` and
#   returns it, so recorded numbers are read from the chapter and never retyped here.
#
# **Say it aloud:** "`bg` is the chapter's gallery, loaded as a module; nothing in it runs until I call it."

# %%
import contextlib
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "../code/debug")
sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import bug_gallery as bg
from diagnostics import Diagnostics, grad_norm, masked_loss, require_finite, tensor_stats
from nbhelpers import CODE

# %matplotlib inline
T_START = time.time()
torch.set_num_threads(4)
ROOT = CODE.parent
LESSON = (ROOT / "tutorial" / "44_debugging_training_runs.md").read_text()
SCRATCH = Path(tempfile.mkdtemp(prefix="nb44_"))
bg.OUT = bg.FIG = SCRATCH                  # receipts go to the temporary folder, not to runs/44
DEVICE = "cpu"


def lesson_block(marker):
    """Return the chapter's recorded ```text block that contains `marker`."""
    at = LESSON.index(marker)
    start = LESSON.rfind("```text\n", 0, at) + len("```text\n")
    return LESSON[start:LESSON.index("```", at)].rstrip()


def show_lesson(marker):
    print("--- recorded in the chapter (DGX Spark):")
    for line in lesson_block(marker).splitlines():
        print("  | " + line)


def lesson_value(marker, key):
    """One number from a recorded line, e.g. lesson_value('fixed: first=', 'final')."""
    line = next(l for l in lesson_block(marker).splitlines() if l.startswith(marker.split("=")[0].rsplit(" ", 1)[0]))
    return float(re.search(rf"{key}=([-0-9.e]+)", line).group(1))


def summary(name, run):
    """The same one-line summary the gallery prints: first, final and largest loss, largest gradient norm."""
    print(f"{name:>24s}: first={run['loss'][0]:.4f} final={run['loss'][-1]:.4f} "
          f"max={max(run['loss']):.4f} max_grad={max(run['norm']):.4f}")


def plot_runs(runs, title, key="loss", ax=None, logy=False, ylabel="cross-entropy (nats)"):
    ax = ax or plt.subplots(figsize=(6, 3.2))[1]
    for name, run in runs.items():
        ax.plot(run[key], label=name)
    if logy:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="optimizer update (zero-based)", ylabel=ylabel)
    ax.legend()
    return ax


print("torch", torch.__version__, "| device:", DEVICE, "| CUDA available:", torch.cuda.is_available())
print("gallery cases available:", ", ".join(bg.BUGS))
print("receipts will go to:", bg.output_root())

# %% [markdown]
# **What to notice.** The gallery exposes each bug as a function named in that list (the chapter runs them as
# `bug_gallery.py --bug NAME`). We will call some of them directly and, where we want a curve, call the gallery's
# training loop `bg.trace(...)` ourselves.

# %% [markdown]
# ## 1. The fixture: one model, one batch, and what the loss should be before training
#
# A **fixture** is the fixed starting state every experiment shares. `bg.build()` builds the Chapter 19 GPT with a
# fixed seed. `bg.batch()` returns `x` and `y`: random token ids, where `y` is `x` moved one position to the left
# (the **next-token target**). `bg.loss_fn` is the mean cross-entropy over all positions.
#
# Before any training, a model that knows nothing should spread its probability evenly over the `V` possible
# tokens. The cross-entropy of that uniform guess is `ln V`. Comparing the first loss with `ln V` is the cheapest
# check there is (chapter §44.6).
#
# **Say it aloud:** "`y` is `x` shifted by one: at position t the model reads `x[t]` and must predict `y[t]`, which
# is `x[t+1]`."
#
# **Predict first:** with `V = 90`, what is `ln V` to two decimals? Will the untrained model's loss be exactly that?

# %%
model = bg.build(DEVICE)
x, y = bg.batch(DEVICE)
V = model.cfg.vocab_size
print("parameters:", model.num_params(), "| layers:", model.cfg.n_layers, "| d_model:", model.cfg.d_model, "| V:", V)
print("x shape", tuple(x.shape), "(batch B, positions T)   y shape", tuple(y.shape))
print("x[0, :6] =", x[0, :6].tolist())
print("y[0, :6] =", y[0, :6].tolist())
print("y is x shifted left by one:", bool(torch.equal(y[:, :-1], x[:, 1:])))

with torch.no_grad():
    logits = model(x)                                   # (B, T, V): one score per token id at each position
    first_loss = float(bg.loss_fn(model, x, y))
print("\nlogits shape:", tuple(logits.shape))
print(f"ln V = ln {V} = {math.log(V):.6f}")
print(f"untrained loss  = {first_loss:.6f}   (difference from ln V: {first_loss - math.log(V):+.6f})")
print()
show_lesson("uniform_ln_vocab")

# %% [markdown]
# **What to notice.** Read the two printed rows column by column: each number in `y` is the number one place to the
# right in `x`. The untrained loss is close to `ln V` but not equal, because the untrained logits are small, not
# exactly zero. The chapter's recorded `uniform_ln_vocab` and `initial_random_target_loss` are the same two numbers.
# If your first loss is far from `ln V`, stop and look at the data and the loss before touching anything else.

# %% [markdown]
# ## 2. The diagnostic toolkit: measure the whole update, not only the loss
#
# One training step is: clear gradients, forward, loss, backward, optimizer step. The chapter's point is that the
# loss is one observation in the middle of that path. This cell runs one step by hand and takes three more
# measurements:
#
# - the **gradient norm**: square every gradient entry, add them all up, take the square root (`grad_norm` in
#   `diagnostics.py`; we also compute it by hand);
# - the **update-to-weight ratio** per layer: the size of the change the optimizer made, divided by the size of the
#   weights before (`Diagnostics.before_step()` then `update_ratios()`);
# - **activation statistics** from forward hooks (`Diagnostics` registers a hook on every leaf module).
#
# **Say it aloud:** "The update ratio is: norm of (new weights minus old weights), divided by norm of old weights."
#
# **Predict first:** AdamW's first step moves each weight by about the learning rate. With `lr = 0.003`, about how
# big is the average absolute change of one weight?

# %%
LR = 0.003                                              # <- edit me
model = bg.build(DEVICE)
opt = bg.make_optimizer(model, LR, 0.0)                 # the lab's AdamW with parameter groups; weight decay 0
x, y = bg.batch(DEVICE)
watched = model.blocks[0].attn.wq.weight                # one weight matrix we will watch closely
before = watched.detach().clone()

with Diagnostics(model) as diag:
    opt.zero_grad(set_to_none=True)                     # 1. clear old gradients
    loss = bg.loss_fn(model, x, y)                      # 2. forward and loss
    require_finite("loss", loss)                        #    raise at once if the loss is NaN or infinite
    loss.backward()                                     # 3. backward: fill p.grad for every parameter p
    by_hand = math.sqrt(sum(float(p.grad.square().sum()) for p in model.parameters() if p.grad is not None))
    diag.before_step()                                  #    remember every weight
    opt.step()                                          # 4. the optimizer changes the weights
    ratios = diag.update_ratios()                       #    how far did each layer move, relative to its size?

print(f"loss = {float(loss.detach()):.4f}")
print(f"gradient norm: by hand {by_hand:.6f} | diagnostics.grad_norm {grad_norm(model):.6f}")
delta = watched.detach() - before
print(f"watched matrix {tuple(watched.shape)}: mean |change| = {float(delta.abs().mean()):.6f}  (learning rate {LR})")
print(f"  its update/weight ratio by hand: {float(delta.norm() / before.norm()):.4f} | "
      f"from Diagnostics: {ratios['blocks.0.attn.wq']:.4f}")
print("layers measured:", len(ratios), "| smallest ratio", f"{min(ratios.values()):.4f}", "| largest", f"{max(ratios.values()):.4f}")
print("forward hooks recorded:", len(diag.forward), "modules, for example head ->",
      {k: (round(v, 4) if isinstance(v, float) else v) for k, v in diag.forward["head"].items()})

print("\n--- the gallery's own toolkit case, bg.toolkit:")
_ = bg.toolkit(DEVICE)

# %% [markdown]
# **What to notice.** The by-hand gradient norm and `grad_norm` agree. The average change of one weight is close to
# the learning rate: on its first step Adam divides each gradient entry by its own size, so every entry moves about
# `lr`, whatever the gradient's magnitude. That is why the update ratio, not the gradient norm, tells you how
# violently the weights are being changed. The gallery's dashboard line prints the same loss and `|g|`, then per
# layer the activation mean/std/max, whether everything is finite, and the update ratio. The last line is
# `torch.autograd.detect_anomaly()` naming the operation that first produced a NaN during backward (a `0/0`).

# %% [markdown]
# ## 3. Bug (a): learning rate too high, and too low
#
# **Reproduce.** `bg.trace(device, lr=...)` builds the fixture model, trains it for 60 updates on the one fixed
# batch, and returns the loss, gradient norm and learning rate at every update. We run it three times; only the
# learning rate differs.
#
# **Say it aloud:** "Same model, same batch, same seed; one variable changed. Whatever differs in the curves is
# caused by the learning rate."
#
# **Predict first:** which run's loss will rise *above* its starting value at some point? Which will barely move?

# %%
RATES = {"high": 0.1, "low": 1e-7, "fixed": 0.003}      # <- edit me
lr_runs = {}
for name, rate in RATES.items():
    lr_runs[name], lr_model, _ = bg.trace(DEVICE, lr=rate)
    summary(name, lr_runs[name])
fixed_model = lr_model                                  # the model trained by the last ("fixed") run, reused later

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
plot_runs(lr_runs, "(a) loss, three learning rates", ax=axes[0], logy=True)
axes[0].axhline(math.log(V), color="gray", linestyle=":", label="ln V")
plot_runs(lr_runs, "(a) gradient norm", key="norm", ax=axes[1], logy=True, ylabel="gradient norm")
plt.tight_layout()
plt.show()
print()
show_lesson("high: first=")

# %% [markdown]
# **What to notice.** All three rows start from the same loss (the fixture is doing its job). The **symptom** of
# the high rate is a spike above the starting loss and a much larger gradient norm; the symptom of the low rate is a
# flat line. The next cell runs the diagnostic that separates "too high" from "too low" from "fine".

# %% [markdown]
# **Diagnostic.** For each run we compute four facts from the recorded curves: did the loss ever exceed its start
# (instability)? how far did it fall in total? how large did the gradient norm get? And, from one fresh step with
# `Diagnostics`, how large is the update relative to the weights at that learning rate?
#
# **Say it aloud:** "A spike above the start with a huge update ratio means too high; no movement with a tiny update
# ratio means too low."
#
# **Predict first:** the update ratio at `lr = 0.1` compared with `lr = 0.003`: about how many times larger?

# %%
def first_step_ratio(rate):
    """Median update/weight ratio over layers for the first optimizer step at this learning rate."""
    m = bg.build(DEVICE)
    o = bg.make_optimizer(m, rate, 0.0)
    xb, yb = bg.batch(DEVICE)
    with Diagnostics(m) as d:
        bg.loss_fn(m, xb, yb).backward()
        d.before_step()
        o.step()
        r = sorted(d.update_ratios().values())
    return r[len(r) // 2]


print(f"{'run':>6s} {'lr':>8s} {'spiked above start':>19s} {'total drop':>11s} {'max |g|':>9s} {'median update/weight':>21s}")
for name, rate in RATES.items():
    run = lr_runs[name]
    print(f"{name:>6s} {rate:8.0e} {str(max(run['loss']) > run['loss'][0] + 1e-6):>19s} "
          f"{run['loss'][0] - run['loss'][-1]:11.4f} {max(run['norm']):9.2f} {first_step_ratio(rate):21.6f}")
print("\nsame starting loss as the chapter recorded:",
      abs(lr_runs["fixed"]["loss"][0] - lesson_value("fixed: first=", "first")) < 5e-5)
print("chapter's recorded final loss for 'fixed':", lesson_value("fixed: first=", "final"),
      "| this machine:", round(lr_runs["fixed"]["loss"][-1], 4))

# %% [markdown]
# **What to notice.** The table is the diagnosis. The high rate moves a typical layer by more than its own size in
# a single step, and the loss spikes; the low rate moves the weights by a vanishing fraction, and the loss
# does not fall; the middle rate is the **fix**, and its curve (the one labelled `fixed` above) is the after-curve. The
# starting loss matches the chapter exactly; the final loss of a 60-step run differs in later digits between
# machines, because rounding differences are amplified step after step. The conclusions in the chapter are about
# the ordering of the three runs, which is the same here.

# %% [markdown]
# ## 4. Bug (e), part 1: the target is not shifted
#
# **Reproduce.** `bg.trace(..., target_self=True)` replaces the target `y` with `x` itself: the model is asked to
# predict the token it is currently reading. The loss curve of this broken run looks excellent.
#
# **Say it aloud:** "A falling loss says the model is solving *a* task. It does not say which task."
#
# **Predict first:** will the broken run's loss end lower or higher than the correct run's? And its *starting* loss,
# compared with `ln V`?

# %%
TARGET_SELF = True                                      # <- edit me: False removes the bug
bug_run, bug_model, _ = bg.trace(DEVICE, target_self=TARGET_SELF)
mask_runs = {"self_target (bug)": bug_run, "fixed_shift": lr_runs["fixed"]}
for name, run in mask_runs.items():
    summary(name, run)
ax = plot_runs(mask_runs, "(e) the broken run has the prettier curve", logy=True)
ax.axhline(math.log(V), color="gray", linestyle=":")
plt.show()
show_lesson("self_target: first=")

# %% [markdown]
# **What to notice.** The buggy run starts well below `ln V` (the dotted line) and falls faster and further than the
# correct one. Nothing in the curve says "broken". A first loss far *below* `ln V` on random tokens is itself a
# clue: nobody can predict random next tokens better than chance, so the task being scored must be a different one.

# %% [markdown]
# **Diagnostic and fix.** Two checks expose it. (1) Look at the data: print the start of `x` and of the target and
# test the shift directly. (2) Score both trained models on the task we actually care about, the true next token.
# The fix is to pass the shifted target, which is the `fixed_shift` run above.
#
# **Say it aloud:** "The target at position t must equal the input at position t plus one."
#
# **Predict first:** what loss will the copy-trained model get on true next-token prediction: near 0, near `ln V`,
# or worse than `ln V`?

# %%
def is_shifted(inputs, targets):
    """True when every target is the following input token."""
    return bool(torch.equal(targets[:, :-1], inputs[:, 1:]))


x, y = bg.batch(DEVICE)
buggy_target = x if TARGET_SELF else y
print("x[0, :5]            =", x[0, :5].tolist())
print("buggy target[0, :5] =", buggy_target[0, :5].tolist(), "-> shifted by one?", is_shifted(x, buggy_target))
print("fixed target[0, :5] =", y[0, :5].tolist(), "-> shifted by one?", is_shifted(x, y))
with torch.no_grad():
    for name, m in (("copy-trained (bug)", bug_model), ("next-token-trained (fix)", fixed_model)):
        print(f"{name:>26s}: loss on the true next-token task = {float(bg.loss_fn(m, x, y)):8.4f}"
              f" | loss on the copy task = {float(bg.loss_fn(m, x, x)):8.4f}")
print(f"{'':>26s}  (ln V = {math.log(V):.4f})")

# %% [markdown]
# **What to notice.** The shift test fails for the buggy target and passes for the fixed one. The copy-trained model
# is worse than chance on the real task: it confidently predicts the current token where the next one is wanted. The
# attention mask was never wrong; the task was. Printing five input ids next to five target ids would have caught
# this before the first step.

# %% [markdown]
# ## 5. Bug (e), part 2: a masked loss divided by the wrong count
#
# Often only some positions are supervised (padding is ignored; in fine-tuning only the answer counts). `keep` is a
# true/false tensor marking the supervised positions. The bug multiplies the per-token losses by `keep` and then
# takes the mean over **all** positions. The fix, `masked_loss` in `diagnostics.py`, selects the supervised losses
# first and averages only those.
#
# **Say it aloud:** "A mean is a sum divided by a count. The count must be the number of supervised tokens, not the
# number of positions."
#
# **Predict first:** if 4 of every 32 positions are supervised, the wrong mean is the right mean divided by what?

# %%
LAST_K = 4                                              # <- edit me: supervise the last K positions of each row
x, y = bg.batch(DEVICE)
with torch.no_grad():
    logits = fixed_model(x)
    keep = torch.zeros_like(y, dtype=torch.bool)
    keep[:, -LAST_K:] = True
    per_token = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)   # (B, T)
    wrong = (per_token * keep).mean()                   # divides by every position
    right = masked_loss(logits, y, keep)                # divides by supervised positions only
print("per-token loss shape:", tuple(per_token.shape))
print("supervised positions:", int(keep.sum()), "of", keep.numel())
print(f"sum of supervised losses = {float(per_token[keep].sum()):.6f}")
print(f"wrong: sum / {keep.numel()} = {float(wrong):.6f}")
print(f"right: sum / {int(keep.sum())} = {float(right):.6f}")
print(f"right / wrong = {float(right / wrong):.4f}   and   total / supervised = {keep.numel() / int(keep.sum()):.4f}")
try:
    masked_loss(logits, y, torch.zeros_like(keep))
except ValueError as exc:
    print("a batch with no supervised token ->", type(exc).__name__ + ":", exc)

# %% [markdown]
# **What to notice.** The wrong mean is too small by exactly the factor total/supervised (the last printed line). A
# loss that is too small by that factor also makes the gradient too small by that factor, which then looks like a
# learning-rate problem. The helper refuses a batch with no supervised token instead of returning a misleading zero. (The chapter's
# recorded `mask_wrong_denominator` line, printed in section 4, shows the same counts and the same factor; its two
# loss values differ from ours because they come from the model as trained on the Spark.)

# %% [markdown]
# ## 6. Bug (h): forgetting `zero_grad`
#
# **Reproduce the mechanism.** PyTorch's `backward()` **adds** into each parameter's `.grad`; it does not replace
# what is there. `bg.zero_grad` leaves the weights untouched, calls backward twice on the same batch, then clears
# and calls it once more.
#
# **Say it aloud:** "Backward accumulates. Two backward calls without a clear give twice the gradient."
#
# **Predict first:** the ratio `accumulated_norm / first_norm` for two identical backward calls.

# %%
_ = bg.zero_grad(DEVICE)
print()
show_lesson("first_norm=")

# %% [markdown]
# **What to notice.** The norm exactly doubles, and clearing restores it. Same numbers as the chapter. Now the
# symptom in a training curve.

# %% [markdown]
# **Symptom, diagnostic, fix.** `bg.trace(..., zero=False)` trains without ever clearing, so at update `t` the
# optimizer is handed the sum of all gradients since the start. The diagnostic is the gradient norm itself: compare
# it with the clean run's.
#
# **Say it aloud:** "The gradient the optimizer sees is no longer the gradient of this step's loss."
#
# **Predict first:** will the gradient norm of the no-clear run stay near the clean run's, or grow away from it?

# %%
ZERO = False                                            # <- edit me: True is the fix
zero_runs = {"missing zero_grad (bug)": bg.trace(DEVICE, zero=ZERO)[0], "fixed": lr_runs["fixed"]}
for name, run in zero_runs.items():
    summary(name, run)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
plot_runs(zero_runs, "(h) loss", ax=axes[0], logy=True)
plot_runs(zero_runs, "(h) gradient norm handed to the optimizer", key="norm", ax=axes[1], logy=True, ylabel="gradient norm")
plt.tight_layout()
plt.show()
bug, ok = zero_runs["missing zero_grad (bug)"], zero_runs["fixed"]
print("gradient norm at update 0 :", round(bug["norm"][0], 4), "vs", round(ok["norm"][0], 4), "(identical: nothing accumulated yet)")
print("gradient norm at update 1 :", round(bug["norm"][1], 4), "vs", round(ok["norm"][1], 4))
print("largest gradient norm     :", round(max(bug["norm"]), 2), "vs", round(max(ok["norm"]), 2))
print("final loss                :", round(bug["loss"][-1], 4), "vs", round(ok["loss"][-1], 4))

# %% [markdown]
# **What to notice.** The two runs agree at update 0 and separate from update 1 on. In the broken run the norm
# handed to the optimizer keeps growing, because the buffer holds the sum of every gradient since the start, most of
# them computed for weights that no longer exist. The loss wanders near its starting value instead of falling.
# Nothing crashes and nothing is NaN, which is why this bug survives in real code. The check that catches it is the
# one above: look at `.grad` (or its norm) at the start of an update, where it should be empty.

# %% [markdown]
# ## 7. Bug (l): a schedule that reaches zero early
#
# A **schedule** is a function from the update number to the learning rate. The broken one decays linearly to zero
# over 8 updates, a horizon that was meant to be the warmup length, and stays at zero. The repaired one is Chapter
# 19's `lr_at`: warm up for 8 updates, then decay over the full 60 to a small nonzero floor.
#
# **Say it aloud:** "With learning rate zero, backward still computes gradients, but the step multiplies them by
# nothing."
#
# **Predict first:** after which update does the broken run's loss stop changing?

# %%
PEAK, WRONG_HORIZON, STEPS = 0.003, 8, 60               # <- edit me
bad_schedule = lambda s: PEAK * max(0.0, 1 - s / WRONG_HORIZON)
good_schedule = lambda s: bg.lr_at(s, PEAK, PEAK / 10, 8, STEPS)
sched_runs = {"early_zero (bug)": bg.trace(DEVICE, steps=STEPS, schedule=bad_schedule)[0],
              "fixed": bg.trace(DEVICE, steps=STEPS, schedule=good_schedule)[0]}
for name, run in sched_runs.items():
    summary(name, run)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
plot_runs(sched_runs, "(l) learning rate actually used", key="lr", ax=axes[0], ylabel="learning rate")
plot_runs(sched_runs, "(l) loss", ax=axes[1], logy=True)
plt.tight_layout()
plt.show()
show_lesson("early_zero: first=")

# %% [markdown]
# **Diagnostic.** Log the learning rate the optimizer actually used (not the one you intended) and look at it next
# to the loss. Then confirm the mechanism: once the rate is zero, the loss must stop changing while the gradient
# norm stays well above zero.
#
# **Predict first:** is the gradient norm zero while the loss is frozen?

# %%
bug = sched_runs["early_zero (bug)"]
for s in (0, WRONG_HORIZON, 30, STEPS - 1):
    print(f"update {s:2d}: lr bug = {bug['lr'][s]:.6f}   lr fixed = {sched_runs['fixed']['lr'][s]:.6f}")
first_zero = next(s for s, r in enumerate(bug["lr"]) if r == 0.0)
frozen = bug["loss"][first_zero + 1:]
print("\nfirst update with lr = 0:", first_zero)
print(f"loss after that: min {min(frozen):.6f}, max {max(frozen):.6f} -> spread {max(frozen) - min(frozen):.2e}")
print(f"gradient norm while frozen: {min(bug['norm'][first_zero + 1:]):.4f} (not zero: gradients exist, steps do not)")
print("fixed run kept improving after that update:",
      sched_runs["fixed"]["loss"][-1] < sched_runs["fixed"]["loss"][first_zero + 1])

# %% [markdown]
# **What to notice.** The loss is frozen from the first zero-rate update on, with a perfectly healthy gradient
# norm. A flat loss with nonzero gradients and a zero learning rate is not a "plateau"; it is a schedule bug. The
# fix keeps a nonzero rate over the whole planned horizon, and its curve keeps falling. The printed rates at the
# four updates match the chapter's recorded line.

# %% [markdown]
# ## 8. Bug (b): no warmup on a post-LayerNorm model
#
# `post=True` makes the gallery swap each block's normalization to **post-LN** (normalize after adding the residual
# branch), which is more sensitive to large early steps. `warmup=W` ramps the rate linearly from near zero to its
# peak over the first `W` updates. Three runs: an aggressive rate with no warmup, the same peak with warmup, and
# warmup with a lower peak.
#
# **Say it aloud:** "Warmup controls how fast we reach the peak rate; it does not make a too-high peak safe."
#
# **Predict first:** is adding warmup alone enough to rescue the run at the aggressive peak?

# %%
WARMUP_CASES = {"no_warmup": (0.01, 0), "warmup_only": (0.01, 40), "fixed": (0.005, 40)}   # <- edit me: (peak lr, warmup)
warm_runs = {}
for name, (rate, warm) in WARMUP_CASES.items():
    warm_runs[name] = bg.trace(DEVICE, lr=rate, steps=100, warmup=warm, post=True)[0]
    summary(name, warm_runs[name])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
plot_runs(warm_runs, "(b) learning rate", key="lr", ax=axes[0], ylabel="learning rate")
plot_runs(warm_runs, "(b) loss, post-LN model", ax=axes[1], logy=True)
plt.tight_layout()
plt.show()
for name, run in warm_runs.items():
    low = min(range(len(run["loss"])), key=run["loss"].__getitem__)
    print(f"{name:>12s}: lowest loss {run['loss'][low]:.4f} at update {low:2d} (lr then {run['lr'][low]:.5f}, peak {max(run['lr']):.5f}); "
          f"final {run['loss'][-1]:.4f}; ended below half its starting loss? {run['loss'][-1] < run['loss'][0] / 2}")
show_lesson("no_warmup: first=")

# %% [markdown]
# **What to notice.** The diagnostic is the pair of plots read together: learning rate on the left, loss on the
# right. Both runs at the aggressive peak learn for a while and then lose it again, ending back near the starting
# loss. Warmup alone only postponed that: its lowest loss came later, at a moment when its rate was still below the
# peak (compare the two rates on its printed line). Only the run that both warms up and uses a lower peak keeps what
# it learned. The final true/false column agrees with the chapter's recorded ordering (two runs end near 4, the
# fixed one near 0); the exact numbers, and how high each unstable run climbs on the way, differ between machines,
# because an unstable run amplifies rounding differences.

# %% [markdown]
# ## 9. Bug (f): validation data that the model has already seen
#
# **Reproduce.** `fixed_model` was trained on the fixed batch. If we call that same batch "validation", the score
# is wonderful. A fresh batch (a different seed) is the honest control.
#
# **Diagnostic.** Do not argue from the scores; count the overlap in example identities. Here an example's identity
# is its row of token ids.
#
# **Say it aloud:** "Leakage is established by showing shared examples, not by a suspiciously good number."
#
# **Predict first:** on random tokens, what loss should an honest validation give: below, at, or above `ln V`?

# %%
train_x, train_y = bg.batch(DEVICE)                     # the batch the model was trained on (seed 10)
fresh_x, fresh_y = bg.batch(DEVICE, seed=99)            # <- edit me: any other seed is unseen data
with torch.no_grad():
    leaked = float(bg.loss_fn(fixed_model, train_x, train_y))
    honest = float(bg.loss_fn(fixed_model, fresh_x, fresh_y))
train_ids = {tuple(row) for row in train_x.tolist()}
print("rows shared between training and the leaked 'validation' set:", len(train_ids & {tuple(r) for r in train_x.tolist()}), "of", len(train_ids))
print("rows shared between training and the fresh validation set   :", len(train_ids & {tuple(r) for r in fresh_x.tolist()}), "of", len(train_ids))
print(f"leaked validation loss = {leaked:.4f} | honest validation loss = {honest:.4f} | ln V = {math.log(V):.4f}")

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(["leaked 'val' (bug)", "disjoint val (fix)"], [leaked, honest], color=["tab:red", "tab:green"])
ax.axhline(math.log(V), color="gray", linestyle=":", label="ln V")
ax.set_ylabel("cross-entropy (nats)")
ax.set_title("(f) the same model, two 'validation' sets")
ax.legend()
plt.show()
print("--- the gallery's own case, bg.leakage:")
_ = bg.leakage(DEVICE)
show_lesson("fresh_train_loss=")

# %% [markdown]
# **What to notice.** Every "validation" row was a training row in the leaked split and none in the disjoint one.
# The honest loss is *above* `ln V`: a model that memorized one random batch is confidently wrong on new random
# tokens. The repaired number is worse, and it is the true one.

# %% [markdown]
# ## 10. Bug (g): forgetting `eval()` or `train()`
#
# **Dropout** randomly zeroes activations in training mode and does nothing in evaluation mode. The lab model has no
# dropout, so the gallery attaches one (`dropout=True`). `model.train()` / `model.eval()` set the mode;
# `torch.no_grad()` is a separate switch that stops autograd from recording. Neither implies the other.
#
# **Say it aloud:** "`eval()` changes how layers behave; `no_grad()` changes whether gradients are recorded."
#
# **Predict first:** inside `torch.no_grad()` but still in training mode, will two forward passes on the same input
# be equal?

# %%
m = bg.build(DEVICE, dropout=True)
x, _ = bg.batch(DEVICE)
m.train()
with torch.no_grad():                                   # the bug: no_grad, but eval() was forgotten
    a, b = m(x), m(x)
print(f"train mode, no_grad : dropout active = {m.embed[1].training}; largest difference between two passes = {float((a - b).abs().max()):.4f}")
m.eval()
c, d = m(x), m(x)
print(f"eval mode, grad on  : dropout active = {m.embed[1].training}; largest difference = {float((c - d).detach().abs().max()):.4f}; "
      f"output requires grad = {c.requires_grad}")


@contextlib.contextmanager
def evaluating(model):
    """The fix as a habit: switch to eval mode, and afterwards restore whatever mode the model was in."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield model
    finally:
        model.train(was_training)


m.train()
with evaluating(m):
    e, f = m(x), m(x)
    inside = m.embed[1].training
print(f"with evaluating(m)  : dropout active inside = {inside}; passes equal = {bool(torch.equal(e, f))}; "
      f"mode restored afterwards (training) = {m.training}")
print("\n--- the gallery's own case, bg.modes:")
_ = bg.modes(DEVICE)
show_lesson("forgot_eval_equal")

# %% [markdown]
# **What to notice.** In training mode the two passes differ even under `no_grad()`: validation with a forgotten
# `eval()` is noisy and pessimistic. In eval mode they agree, and the output still requires grad, because eval mode
# does not turn autograd off. The context manager does both and puts the mode back, which prevents the opposite bug
# (training the rest of the run with dropout silently off).

# %% [markdown]
# ## 11. Bug (i): an exploding gradient, and what clipping does
#
# **Gradient clipping** rescales the whole gradient when its norm exceeds a threshold `c`:
# `g' = g * min(1, c / ||g||)`. The direction is kept; only the length is capped. First the chapter's worked
# example by hand, then PyTorch's `clip_grad_norm_`, then the gallery's injected explosion (the loss multiplied by
# 10000 before backward).
#
# **Say it aloud:** "If the norm is above c, multiply every entry by c over the norm. Otherwise leave it alone."
#
# **Predict first:** clip the vector (6, 8) to norm 1. What are the two entries afterwards?

# %%
G, C = [6.0, 8.0], 1.0                                  # <- edit me
g = torch.tensor(G)
norm = float(g.norm())
factor = min(1.0, C / norm)
print(f"g = {G}: norm = sqrt({' + '.join(f'{v:g}^2' for v in G)}) = {norm:g}")
print(f"factor = min(1, {C:g} / {norm:g}) = {factor:g}")
print(f"clipped = {[round(v * factor, 6) for v in G]}  (norm {float((g * factor).norm()):.6f}); "
      f"ratio of entries before {G[0] / G[1]:.4f}, after {(G[0] * factor) / (G[1] * factor):.4f}")
p = torch.nn.Parameter(torch.zeros(len(G)))
p.grad = g.clone()
returned = float(torch.nn.utils.clip_grad_norm_([p], C, error_if_nonfinite=True))
print(f"clip_grad_norm_ returned {returned:g} (the norm BEFORE clipping) and left p.grad = {[round(v, 6) for v in p.grad.tolist()]}")
print("\n--- the gallery's own case, bg.clipping:")
_ = bg.clipping(DEVICE)
show_lesson("injected_loss_multiplier")

# %% [markdown]
# **What to notice.** The function's return value is the norm *before* clipping: log it, because it is your record
# of how often and how hard clipping acted. After clipping the norm is the threshold and the ratio between entries
# is unchanged. In the gallery's case the pre-clip norm is the clean norm from section 6 times the injected
# multiplier. Clipping is a safeguard against one enormous finite step; it does not repair the cause of a large
# gradient, and it cannot repair a NaN (`error_if_nonfinite=True` makes that an error instead of a silent no-op).

# %% [markdown]
# ## 12. Bug (m): weight decay applied to norms and embeddings
#
# AdamW's **weight decay** multiplies each decayed weight by `(1 - lr * weight_decay)` at every step, separately
# from the gradient. Normalization gains (which start at 1) and embeddings should usually be left out of it. The
# bug is the one-line `torch.optim.AdamW(model.parameters(), ...)`, which decays everything; the fix is the lab's
# `make_optimizer`, which builds parameter groups. To isolate decay, the gradients are set to exactly zero, so any
# change in a weight is caused by decay alone.
#
# **Say it aloud:** "With zero gradient, after t steps a decayed weight is its start times (1 minus lr times decay)
# to the power t."
#
# **Predict first:** with `lr = 0.01` and `weight_decay = 0.5`, what fraction of the final norm layer's gain is left
# after 20 steps?

# %%
DECAY_LR, WEIGHT_DECAY, DECAY_STEPS = 0.01, 0.5, 20     # <- edit me
decay_curves = {}
for name, wrong in (("all parameters (bug)", True), ("parameter groups (fix)", False)):
    m = bg.build(DEVICE)
    o = (torch.optim.AdamW(m.parameters(), lr=DECAY_LR, weight_decay=WEIGHT_DECAY) if wrong
         else bg.make_optimizer(m, DECAY_LR, WEIGHT_DECAY))
    start = m.norm.weight.detach().clone()
    ratio = [1.0]
    for _ in range(DECAY_STEPS):
        for prm in m.parameters():
            prm.grad = torch.zeros_like(prm)            # zero gradient: only decay can move a weight
        o.step()
        ratio.append(float(m.norm.weight.detach().norm() / start.norm()))
    decay_curves[name] = ratio
    print(f"{name:>24s}: final-norm gain after {DECAY_STEPS} steps = {ratio[-1]:.6f} of its start; "
          f"groups with decay / without: {sum(g['weight_decay'] > 0 for g in o.param_groups)} / "
          f"{sum(g['weight_decay'] == 0 for g in o.param_groups)}")
predicted = [(1 - DECAY_LR * WEIGHT_DECAY) ** t for t in range(DECAY_STEPS + 1)]
print(f"prediction (1 - {DECAY_LR} * {WEIGHT_DECAY})^{DECAY_STEPS} = {predicted[-1]:.6f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
for name, ratio in decay_curves.items():
    ax.plot(ratio, label=name)
ax.plot(predicted, "k:", label="(1 - lr*wd)^t")
ax.set(title="(m) the final norm layer's gain under zero gradient", xlabel="optimizer step", ylabel="norm / starting norm")
ax.legend()
plt.show()
print("--- the gallery's own case, bg.decay:")
_ = bg.decay(DEVICE)

# %% [markdown]
# **What to notice.** With the one-line optimizer the gain shrinks along the predicted curve even though its
# gradient is zero; with parameter groups it does not move. The **diagnostic** is to list the optimizer's parameter
# groups and their `weight_decay` values (the bug has a single group with decay; the fix has one with and one
# without), or to run exactly this zero-gradient test. The gallery prints the same ratio for the embedding.

# %% [markdown]
# ## 13. The protocol: overfit one batch on a tiny model
#
# The chapter's closing protocol (§44.6): freeze one batch, shrink the model, and check that the loss goes from
# about `ln V` to nearly zero. If a tiny model cannot memorize four rows, something between data and optimizer is
# broken, and a smaller experiment has fewer places for the bug to hide. `bg.build(tiny=True)` is the tiny fixture.
#
# **Say it aloud:** "If it cannot overfit one batch, do not train it on a million."
#
# **Predict first:** where does the tiny model's loss start, and roughly where does it end after 100 updates?

# %%
TINY_LR, TINY_STEPS = 0.01, 100                         # <- edit me
tiny = bg.build(DEVICE, tiny=True)
opt = bg.make_optimizer(tiny, TINY_LR, 0.0)
x, y = bg.batch(DEVICE)
tiny_losses = []
for _ in range(TINY_STEPS):
    opt.zero_grad(set_to_none=True)
    loss = bg.loss_fn(tiny, x, y)
    loss.backward()
    opt.step()
    tiny_losses.append(float(loss.detach()))
print(f"tiny model: {tiny.num_params()} parameters; first loss {tiny_losses[0]:.6f}; final loss {tiny_losses[-1]:.6f}; ln V = {math.log(V):.6f}")
ax = plot_runs({"tiny model": {"loss": tiny_losses}, "full fixture": lr_runs["fixed"]}, "overfit one batch", logy=True)
ax.axhline(math.log(V), color="gray", linestyle=":")
plt.show()
show_lesson("tiny_params=")

# %% [markdown]
# **What to notice.** The tiny model starts near `ln V` and drives the loss close to zero: data, model, loss and
# optimizer are connected correctly. Its parameter count and first loss match the chapter's recorded `tiny_params`
# line. Every bug above was found by the same routine: fix the state, change one thing, and measure something other
# than the loss.

# %% [markdown]
# ## Try it
#
# 1. **Find the edge.** Train at learning rates 0.003, 0.01, 0.03 and 0.1. At which rate does the loss first spike
#    above its starting value?
# 2. **Accumulate three times.** Call backward three times on the same batch without clearing. Predict the gradient
#    norm ratio, then measure it.
# 3. **Clip another vector.** Clip (3, 4) to norm 2.5 by hand, then with `clip_grad_norm_`.
# 4. **Another mask.** Supervise the last 8 positions instead of the last 4. Predict `right / wrong`.
# 5. **A less wrong schedule.** Let the broken schedule reach zero after 20 updates instead of 8. Does the run still
#    freeze? Where does it end compared with the 8-update version?
#
# The answers follow; each one runs.

# %% [markdown]
# **Answer 1.** Scan the rates and apply the section 3 test (`max loss > first loss`).

# %%
for rate in (0.003, 0.01, 0.03, 0.1):
    run = lr_runs["fixed"] if rate == 0.003 else bg.trace(DEVICE, lr=rate)[0]
    print(f"lr={rate:<6g} max loss {max(run['loss']):7.4f}  spiked above start: {str(max(run['loss']) > run['loss'][0] + 1e-6):5s}  final {run['loss'][-1]:.4f}")

# %% [markdown]
# **Answer 2.** Backward adds, so `k` identical calls give `k` times the gradient and `k` times the norm.

# %%
K = 3
m = bg.build(DEVICE)
x, y = bg.batch(DEVICE)
norms = []
for _ in range(K):
    bg.loss_fn(m, x, y).backward()                      # no zero_grad in between
    norms.append(grad_norm(m))
print("norm after each backward:", [round(n, 6) for n in norms])
print("ratios to the first     :", [round(n / norms[0], 6) for n in norms])

# %% [markdown]
# **Answer 3.** The norm of (3, 4) is 5; the factor is 2.5 / 5; both entries are halved.

# %%
g = torch.tensor([3.0, 4.0])
factor = min(1.0, 2.5 / float(g.norm()))
print("norm", float(g.norm()), "| factor", factor, "| by hand", (g * factor).tolist())
p = torch.nn.Parameter(torch.zeros(2))
p.grad = g.clone()
print("clip_grad_norm_ returned", float(torch.nn.utils.clip_grad_norm_([p], 2.5)), "| p.grad =", [round(v, 6) for v in p.grad.tolist()])

# %% [markdown]
# **Answer 4.** The factor is total / supervised positions.

# %%
x, y = bg.batch(DEVICE)
with torch.no_grad():
    logits = fixed_model(x)
    keep = torch.zeros_like(y, dtype=torch.bool)
    keep[:, -8:] = True
    per_token = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    wrong, right = (per_token * keep).mean(), masked_loss(logits, y, keep)
print(f"supervised {int(keep.sum())} of {keep.numel()} -> predicted factor {keep.numel() / int(keep.sum()):g}; measured right / wrong = {float(right / wrong):.4f}")

# %% [markdown]
# **Answer 5.** It still freezes, only later: the loss stops changing once the rate reaches zero. More updates
# happened before that, so it ends lower than the 8-update version, and still above the repaired schedule.

# %%
late = bg.trace(DEVICE, steps=STEPS, schedule=lambda s: PEAK * max(0.0, 1 - s / 20))[0]
first_zero_late = next(s for s, r in enumerate(late["lr"]) if r == 0.0)
print("first update with lr = 0:", first_zero_late)
print(f"loss spread after it: {max(late['loss'][first_zero_late + 1:]) - min(late['loss'][first_zero_late + 1:]):.2e}")
print(f"final loss: zero after 8 = {sched_runs['early_zero (bug)']['loss'][-1]:.4f} | zero after 20 = {late['loss'][-1]:.4f} "
      f"| repaired = {sched_runs['fixed']['loss'][-1]:.4f}")

# %% [markdown]
# ## Clean up
#
# The gallery wrote one receipt (the anomaly traceback from section 2) into the temporary folder. List it, delete
# the folder, and print the total run time.

# %%
print("files the gallery wrote:", sorted(p.name for p in SCRATCH.iterdir()))
shutil.rmtree(SCRATCH)
print("temporary folder removed:", not SCRATCH.exists())
print(f"notebook run time: {time.time() - T_START:.1f} seconds")
