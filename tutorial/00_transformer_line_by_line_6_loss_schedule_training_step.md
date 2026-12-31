# The Transformer, line by line 6: the loss, the learning-rate schedule and one training step

> **Level:** 201. Assumes you can read a Python function and a tensor shape ([Chapter 4](04_coding_from_zero.md)). Every other idea is taught here from the start.
> **Goal:** Read aloud and explain every line of `noam_lr`, `make_optimizer_and_scheduler`, `label_smoothed_loss` and the whole training script, and reproduce one training step for one parameter with hand arithmetic.
> **Code:** [`code/transformer.py`](../code/transformer.py) lines 315–351, [`code/02_train_reverse_task.py`](../code/02_train_reverse_task.py) lines 1–118, companion [`code/transformer_lbl/part6.py`](../code/transformer_lbl/part6.py) and [tests](../code/transformer_lbl/test_part6.py) · notebook: [notebooks/nb00t_6_loss_schedule_training_step.ipynb](../notebooks/nb00t_6_loss_schedule_training_step.ipynb).
> **Time:** 6 to 8 hours in sittings of about one hour. Stop at any `##` heading.

This is Part 6 of the section "The Transformer, line by line". Parts 1 to 5 built the model: token ids go in, **logits** come out. A logit is one real number per vocabulary token; a larger logit means "the model prefers this token". This part teaches what happens next: how logits become one number called the **loss**, how the loss changes every parameter, and how large each change is.

The faster treatments of the same ground are [Chapter 10](10_training_and_inference.md) (§10.2 to §10.5, §10.10), [Chapter 9](09_build_it_yourself.md) (the training loop you type yourself), [Chapter 15](15_backprop_by_hand.md) and [Chapter 18](18_optimization_deep_dive.md) (optimizers in depth). Read them after this lesson if you want a second view. The sibling lessons are [Part 0, the map](00_transformer_line_by_line_0_map_and_how_to_read.md), [Part 5, the decoder and the full model](00_transformer_line_by_line_5_decoder_and_full_model.md), [Part 7, greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md), and [Part 8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [Part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) for the mathematics of the backward pass.

## How to read this lesson

**Listings.** A block of source code is always an exact quotation. The line numbers are in a comment before the block, and a test fails if the block differs from the file by one character.

**Python blocks.** Every other Python block is a complete program. Run it from the repository root. Its output is printed under it, and a test runs each block again and compares the output. You can type a block into a file, or run it by its name:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py list
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py snippet softmax-by-hand
```

`OMP_NUM_THREADS=4` limits PyTorch to four processor threads. `.venv/bin/python` is the Python interpreter of this project.

**Labels.** `[run here]` means the output was produced on the CPU of the laptop that holds this repository, with torch 2.15.0, on 2026-12-08. `[from docs]` means the statement comes from the official documentation page at the link, opened on that date.

**Shape letters.** A *shape* is the list of sizes of a tensor. This lesson uses these letters:

| Letter | Say | Meaning | Tiny model | Training script |
|---|---|---|---|---|
| `B` | "batch" | number of sequences processed together | 1 | 64 |
| `S` | "source length" | tokens in each source sequence, padding included | 4 | 10 |
| `T` | "target length" | tokens in each target sequence, padding included | 3 | 11 |
| `V` | "vocabulary size" | number of different tokens | 8 | 13 |
| `D` | "d model" | length of the vector that represents one token inside the model | 4 | 64 |

**The tiny model.** All lessons of the section share one small model, `common.tiny_model()`, and one batch, `common.tiny_batch()`. Token id 0 is `<pad>` (padding: a filler that makes sequences equally long), 1 is `<bos>` ("beginning of sequence"), 2 is `<eos>` ("end of sequence"), and 3 to 7 are ordinary tokens.

### 🧠 Think: the question behind this lesson

A model that is always right and fully certain gives probability 1 to the correct token. The ordinary loss is then 0. Vaswani et al. (2017) did not train with the ordinary loss. They trained against a softened target, an idea that [Szegedy and colleagues](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md) introduced in 2015 for image classifiers, and they wrote that it "hurts perplexity" but "improves accuracy and BLEU score" ([the paper](../paper/explainers/attention_is_all_you_need_1706.03762.md), §5.4). They also changed the learning rate at every step with a formula (§5.3, Eq. 3) instead of keeping it constant.

The question: **when the reverse-task script trains its model to 100 % correct answers, what value does the printed loss approach, and why can it not go lower?**

Two predictions, before you read on:

1. The script's vocabulary has 13 tokens and the smoothing value is 0.1. Is the lowest possible loss nearer 0.0, nearer 0.1 or nearer 0.6?
2. At the first training step, the gradient of one weight is about 0.004 and the gradient of another weight is 100 times larger. Which weight does Adam move further at that first step: the first, the second, or both the same distance?

Prediction: ____ (write it in your log before continuing)

---

## 6.1 Where we start: the logits of the tiny model

Part 5 ended with `Transformer.forward`, which returns logits of shape `(B, T, V)`. Say the shape aloud: "batch by target length by vocabulary size". For the tiny model that is `(1, 3, 8)`: one sequence, three target positions, eight scores at each position.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py logits
```

<!-- run:part6 logits -->
```text
src     = [[3, 5, 4, 0]]  shape (1, 4) (B, S)
tgt_in  = [[1, 6, 7]]     shape (1, 3) (B, T)
tgt_out = [[6, 7, 2]]     shape (1, 3) (B, T)
logits shape (1, 3, 8) (B, T, V)
logits[0, 0] = [ 0.671119   0.961955  -0.169044   0.867339  -0.739656   0.588272   0.774217   1.203879]
logits[0, 1] = [ 0.545836   1.100553   0.068348   1.201909  -0.699168   0.507102   1.236107   1.287124]
logits[0, 2] = [ 0.559943   1.075112   0.013341   1.027328  -0.776415   0.777711   1.216950   1.144542]
```

**What each name holds.**

- `src` is the source sequence: token ids 3, 5, 4 and one `<pad>`.
- `tgt_in` is the **decoder input**: `<bos>` followed by the first two target tokens. It is the target "shifted right" by one place.
- `tgt_out` is what the model must predict at each position: 6, then 7, then `<eos>`. It is the same sequence shifted left by one place.
- `logits[0, t]` holds eight scores. They are the model's opinion about `tgt_out[0, t]`, computed from `src` and from `tgt_in[0, 0..t]` only.

Read the two target rows as columns. At position 0 the decoder has seen `<bos>` and must predict 6. At position 1 it has seen `<bos>, 6` and must predict 7. At position 2 it has seen `<bos>, 6, 7` and must predict `<eos>`. Giving the decoder the *correct* earlier tokens, and not its own earlier guesses, is called **teacher forcing**.

**How to think.** An expert who sees a loss function asks four questions in this order. What are the scores, and what shape do they have? What is the correct answer at each position? How is one position scored? How are the positions combined into one number? Sections 6.2 to 6.5 answer them in that order.

## 6.2 From logits to probabilities: softmax

Logits are not probabilities. They can be negative, and they do not add up to 1. **Softmax** turns a list of logits $z_1,\dots,z_V$ into probabilities:

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{V} e^{z_j}}$$

Say it aloud: "p sub k equals e to the z sub k, divided by the sum over j of e to the z sub j". Here $e \approx 2.71828$ is Euler's number, and $e^{z}$ ("e to the z") is the exponential function. The exponential of any real number is positive, so every $p_k$ is positive. Each $p_k$ is one part of the total, so the $p_k$ add up to 1.

Do it by hand for position 0. The program prints every exponential, their sum and every division.

<!-- py:softmax-by-hand -->
```python
import math

z = [0.671119, 0.961955, -0.169044, 0.867339, -0.739656, 0.588272, 0.774217, 1.203879]
exps = [math.exp(v) for v in z]          # step 1: one exponential per logit
total = sum(exps)                         # step 2: add them
for k, (v, e) in enumerate(zip(z, exps)):
    print(f"token {k}: exp({v:9.6f}) = {e:.6f}   p = {e:.6f} / {total:.6f} = {e / total:.6f}")
print(f"sum of the exponentials = {total:.6f}")
print(f"sum of the probabilities = {sum(e / total for e in exps):.6f}")
```

**[run here]** Output:

<!-- out:softmax-by-hand -->
```text
token 0: exp( 0.671119) = 1.956425   p = 1.956425 / 15.578338 = 0.125586
token 1: exp( 0.961955) = 2.616807   p = 2.616807 / 15.578338 = 0.167977
token 2: exp(-0.169044) = 0.844472   p = 0.844472 / 15.578338 = 0.054208
token 3: exp( 0.867339) = 2.380568   p = 2.380568 / 15.578338 = 0.152813
token 4: exp(-0.739656) = 0.477278   p = 0.477278 / 15.578338 = 0.030637
token 5: exp( 0.588272) = 1.800874   p = 1.800874 / 15.578338 = 0.115601
token 6: exp( 0.774217) = 2.168893   p = 2.168893 / 15.578338 = 0.139225
token 7: exp( 1.203879) = 3.333021   p = 3.333021 / 15.578338 = 0.213952
sum of the exponentials = 15.578338
sum of the probabilities = 1.000000
```

The correct token at position 0 is token 6. The untrained model gives it the probability on the line "token 6". A model that guessed uniformly would give each of 8 tokens the probability 1/8 = 0.125, so this model is near a uniform guess. That is what an untrained model should look like.

Now confirm that PyTorch computes the same numbers from the real model.

<!-- py:softmax-torch -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)           # (B, T, V) = (1, 3, 8)
probs = logits.softmax(dim=-1)            # (1, 3, 8)
print("probs[0, 0] =", [round(p, 6) for p in probs[0, 0].tolist()])
print("each position sums to", [round(s, 6) for s in probs.sum(dim=-1)[0].tolist()])
```

**[run here]** Output:

<!-- out:softmax-torch -->
```text
probs[0, 0] = [0.125586, 0.167977, 0.054208, 0.152813, 0.030637, 0.115601, 0.139225, 0.213952]
each position sums to [1.0, 1.0, 1.0]
```

**Say it aloud.** `logits.softmax(dim=-1)`: "logits dot softmax over the last dimension". `dim=-1` means "the last axis", which is the vocabulary axis of size `V`. The sum in the denominator therefore runs over the 8 tokens of one position, never over positions.

**A common mistake.** `dim=1` in place of `dim=-1` normalises over the `T` axis. The result has the same shape, and no error appears:

<!-- py:softmax-wrong-dim -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common

model = common.tiny_model()
src, tgt_in, _ = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)
wrong = logits.softmax(dim=1)             # normalises over the 3 positions: WRONG
print("shape", tuple(wrong.shape))
print("sum over the vocabulary at position 0:", round(wrong[0, 0].sum().item(), 6))
print("sum over the positions for token 0   :", round(wrong[0, :, 0].sum().item(), 6))
```

**[run here]** Output:

<!-- out:softmax-wrong-dim -->
```text
shape (1, 3, 8)
sum over the vocabulary at position 0: 2.458058
sum over the positions for token 0   : 1.0
```

The sum over the vocabulary is no longer 1. A shape check does not catch this mistake. A sum check does.

## 6.3 Why the code uses log-softmax

The loss needs the *logarithm* of a probability, $\ln p_k$ ("the natural log of p sub k": the power to which $e$ must be raised to give $p_k$). You could compute `probs.log()`. The code calls `log_softmax` instead. The reason is arithmetic inside the computer.

Take the logarithm of the softmax formula. The log of a quotient is a difference, and $\ln e^{z_k} = z_k$:

$$\ln p_k \;=\; \ln\frac{e^{z_k}}{\sum_j e^{z_j}} \;=\; z_k - \ln\sum_{j} e^{z_j}$$

The second term is called **log-sum-exp**. A direct computation of $e^{z_j}$ fails for a large logit: a 64-bit float cannot hold $e^{1000}$. The fix is to subtract the largest logit $m$ first. For every $j$, $e^{z_j} = e^{m}\,e^{z_j - m}$, so

$$\ln\sum_j e^{z_j} \;=\; \ln\Big(e^{m}\sum_j e^{z_j-m}\Big) \;=\; m + \ln\sum_j e^{z_j - m}$$

Every exponent $z_j - m$ is now zero or negative, so every exponential is between 0 and 1. Nothing overflows. The next block shows the failure and the fix.

<!-- py:log-softmax-stable -->
```python
import math
import torch

z = [1000.0, 0.0]
try:
    math.exp(z[0])
except OverflowError as err:
    print("math.exp(1000.0) ->", type(err).__name__, err)

t = torch.tensor(z, dtype=torch.float64)
print("softmax then log :", t.softmax(dim=-1).log().tolist())
print("log_softmax      :", t.log_softmax(dim=-1).tolist())

m = max(z)                                             # the log-sum-exp trick by hand
lse = m + math.log(sum(math.exp(v - m) for v in z))
print("by hand          :", [v - lse for v in z])
```

**[run here]** Output:

<!-- out:log-softmax-stable -->
```text
math.exp(1000.0) -> OverflowError math range error
softmax then log : [0.0, -inf]
log_softmax      : [0.0, -1000.0]
by hand          : [0.0, -1000.0]
```

"Softmax then log" gives `-inf` for the second token: its probability rounded to exactly 0, and $\ln 0$ is minus infinity. A loss of infinity stops training. `log_softmax` gives the correct answer, −1000. [from docs] The documentation of [`torch.nn.functional.log_softmax`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html) says: "While mathematically equivalent to log(softmax(x)), doing these two operations separately is slower and numerically unstable."

**Check yourself.** What is `log_softmax` of the two logits `[5.0, 5.0]`? *(Both probabilities are 1/2, so both values are $\ln 0.5 = -0.693147$. By the formula: $m = 5$, the sum is $e^0 + e^0 = 2$, log-sum-exp is $5 + \ln 2$, and $5 - (5 + \ln 2) = -\ln 2$.)*

## 6.4 Cross-entropy for one position, then the average

**One position.** The model gives probability $p_y$ to the correct token $y$. The **cross-entropy loss** of that position is

$$\ell = -\ln p_y$$

Say it aloud: "the loss is minus the natural log of the probability of the correct token". If $p_y = 1$ the loss is $-\ln 1 = 0$. As $p_y$ falls toward 0 the loss grows without limit. The unit is the **nat** (a quantity of information measured with the natural logarithm).

**All positions.** The loss of a batch is the mean of $\ell$ over the positions whose target is *not* padding. A padding position has no correct answer, so it must not count.

<!-- py:cross-entropy-by-hand -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import torch.nn.functional as F
import common

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)                        # (1, 3, 8)
logp = logits.log_softmax(dim=-1)                      # (1, 3, 8)

losses = []
for t, y in enumerate(tgt_out[0].tolist()):
    lp = logp[0, t, y].item()
    losses.append(-lp)
    print(f"position {t}: correct token {y}, log-probability {lp:.6f}, loss {-lp:.6f}")
print(f"mean = ({losses[0]:.6f} + {losses[1]:.6f} + {losses[2]:.6f}) / 3 = {sum(losses) / 3:.6f}")

builtin = F.cross_entropy(logits.view(-1, 8), tgt_out.view(-1), ignore_index=0)
print(f"F.cross_entropy      = {builtin.item():.6f}")
```

**[run here]** Output:

<!-- out:cross-entropy-by-hand -->
```text
position 0: correct token 6, log-probability -1.971664, loss 1.971664
position 1: correct token 7, log-probability -1.622565, loss 1.622565
position 2: correct token 2, log-probability -2.856960, loss 2.856960
mean = (1.971664 + 1.622565 + 2.856960) / 3 = 2.150396
F.cross_entropy      = 2.150396
```

The hand mean and `F.cross_entropy` agree. A uniform guess over 8 tokens costs $\ln 8 = 2.079442$ nats (`math.log(8)`); the untrained tiny model is a little worse than that.

[from docs] [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html): "The input is expected to contain the unnormalized logits for each class". That is why `Transformer.forward` returns logits and applies no softmax: the loss applies log-softmax itself. `ignore_index` "Specifies a target value that is ignored and does not contribute to the input gradient", and the mean divides by the number of targets that are not ignored.


---

## 6.5 `label_smoothed_loss`, line by line

Ordinary cross-entropy compares the model with a **one-hot** target: probability 1 on the correct token and 0 on all others. **Label smoothing** replaces that target with a softer one. The correct token gets $1-\epsilon$ and the remaining $\epsilon$ ("epsilon", a small positive number, here 0.1) is shared among other tokens. The function below builds that soft target and scores the model against it.

<!-- lbl:code/transformer.py:331-335 -->
```python


# ---------------------------------------------------------------------------
# Sec 5.4 -- Label-smoothed cross-entropy (eps_ls = 0.1)
# ---------------------------------------------------------------------------
```

**Lines 331–335.** Two blank lines end the previous function (the Python style guide asks for two blank lines between top-level functions). Three comment lines follow. A line that starts with `#` is a comment: Python ignores it. This comment names the section of the paper that the function implements: "Sec 5.4", Regularization, with the paper's value $\epsilon_{ls} = 0.1$. The whole of what the paper says is one sentence pair: "During training, we employed label smoothing of value ϵls = 0.1 [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score." (§5.4).

<!-- lbl:code/transformer.py:336-336 -->
```python
def label_smoothed_loss(logits, target, eps=0.1, pad_idx=0):
```

**Say it aloud.** "Define label smoothed loss, taking logits, target, eps equal to zero point one, and pad idx equal to zero."

**What each name holds.**

| Name | Type | Shape | Tiny model | Meaning |
|---|---|---|---|---|
| `logits` | float tensor | `(B, T, V)` | `(1, 3, 8)` | the model's scores |
| `target` | integer tensor | `(B, T)` | `[[6, 7, 2]]` | the correct token id at each position |
| `eps` | Python float | none | 0.1 | the smoothing value $\epsilon$ |
| `pad_idx` | Python int | none | 0 | the token id that means "padding" |

`eps=0.1` and `pad_idx=0` are **default values**: a caller who omits them gets these.

<!-- lbl:code/transformer.py:337-340 -->
```python
    """Cross-entropy against a smoothed target distribution: the true token
    gets 1-eps, the other V-1 tokens share eps. Padding positions ignored.
    (PyTorch's built-in F.cross_entropy(label_smoothing=eps) spreads eps over
    all V tokens instead of V-1; the difference is negligible.)"""
```

**Lines 337–340.** A string in triple quotes directly under a `def` line is the **docstring**: the function's own documentation, which `help(label_smoothed_loss)` prints. It makes three statements. Each is tested below: the true token gets `1-eps`; the other `V-1` tokens share `eps`; padding positions are ignored. It also warns that PyTorch's built-in option spreads `eps` over all `V` tokens. §6.6 measures that difference.

<!-- lbl:code/transformer.py:341-341 -->
```python
    V = logits.size(-1)
```

**Say it aloud.** "V equals logits dot size of minus one." `logits.size(-1)` returns the length of the last axis as a Python integer. For the tiny model `V` is 8. The function reads `V` from the tensor, so it needs no vocabulary argument.

<!-- lbl:code/transformer.py:342-342 -->
```python
    logp = logits.log_softmax(dim=-1).view(-1, V)
```

**Say it aloud.** "log p equals logits dot log softmax over the last dimension, dot view minus one, V."

Two operations happen, left to right.

1. `logits.log_softmax(dim=-1)` is §6.3: the log-probabilities, shape `(B, T, V)`.
2. `.view(-1, V)` changes the shape to `(B·T, V)`. The `-1` means "compute this size for me": the total number of elements divided by `V`. Each row is now one position, and the positions of all sequences lie under each other. No number changes and no number moves in memory.

<!-- py:line-342-view -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common

x = torch.arange(12).view(2, 3, 2)        # a three-axis example: (B, T, V) = (2, 3, 2)
print("before view:", tuple(x.shape), x.tolist())
print("after view :", tuple(x.view(-1, 2).shape), x.view(-1, 2).tolist())

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)
V = logits.size(-1)
logp = logits.log_softmax(dim=-1).view(-1, V)
print("V =", V, " logits", tuple(logits.shape), "-> logp", tuple(logp.shape))
for row in logp.tolist():
    print("  " + "  ".join(f"{v:9.6f}" for v in row))
```

**[run here]** Output:

<!-- out:line-342-view -->
```text
before view: (2, 3, 2) [[[0, 1], [2, 3], [4, 5]], [[6, 7], [8, 9], [10, 11]]]
after view : (6, 2) [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
V = 8  logits (1, 3, 8) -> logp (3, 8)
  -2.074762  -1.783926  -2.914926  -1.878542  -3.485537  -2.157609  -1.971664  -1.542002
  -2.363853  -1.809136  -2.841341  -1.707780  -3.608856  -2.402586  -1.673581  -1.622565
  -2.310358  -1.795189  -2.856960  -1.842973  -3.646716  -2.092590  -1.653351  -1.725759
```

[from docs] [`torch.Tensor.view`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) "Returns a new tensor with the same data as the self tensor but of a different shape."

<!-- lbl:code/transformer.py:343-343 -->
```python
    target = target.reshape(-1)
```

**Say it aloud.** "target equals target dot reshape minus one." The targets change from shape `(B, T)` to `(B·T,)`: one long list. Row `i` of `logp` and entry `i` of `target` now describe the same position. For the tiny batch `target` becomes `[6, 7, 2]`.

**Why `reshape` here and `view` on the line before?** `view` never copies, so it works only when the new shape can be read from the tensor's memory as it lies. That is always so when the memory is laid out in order (the tensor is "contiguous"), and it can fail when it is not. `reshape` works always: it returns a view when it can and a copy when it must. A target that was cut out of a larger tensor, for example with `tgt[:, 1:]`, is not contiguous, and `view` then stops with an error:

<!-- py:line-343-reshape -->
```python
import torch

full = torch.tensor([[1, 6, 7, 2], [1, 5, 2, 0]])
target = full[:, 1:]                       # (2, 3), not contiguous
print("contiguous:", target.is_contiguous())
try:
    target.view(-1)
except RuntimeError as err:
    print("view    ->", str(err).split(".")[0])
print("reshape ->", target.reshape(-1).tolist())
```

**[run here]** Output:

<!-- out:line-343-reshape -->
```text
contiguous: False
view    -> view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces)
reshape -> [6, 7, 2, 5, 2, 0]
```

<!-- lbl:code/transformer.py:344-345 -->
```python
    with torch.no_grad():
        true_dist = torch.full_like(logp, eps / (V - 1))
```

**Say it aloud.** "With torch dot no grad: true dist equals torch dot full like log p, eps divided by V minus one."

`with torch.no_grad():` opens a block in which PyTorch does not record operations for the backward pass. The target distribution is a constant: the loss must change the model, never the target. [from docs] [`torch.no_grad`](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html): "Context-manager that disables gradient calculation."

`torch.full_like(logp, value)` makes a new tensor with the shape, number type and device of `logp`, and every entry equal to `value`. [from docs] [`torch.full_like`](https://docs.pytorch.org/docs/stable/generated/torch.full_like.html): "Returns a tensor with the same size as input filled with fill_value."

The value is `eps / (V - 1)`. For the tiny model that is 0.1 / 7. After this line every one of the 8 columns of every row holds that number, **including the padding column and the column of the correct token**.

<!-- lbl:code/transformer.py:346-346 -->
```python
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)
```

**Say it aloud.** "true dist dot scatter underscore: along dimension one, at the indices target dot unsqueeze one, write one minus eps."

Three pieces:

- `target.unsqueeze(1)` adds an axis of length 1 at position 1: shape `(B·T,)` becomes `(B·T, 1)`, a column. `[6, 7, 2]` becomes `[[6], [7], [2]]`.
- `scatter_(1, index, value)` writes `value` into each row at the column that `index` names. For a two-axis tensor and `dim=1`: `true_dist[i][index[i][0]] = value`. Row 0 gets the value at column 6, row 1 at column 7, row 2 at column 2.
- The underscore at the end of the name means **in place**: the method changes `true_dist` itself and makes no new tensor.

[from docs] [`torch.Tensor.scatter_`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_.html) states the rule for a three-axis tensor, "self[i][index[i][j][k]][k] = src[i][j][k]  # if dim == 1"; the form with a single number says it "Writes the value from value into self at the indices specified in the index tensor". The two-axis rule above is that rule with the last axis removed.

<!-- py:lines-345-346-target -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common

_, _, tgt_out = common.tiny_batch()
V, eps = 8, 0.1
target = tgt_out.reshape(-1)                                   # [6, 7, 2]
logp = torch.zeros(3, V)                                       # only its shape matters here
true_dist = torch.full_like(logp, eps / (V - 1))
print("after full_like, row 0:", [round(v, 6) for v in true_dist[0].tolist()])
print("target.unsqueeze(1)   :", target.unsqueeze(1).tolist())
true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)
for i, row in enumerate(true_dist.tolist()):
    print(f"row {i} (correct token {target[i].item()}):", "  ".join(f"{v:.6f}" for v in row))
print("row sums:", [round(s, 6) for s in true_dist.sum(dim=1).tolist()])
print(f"check: 0.9 + 7 * (0.1 / 7) = {0.9 + 7 * (0.1 / 7):.6f}")
```

**[run here]** Output:

<!-- out:lines-345-346-target -->
```text
after full_like, row 0: [0.014286, 0.014286, 0.014286, 0.014286, 0.014286, 0.014286, 0.014286, 0.014286]
target.unsqueeze(1)   : [[6], [7], [2]]
row 0 (correct token 6): 0.014286  0.014286  0.014286  0.014286  0.014286  0.014286  0.900000  0.014286
row 1 (correct token 7): 0.014286  0.014286  0.014286  0.014286  0.014286  0.014286  0.014286  0.900000
row 2 (correct token 2): 0.014286  0.014286  0.900000  0.014286  0.014286  0.014286  0.014286  0.014286
row sums: [1.0, 1.0, 1.0]
check: 0.9 + 7 * (0.1 / 7) = 1.000000
```

**What the code does, stated exactly.** For a position whose correct token is $y$, the target distribution $q$ is

$$q_k = \begin{cases} 1-\epsilon & \text{if } k = y\\[2pt] \dfrac{\epsilon}{V-1} & \text{if } k \neq y \end{cases}$$

Each row adds up to $(1-\epsilon) + (V-1)\cdot\frac{\epsilon}{V-1} = 1$, so $q$ is a probability distribution. The $\epsilon$ is spread over the $V-1$ *wrong* tokens. The padding token is one of them: it receives $\epsilon/(V-1)$ like every other wrong token.

**A common mistake.** Without `unsqueeze(1)` the index has one axis and the tensor has two. PyTorch refuses:

<!-- py:line-346-mistake -->
```python
import torch

true_dist = torch.full((3, 8), 0.1 / 7)
target = torch.tensor([6, 7, 2])
try:
    true_dist.scatter_(1, target, 0.9)
except RuntimeError as err:
    print("RuntimeError:", err)
```

**[run here]** Output:

<!-- out:line-346-mistake -->
```text
RuntimeError: Index tensor must have the same number of dimensions as self tensor
```

<!-- lbl:code/transformer.py:347-347 -->
```python
    loss = -(true_dist * logp).sum(dim=-1)
```

**Say it aloud.** "loss equals minus, open bracket, true dist times log p, close bracket, dot sum over the last dimension."

This is the cross-entropy between the target $q$ and the model's probabilities $p$:

$$\ell = -\sum_{k=1}^{V} q_k \ln p_k$$

`true_dist * logp` multiplies entry by entry: shape `(B·T, V)`. `.sum(dim=-1)` adds the `V` products of each row: shape `(B·T,)`, one loss per position. With a one-hot $q$ only the term $k=y$ remains and the formula becomes $-\ln p_y$, the loss of §6.4. Label smoothing therefore *generalises* ordinary cross-entropy; `eps=0` gives it back.

By hand for position 0 (correct token 6). The program prints each of the 8 products.

<!-- py:line-347-by-hand -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common
from transformer import label_smoothed_loss

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in)
logp = logits.log_softmax(dim=-1)[0, 0].tolist()               # position 0
y, V, eps = 6, 8, 0.1
total = 0.0
for k in range(V):
    q = 1.0 - eps if k == y else eps / (V - 1)
    total += q * logp[k]
    print(f"k={k}: q = {q:.6f}  ln p = {logp[k]:9.6f}  product = {q * logp[k]:9.6f}")
print(f"sum of the products = {total:.6f}")
print(f"loss at position 0  = {-total:.6f}")
only_position_0 = label_smoothed_loss(logits[:, :1], tgt_out[:, :1])
print(f"label_smoothed_loss on position 0 alone = {only_position_0.item():.6f}")
```

**[run here]** Output:

<!-- out:line-347-by-hand -->
```text
k=0: q = 0.014286  ln p = -2.074762  product = -0.029639
k=1: q = 0.014286  ln p = -1.783926  product = -0.025485
k=2: q = 0.014286  ln p = -2.914926  product = -0.041642
k=3: q = 0.014286  ln p = -1.878542  product = -0.026836
k=4: q = 0.014286  ln p = -3.485537  product = -0.049793
k=5: q = 0.014286  ln p = -2.157609  product = -0.030823
k=6: q = 0.900000  ln p = -1.971664  product = -1.774498
k=7: q = 0.014286  ln p = -1.542002  product = -0.022029
sum of the products = -2.000745
loss at position 0  = 2.000745
label_smoothed_loss on position 0 alone = 2.000745
```

The hand value equals the function's value for that position. Compare it with the ordinary loss of position 0 in §6.4 (1.971664): here the smoothed loss is larger by 0.029081. Two things changed, and they pull in opposite directions. The correct token's term shrank, from $1.0 \times 1.971664$ to $0.9 \times 1.971664 = 1.774498$. The seven wrong tokens now add $0.226247$ (the seven other products). In one line: smoothed loss $= (1-\epsilon)\cdot(-\ln p_y) + \epsilon\cdot(\text{the mean of } -\ln p_k \text{ over the wrong tokens})$. For position 0 that is $0.9 \cdot 1.971664 + 0.1 \cdot 2.262472 = 2.000745$.

**A common mistake.** "The smoothed loss is always larger than the plain loss." It is not. The line above shows the rule: the smoothed loss is larger only when the wrong tokens have, on average, a larger $-\ln p$ than the correct token. At position 2 of the tiny batch the untrained model gives the correct token (`<eos>`) *less* probability than most wrong tokens: the plain loss is 2.856960 and the smoothed loss is $0.9 \cdot 2.856960 + 0.1 \cdot 2.152419 = 2.786506$, which is smaller. (Check: the three smoothed position losses 2.000745, 1.694696 and 2.786506 have the mean 2.160649, the value that §6.6 prints.) For a trained model the correct token is the most probable one, and the smoothed loss is then the larger of the two.

<!-- lbl:code/transformer.py:348-348 -->
```python
    keep = target != pad_idx
```

**Say it aloud.** "keep equals target not equal to pad idx." The comparison runs on every entry and gives a tensor of `True` and `False` values (a **boolean mask**) of shape `(B·T,)`. `True` marks a real position.

<!-- lbl:code/transformer.py:349-351 -->
```python
    return loss[keep].mean()


```

**Say it aloud.** "Return loss indexed by keep, dot mean." `loss[keep]` selects the entries of `loss` where `keep` is `True`. `.mean()` adds them and divides by their count. The result is a tensor with no axes (a **scalar**): the average loss per real token. This average requires at least one non-padding target. An all-padding batch selects no losses and returns `nan` ("not a number"); reject or skip such a batch before computing the loss. The reverse-task generator avoids this case because every target contains digits and `EOS`. Lines 350 and 351 are the two blank lines that end the function.

**How padding is handled, stated exactly.** A padding position passes through lines 345 to 347 like any other position. `scatter_` puts $1-\epsilon$ on the `<pad>` column of its row, and line 347 computes a loss for it. Line 349 then discards that loss. The padding position contributes nothing to the sum and nothing to the count.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py ablations
```

<!-- run:part6 ablations -->
```text
gradient of the traced weight after backward call 1 and call 2
  with opt.zero_grad()   : 0.004314352  0.004314352
  without opt.zero_grad(): 0.004314352  0.008628704
  ratio call 2 / call 1 without zero_grad: 2.000000
loss, last target = <eos> (3 real positions): 2.160649
loss, last target = <pad> (2 real positions): 1.847721
per-position losses with the pad target     : 2.000745  1.694696  2.302373
mean over ALL 3 positions (the mistake)     : 1.999271
```

Read the last four lines. With `<eos>` as the last target there are 3 real positions. With `<pad>` as the last target the loss is the mean of the first 2 position losses only: the third per-position loss is computed and then dropped. The last line is the mistake: `loss.mean()` without `[keep]` averages over all 3 positions. The model is then trained to predict padding, and the number depends on how much padding a batch happens to contain. (The first three lines of this output belong to §6.12.)

**The whole function again**, now that every line is known:

<!-- lbl:code/transformer.py:336-349 -->
```python
def label_smoothed_loss(logits, target, eps=0.1, pad_idx=0):
    """Cross-entropy against a smoothed target distribution: the true token
    gets 1-eps, the other V-1 tokens share eps. Padding positions ignored.
    (PyTorch's built-in F.cross_entropy(label_smoothing=eps) spreads eps over
    all V tokens instead of V-1; the difference is negligible.)"""
    V = logits.size(-1)
    logp = logits.log_softmax(dim=-1).view(-1, V)
    target = target.reshape(-1)
    with torch.no_grad():
        true_dist = torch.full_like(logp, eps / (V - 1))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)
    loss = -(true_dist * logp).sum(dim=-1)
    keep = target != pad_idx
    return loss[keep].mean()
```

## 6.6 Three conventions for "label smoothing 0.1"

The paper gives the value 0.1 and a citation. It does not give a formula. Three definitions are in use, and they give different targets.

| Convention | Correct token | Each other token | Padding column |
|---|---|---|---|
| This code (`label_smoothed_loss`) | $1-\epsilon$ | $\epsilon/(V-1)$ | treated as an ordinary wrong token |
| Szegedy et al. (2015), §7, and PyTorch `label_smoothing=ε` | $1-\epsilon+\epsilon/V$ | $\epsilon/V$ | treated as an ordinary token |
| The Annotated Transformer, `LabelSmoothing` | $1-\epsilon$ | $\epsilon/(V-2)$ | set to 0 |

Sources for the rows. Szegedy et al. write that they replace the label distribution with "q′(k|x) = (1 − ε)δk,y + εu(k)" and "used the uniform distribution u(k) = 1/K" (arXiv:1512.00567, §7; $K$ is their letter for the number of classes, $\delta_{k,y}$ is 1 when $k=y$ and 0 otherwise). [from docs] PyTorch's [`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) says of `label_smoothing`: "The targets become a mixture of the original ground truth and a uniform distribution as described in Rethinking the Inception Architecture for Computer Vision." The [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) fills its target with `self.smoothing / (self.size - 2)` and then sets `true_dist[:, self.padding_idx] = 0`.

Now the numbers, on the tiny logits.

<!-- py:three-conventions -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import torch.nn.functional as F
import common
from transformer import label_smoothed_loss

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
with torch.no_grad():
    logits = model(src, tgt_in).double()
V, eps = 8, 0.1
flat, tgt = logits.view(-1, V), tgt_out.view(-1)

print("target for correct token 6, V = 8, eps = 0.1")
print(f"  this code: correct {1 - eps:.6f}   other {eps / (V - 1):.6f}")
print(f"  PyTorch  : correct {1 - eps + eps / V:.6f}   other {eps / V:.6f}")

ours = label_smoothed_loss(logits, tgt_out, eps=eps).item()
builtin = F.cross_entropy(flat, tgt, label_smoothing=eps, ignore_index=0).item()
matched = F.cross_entropy(flat, tgt, label_smoothing=eps * V / (V - 1), ignore_index=0).item()
plain = F.cross_entropy(flat, tgt, ignore_index=0).item()
print(f"plain cross-entropy                      = {plain:.9f}")
print(f"label_smoothed_loss(eps=0.1)             = {ours:.9f}")
print(f"F.cross_entropy(label_smoothing=0.1)     = {builtin:.9f}")
print(f"difference                               = {ours - builtin:.9f}")
print(f"F.cross_entropy(label_smoothing=0.1*8/7) = {matched:.9f}")
print(f"label_smoothed_loss(eps=0)               = {label_smoothed_loss(logits, tgt_out, eps=0.0).item():.9f}")
```

**[run here]** Output:

<!-- out:three-conventions -->
```text
target for correct token 6, V = 8, eps = 0.1
  this code: correct 0.900000   other 0.014286
  PyTorch  : correct 0.912500   other 0.012500
plain cross-entropy                      = 2.150396310
label_smoothed_loss(eps=0.1)             = 2.160648952
F.cross_entropy(label_smoothing=0.1)     = 2.159367372
difference                               = 0.001281580
F.cross_entropy(label_smoothing=0.1*8/7) = 2.160648952
label_smoothed_loss(eps=0)               = 2.150396310
```

**What the output shows.**

- The two conventions with the same "0.1" give different losses. The difference is in the third decimal place here.
- They agree exactly after one change of the PyTorch value. PyTorch puts $\epsilon'/V$ on each wrong token. This code puts $\epsilon/(V-1)$. Set them equal: $\epsilon'/V = \epsilon/(V-1)$, so $\epsilon' = \epsilon\,V/(V-1)$. With that value the correct token gets $1-\epsilon'+\epsilon'/V = 1-\epsilon'\,(V-1)/V = 1-\epsilon$. Both entries match, and the last-but-one printed line confirms it.
- `eps=0` returns the plain cross-entropy.

The docstring calls the difference "negligible". That is a statement about large vocabularies: the factor $V/(V-1)$ is 8/7 for the tiny model and 37000/36999 for the paper's vocabulary of about 37,000 tokens (§5.1). Two reports that both say "label smoothing 0.1" can still describe different targets. Name the convention when you report a smoothed loss.

## 6.7 The floor of the smoothed loss

**Claim.** In exact arithmetic, for one position, the smoothed loss cannot go below

$$H(q) = -(1-\epsilon)\ln(1-\epsilon) \;-\; \epsilon\,\ln\frac{\epsilon}{V-1}$$

and it equals this value exactly when the model's probabilities equal the target, $p = q$. $H(q)$ is called the **entropy** of $q$.

**Derivation, one step at a time.** Start from the loss and add and subtract the same quantity, $\sum_k q_k \ln q_k$:

$$\ell = -\sum_k q_k \ln p_k = \underbrace{-\sum_k q_k \ln q_k}_{H(q)} \;+\; \underbrace{\sum_k q_k \ln\frac{q_k}{p_k}}_{\mathrm{KL}(q\,\|\,p)}$$

Check the algebra: $\sum_k q_k \ln\frac{q_k}{p_k} = \sum_k q_k\ln q_k - \sum_k q_k \ln p_k$; add $-\sum_k q_k\ln q_k$ and only $-\sum_k q_k\ln p_k$ remains. The first part, $H(q)$, does not contain $p$: the model cannot change it. The second part is the **Kullback–Leibler divergence** from $q$ to $p$.

The second part is never negative. For every positive number $x$, $\ln x \le x - 1$, with equality only at $x=1$ (the line $x-1$ touches the curve $\ln x$ at $x=1$ and lies above it elsewhere). Put $x = p_k/q_k$:

$$-\mathrm{KL}(q\,\|\,p) = \sum_k q_k \ln\frac{p_k}{q_k} \;\le\; \sum_k q_k\Big(\frac{p_k}{q_k}-1\Big) = \sum_k p_k - \sum_k q_k = 1 - 1 = 0$$

So $\mathrm{KL}(q\,\|\,p)\ge 0$, and it is 0 only when $p_k = q_k$ for every $k$. Therefore $\ell \ge H(q)$.

Now compute $H(q)$ for the target of this code. One term has $q_k = 1-\epsilon$. The other $V-1$ terms each have $q_k = \epsilon/(V-1)$:

$$H(q) = -(1-\epsilon)\ln(1-\epsilon) - (V-1)\cdot\frac{\epsilon}{V-1}\ln\frac{\epsilon}{V-1} = -(1-\epsilon)\ln(1-\epsilon) - \epsilon\ln\frac{\epsilon}{V-1}$$

The mean over a nonempty set of positions whose losses are each at least $H(q)$ is at least $H(q)$, so the floor holds for the batch loss too. Floating-point calculations can round slightly below this exact bound; the numerical check below accounts for that.

**Why use `p.log()` as logits?** For positive probabilities that sum to 1, $\operatorname{softmax}(\ln p)_k = e^{\ln p_k}/\sum_j e^{\ln p_j} = p_k/\sum_j p_j = p_k$. Say it aloud: "softmax of log probabilities returns the probabilities, because they already sum to one." The function expects logits, so `p.log()` lets us test a chosen probability distribution. All entries of `p` below are positive.

**Verify.** The block computes the floor for three vocabulary sizes, then feeds the function five models that differ only in their confidence. The model with `p(correct) = 0.9` equals the target exactly ($p = q$); two are less confident and two are more confident.

<!-- py:floor -->
```python
import math
import torch
import sys
sys.path.insert(0, "code")
from transformer import label_smoothed_loss

def floor(V, eps=0.1):
    return -(1 - eps) * math.log(1 - eps) - eps * math.log(eps / (V - 1))

for V in (8, 13, 37000):
    print(f"V = {V:>5}: floor = {floor(V):.6f}")

V, eps, y = 13, 0.1, 5
print(f"V = 13 by parts: -(0.9 * ln 0.9) = {-(0.9 * math.log(0.9)):.6f},"
      f"  -(0.1 * ln(0.1 / 12)) = {-(0.1 * math.log(0.1 / 12)):.6f}")
target = torch.tensor([[y]])
for p_correct in (0.5, 0.8, 0.9, 0.99, 0.999999):
    p = torch.full((V,), (1 - p_correct) / (V - 1), dtype=torch.float64)
    p[y] = p_correct
    loss = label_smoothed_loss(p.log().view(1, 1, V), target, eps=eps).item()
    print(f"p(correct) = {p_correct:<8}  smoothed loss = {loss:.6f}  plain loss = {-math.log(p_correct):.6f}")
```

**[run here]** Output:

<!-- out:floor -->
```text
V =     8: floor = 0.519674
V =    13: floor = 0.573574
V = 37000: floor = 1.376948
V = 13 by parts: -(0.9 * ln 0.9) = 0.094824,  -(0.1 * ln(0.1 / 12)) = 0.478749
p(correct) = 0.5       smoothed loss = 0.941638  plain loss = 0.693147
p(correct) = 0.8       smoothed loss = 0.610264  plain loss = 0.223144
p(correct) = 0.9       smoothed loss = 0.573574  plain loss = 0.105361
p(correct) = 0.99      smoothed loss = 0.718053  plain loss = 0.010050
p(correct) = 0.999999  smoothed loss = 1.630043  plain loss = 0.000001
```

The smoothed loss is smallest at `p(correct) = 0.9`, where it equals the floor for `V = 13`. Past 0.9 the plain loss keeps falling toward 0 and the smoothed loss rises again: more confidence is penalised. This answers the first prediction of the 🧠 block: the reverse-task loss (V = 13) cannot go below the `V = 13` floor in exact arithmetic, however well the model trains. A computed value may undershoot it through rounding.

**Check the numerical boundary.** At `p = q`, this float32 calculation can fall slightly below the floor computed with Python floats. We allow an absolute tolerance of `1e-6` nats for this small `V = 13`, `eps = 0.1` float32 example. This is a practical tolerance, not an error bound for every vocabulary or number type.

<!-- py:floor-rounding -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import part6
from transformer import label_smoothed_loss

q = torch.full((1, 1, 13), 0.1 / 12, dtype=torch.float32)  # (B, T, V)
q[0, 0, 1] = 0.9
measured = label_smoothed_loss(q.log(), torch.tensor([[1]])).item()
floor = part6.smoothing_floor(13)
print(f"measured loss = {measured:.12f}")
print(f"exact-formula floor in Python floats = {floor:.12f}")
print(f"difference = {measured - floor:.3e}")
print("within the example's tolerance:", measured >= floor - 1e-6)
```

**[run here]** Output:

<!-- out:floor-rounding -->
```text
measured loss = 0.573573291302
exact-formula floor in Python floats = 0.573573638370
difference = -3.471e-07
within the example's tolerance: True
```

**Why smoothing "hurts perplexity" and helps BLEU, in the paper's words.** **Perplexity** is $e$ raised to the plain cross-entropy, so a lower plain loss means a lower perplexity. A model trained on the smoothed target is pulled toward $p_y = 1-\epsilon$, and away from $p_y = 1$. Its plain loss on a correct token is then near $-\ln 0.9$ and no longer near 0. That is the paper's "hurts perplexity, as the model learns to be more unsure". **Accuracy** counts whether the most probable token is the correct one. It depends only on which token is on top, never on how large the top probability is. **BLEU** scores the words that the decoder writes out. The decoder (greedy or beam search, Part 7) chooses by *comparing* candidates, so BLEU depends on how the model ranks tokens and sequences, and it does not reward a top probability of 0.999 over one of 0.9. The paper reports that both improve (§5.4), and its Table 3, rows (D), lists the measured effect of changing $\epsilon_{ls}$. The paper gives no further explanation, and this lesson adds none: why a softer target gives better translations is an empirical finding there. Müller, Kornblith and Hinton (2019), "When Does Label Smoothing Help?", study the question.

**Check yourself.** For $V=2$ and $\epsilon = 0.1$, what is the floor? *(The target is 0.9 and 0.1. $H = -0.9\ln 0.9 - 0.1\ln 0.1 = 0.094824 + 0.230259 = 0.325083$. Check: `-(0.9*math.log(0.9)) - 0.1*math.log(0.1)`.)*


---

## 6.8 The learning-rate schedule: `noam_lr`, line by line

Training changes each parameter by a small amount at each step. The **learning rate** is the number that sets the size of that change. The paper does not keep it constant. §5.3: "We varied the learning rate over the course of training, according to the formula"

$$lrate = d_{\text{model}}^{-0.5}\cdot\min\big(step\_num^{-0.5},\; step\_num\cdot warmup\_steps^{-1.5}\big) \qquad (3)$$

Say it aloud: "l rate equals d model to the power minus one half, times the smaller of two numbers: step num to the power minus one half, and step num times warmup steps to the power minus three halves." A power of $-0.5$ means "one divided by the square root": $x^{-0.5} = 1/\sqrt{x}$. A power of $-1.5$ means $x^{-1.5} = 1/(x\sqrt{x})$. The paper continues: "This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000."

<!-- lbl:code/transformer.py:315-317 -->
```python
# ---------------------------------------------------------------------------
# Sec 5.3 -- Learning-rate schedule, Eq. (3)
# ---------------------------------------------------------------------------
```

**Lines 315–317.** A comment that names the paper section and the equation.

<!-- lbl:code/transformer.py:318-318 -->
```python
def noam_lr(step, d_model=512, warmup=4000, factor=1.0):
```

**Say it aloud.** "Define noam l r, taking step, d model equal to 512, warmup equal to 4000, and factor equal to one point zero." The defaults 512 and 4000 are the paper's base model (Table 3) and its warmup. `factor` is not in the paper: it multiplies the whole schedule, so that a user can scale it. The name honours Noam Shazeer, one of the paper's authors; the name is a community habit and is not in the paper.

<!-- lbl:code/transformer.py:319-319 -->
```python
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"""
```

**Line 319.** The docstring is Eq. 3 in plain text. `^` here is the writer's notation for a power; in Python code the power operator is `**`.

<!-- lbl:code/transformer.py:320-320 -->
```python
    step = max(step, 1)
```

**Say it aloud.** "step equals the larger of step and one." `max(step, 1)` returns `step` when it is 1 or more, and 1 otherwise. **Why the line is there:** Eq. 3 contains $step^{-0.5}$, and for step 0 that is a division by zero:

<!-- py:line-320-zero -->
```python
try:
    print(0 ** -0.5)
except ZeroDivisionError as err:
    print("ZeroDivisionError:", err)
print("max(0, 1) =", max(0, 1), "  max(7, 1) =", max(7, 1))
```

**[run here]** Output:

<!-- out:line-320-zero -->
```text
ZeroDivisionError: 0.0 cannot be raised to a negative power
max(0, 1) = 1   max(7, 1) = 7
```

Counting in programs often starts at 0. This line makes step 0 behave like step 1, and the function never fails.

<!-- lbl:code/transformer.py:321-321 -->
```python
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
```

**Say it aloud.** "Return factor times d model to the power minus one half, times the smaller of: step to the power minus one half, and step times warmup to the power minus one and a half."

**Python mechanics.** `**` binds more tightly than `*`, and the unary minus in `** -0.5` belongs to the exponent. So `factor * d_model ** -0.5 * min(...)` is `factor * (d_model ** (-0.5)) * min(...)`. `min(a, b)` returns the smaller of its two arguments.

**The two branches.** Write $s$ for the step, $w$ for the warmup, $d$ for $d_\text{model}$.

- Branch 1 is $s^{-0.5} = 1/\sqrt{s}$. It *falls* as $s$ grows.
- Branch 2 is $s\cdot w^{-1.5}$. It is $s$ times a constant, so it *rises* in a straight line.

`min` picks the lower one. Early, the rising line is lower. Late, the falling curve is lower.

**Where they cross.** Set the two branches equal and solve for $s$:

$$s^{-0.5} = s\cdot w^{-1.5}$$

Multiply both sides by $s^{0.5}$. On the left, $s^{-0.5}\cdot s^{0.5} = s^{0} = 1$. On the right, $s\cdot s^{0.5} = s^{1.5}$:

$$1 = s^{1.5}\cdot w^{-1.5}$$

Multiply both sides by $w^{1.5}$: $\;w^{1.5} = s^{1.5}$. Raise both sides to the power $1/1.5$: $\;s = w$.

The branches cross exactly at step = warmup. Before it the learning rate rises; after it the learning rate falls. The crossing is the **peak**.

**The peak value.** Put $s = w$ into branch 1: $\;lrate_\text{peak} = d^{-0.5}\cdot w^{-0.5} = \dfrac{1}{\sqrt{d\cdot w}}$.

- Paper: $d = 512$, $w = 4000$. $d\cdot w = 2{,}048{,}000$.
- Script: $d = 64$, $w = 400$. $d\cdot w = 25{,}600$, and $\sqrt{25600} = 160$, so the peak is $1/160 = 0.00625$.

<!-- py:schedule-by-hand -->
```python
import math
import sys
sys.path.insert(0, "code")
from transformer import noam_lr

for name, d, w in (("paper ", 512, 4000), ("script", 64, 400)):
    peak = 1 / math.sqrt(d * w)
    print(f"{name}: d*w = {d * w}, sqrt = {math.sqrt(d * w):.6f}, peak = 1/sqrt = {peak:.10f},"
          f" noam_lr({w}) = {noam_lr(w, d, w):.10f}")

d, w = 64, 400
for s in (1, 399, 400, 401):
    b1 = s ** -0.5
    b2 = s * w ** -1.5
    print(f"step {s:>3}: branch 1 = {b1:.8f}  branch 2 = {b2:.8f}  min = {min(b1, b2):.8f}"
          f"  times {d ** -0.5} = {d ** -0.5 * min(b1, b2):.8f}")
print("noam_lr(0, 64, 400) == noam_lr(1, 64, 400):", noam_lr(0, 64, 400) == noam_lr(1, 64, 400))
print("factor=2 doubles it:", noam_lr(400, 64, 400, factor=2.0))
```

**[run here]** Output:

<!-- out:schedule-by-hand -->
```text
paper : d*w = 2048000, sqrt = 1431.083506, peak = 1/sqrt = 0.0006987712, noam_lr(4000) = 0.0006987712
script: d*w = 25600, sqrt = 160.000000, peak = 1/sqrt = 0.0062500000, noam_lr(400) = 0.0062500000
step   1: branch 1 = 1.00000000  branch 2 = 0.00012500  min = 0.00012500  times 0.125 = 0.00001563
step 399: branch 1 = 0.05006262  branch 2 = 0.04987500  min = 0.04987500  times 0.125 = 0.00623438
step 400: branch 1 = 0.05000000  branch 2 = 0.05000000  min = 0.05000000  times 0.125 = 0.00625000
step 401: branch 1 = 0.04993762  branch 2 = 0.05012500  min = 0.04993762  times 0.125 = 0.00624220
noam_lr(0, 64, 400) == noam_lr(1, 64, 400): True
factor=2 doubles it: 0.0125
```

At step 399 branch 2 is the smaller one; at step 401 branch 1 is; at step 400 they are equal. The table and the figure show both settings.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py schedule
```

<!-- run:part6 schedule -->
```text
step      paper (d_model=512, warmup=4000)   script (d_model=64, warmup=400)
     1    1.746928e-07                       1.562500e-05
     2    3.493856e-07                       3.125000e-05
    10    1.746928e-06                       1.562500e-04
   100    1.746928e-05                       1.562500e-03
   400    6.987712e-05                       6.250000e-03
  1000    1.746928e-04                       3.952847e-03
  2500    4.367320e-04                       2.500000e-03
  4000    6.987712e-04                       1.976424e-03
  8000    4.941059e-04                       1.397542e-03
 16000    3.493856e-04                       9.882118e-04
100000    1.397542e-04                       3.952847e-04
peak, paper : step 4000, lr = 0.0006987712
peak, script: step  400, lr = 0.0062500000
```

![The schedule of Eq. 3 for the paper's settings and for the training script. In each panel the dashed line is the rising branch, the dotted curve is the falling branch, and the solid curve is their minimum.](figures/tlbl6_lr_schedule.png)

The figure comes from `OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py figure --out tutorial/figures/tlbl6_lr_schedule.png`.

**Why warm up?** The paper states what the schedule does and not why. A common interpretation has two parts. At the first steps Adam (§6.9) has seen few gradients, so its estimates are unreliable. And a model whose weights are still random can be damaged by a large first change. [Chapter 18](18_optimization_deep_dive.md) (§18.4) shows one run that collapses without warmup. The next transcript is a smaller test on the script's own model: the same 300 steps, once with Eq. 3 and once with the peak learning rate from step 1.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py no-warmup
```

<!-- run:part6 no-warmup -->
```text
smoothed loss every 50 steps (script's model, seed 0, 300 steps)
step                  50     100     150     200     250     300
Eq. 3, warmup 400  2.242   1.870   1.497   1.341   1.091   0.935
peak lr from step1 2.285   2.091   1.841   1.692   1.391   1.234
```

In this run both variants learn; the one with warmup has the lower loss at every printed step. This is one seed and 300 steps. It does not show a collapse, and it does not show what happens for a deep model. It also cannot separate two explanations. In 300 steps the schedule never reaches its peak (that is step 400), so the first variant used a *smaller* learning rate than the second at every step. "A gradual start helps" and "0.00625 is too large for this model" both predict this table. A test that separates them compares the schedule with a constant learning rate equal to the schedule's own *average* over the run.

**A common mistake.** Passing a step that counts from 0 and expecting a learning rate of 0 at the start. Line 320 turns step 0 into step 1, so `noam_lr(0)` and `noam_lr(1)` are equal (the block above printed `True`).

**Check yourself.** For $d = 64$ and $w = 400$, what is the learning rate at step 100? *(Step 100 is before the peak, so branch 2 applies: $100 \cdot 400^{-1.5} = 100/8000 = 0.0125$. Times $64^{-0.5} = 0.125$ gives $0.0015625$, the table's `1.562500e-03`.)*

## 6.9 Adam, derived slowly

The **gradient** $g$ of a parameter $\theta$ ("theta") is the slope of the loss with respect to that parameter: how much the loss rises when $\theta$ rises by a small amount, per unit of that amount. Plain **gradient descent** moves each parameter against its gradient: $\theta \leftarrow \theta - \eta\, g$, where $\eta$ ("eta") is the learning rate.

**Adam** (Kingma and Ba, 2014, "Adam: A Method for Stochastic Optimization") changes two things. The paper uses it with $\beta_1 = 0.9$, $\beta_2 = 0.98$ and $\epsilon = 10^{-9}$ (§5.3). ($\beta$ is "beta". This $\epsilon$ is a different quantity from the $\epsilon$ of label smoothing; the paper writes the smoothing one as $\epsilon_{ls}$.)

**Step 1: an average of recent gradients.** Gradients from single batches are noisy. Adam keeps a running average $m$, the **first moment estimate**:

$$m_t = \beta_1\, m_{t-1} + (1-\beta_1)\, g_t, \qquad m_0 = 0$$

Say it aloud: "m at step t equals beta one times the previous m, plus one minus beta one times the gradient at step t." With $\beta_1 = 0.9$: keep 90 % of the old average and take 10 % of the new gradient.

**Step 2: an average of recent squared gradients.** Adam also tracks how large the gradients are, with the **second moment estimate** $v$:

$$v_t = \beta_2\, v_{t-1} + (1-\beta_2)\, g_t^2, \qquad v_0 = 0$$

A squared number is never negative, so $v$ measures size without sign.

**Step 3: bias correction, and why it is needed.** Both averages start at 0. That start value is not a real gradient, and it pulls the early averages toward 0. Follow $m$ when the gradient is the same number $g$ at every step:

- $m_1 = 0.9\cdot 0 + 0.1\, g = 0.1\,g$
- $m_2 = 0.9\cdot 0.1\,g + 0.1\,g = 0.19\,g$
- $m_3 = 0.9\cdot 0.19\,g + 0.1\,g = 0.271\,g$

The true average of "always $g$" is $g$, but $m_1$ is ten times too small. The general pattern is $m_t = (1-\beta_1^t)\,g$: indeed $1 - 0.9 = 0.1$, $1-0.9^2 = 0.19$, $1-0.9^3 = 0.271$. Proof by one step of algebra: if $m_{t-1} = (1-\beta_1^{t-1})g$, then $m_t = \beta_1(1-\beta_1^{t-1})g + (1-\beta_1)g = (\beta_1 - \beta_1^{t} + 1 - \beta_1)\,g = (1-\beta_1^{t})\,g$. Dividing by that factor removes the error:

$$\hat m_t = \frac{m_t}{1-\beta_1^{t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{t}}$$

Say "m hat" and "v hat". As $t$ grows, $\beta^t$ goes to 0 and the correction goes to 1: it matters only early.

**Step 4: the update.**

$$\theta_t = \theta_{t-1} - \eta_t\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

The quotient $\hat m/\sqrt{\hat v}$ is "average gradient divided by typical gradient size". For a constant nonzero gradient its size is 1. With changing gradients, the two averages use different histories and the quotient can exceed 1. The learning rate sets the scale of the update; it is not a general upper bound on its size. The small $\epsilon$ prevents a division by zero when $v$ is 0. [from docs] [`torch.optim.Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) lists the same five lines, and its defaults are `lr=0.001, betas=(0.9, 0.999), eps=1e-08`; eps is the "term added to the denominator to improve numerical stability". The paper's $\beta_2$ and $\epsilon$ differ from these defaults, which is why the code must pass them.

**The first step is special.** At $t=1$: $m_1 = (1-\beta_1)g_1$ so $\hat m_1 = g_1$; $v_1 = (1-\beta_2)g_1^2$ so $\hat v_1 = g_1^2$ and $\sqrt{\hat v_1} = |g_1|$. The update is $\eta\, g_1/(|g_1| + \epsilon)$, which is $\eta$ times $+1$ or $-1$ up to the tiny $\epsilon$. **At the first step Adam moves every parameter whose gradient magnitude is much larger than $\epsilon$ by approximately the learning rate, opposite that gradient.** This answers the second prediction of the 🧠 block: both weights move the same distance.

**The exception, stated exactly.** The factor is $|g_1|/(|g_1|+\epsilon)$. It is close to 1 only when $|g_1|$ is much larger than $\epsilon = 10^{-9}$. A parameter whose gradient is exactly 0 has $\hat m_1 = 0$ and does not move at all. A parameter whose gradient is as small as $\epsilon$ moves by half the learning rate, and a still smaller gradient moves it less. Both cases occur in the tiny model at step 1 ([run here], author evidence (local/historical artifact omitted)): of its 464 parameters, 416 move by approximately the learning rate, 36 have a gradient of exactly 0 and stay where they are (the weights and biases of four feed-forward units, two in the encoder and two in the decoder, whose ReLU output is 0 at every position of this batch), and 12 are the biases of the three attention key projections, whose gradient is zero in exact arithmetic (Part 9 derives this) and about $10^{-17}$ in floating point. So "Adam ignores the size of the gradient at step 1" is true for a gradient of $0.004$ and for one of $0.4$, and false for a gradient of 0.

**Three steps by hand for one scalar parameter.** Start at $\theta_0 = 1$ with a constant learning rate 0.001 and the gradients $+0.5$, $-0.2$, $+0.3$.

<!-- py:adam-by-hand -->
```python
import math

beta1, beta2, eps, lr = 0.9, 0.98, 1e-9, 0.001
theta, m, v = 1.0, 0.0, 0.0
for t, g in enumerate([0.5, -0.2, 0.3], start=1):
    m_new = beta1 * m + (1 - beta1) * g
    v_new = beta2 * v + (1 - beta2) * g * g
    print(f"step {t}, g = {g}")
    print(f"  m = 0.9 * {m:.6f} + 0.1 * {g} = {m_new:.6f}")
    print(f"  v = 0.98 * {v:.6f} + 0.02 * {g * g:.4f} = {v_new:.6f}")
    m, v = m_new, v_new
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    print(f"  m_hat = {m:.6f} / (1 - 0.9^{t}) = {m:.6f} / {1 - beta1 ** t:.6f} = {m_hat:.6f}")
    print(f"  v_hat = {v:.6f} / (1 - 0.98^{t}) = {v:.6f} / {1 - beta2 ** t:.6f} = {v_hat:.6f}")
    update = lr * m_hat / (math.sqrt(v_hat) + eps)
    print(f"  update = 0.001 * {m_hat:.6f} / (sqrt({v_hat:.6f}) + 1e-9) = {update:.9f}")
    print(f"  theta = {theta:.9f} - {update:.9f} = {theta - update:.9f}")
    theta -= update
```

**[run here]** Output:

<!-- out:adam-by-hand -->
```text
step 1, g = 0.5
  m = 0.9 * 0.000000 + 0.1 * 0.5 = 0.050000
  v = 0.98 * 0.000000 + 0.02 * 0.2500 = 0.005000
  m_hat = 0.050000 / (1 - 0.9^1) = 0.050000 / 0.100000 = 0.500000
  v_hat = 0.005000 / (1 - 0.98^1) = 0.005000 / 0.020000 = 0.250000
  update = 0.001 * 0.500000 / (sqrt(0.250000) + 1e-9) = 0.001000000
  theta = 1.000000000 - 0.001000000 = 0.999000000
step 2, g = -0.2
  m = 0.9 * 0.050000 + 0.1 * -0.2 = 0.025000
  v = 0.98 * 0.005000 + 0.02 * 0.0400 = 0.005700
  m_hat = 0.025000 / (1 - 0.9^2) = 0.025000 / 0.190000 = 0.131579
  v_hat = 0.005700 / (1 - 0.98^2) = 0.005700 / 0.039600 = 0.143939
  update = 0.001 * 0.131579 / (sqrt(0.143939) + 1e-9) = 0.000346814
  theta = 0.999000000 - 0.000346814 = 0.998653186
step 3, g = 0.3
  m = 0.9 * 0.025000 + 0.1 * 0.3 = 0.052500
  v = 0.98 * 0.005700 + 0.02 * 0.0900 = 0.007386
  m_hat = 0.052500 / (1 - 0.9^3) = 0.052500 / 0.271000 = 0.193727
  v_hat = 0.007386 / (1 - 0.98^3) = 0.007386 / 0.058808 = 0.125595
  update = 0.001 * 0.193727 / (sqrt(0.125595) + 1e-9) = 0.000546643
  theta = 0.998653186 - 0.000546643 = 0.998106543
```

Now the same three steps with `torch.optim.Adam`, printed to 15 decimal places beside the hand values.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py adam3
```

<!-- run:part6 adam3 -->
```text
theta_0 = 1.0, lr = 0.001, beta1 = 0.9, beta2 = 0.98, eps = 1e-09
step 1: g = +0.5
   m = 0.050000000000000   m_hat = 0.500000000000000
   v = 0.005000000000000   v_hat = 0.250000000000000
   update = 0.000999999998000
   theta by hand   = 0.999000000002000
   theta by torch  = 0.999000000002000
step 2: g = -0.2
   m = 0.025000000000000   m_hat = 0.131578947368421
   v = 0.005700000000000   v_hat = 0.143939393939394
   update = 0.000346813961012
   theta by hand   = 0.998653186040988
   theta by torch  = 0.998653186040988
step 3: g = +0.3
   m = 0.052500000000000   m_hat = 0.193726937269373
   v = 0.007386000000000   v_hat = 0.125595157121480
   update = 0.000546642714745
   theta by hand   = 0.998106543326243
   theta by torch  = 0.998106543326243
```

The hand value and the `torch` value agree in every printed digit at all three steps. Step 1 also shows the special case: the update is 0.001 (minus a trace from $\epsilon$) although the gradient was 0.5. At step 2 the gradient is negative but `m_hat` is positive, so Adam still lowers the parameter. This is an uphill direction for the current loss with respect to that parameter. Later steps follow the gradient history and need not lower the current batch loss.

**Check yourself.** Without bias correction, how large would the first update be? *(Use $m_1 = 0.05$ and $v_1 = 0.005$ directly: $0.001\cdot 0.05/\sqrt{0.005} = 0.001 \cdot 0.05/0.070711 = 0.000707$. With correction it is 0.001. The uncorrected ratio is $(1-\beta_1)/\sqrt{1-\beta_2} = 0.1/0.141421 = 0.707$; with PyTorch's default $\beta_2 = 0.999$ it would be $0.1/0.031623 = 3.16$, a first step three times too large.)*

## 6.10 `make_optimizer_and_scheduler`, line by line

<!-- lbl:code/transformer.py:322-324 -->
```python


def make_optimizer_and_scheduler(model, d_model=512, warmup=4000, factor=1.0):
```

**Say it aloud.** "Define make optimizer and scheduler, taking model, d model equal to 512, warmup equal to 4000, factor equal to one point zero." Lines 322 and 323 are the two blank lines between functions. The function builds two objects and returns both.

<!-- lbl:code/transformer.py:325-326 -->
```python
    """Adam(beta1=0.9, beta2=0.98, eps=1e-9) + the warmup/inverse-sqrt schedule.
    LambdaLR multiplies the base lr (1.0) by noam_lr(step)."""
```

**Lines 325–326.** The docstring states the paper's three Adam numbers and the one fact that §6.10 must explain: "LambdaLR multiplies the base lr (1.0) by noam_lr(step)".

<!-- lbl:code/transformer.py:327-327 -->
```python
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
```

**Say it aloud.** "opt equals torch dot optim dot Adam of model dot parameters, with l r equal to one point zero, betas equal to the pair zero point nine and zero point nine eight, and eps equal to one e minus nine."

- `model.parameters()` yields every trainable tensor of the model. The optimizer keeps a reference to each one, so that `opt.step()` can change them later. `len(list(model.parameters()))` counts them; the block below prints the count for the tiny model.
- `betas=(0.9, 0.98)` is a **tuple**: an ordered pair, $(\beta_1, \beta_2)$.
- `1e-9` is Python's way to write $10^{-9}$.
- `lr=1.0` is the **base learning rate**. It looks far too large. It is never used as it stands; the next line explains.

<!-- lbl:code/transformer.py:328-329 -->
```python
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: noam_lr(s + 1, d_model, warmup, factor))
```

**Say it aloud.** "sched equals torch dot optim dot l r scheduler dot Lambda L R of opt, and a lambda that takes s and returns noam l r of s plus one, d model, warmup, factor."

**`lambda`.** `lambda s: expression` makes a small function without a name. It takes `s` and returns the value of the expression. The names `d_model`, `warmup` and `factor` inside it are the arguments of the enclosing function; the lambda remembers them.

**Parameter group.** A parameter group is a collection of parameter tensors that share optimizer settings, such as the learning rate and `betas`. Passing `model.parameters()` here creates one group. `opt.param_groups[0]` is the dictionary holding its parameters and settings.

**`LambdaLR`.** [from docs] [`torch.optim.lr_scheduler.LambdaLR`](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html): "The learning rate of each parameter group is set to the initial lr times a given function." The function receives "an integer parameter epoch". The scheduler keeps a counter that starts at 0 and rises by 1 at each `sched.step()`. The learning rate in use is

$$\text{lr} = \text{base lr} \times \text{lambda}(\text{counter}) = 1.0 \times \text{noam\_lr}(\text{counter} + 1)$$

**Why the base is 1.0.** Eq. 3 gives the learning rate itself, not a multiplier. `LambdaLR` can only multiply. Multiplying by 1.0 changes nothing, so the product *is* Eq. 3. A base of 0.001 would make every learning rate a thousand times too small.

**Why `s + 1`.** The counter starts at 0, and the paper's first step is step 1. With `s + 1`, the first update uses `noam_lr(1)`, the second `noam_lr(2)`, and so on. (Line 320 would also have saved step 0 from a division by zero, but then steps 0 and 1 would share one value and the whole schedule would lag one step.)

<!-- lbl:code/transformer.py:330-330 -->
```python
    return opt, sched
```

**Line 330.** `return opt, sched` returns a tuple of two objects. The caller unpacks it: `opt, sched = make_optimizer_and_scheduler(...)`.

Watch the learning rate that the optimizer holds while the scheduler steps:

<!-- py:lambdalr -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import warnings
import common
from transformer import make_optimizer_and_scheduler, noam_lr

model = common.tiny_model()
opt, sched = make_optimizer_and_scheduler(model, d_model=4, warmup=400)
print("parameter tensors given to Adam:", len(opt.param_groups[0]["params"]))
print("betas:", opt.param_groups[0]["betas"], " eps:", opt.param_groups[0]["eps"],
      " base lr:", opt.param_groups[0]["initial_lr"])
for k in range(3):
    lr = opt.param_groups[0]["lr"]
    print(f"after {k} sched.step() calls: lr = {lr:.6e}   noam_lr({k + 1}, 4, 400) = {noam_lr(k + 1, 4, 400):.6e}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # this demo steps the scheduler without opt.step()
        sched.step()
```

**[run here]** Output:

<!-- out:lambdalr -->
```text
parameter tensors given to Adam: 43
betas: (0.9, 0.98)  eps: 1e-09  base lr: 1.0
after 0 sched.step() calls: lr = 6.250000e-05   noam_lr(1, 4, 400) = 6.250000e-05
after 1 sched.step() calls: lr = 1.250000e-04   noam_lr(2, 4, 400) = 1.250000e-04
after 2 sched.step() calls: lr = 1.875000e-04   noam_lr(3, 4, 400) = 1.875000e-04
```

For the tiny model $d = 4$, so $d^{-0.5} = 0.5$ and the first learning rate is $0.5 \cdot 1 \cdot 400^{-1.5} = 0.5/8000 = 0.0000625$. The printed first value agrees.

**A common mistake.** Building the optimizer with a "normal" learning rate, for example `lr=1e-3`, and keeping the scheduler. The schedule is then multiplied by 0.001 and the model hardly moves:

<!-- py:base-lr-mistake -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import common
from transformer import noam_lr

model = common.tiny_model()
opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)   # WRONG base
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: noam_lr(s + 1, 4, 400))
print(f"lr in use      = {opt.param_groups[0]['lr']:.6e}")
print(f"Eq. 3 at step 1 = {noam_lr(1, 4, 400):.6e}")
```

**[run here]** Output:

<!-- out:base-lr-mistake -->
```text
lr in use      = 6.250000e-08
Eq. 3 at step 1 = 6.250000e-05
```

No error and no warning appears. Only printing the learning rate reveals it. That is one reason the training script prints `lr` in every log line.


---

## 6.11 The training script, line by line: the task and the data

The file `code/02_train_reverse_task.py` is 118 lines. It uses every function of this lesson. Several blocks below load it with `part6.load_reverse_script()`. A file whose name starts with a digit cannot be named in an `import` statement, so that helper loads it by its path with `importlib` ([from docs] [`importlib.util.spec_from_file_location`](https://docs.python.org/3/library/importlib.html#importlib.util.spec_from_file_location)). Loading the file runs lines 1 to 59 and defines its functions. It does not train: line 117 prevents that.

<!-- lbl:code/02_train_reverse_task.py:1-5 -->
```python
"""
02_train_reverse_task.py -- Train the full encoder-decoder Transformer on a toy
"translation" task: reverse a sequence of digits.

    source:  3 9 4 1 7        target:  7 1 4 9 3
```

**Lines 1–5.** The file opens with a docstring for the whole module. It names the task: the input is a sequence of digits, and the correct output is the same digits in the opposite order.

<!-- lbl:code/02_train_reverse_task.py:6-10 -->
```python

This small task uses the encoder, cross-attention and autoregressive decoder.
The recorded run shows an anti-diagonal in the averaged final cross-attention.
Correct reversal need not use that pattern: encoder states can mix positions.
Trains in ~1-2 minutes on a laptop CPU.
```

**Lines 6–10. Why the reverse task is a good first test.** The docstring names the three large parts of the model and distinguishes the recorded attention pattern from a requirement. The encoder must represent the whole input, because the first output digit is the *last* input digit. Output position 1 needs the digit from input position $n$, and output position 2 needs the digit from input position $n-1$. This run learns an **anti-diagonal** in the final layer's cross-attention averaged over heads (a line from the top right to the bottom left), consistent with reading digits in reverse order. Correct reversal does not require that pattern: cross-attention reads encoder representations, which can already mix information from different input positions. Check success with the generated digits, not with the attention map alone. The decoder must generate **autoregressively**: one token at a time, each from the tokens before it. Three more properties make it a good *first* test. The data is generated in memory, so no download can fail. Every answer is checked exactly, so the score needs no judgment. And a model with a bug in a mask or in the positions fails visibly, where a real translation model would only become a little worse.

<!-- lbl:code/02_train_reverse_task.py:11-14 -->
```python

Run:
    python code/02_train_reverse_task.py
"""
```

**Lines 11–14.** The run command, and the end of the docstring. §6.14 runs it.

<!-- lbl:code/02_train_reverse_task.py:15-18 -->
```python

import time

import torch
```

**Lines 15–18.** `import time` loads Python's clock functions. `import torch` loads PyTorch. Blank lines separate the standard library from installed packages, a convention of the Python style guide.

<!-- lbl:code/02_train_reverse_task.py:19-22 -->
```python

from transformer import (Transformer, TransformerConfig, beam_search,
                         count_parameters, greedy_decode, label_smoothed_loss,
                         make_optimizer_and_scheduler)
```

**Say it aloud.** "From transformer import Transformer, Transformer Config, beam search, count parameters, greedy decode, label smoothed loss, make optimizer and scheduler." The parentheses let one import statement continue over three lines. `transformer` is `code/transformer.py`: Python finds it because the directory of the script that is run (`code/`) is first on the module search path. Seven names arrive. Five were taught in this lesson and in Parts 1 to 5 (`Transformer`, `TransformerConfig`, `count_parameters`, `label_smoothed_loss`, `make_optimizer_and_scheduler`), and `greedy_decode` and `beam_search` belong to Part 7.

<!-- lbl:code/02_train_reverse_task.py:23-24 -->
```python

torch.manual_seed(0)
```

**Say it aloud.** "torch dot manual seed of zero." [from docs] [`torch.manual_seed`](https://docs.pytorch.org/docs/stable/generated/torch.manual_seed.html): "Sets the seed for generating random numbers on all devices." Random numbers in a computer come from a formula that starts from a **seed**. The same seed gives the same sequence. Every run of the script on the same machine with the same PyTorch version therefore creates the same initial weights and the same batches, and prints the same losses. (Across PyTorch versions or processor types the last digits can differ: [from docs] the [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) note says "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms.") **Without this line** two runs print different numbers, and you cannot tell a real change from chance.

<!-- lbl:code/02_train_reverse_task.py:25-29 -->
```python

# Vocabulary: 0 = PAD, 1 = BOS (start), 2 = EOS (end), 3..12 = digits 0..9
PAD, BOS, EOS, OFFSET = 0, 1, 2, 3
VOCAB = OFFSET + 10
MIN_LEN, MAX_LEN = 3, 10
```

**Lines 25–29. The vocabulary.**

- Line 27 assigns four names at once (**tuple unpacking**): `PAD = 0`, `BOS = 1`, `EOS = 2`, `OFFSET = 3`. Names in capitals are constants by convention.
- A digit `d` is stored as the token id `d + OFFSET`. Digit 0 is token 3; digit 9 is token 12. Token ids 0, 1 and 2 are reserved for the three special tokens.
- Line 28: `VOCAB = OFFSET + 10` is 13. This is `V`.
- Line 29: a sequence has at least 3 and at most 10 digits.

<!-- lbl:code/02_train_reverse_task.py:30-34 -->
```python


def make_batch(batch_size):
    """Random digit strings of random length, padded. Returns
    src (B, S), tgt_in (B, T) = [BOS, y1..yn], tgt_out (B, T) = [y1..yn, EOS]."""
```

**Say it aloud.** "Define make batch, taking batch size." The docstring names the three tensors it returns and their shapes. `src` is `(B, S)`. `tgt_in` is `[BOS, y1..yn]`, the decoder input. `tgt_out` is `[y1..yn, EOS]`, the correct answers.

<!-- lbl:code/02_train_reverse_task.py:35-35 -->
```python
    lens = torch.randint(MIN_LEN, MAX_LEN + 1, (batch_size,))
```

**Say it aloud.** "lens equals torch dot randint from MIN LEN to MAX LEN plus one, with shape batch size." [from docs] [`torch.randint`](https://docs.pytorch.org/docs/stable/generated/torch.randint.html): "Returns a tensor filled with random integers generated uniformly between low (inclusive) and high (exclusive)." The upper limit is *excluded*, so `MAX_LEN + 1` is needed to make length 10 possible. `(batch_size,)` is a tuple with one element: the result has one axis. `lens[b]` is the number of digits of sequence `b`.

<!-- lbl:code/02_train_reverse_task.py:36-38 -->
```python
    src = torch.full((batch_size, MAX_LEN), PAD)
    tgt_in = torch.full((batch_size, MAX_LEN + 1), PAD)
    tgt_out = torch.full((batch_size, MAX_LEN + 1), PAD)
```

**Lines 36–38.** `torch.full(shape, value)` makes a tensor of that shape with every entry equal to `value`. All three tensors start full of `PAD` (0). The real tokens are written over the padding next; what is not overwritten stays padding. `src` has `MAX_LEN` = 10 columns. The two targets have `MAX_LEN + 1` = 11 columns, because each holds up to 10 digits *and* one special token.

<!-- lbl:code/02_train_reverse_task.py:39-39 -->
```python
    for b, n in enumerate(lens.tolist()):
```

**Say it aloud.** "For b and n in enumerate of lens dot tolist." `lens.tolist()` turns the tensor into a Python list of integers. `enumerate` pairs each item with its position: `b` is the row number and `n` is that row's length. [from docs] [`enumerate`](https://docs.python.org/3/library/functions.html#enumerate) "returns a tuple containing a count (from start which defaults to 0) and the values obtained from iterating over iterable."

<!-- lbl:code/02_train_reverse_task.py:40-41 -->
```python
        digits = torch.randint(0, 10, (n,)) + OFFSET
        rev = digits.flip(0)
```

**Line 40.** `torch.randint(0, 10, (n,))` draws `n` digits from 0 to 9. `+ OFFSET` adds 3 to each, which turns digits into token ids 3 to 12. **Line 41.** `digits.flip(0)` reverses the order along axis 0. [from docs] [`torch.flip`](https://docs.pytorch.org/docs/stable/generated/torch.flip.html): "Reverse the order of an n-D tensor along given axis in dims." `rev` is the correct answer.

<!-- lbl:code/02_train_reverse_task.py:42-42 -->
```python
        src[b, :n] = digits
```

**Say it aloud.** "src at row b, columns up to n, equals digits." The slice `:n` means columns 0 to `n-1`. The digits go at the start of the row; columns `n` to 9 stay `PAD`.

<!-- lbl:code/02_train_reverse_task.py:43-44 -->
```python
        tgt_in[b, 0] = BOS
        tgt_in[b, 1:n + 1] = rev                 # "shifted right" decoder input
```

**Lines 43–44. The decoder input.** Column 0 gets `BOS`. Columns 1 to `n` get the reversed digits (`1:n + 1` means columns 1 to `n`). The comment calls this "shifted right": each answer token sits one column to the right of where it sits in `tgt_out`.

<!-- lbl:code/02_train_reverse_task.py:45-46 -->
```python
        tgt_out[b, :n] = rev                     # what we want it to predict
        tgt_out[b, n] = EOS
```

**Lines 45–46. The answers.** Columns 0 to `n-1` get the reversed digits. Column `n` gets `EOS`. The model must learn to produce `EOS` after the last digit; that is how it says "the output ends here".

<!-- lbl:code/02_train_reverse_task.py:47-47 -->
```python
    return src, tgt_in, tgt_out
```

**Line 47.** The function returns the three tensors as a tuple.

A printed example with two sequences. Read it column by column.

<!-- py:make-batch -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import part6

rev = part6.load_reverse_script()
print("PAD, BOS, EOS, OFFSET, VOCAB =", rev.PAD, rev.BOS, rev.EOS, rev.OFFSET, rev.VOCAB)
torch.manual_seed(0)
src, tgt_in, tgt_out = rev.make_batch(2)
print("src     shape", tuple(src.shape), "dtype", src.dtype)
print("tgt_in  shape", tuple(tgt_in.shape))
print("tgt_out shape", tuple(tgt_out.shape))
for b in range(2):
    print(f"row {b}: src     = {src[b].tolist()}")
    print(f"       tgt_in  = {tgt_in[b].tolist()}")
    print(f"       tgt_out = {tgt_out[b].tolist()}")
    print(f"       digits in: {rev.show(src[b].tolist())}   digits out: {rev.show(tgt_out[b].tolist())}")
print("real target positions:", int((tgt_out != rev.PAD).sum()), "of", tgt_out.numel())
```

**[run here]** Output:

<!-- out:make-batch -->
```text
PAD, BOS, EOS, OFFSET, VOCAB = 0 1 2 3 13
src     shape (2, 10) dtype torch.int64
tgt_in  shape (2, 11)
tgt_out shape (2, 11)
row 0: src     = [6, 3, 6, 12, 10, 6, 10, 0, 0, 0]
       tgt_in  = [1, 10, 6, 10, 12, 6, 3, 6, 0, 0, 0]
       tgt_out = [10, 6, 10, 12, 6, 3, 6, 2, 0, 0, 0]
       digits in: 3 0 3 9 7 3 7   digits out: 7 3 7 9 3 0 3
row 1: src     = [6, 4, 9, 9, 12, 11, 9, 9, 11, 7]
       tgt_in  = [1, 7, 11, 9, 9, 11, 12, 9, 9, 4, 6]
       tgt_out = [7, 11, 9, 9, 11, 12, 9, 9, 4, 6, 2]
       digits in: 3 1 6 6 9 8 6 6 8 4   digits out: 4 8 6 6 8 9 6 6 1 3
real target positions: 19 of 22
```

In each row, `tgt_in` is `tgt_out` moved one column to the right with `BOS` (1) in front, and `tgt_out` ends with `EOS` (2) where `tgt_in` has its last digit. Zeros are padding. The last line counts the positions that `label_smoothed_loss` will keep.

**A common mistake.** Feeding `tgt_out` to the decoder as its input. The decoder then sees at position $t$ the token it must predict at position $t$, and it learns to copy. The training loss falls fast and generation fails, because at generation time no answer is available. The causal mask (Part 2) cannot prevent this: it hides *later* positions, and here the answer sits at the *same* position.

<!-- lbl:code/02_train_reverse_task.py:48-50 -->
```python


def show(ids):
```

**Lines 48–50.** `show(ids)` turns a list of token ids back into readable digits.

<!-- lbl:code/02_train_reverse_task.py:51-54 -->
```python
    out = []
    for t in ids:
        if t == EOS:
            break
```

**Lines 51–54.** `out` starts as an empty list. The loop reads the ids in order. `break` leaves the loop at the first `EOS`: everything after the end marker is ignored.

<!-- lbl:code/02_train_reverse_task.py:55-57 -->
```python
        if t >= OFFSET:
            out.append(str(t - OFFSET))
    return " ".join(out)
```

**Lines 55–57.** An id of 3 or more is a digit; `t - OFFSET` recovers the digit and `str` makes it text. Ids 0 and 1 (`PAD`, `BOS`) are skipped. `" ".join(out)` glues the texts together with one space between them. The block above used `show` for its "digits in" and "digits out" columns.

## 6.12 The training script, line by line: the model and the loop

<!-- lbl:code/02_train_reverse_task.py:58-62 -->
```python


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"   # a GPU just makes this faster
    print(f"device: {device}")
```

**Lines 58–62.** `main()` holds the program. Line 61 is a **conditional expression**: `device` is the text `"cuda"` when an NVIDIA GPU is usable, else `"cpu"`. A **device** is the place where tensors live and where the arithmetic runs. Line 62 prints it with an **f-string**: text with an `f` before the opening quote, in which `{device}` is replaced by the value of `device`.

<!-- lbl:code/02_train_reverse_task.py:63-65 -->
```python
    cfg = TransformerConfig(src_vocab=VOCAB, tgt_vocab=VOCAB, d_model=64,
                            n_layers=2, n_heads=4, d_ff=256, dropout=0.1,
                            max_len=64)
```

**Lines 63–65. The model's configuration.** Both vocabularies have 13 tokens. `d_model=64`: each token is a vector of 64 numbers (the paper's base model uses 512). `n_layers=2` encoder layers and 2 decoder layers (paper: 6). `n_heads=4` attention heads (paper: 8). `d_ff=256`, the inner size of the feed-forward layers (paper: 2048). `dropout=0.1`, the paper's $P_{drop}$ (§5.4). `max_len=64`: positions 0 to 63 have a positional encoding. Part 1 teaches `TransformerConfig`.

<!-- lbl:code/02_train_reverse_task.py:66-67 -->
```python
    model = Transformer(cfg).to(device)
    print(f"model: {count_parameters(model):,} parameters")
```

**Line 66.** `Transformer(cfg)` builds the model with random initial weights (Part 5). `.to(device)` moves all its parameters to the device and returns the model. **Line 67.** `count_parameters(model)` adds up the sizes of all trainable tensors. The format `:,` writes an integer with a comma every three digits ([from docs] [format specification mini-language](https://docs.python.org/3/library/string.html#formatspec)).

<!-- lbl:code/02_train_reverse_task.py:68-73 -->
```python

    # The paper's schedule with a shorter warmup (400 instead of 4000) for this
    # short run. With d_model=64 the formula already peaks at a fairly large LR
    # (64^-0.5 * 400^-0.5 = 6.25e-3), which a tiny model handles well; use the
    # `factor` argument to scale the whole schedule up or down if needed.
    opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, warmup=400, factor=1.0)
```

**Lines 68–73.** The comment explains two choices. The warmup is 400 steps, not 4,000, because the whole run is 2,500 steps. The peak learning rate is then $64^{-0.5}\cdot 400^{-0.5} = 0.00625$, the value derived in §6.8. Line 73 calls the function of §6.10 with the model's own `d_model`.

<!-- lbl:code/02_train_reverse_task.py:74-76 -->
```python

    steps, t0 = 2500, time.time()
    for step in range(1, steps + 1):
```

**Lines 74–76.** Two names are assigned at once: `steps = 2500` and `t0 = time.time()`. [from docs] [`time.time`](https://docs.python.org/3/library/time.html#time.time): "Return the time in seconds since the epoch as a floating-point number." `t0` is the start time. `range(1, steps + 1)` counts 1, 2, …, 2500: the upper limit is excluded, so `+ 1` is needed. Each pass through the loop body is one **training step**.

<!-- lbl:code/02_train_reverse_task.py:77-77 -->
```python
        model.train()
```

**Say it aloud.** "model dot train." [from docs] [`torch.nn.Module.train`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train): "Set the module in training mode." It changes no weight. It sets a flag that a few layers read. In this model the layer is **dropout**: in training mode it sets each of its inputs to zero with probability 0.1 (about 10 % of them, chosen anew at every call) and multiplies the others by $1/(1-0.1) = 1.111$, so that the average size of its output stays the same; in evaluation mode it does nothing.

**Why the line is inside the loop.** `greedy_decode` (line 87) calls `model.eval()` and leaves the model in evaluation mode. Without line 77 inside the loop, every step after the first evaluation would train without dropout.

<!-- py:train-eval-mode -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import part6
from transformer import Transformer, TransformerConfig, greedy_decode

rev = part6.load_reverse_script()
torch.manual_seed(0)
cfg = TransformerConfig(src_vocab=13, tgt_vocab=13, d_model=64, n_layers=2, n_heads=4,
                        d_ff=256, dropout=0.1, max_len=64)
model = Transformer(cfg)
src, tgt_in, tgt_out = rev.make_batch(4)
model.train()
a, b = model(src, tgt_in), model(src, tgt_in)
print("train mode, same input twice, largest difference:", round((a - b).abs().max().item(), 4))
model.eval()
a, b = model(src, tgt_in), model(src, tgt_in)
print("eval mode,  same input twice, largest difference:", (a - b).abs().max().item())
model.train()
greedy_decode(model, src, 12, rev.BOS, rev.EOS)
print("model.training after greedy_decode:", model.training)
```

**[run here]** Output:

<!-- out:train-eval-mode -->
```text
train mode, same input twice, largest difference: 2.2866
eval mode,  same input twice, largest difference: 0.0
model.training after greedy_decode: False
```

<!-- lbl:code/02_train_reverse_task.py:78-78 -->
```python
        src, tgt_in, tgt_out = (t.to(device) for t in make_batch(64))
```

**Say it aloud.** "src, tgt in, tgt out equal t dot to device, for t in make batch of 64." `make_batch(64)` returns three tensors. The expression in parentheses is a **generator expression**: it moves each tensor to the device in turn. The three results are unpacked into three names. Each step draws a new random batch, without checking for repeated batches or sequences. Random sampling does not guarantee that an input is new.

<!-- lbl:code/02_train_reverse_task.py:79-79 -->
```python
        logits = model(src, tgt_in)                         # teacher forcing
```

**Say it aloud.** "logits equals model of src and tgt in." Calling the model runs `Transformer.forward` (Part 5). Input shapes: `src` `(64, 10)`, `tgt_in` `(64, 11)`. Output: `logits` `(64, 11, 13)`. The decoder receives the **shifted** target `tgt_in`, never `tgt_out`. The comment says "teacher forcing" (§6.1).

<!-- lbl:code/02_train_reverse_task.py:80-80 -->
```python
        loss = label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=PAD)
```

**Line 80.** §6.5, with the paper's $\epsilon = 0.1$. `logits` are scored against `tgt_out`. The result `loss` is a scalar tensor that remembers how it was computed.

<!-- lbl:code/02_train_reverse_task.py:81-81 -->
```python
        opt.zero_grad()
```

**Say it aloud.** "opt dot zero grad." Every parameter tensor has a companion, `.grad`, that holds its gradient. [from docs] [`Optimizer.zero_grad`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html): "Reset the gradients of all optimized torch.Tensor s." By default it sets them to `None`. **Why the line is there:** [from docs] [`torch.Tensor.backward`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) "accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it." "Accumulates" means *adds to what is already there*. The first three lines of the `ablations` transcript in §6.5 show it: with `zero_grad` the gradient of the traced weight is the same number after each of two backward calls; without it the second call leaves exactly twice the number. A training loop without this line uses the sum of all gradients since the start.

<!-- lbl:code/02_train_reverse_task.py:82-82 -->
```python
        loss.backward()
```

**Say it aloud.** "loss dot backward." This one call computes, for every parameter $\theta$ of the model, the gradient $\partial\,\text{loss}/\partial\theta$ ("the partial derivative of the loss with respect to theta"), and stores it in that parameter's `.grad`. It changes no parameter. PyTorch recorded every operation of the forward pass; `backward` walks that record from the loss back to the parameters and applies the chain rule at each operation. Parts [8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [9](00_transformer_line_by_line_9_backward_pass_part_2.md) derive each of those steps by hand, and [Chapter 15](15_backprop_by_hand.md) is the faster treatment.

<!-- py:backward-fills-grad -->
```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import common
from transformer import label_smoothed_loss

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
w = dict(model.named_parameters())["decoder.layers.0.ffn.w_2.weight"]
print("before backward: w.grad is", w.grad)
loss = label_smoothed_loss(model(src, tgt_in), tgt_out)
before = w.detach().clone()
loss.backward()
print("after backward : w.grad has shape", tuple(w.grad.shape), "and w.grad[0, 0] =", round(w.grad[0, 0].item(), 9))
print("backward changed the weights:", not bool((w.detach() == before).all()))
```

**[run here]** Output:

<!-- out:backward-fills-grad -->
```text
before backward: w.grad is None
after backward : w.grad has shape (4, 8) and w.grad[0, 0] = 0.004314356
backward changed the weights: False
```

**Why the last digits differ from the `ablations` transcript.** This block prints `0.004314356`. The `ablations` transcript in §6.5 and the trace in §6.13 print `0.004314352` for the same weight. Neither is a mistake. This block uses the model as it is built, in 32-bit floats, which carry about 7 significant digits; the other two convert the model to 64-bit floats first (about 16 digits). These two measured gradients agree in their first six significant digits. Storage precision does not guarantee that many correct digits after a computation: cancellation and accumulated rounding can cause larger errors. Check the number type and the sensitivity of the calculation when interpreting a discrepancy.

**Gradient clipping is not in this script.** Many training loops add a line between `backward` and `step` that limits the total size of the gradient, [`torch.nn.utils.clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) ([from docs] "Clip the gradient norm of an iterable of parameters."). This script has no such line, and the paper does not mention clipping. [Chapter 18](18_optimization_deep_dive.md) tests it.

<!-- lbl:code/02_train_reverse_task.py:83-83 -->
```python
        opt.step()
```

**Say it aloud.** "opt dot step." [from docs] [`Optimizer.step`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html): "Perform a single optimization step to update parameter." Adam reads each parameter's `.grad`, updates that parameter's $m$ and $v$, and changes the parameter by the rule of §6.9, with the learning rate that the scheduler last set. This is the only line of the loop that changes the model.

<!-- lbl:code/02_train_reverse_task.py:84-84 -->
```python
        sched.step()
```

**Say it aloud.** "sched dot step." The scheduler's counter rises by 1 and the optimizer's learning rate is set to the value for the *next* step. **The order matters.** [from docs] The [`torch.optim` page](https://docs.pytorch.org/docs/stable/optim.html) says "Learning rate scheduling should be applied after optimizer's update", and warns that the other order "will skip the first value of the learning rate schedule".

**The six lines as one sentence.** Forward (79), score (80), clear old gradients (81), compute new gradients (82), change the parameters (83), prepare the next learning rate (84). `zero_grad` may stand anywhere after the previous `step` and before `backward`.

## 6.13 One complete training step, every number, for one parameter

Now follow one number through lines 79 to 84. The parameter is one weight of the tiny model: row 0, column 0 of `decoder.layers.0.ffn.w_2.weight`, the second linear layer of the decoder's feed-forward block (Part 4). The model is converted to 64-bit floats for this trace, so that Python's hand arithmetic can match PyTorch in every printed digit. The optimizer is `make_optimizer_and_scheduler(model, 4, warmup=400)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py step-trace
```

<!-- run:part6 step-trace -->
```text
parameter: decoder.layers.0.ffn.w_2.weight[0, 0]   (float64 copy of the tiny model)
--- training step 1 ---
loss                  = 2.160648895462
value before          = -0.127856850624
gradient              = 0.004314352035
learning rate (torch) = 6.250000000000e-05
learning rate (hand)  = 6.250000000000e-05
m (torch)             = 4.314352034742e-04
m (hand)              = 4.314352034742e-04
v (torch)             = 3.722726695937e-07
v (hand)              = 3.722726695937e-07
m_hat (hand)          = 4.314352034742e-03
v_hat (hand)          = 1.861363347968e-05
update (hand)         = 6.249998551347e-05
value after (torch)   = -0.127919350610
value after (hand)    = -0.127919350610
lr for the next step  = 1.250000000000e-04
--- training step 2 ---
loss                  = 2.159630146248
value before          = -0.127919350610
gradient              = 0.004347468768
learning rate (torch) = 1.250000000000e-04
learning rate (hand)  = 1.250000000000e-04
m (torch)             = 8.230385598941e-04
m (hand)              = 8.230385598941e-04
v (torch)             = 7.428369099197e-07
v (hand)              = 7.428369099197e-07
m_hat (hand)          = 4.331781894180e-03
v_hat (hand)          = 1.875850782625e-05
update (hand)         = 1.250193826603e-04
value after (torch)   = -0.128044369992
value after (hand)    = -0.128044369992
lr for the next step  = 1.875000000000e-04
```

Now the same step by hand. The only inputs to the hand calculation taken from PyTorch are the value before and the gradient. Everything else is arithmetic. The block selects `param` from the same `model` used for the forward pass and optimizer. Change `name` and `index` to trace another entry. After constructing `model`, `[(n, tuple(p.shape)) for n, p in model.named_parameters()]` lists the valid names and shapes. Use one index per tensor axis; a bias vector needs a one-element tuple such as `(0,)`.

<!-- py:step-by-hand -->
```python
import math
import sys
sys.path.insert(0, "code/transformer_lbl")
import common
from transformer import label_smoothed_loss, make_optimizer_and_scheduler

model = common.tiny_model().double()
model.train()
name, index = "decoder.layers.0.ffn.w_2.weight", (0, 0)  # change these for your trace
param = dict(model.named_parameters())[name]           # (D, D_ff) for this weight
src, tgt_in, tgt_out = common.tiny_batch()              # (1, 4), (1, 3), (1, 3)
opt, sched = make_optimizer_and_scheduler(model, model.cfg.d_model, warmup=400)
theta = param[index].item()                           # value before the update
loss = label_smoothed_loss(model(src, tgt_in), tgt_out) # scalar
opt.zero_grad()
loss.backward()
g = param.grad[index].item()                          # gradient of this same parameter
print(f"value before theta = {theta:.12f}")
print(f"gradient g         = {g:.12f}")

lr = 4 ** -0.5 * min(1 ** -0.5, 1 * 400 ** -1.5)        # Eq. 3 at step 1, d_model = 4
print(f"lr = 0.5 * min(1, 1/8000) = 0.5 * {400 ** -1.5:.9f} = {lr:.9f}")

m = 0.9 * 0.0 + 0.1 * g
v = 0.98 * 0.0 + 0.02 * g * g
print(f"m = 0.1 * g = {m:.12e}")
print(f"v = 0.02 * g * g = 0.02 * {g * g:.12e} = {v:.12e}")
m_hat = m / (1 - 0.9)
v_hat = v / (1 - 0.98)
print(f"m_hat = m / 0.1 = {m_hat:.12e}        (equal to g)")
print(f"v_hat = v / 0.02 = {v_hat:.12e}       (equal to g * g)")
update = lr * m_hat / (math.sqrt(v_hat) + 1e-9)
print(f"sqrt(v_hat) = {math.sqrt(v_hat):.12e}   (equal to |g|)")
print(f"update = lr * m_hat / (sqrt(v_hat) + 1e-9) = {update:.12e}")
print(f"value after = {theta:.12f} - {update:.12e} = {theta - update:.12f}")
opt.step()
print(f"PyTorch's value after = {param[index].item():.12f}")
print(f"update / lr = {update / lr:.9f}")
```

**[run here]** Output:

<!-- out:step-by-hand -->
```text
value before theta = -0.127856850624
gradient g         = 0.004314352035
lr = 0.5 * min(1, 1/8000) = 0.5 * 0.000125000 = 0.000062500
m = 0.1 * g = 4.314352034742e-04
v = 0.02 * g * g = 0.02 * 1.861363347968e-05 = 3.722726695937e-07
m_hat = m / 0.1 = 4.314352034742e-03        (equal to g)
v_hat = v / 0.02 = 1.861363347968e-05       (equal to g * g)
sqrt(v_hat) = 4.314352034742e-03   (equal to |g|)
update = lr * m_hat / (sqrt(v_hat) + 1e-9) = 6.249998551347e-05
value after = -0.127856850624 - 6.249998551347e-05 = -0.127919350610
PyTorch's value after = -0.127919350610
update / lr = 0.999999768
```

**Read the result.** The gradient is positive: raising this weight raises the loss. Adam therefore lowers the weight. The distance is the learning rate times a factor that is 1 minus a trace (the last line), exactly as §6.9 predicted for a first step. The hand value and PyTorch's value agree in all 12 printed decimals. Step 2 in the transcript shows the general case: $m$ and $v$ now mix two gradients, the learning rate has doubled, and the hand value again equals PyTorch's.

The loss printed at step 2 is lower than at step 1. One step with a learning rate of 0.0000625 moved parameters whose gradient magnitudes are much larger than Adam's epsilon by about that amount (§6.9 names the exceptions), and that was enough to lower the loss in its third decimal place: 2.160649 − 2.159630 = 0.001019.

## 6.14 The training script, line by line: logging, evaluation, the look inside

<!-- lbl:code/02_train_reverse_task.py:85-89 -->
```python
        if step % 250 == 0:
            src, _, tgt_out = (t.to(device) for t in make_batch(256))
            pred = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)[:, 1:]
            exact = sum(show(p.tolist()) == show(t.tolist())
                        for p, t in zip(pred, tgt_out)) / len(src)
```

**Line 85.** `%` is the remainder of a division. `step % 250 == 0` is true at steps 250, 500, …, 2500: ten times. **Line 86.** A newly sampled batch of 256 sequences for evaluation. Sampling is independent of training and does not exclude inputs seen during training. The underscore `_` is a name for a value that will not be used: the decoder input is not needed, because the model must now generate by itself. Note that this line overwrites `src` and `tgt_out`; the `loss` printed below is still the training loss of line 80.

**Line 87.** `greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)` generates up to 12 tokens for each source sequence: `BOS`, up to 10 digits, `EOS`. At each position it takes the token with the highest logit. [Part 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) teaches every line of it. The result starts with the `BOS` column; `[:, 1:]` ("all rows, columns from 1 on") removes that column.

**Lines 88–89. Exact match.** `zip(pred, tgt_out)` pairs each predicted row with its correct row. `show(...)` turns each into text, cut at `EOS`. `==` gives `True` when the displayed digit strings match exactly: one wrong digit makes the comparison false. `sum` over `True`/`False` values counts the `True` ones, because Python treats `True` as 1. Dividing by `len(src)`, the number of rows, gives the fraction of displayed digit strings that match exactly. `show` ignores `PAD` and `BOS`, stops at `EOS`, and does not require an `EOS` to have been emitted. This metric does not establish correct special-token generation.

<!-- lbl:code/02_train_reverse_task.py:90-92 -->
```python
            print(f"step {step:5d}  loss {loss.item():.3f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  "
                  f"exact-match {exact:6.1%}  ({time.time() - t0:.0f}s)")
```

**Lines 90–92. The log line.** Three f-strings next to each other are joined into one. The part after the colon in each `{}` is a format ([from docs] [format specification mini-language](https://docs.python.org/3/library/string.html#formatspec)):

| In the code | Meaning | Example output |
|---|---|---|
| `{step:5d}` | integer, right-aligned in 5 characters | `  250` |
| `{loss.item():.3f}` | 3 digits after the point | `1.091` |
| `{sched.get_last_lr()[0]:.2e}` | scientific notation, 2 digits after the point | `3.92e-03` |
| `{exact:6.1%}` | times 100, 1 digit after the point, a percent sign, 6 characters wide | ` 45.7%` |
| `{time.time() - t0:.0f}` | seconds since the start, no decimals | `7` |

`loss.item()` turns the scalar tensor into a Python number. `sched.get_last_lr()` returns a list with one learning rate per parameter group ([from docs] "Get the most recent learning rates computed by this scheduler."); `[0]` takes the only one.

**A detail an expert checks.** The log is printed after `sched.step()`. The printed learning rate is therefore the one for the *next* step: at "step 250" it is `noam_lr(251)`.

<!-- py:printed-lr -->
```python
import sys
sys.path.insert(0, "code")
from transformer import noam_lr

print(f"noam_lr(250, 64, 400) = {noam_lr(250, 64, 400):.2e}")
print(f"noam_lr(251, 64, 400) = {noam_lr(251, 64, 400):.2e}   <- the log line at step 250 prints this")
print(f"noam_lr(2501, 64, 400) = {noam_lr(2501, 64, 400):.2e}")
```

**[run here]** Output:

<!-- out:printed-lr -->
```text
noam_lr(250, 64, 400) = 3.91e-03
noam_lr(251, 64, 400) = 3.92e-03   <- the log line at step 250 prints this
noam_lr(2501, 64, 400) = 2.50e-03
```

<!-- lbl:code/02_train_reverse_task.py:93-99 -->
```python

    print("\nSamples (greedy | beam search):")
    for _ in range(5):
        src, _, _ = (t.to(device) for t in make_batch(1))
        g = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)[0, 1:].tolist()
        b = beam_search(model, src, MAX_LEN + 2, BOS, EOS, beam_size=4)[1:].tolist()
        print(f"  in : {show(src[0].tolist()):20s} out: {show(g):20s} | {show(b)}")
```

**Lines 93–99. Five samples.** `"\n"` at the start of the text prints an empty line first. For each sample, `make_batch(1)` makes one sequence. Line 97 decodes it greedily; `[0, 1:]` takes row 0 without `BOS`. Line 98 decodes it with **beam search**, which keeps the 4 best partial outputs at each step (Part 7); it returns one sequence, so `[1:]` is enough. Line 99 prints the input and both outputs. `:20s` pads a text to 20 characters so that the columns line up.

<!-- lbl:code/02_train_reverse_task.py:100-103 -->
```python

    # Look inside: cross-attention of the last decoder layer, averaged over heads.
    src = torch.tensor([[OFFSET + d for d in [1, 2, 3, 4, 5, 6]]], device=device)
    ys = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)
```

**Lines 100–103.** A fixed input: the digits 1 2 3 4 5 6 as token ids 4 to 9. The **list comprehension** `[OFFSET + d for d in [1, 2, 3, 4, 5, 6]]` builds the list; the outer brackets make it one row of a batch, shape `(1, 6)`. Line 103 generates the output `ys`, shape `(1, 8)` when the model is correct: `BOS`, six digits, `EOS`.

<!-- lbl:code/02_train_reverse_task.py:104-107 -->
```python
    model.eval()
    with torch.no_grad():
        model(src, ys)
    attn = model.decoder.layers[-1].cross_attn.attn[0].mean(0)  # avg over heads
```

**Lines 104–107.** `model.eval()` turns dropout off. `with torch.no_grad():` records nothing for a backward pass, which saves time and memory. Line 106 runs one forward pass and discards the logits: the purpose is a side effect. Each attention module stores its most recent attention weights in an attribute named `attn` (Part 3). Line 107 reads them from the last decoder layer's cross-attention: `model.decoder.layers[-1]` is the last layer, `.cross_attn.attn` has shape `(B, H, T, S)` = `(1, 4, 8, 6)`, `[0]` takes the only batch element, and `.mean(0)` averages over the 4 heads. The result is `(T, S)` = `(8, 6)`: one row per output position, one column per input position, and each row adds up to 1.

<!-- lbl:code/02_train_reverse_task.py:108-114 -->
```python
    print("\nCross-attention (rows = output step, cols = input digit 1..6),"
          " averaged over heads:")
    print("        " + "  ".join(f"in{d}" for d in range(1, 7)))
    for i, row in enumerate(attn[: 6]):
        print(f"out {show([ys[0, i + 1].item()]):>2s}: "
              + "  ".join(f"{w:.2f}" for w in row.tolist()))
    print("Output 6 looks at input 6, output 5 at input 5, ... -> an anti-diagonal.")
```

**Lines 108–114.** The table is printed. Line 110 builds the header with a generator expression inside `join`. Line 111 loops over the first six rows of `attn` (`attn[: 6]`), the rows that predict the six digits. In line 112, `ys[0, i + 1]` is the digit predicted by row `i` (the `+ 1` skips `BOS`), and `:>2s` right-aligns it in 2 characters. Line 113 prints the six weights of the row with 2 decimals. Line 114 states what to look for.

<!-- lbl:code/02_train_reverse_task.py:115-118 -->
```python


if __name__ == "__main__":
    main()
```

**Lines 115–118.** [from docs] [`__main__`](https://docs.python.org/3/library/__main__.html): "Code within this block won't run unless the module is executed in the top-level environment." When you run the file, Python sets `__name__` to `"__main__"` and `main()` runs. When another program loads the file, as `part6.load_reverse_script()` does, `__name__` is the module's own name and nothing trains. That is why this lesson can borrow `make_batch` without waiting for 2,500 steps.

### Run it

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/02_train_reverse_task.py
```

<!-- evidence:runs/transformer_lbl_20261208/part6/train_reverse_task_stdout.txt -->
```text
device: cpu
model: 234,304 parameters
step   250  loss 1.091  lr 3.92e-03  exact-match  45.7%  (7s)
step   500  loss 0.832  lr 5.58e-03  exact-match  85.9%  (12s)
step   750  loss 0.686  lr 4.56e-03  exact-match  88.7%  (16s)
step  1000  loss 0.691  lr 3.95e-03  exact-match  94.5%  (21s)
step  1250  loss 0.661  lr 3.53e-03  exact-match  97.7%  (26s)
step  1500  loss 0.655  lr 3.23e-03  exact-match  97.7%  (30s)
step  1750  loss 0.625  lr 2.99e-03  exact-match  96.9%  (36s)
step  2000  loss 0.647  lr 2.79e-03  exact-match  97.7%  (41s)
step  2250  loss 0.616  lr 2.63e-03  exact-match 100.0%  (47s)
step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (53s)

Samples (greedy | beam search):
  in : 2 6 2 8 7            out: 7 8 2 6 2            | 7 8 2 6 2
  in : 8 4 6 3 7 1 3 4 2    out: 2 4 3 1 7 3 6 4 8    | 2 4 3 1 7 3 6 4 8
  in : 9 8 0 1              out: 1 0 8 9              | 1 0 8 9
  in : 8 9 6 8 2 6 7 9 6 1  out: 1 6 9 7 6 2 8 6 9 8  | 1 6 9 7 6 2 8 6 9 8
  in : 2 4 4 0 0 2          out: 2 0 0 4 4 2          | 2 0 0 4 4 2

Cross-attention (rows = output step, cols = input digit 1..6), averaged over heads:
        in1  in2  in3  in4  in5  in6
out  6: 0.00  0.00  0.00  0.00  0.00  1.00
out  5: 0.00  0.00  0.00  0.00  1.00  0.00
out  4: 0.00  0.00  0.00  0.99  0.01  0.00
out  3: 0.00  0.00  0.99  0.01  0.00  0.00
out  2: 0.00  0.99  0.00  0.00  0.00  0.00
out  1: 1.00  0.00  0.00  0.00  0.00  0.00
Output 6 looks at input 6, output 5 at input 5, ... -> an anti-diagonal.
```

This is the complete output of one run on 2026-12-08, saved as author evidence (local/historical artifact omitted).

**Read it with what you know.**

- `lr` rises to step 400 and falls after it. `5.58e-03` at step 500 is already past the peak of 0.00625. The value at step 250 is `noam_lr(251)`, as computed above.
- `loss` falls from above 1 to about 0.6 and slows down. In exact arithmetic it cannot pass the floor of §6.7 for `V = 13`; numerical checks need a rounding tolerance. The printed loss is also measured with dropout on, and on one batch of 64 sequences.
- `exact-match` reaches 100 % on 256 independently sampled digit strings. These draws can repeat training inputs. In a replay of this seeded run, 69 of the 256 final evaluation inputs had appeared in training (overlap check (local/historical artifact omitted)). The score includes both seen and unseen inputs. Short strings recur often because the generator samples lengths 3 through 10 equally.
- Greedy decoding and beam search give the same output for all five samples.
- The attention table shows the anti-diagonal learned in this run: the row that outputs 6 puts its weight on input 6.

**Comparison with the transcript in Chapter 10 (§10.10).** That chapter prints an abridged transcript: three of the ten log lines (steps 250, 1000, 2500), one of the five samples, and the attention rows without the header line and without the `device:` line. Every loss, learning rate and exact-match value that it shows is identical to this run. The elapsed times differ: Chapter 10 shows 4 s, 17 s and 41 s at those three steps, and this run took 7 s, 21 s and 53 s. Elapsed time depends on the machine's load; the other columns depend only on the seed.

### 🔬 Do: an experiment, end to end

**Research move:** test a derived bound against a real training run.

**Hypothesis.** §6.7 proves that the smoothed loss of every position is at least the entropy of the target. We expect the numerical smoothed loss to respect that floor within the `1e-6` tolerance from §6.7, while the plain cross-entropy of the same logits goes below it.

**Prediction** (write yours first): after 600 steps, is the smallest smoothed batch loss above the floor for every seed? Is the smallest plain cross-entropy below the floor?

**Design.** The variable is the loss definition (smoothed with $\epsilon = 0.1$, or plain), computed on the same logits of the same batches. The control is everything else: the script's model, `make_batch(64)`, the schedule with warmup 400. The baseline is the floor for `V = 13`. The **metric** is the smallest batch loss in the run and the mean loss over the last 50 batches. The variance source is the seed: run three seeds and report the range across seeds. Use your own seeds; the reference below uses 0, 1 and 2.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part6.py experiment \
  --out work/day0/transformer_lbl/part6/mine --seeds 3 4 5
```

The command takes about half a minute and writes `results.json` and `raw.txt` under `work/day0/transformer_lbl/part6/mine/`.

**Reference output [run here]** (seeds 0, 1, 2; author evidence (local/historical artifact omitted)):

<!-- evidence:runs/transformer_lbl_20261208/part6/experiment_seeds012.txt -->
```text
floor (entropy of the smoothed target, V=13, eps=0.1): 0.573574
seed  steps  min smoothed  last-50 smoothed  min plain CE  last-50 plain CE  min smoothed - floor
   0    600      0.708342          0.800462      0.282258          0.386508              0.134769
   1    600      0.722411          0.786956      0.290922          0.371140              0.148837
   2    600      0.732967          0.780709      0.305080          0.360568              0.159393
last-50 smoothed loss: mean 0.789376, range 0.780709 to 0.800462 over 3 seeds
```

**Results table to fill in.**

| Seed | Min smoothed | Last-50 smoothed | Min plain | Min smoothed − floor |
|---|---|---|---|---|
| | | | | |
| | | | | |
| | | | | |

**Analysis questions.** Is every entry of the last column at least `-1e-6`, the stated tolerance? Is the plain minimum below the floor? How large is the range of the last-50 smoothed loss across seeds, compared with its distance to the floor?

**What would change your mind.** In exact arithmetic the loss is at least the floor, with equality allowed. In a numerical run, investigate a shortfall only after accounting for rounding in the target, log-softmax and reduction. A shortfall larger than our stated tolerance calls for a higher-precision check and an implementation check; a tiny undershoot alone does not refute the theorem. A plain cross-entropy that stayed above the floor would count against the second half of the hypothesis.

**What it does not show.** Three seeds and 600 steps say nothing about whether smoothing makes a better model. The experiment does not compare a smoothed run with an unsmoothed run.

### 🛠 Build: the artefact

Keep two files under `work/day0/transformer_lbl/part6/`: the experiment output in `mine/` (from the command above), and `step_by_hand.md`, your own hand calculation of training step 1 for a *different* parameter of the tiny model. Edit `name` and `index` in the `step-by-hand` block of §6.13 to choose an entry other than the reference entry, get its value and gradient from that block's single `model`, and write out the learning rate, `m`, `v`, `m_hat`, `v_hat`, the update and the value after, with the arithmetic. Compare with the author's trace in `runs/transformer_lbl_20261208/part6/` after you finish; do not copy it. It follows another parameter, so its numbers will not be yours.

**Done when** this prints `ok`. It fails on a fresh clone, because the directory does not exist. It rejects the reference seeds, and it requires your own write-up to name the quantities and to be a different file from the author's trace.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/day0/transformer_lbl/part6/mine/results.json')); assert len(r) >= 3 and sorted(x['seed'] for x in r) != [0, 1, 2] and all(x['min_smoothed'] >= x['floor'] - 1e-6 for x in r)" \
  && grep -q "m_hat" work/day0/transformer_lbl/part6/step_by_hand.md && grep -q "v_hat" work/day0/transformer_lbl/part6/step_by_hand.md \
  && ! cmp -s work/day0/transformer_lbl/part6/step_by_hand.md runs/transformer_lbl_20261208/part6/step_trace.txt \
  && grep -E "^Prediction score: *(hit|near|miss)" work/day0/transformer_lbl/part6/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. A 2-minute explanation.** Record yourself. Fill this skeleton with your own numbers:

- *Claim:* "At Adam's first step, a parameter with gradient magnitude much larger than epsilon moves by approximately the learning rate, opposite that gradient. Later steps depend on the gradient history and need not lower the current batch loss. The smoothed loss has an exact-arithmetic floor of ____ for a vocabulary of 13."
- *Why:* the target puts ____ on the correct token and ____ on each other token; cross-entropy against it is entropy plus a divergence that is never negative; Adam divides the average gradient by the typical gradient size.
- *Evidence:* "For the weight I traced, the value went from ____ to ____ at a learning rate of ____; my hand value matched PyTorch to ____ digits. In my experiment the smallest smoothed loss was ____ above the floor."
- *Caveat:* what the experiment does not show.

**2. Whiteboard tasks, from memory.** (a) Derive that the two branches of Eq. 3 cross at step = warmup, and the peak value $1/\sqrt{d\cdot w}$. (b) Write the five formulas of Adam and derive the first update's size $\eta |g|/(|g|+\epsilon)$ and state when it is approximately $\eta$. (c) Draw the three rows `src`, `tgt_in`, `tgt_out` for the digits 3 9 4 with every special token.

**3. A written abstract** of at most 150 words in paper voice, about a result you measured. State the precise claim and its limit. Example of the form: "We verify on a 234,304-parameter Transformer trained for 600 steps on digit reversal that the label-smoothed loss (ε = 0.1, V = 13) stays above its entropy floor of 0.5736 nats for all three seeds, while plain cross-entropy on the same logits falls below it. The result confirms the bound; it does not measure the effect of smoothing on accuracy."

**4. Research-discussion questions**, in the voice of a senior researcher:

- "Your training loss stopped at 0.6. Is the model still wrong 45 % of the time?" *No. With smoothing the exact loss has a floor of about 0.5736 for this vocabulary; this run reaches 100 % digit-string exact match. To judge the model, report the plain cross-entropy or the exact-match rate, and name the smoothing convention.*
- "Why not a constant learning rate of 0.00625?" *It may work for this small model; the 300-step test in §6.8 found a higher loss without warmup at every printed step, for one seed. The follow-up question is how that changes with depth and seeds; Chapter 18 runs that test.*
- "What breaks if `sched.step()` comes before `opt.step()`?" *The first update uses the learning rate of step 2 and every later update is one step ahead. Near step 1 that doubles the first learning rate. I would test it by printing `opt.param_groups[0]['lr']` just before each `opt.step()`.*

### 📓 Act: the researcher's log

Create `work/day0/transformer_lbl/part6/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md)):

```text
# Research log entry: Transformer line by line 6, loss, schedule, training step
Date (include timezone):
Question:    What does the printed loss approach when the reverse task is solved? How far does Adam move a parameter at step 1?
Prediction:  (🧠) lowest possible loss nearer 0.0 / 0.1 / 0.6: __ ; first-step distance: small-gradient weight / large-gradient weight / same: __
             (🔬) smallest smoothed loss above the floor for every seed: yes / no: __ ; smallest plain loss below the floor: yes / no: __
Setup:       code/transformer_lbl/part6.py experiment --out work/day0/transformer_lbl/part6/mine --seeds __ __ __ ; CPU, OMP_NUM_THREADS=4
Result:      floor __ ; min smoothed __, __, __ ; min plain __, __, __ ; last-50 smoothed range __ to __
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment. Replace the template line with one word and a reason: "hit" if both 🧠 answers were right (nearer 0.6; the same distance) and both 🔬 answers were yes; "near" if one of the four was wrong; "miss" otherwise. Do not change what counts as success after you have seen the output.

**Open questions this lesson leaves** (choose one for "Next"):

- Does smoothing improve exact match or only change the loss scale? Train with `eps=0.0` and compare over seeds. ([Chapter 10](10_training_and_inference.md), [Chapter 23](23_reproducing_the_paper.md))
- Why does a softer target help generalisation at all? ([Szegedy et al. explainer](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md))
- What does the bias correction change after step 100? ([Adam explainer](../paper/explainers/kingma_adam_1412.6980.md), [Chapter 18](18_optimization_deep_dive.md))
- How does the gradient that `backward` stores arise, operation by operation? ([Part 8](00_transformer_line_by_line_8_backward_pass_part_1.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). Save the critique under "Critique received" and write three lines under "My response": agree / disagree, with evidence / next step.

## ✅ Check yourself

1. Logits have shape `(64, 11, 13)`. What is the shape of `logp` after line 342, and of `loss` after line 347? *(`(704, 13)`, because 64 · 11 = 704 positions; then `(704,)`, one loss per position.)*
2. With `V = 13` and `eps = 0.1`, what does the target row hold for correct token 5? *(0.9 in column 5 and 0.1/12 = 0.008333 in each of the other 12 columns, the padding column included.)*
3. Which PyTorch `label_smoothing` value reproduces this code's `eps = 0.1` for `V = 13`? *($\epsilon' = \epsilon V/(V-1) = 0.1 \cdot 13/12 = 0.108333$.)*
4. Why can the smoothed loss not reach 0? *(Loss = entropy of the target + KL divergence. The divergence is at least 0 and the entropy of a smoothed target is positive.)*
5. The paper's peak learning rate, to three significant digits? *($1/\sqrt{512 \cdot 4000} = 1/\sqrt{2048000} = 0.000699$, at step 4000.)*
6. At step 1, the gradient of a weight is $-3$. With learning rate 0.0000625, how does Adam change the weight? *(It raises it by 0.0000625, up to the tiny effect of $\epsilon$: $\hat m = -3$, $\sqrt{\hat v} = 3$, quotient $-1$, and the update is subtracted.)*
7. The digits are 3 9 4. Write `src`, `tgt_in` and `tgt_out` as token ids with padding to the script's lengths. *(`src` = 6 12 7 and seven zeros; reversed digits 4 9 3 are ids 7 12 6; `tgt_in` = 1 7 12 6 and seven zeros; `tgt_out` = 7 12 6 2 and seven zeros.)*
8. The loop is changed so that `opt.zero_grad()` is deleted. What does `opt.step()` use at step 3? *(The sum of the gradients of steps 1, 2 and 3.)*
9. The log line at step 500 shows `lr 5.58e-03`. Which step's learning rate is that? *(Step 501: the log is printed after `sched.step()`. $0.125/\sqrt{501} = 0.005585$.)*

## Sources

**Primary sources** (all accessed 2026-12-08)

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin, "Attention Is All You Need", 2017, arXiv:1706.03762, <https://arxiv.org/abs/1706.03762>; text on disk at [`paper/attention_is_all_you_need.txt`](../paper/README.md). §5.3 and Eq. 3 (§6.8 to §6.10), §5.4 (§6.5 to §6.7, §6.12), §5.1 (vocabulary size, §6.6), Table 3 (§6.7, §6.8).
2. Kingma and Ba, "Adam: A Method for Stochastic Optimization", 2014 (ICLR 2015), arXiv:1412.6980, <https://arxiv.org/abs/1412.6980>. The update rule and bias correction (§6.9).
3. Szegedy, Vanhoucke, Ioffe, Shlens, Wojna, "Rethinking the Inception Architecture for Computer Vision", 2015, arXiv:1512.00567, <https://arxiv.org/abs/1512.00567>, §7. The definition of label smoothing (§6.6).
4. Müller, Kornblith, Hinton, "When Does Label Smoothing Help?", 2019 (NeurIPS 2019), arXiv:1906.02629, <https://arxiv.org/abs/1906.02629>. Named in §6.7 as further reading; no claim here relies on its results.
5. PyTorch documentation, <https://docs.pytorch.org/docs/stable/> (the pages redirect to version 2.15): `torch.optim.Adam` (§6.9), `LambdaLR` and `get_last_lr` (§6.10, §6.14), `torch.optim` "How to adjust learning rate" and `Optimizer.step` (§6.12), `CrossEntropyLoss` (§6.4, §6.6), `log_softmax` (§6.3), `Tensor.view` (§6.5), `Tensor.scatter_`, `full_like`, `no_grad` (§6.5), `Optimizer.zero_grad`, `Tensor.backward`, `Module.train`, `clip_grad_norm_` (§6.12), `randint`, `flip`, `manual_seed` (§6.11).
6. Python documentation, <https://docs.python.org/3/>: `time.time`, `__main__`, the format specification mini-language, `enumerate`, `importlib` (§6.11 to §6.14).
7. This repository: `code/transformer.py`, `code/02_train_reverse_task.py`, and the run outputs under `runs/transformer_lbl_20261208/part6/`.

**Secondary sources to expand with**

- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) (Harvard NLP): a second implementation of the same schedule (`rate()` with `LambdaLR`) and a different smoothing convention; compare its `LabelSmoothing` class with §6.6.
- Goodfellow, Bengio, Courville, *Deep Learning* (2016), chapter 8: momentum, RMSProp and Adam in one notation, with the reasons for each.
- Zhang, Lipton, Li, Smola, *Dive into Deep Learning*, the chapters on optimization algorithms and learning-rate scheduling: runnable code for each optimizer and warmup.
- [Chapter 18](18_optimization_deep_dive.md) of this program: the derivation from SGD to AdamW and measured warmup experiments.
- [Chapter 16](16_probability_and_information_theory.md) of this program: entropy, cross-entropy and KL divergence in depth.

**Unverified claims**

- Which smoothing convention the authors' own training code used. The paper gives no formula, and this lesson did not inspect that code.
- That Szegedy et al. appeared at CVPR 2016: the arXiv page does not state the venue, so this lesson cites the arXiv version and its year.
- That the name "Noam schedule" honours Noam Shazeer: a community habit, not stated in the paper.
- The two secondary textbooks were not opened on 2026-12-08; their chapter topics are given from general knowledge.

Next: [The Transformer, line by line 7: greedy and beam decoding →](00_transformer_line_by_line_7_greedy_and_beam_decoding.md)
