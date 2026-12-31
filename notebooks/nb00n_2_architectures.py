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
# # Notebook 0n-2: Architectures, step by step: convolution, recurrence, and the road to attention
#
# Companion to [Neural Networks Foundations, Part 2: Architectures](../tutorial/00_nn_foundations_2_architectures.md).
# The lesson's code lives in `code/nn/nn2.py`. This notebook imports that file (nothing is copied), calls its small functions and classes with numbers you can change, and rebuilds each worked example by hand next to the library call so you can see that they agree.
#
# **What you can tinker with**
# - the input and kernel of a 1-D sliding window, and its length, stride, padding and dilation (§1)
# - the 5×5 image, the 3×3 filter and the output seed of the hand convolution, forward and backward (§4)
# - a circular shift, and the layer list of a receptive-field calculation (§2)
# - the numbers under average and max pooling, and where their gradients go (§3)
# - a residual sum, and the depth of a stack of the lesson's `VisionBlock` with and without the skip connection (§5)
# - the batch that BatchNorm sees in training versus evaluation, and the axes four normalisation layers average over (§6)
# - the shape trace of the lesson's `TinyCNN` (§7) and a transposed convolution (§8)
# - a three-step recurrent network by hand, the recurrent factor `a` and length `T` of a gradient product, LSTM and GRU gate values (§9, §10)
# - attention scores for two source positions (§13), and the training length and step count of a copy task: fixed vector versus attention (§12)
# - a causal dilated convolution, a three-node graph, and the symbolic cost terms (§14, §16, §17)
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about ten seconds on a laptop CPU (the copy task in Step 17 is most of it). Nothing is written to disk and nothing is downloaded: the lesson's CIFAR-10 run (§7) and embedding training (§15) stay in the lesson.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code, and switch off its figure writer
#
# `nn2.py` has one function per lesson item (`convolution`, `pooling`, `cnn_hand`, ...). Each returns a dictionary of results, and each also calls `nn2.plot(...)`, which saves a PNG under `tutorial/figures/nn/`. A notebook must not write there. So we replace `nn2.plot` with a function that does nothing; the item functions then only compute and return. We never call `prepare_data`, `cifar`, `memory`, `seq2seq`, `embeddings`, `gates` or `main`: those download data, train for a long time, or write files.
#
# **Say it aloud:** `nn2.plot = lambda *args, **kwargs: None` is "from now on, the name `plot` inside the module `nn2` means a function that accepts anything and returns nothing".

# %%
import sys
sys.path.insert(0, "../code/nn")       # the lesson's script lives here
sys.path.insert(0, ".")

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
import nn2
# %matplotlib inline

nn2.plot = lambda *args, **kwargs: None    # the lesson's figure writer, switched off: nothing is saved
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)

print("lesson items:", nn2.ITEMS)
print("torch", torch.__version__, "| threads", torch.get_num_threads())

# %% [markdown]
# **What to notice.** Eighteen item names, one per lesson section. We use the small ones directly and rebuild the trained ones in miniature.

# %% [markdown]
# ## Step 1 (§1): a sliding window in one dimension
#
# A **kernel** is a short list of weights. Slide it along the input; at each position multiply matching entries and add. That is **cross-correlation**, and it is what PyTorch's `conv1d` computes. Classical **convolution** uses the kernel reversed.
#
# **Say it aloud:** `sum(k[a] * x[u + a] for a in range(K))` is "for each tap a, kernel entry a times the input entry a places to the right of u; add them up".
#
# **Predict first:** with `x = (1, 2, 3, 4)` and `k = (2, -1)`, how many outputs are there, and what is the first one?

# %%
x_list = [1., 2., 3., 4.]               # <- edit me
k_list = [2., -1.]                      # <- edit me

L, K = len(x_list), len(k_list)
by_hand = []
for u in range(L - K + 1):
    terms = " + ".join(f"({k_list[a]:g})*({x_list[u + a]:g})" for a in range(K))
    value = sum(k_list[a] * x_list[u + a] for a in range(K))
    by_hand.append(value)
    print(f"window {u}: inputs {x_list[u:u + K]} -> {terms} = {value:g}")

x1 = torch.tensor(x_list).view(1, 1, L)     # B,C,L : batch, channels, length
k1 = torch.tensor(k_list).view(1, 1, K)     # O,C,K : output channels, input channels, kernel size
corr = F.conv1d(x1, k1).flatten().tolist()
conv = F.conv1d(x1, k1.flip(-1)).flatten().tolist()
print("by hand            :", by_hand)
print("F.conv1d           :", corr, "(cross-correlation: kernel as written)")
print("reversed kernel    :", conv, "(classical convolution)")
r = nn2.convolution()
print("lesson's item      :", r["correlation"], r["convolution"])

# %% [markdown]
# **What to notice.** The number of outputs is the number of places the window fits: `L - K + 1`. The hand loop and `F.conv1d` agree, so "conv" in PyTorch means the *unreversed* kernel. Reversing an asymmetric kernel gives different numbers; a symmetric kernel such as `(1, 1)` would not care.

# %% [markdown]
# ## Step 2 (§1): how many outputs? Stride, padding, dilation
#
# **Stride** `s` is how far the window moves each time. **Padding** `p` adds that many zeros on each side. **Dilation** `d` spreads the taps apart: tap `a` sits at offset `d*a`. The taps span `d*(K-1) + 1` positions, and the lesson's `nn2.out_size` counts the windows that fit:
# `(L + 2*p - d*(K-1) - 1) // s + 1`.
#
# **Say it aloud:** `//` is "floor division": divide and throw away the remainder.
#
# **Predict first:** for `L = 7, K = 3, s = 2, p = 1, d = 2`, what is the span of the taps, and how many windows fit in the padded length?

# %%
L, K, s, p, d = 7, 3, 2, 1, 2           # <- edit me

span = d * (K - 1) + 1
padded = [0.] * p + [float(i) for i in range(L)] + [0.] * p
print(f"padded input ({len(padded)} long): {padded}")
print(f"taps span d*(K-1)+1 = {d}*({K}-1)+1 = {span} positions")
outs = []
u = 0
while s * u + span <= len(padded):
    positions = [s * u + d * a for a in range(K)]
    values = [padded[i] for i in positions]
    outs.append(sum(values))
    print(f"window {u}: padded positions {positions} -> values {values} -> sum {sum(values):g}")
    u += 1
print(f"windows that fit: {len(outs)}   nn2.out_size: {nn2.out_size(L, K, s, p, d)}")
y = F.conv1d(torch.arange(float(L)).view(1, 1, L), torch.ones(1, 1, K), stride=s, padding=p, dilation=d)
print("F.conv1d with an all-ones kernel:", y.flatten().tolist(), "| by hand:", outs)

# %% [markdown]
# **What to notice.** Stride and dilation change *where* the taps land, not how many weights the kernel has (still `K`). The floor in the formula means a leftover tail too short for a whole window is simply not used.

# %% [markdown]
# ## Step 3 (§4): convolution by hand on a 5×5 image
#
# Now two dimensions. The image is the numbers 1 to 25 in five rows. The filter is 3×3 with every row `(1, 0, -1)`. The window slides over rows *and* columns; at each stop, multiply the nine matching entries and add.
#
# **Say it aloud:** `(X[i:i+3, j:j+3] * Kf).sum()` is "take the three-by-three patch whose top-left corner is row i, column j; multiply entry by entry with the filter; add the nine products".
#
# **Predict first:** the image grows by one for each step to the right. What does a filter row `(1, 0, -1)` give on `(a, a+1, a+2)`? So what is each output?

# %%
X = torch.arange(1., 26., dtype=torch.float64).view(5, 5)                     # <- edit me (a 5x5 image)
Kf = torch.tensor([[1., 0., -1.]] * 3, dtype=torch.float64)                   # <- edit me (a 3x3 filter)

print("image X:\n", X)
print("filter Kf:\n", Kf)
n_out = nn2.out_size(5, 3)
Y = torch.zeros(n_out, n_out, dtype=torch.float64)
for i in range(n_out):
    for j in range(n_out):
        patch = X[i:i + 3, j:j + 3]
        Y[i, j] = (patch * Kf).sum()
        if (i, j) in [(0, 0), (0, 1), (2, 2)]:
            rows = [f"{(patch[r] * Kf[r]).sum().item():g}" for r in range(3)]
            print(f"output[{i},{j}]: patch rows {patch.tolist()} -> row sums {rows} -> total {Y[i, j].item():g}")
print(f"output size per axis: nn2.out_size(5, 3) = {n_out}")
print("by hand:\n", Y)
Y_torch = F.conv2d(X[None, None], Kf[None, None])[0, 0]      # [None, None] adds batch and channel axes
print("max |hand - F.conv2d| =", (Y - Y_torch).abs().max().item())
print("lesson's cnn_hand output:", nn2.cnn_hand()["output"])

fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
for a_, m, title in zip(ax, [X, Kf, Y], ["image 5x5", "filter 3x3", f"output {n_out}x{n_out}"]):
    im = a_.imshow(m, cmap="coolwarm")
    for (r_, c_), v in np.ndenumerate(m.numpy()):
        a_.text(c_, r_, f"{v:g}", ha="center", va="center", fontsize=8)
    a_.set_title(title, fontsize=10); a_.set_xticks([]); a_.set_yticks([])
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Every patch row is `(a, a+1, a+2)`, and `1*a + 0 - 1*(a+2)` is minus two wherever you are; three rows make minus six. The filter measures "how fast do values change from left to right", and on this image the answer is the same everywhere. The same nine weights were used at all nine positions: that reuse is **weight sharing**.

# %% [markdown]
# ## Step 4 (§4): the reverse pass: every use of a shared weight adds to its gradient
#
# Suppose the loss sends a number back to each output (a **seed** `S`, one per output position). Filter weight `Kf[a, t]` was used once per output position, each time multiplied by a different image entry. Its gradient is the sum over all those uses: `sum over (i, j) of S[i, j] * X[i + a, j + t]`. The lesson's `nn2.manual_filter_grad` does exactly that sum; autograd must agree.
#
# **Say it aloud:** "the gradient of a shared weight is the sum of the gradients of every place it was used".
#
# **Predict first:** the top-left weight `Kf[0, 0]` touches the image patch `X[0:3, 0:3]`. Which patch does `Kf[2, 2]` touch?

# %%
S = torch.tensor([[1., -2., 1.], [0., 1., 0.], [2., 0., -1.]], dtype=torch.float64)   # <- edit me (one seed per output)

Kg = Kf.clone().requires_grad_()
Yg = F.conv2d(X[None, None], Kg[None, None])[0, 0]
objective = (Yg * S).sum()
auto = torch.autograd.grad(objective, Kg)[0]
manual = nn2.manual_filter_grad(X, S)
a_, t_ = 0, 0
terms = " + ".join(f"({S[i, j].item():g})*({X[i + a_, j + t_].item():g})" for i in range(3) for j in range(3) if S[i, j] != 0)
print(f"objective = sum(Y * S) = {objective.item():g}")
print(f"gradient of Kf[{a_},{t_}] by hand: {terms} = {(S * X[a_:a_ + 3, t_:t_ + 3]).sum().item():g}")
print("nn2.manual_filter_grad:\n", manual)
print("autograd:\n", auto)
print("max difference:", (auto - manual).abs().max().item(), "| lesson's item:", nn2.cnn_hand()["filter_grad"])

# %% [markdown]
# **What to notice.** The gradient of the filter is itself a sliding-window sum: the seed slid over the image. Neighbouring filter entries differ by the sum of the seed (moving one column right adds one to every image entry used) and by five times that when moving one row down.

# %% [markdown]
# ## Step 5 (§2): shift the input, the output shifts; and how far a unit can see
#
# **Translation equivariance:** if the input moves by one position, the feature map moves by one position. It holds exactly for stride one with wrap-around (**circular**) padding. With stride two, the output keeps only every second position, so a one-step shift lands on the *other* set of samples.
# The **receptive field** of an output is the set of input positions that can affect it. `nn2.receptive_field` takes a list of layers `(kernel, stride, dilation)` and returns the span and the **jump** (how many input positions one output step corresponds to).
#
# **Say it aloud:** `x.roll(1, -1)` is "shift every entry one place to the right along the last axis, wrapping the last entry round to the front".
#
# **Predict first:** a size-3 stride-2 layer followed by a size-3 dilation-2 layer: how many input positions wide is the span? Does the output see *every* position in that span?

# %%
shift = 1                               # <- edit me
x8 = torch.arange(8.).view(1, 1, 8)
k3 = torch.tensor([1., 2., -1.]).view(1, 1, 3)      # <- edit me


def circular(z):
    return F.conv1d(F.pad(z, (1, 1), mode="circular"), k3)


a_then = circular(x8.roll(shift, -1))        # shift, then convolve
b_then = circular(x8).roll(shift, -1)        # convolve, then shift
print("shift then conv:", a_then.flatten().tolist())
print("conv then shift:", b_then.flatten().tolist())
print("max difference :", (a_then - b_then).abs().max().item())
print("stride 2, keep every second output: original", circular(x8)[..., ::2].flatten().tolist(),
      "| shifted input", circular(x8.roll(shift, -1))[..., ::2].flatten().tolist())

layers = [(3, 2, 1), (3, 1, 2)]         # <- edit me: (kernel, stride, dilation) per layer
span, jump = nn2.receptive_field(layers)
coords = {0}
for kk, ss, dd in reversed(layers):     # walk back from one output to the inputs it reads
    coords = {ss * u + dd * a for u in coords for a in range(kk)}
print(f"nn2.receptive_field({layers}) -> span {span}, jump {jump}")
print(f"input positions actually read: {sorted(coords)}  ({len(coords)} of the {span} in the span)")
r = nn2.equivariance()
print("lesson's item:", {k: r[k] for k in ["circular_error", "stride_phase_difference", "receptive_span", "jump", "kernel_parameters"]})
print("parameters of a 3x3 layer, 3 input channels, 16 output channels, with bias: 16*(3*3*3+1) =", 16 * (3 * 3 * 3 + 1),
      "| PyTorch:", sum(p.numel() for p in nn.Conv2d(3, 16, 3).parameters()))

# %% [markdown]
# **What to notice.** Shift-then-convolve equals convolve-then-shift: difference zero. After stride-two sampling the two lists share no simple shift relation: downsampling breaks exact equivariance. The receptive field has holes: the span says how *far* the output reaches, not how many positions it reads.

# %% [markdown]
# ## Step 6 (§3): pooling, and where its gradient goes
#
# **Average pooling** replaces each window by its mean; **max pooling** by its largest entry. On the way back, the mean sends an equal share to every entry of its window; the max sends everything to the winner and nothing to the others. Windows here overlap (length two, stride one), so one input can receive from two windows, and the contributions **add**.
#
# **Say it aloud:** `F.max_pool1d(x, 2, stride=1)` is "the largest of each pair of neighbours".
#
# **Predict first:** for `(1, 3, 2, 0)`, which entry wins two windows? What gradient does it receive when we differentiate the sum of all maxima?

# %%
values = [1., 3., 2., 0.]               # <- edit me
xp = torch.tensor(values, requires_grad=True)

avg = F.avg_pool1d(xp.view(1, 1, -1), 2, stride=1)
mx = F.max_pool1d(xp.view(1, 1, -1), 2, stride=1)
for u in range(len(values) - 1):
    w = values[u:u + 2]
    print(f"window {u}: {w} -> mean {sum(w) / 2:g}, max {max(w):g} (winner index {u + w.index(max(w))})")
g_avg = torch.autograd.grad(avg.sum(), xp, retain_graph=True)[0]
g_max = torch.autograd.grad(mx.sum(), xp)[0]
print("average:", avg.flatten().tolist(), "| maximum:", mx.flatten().tolist())
print("gradient of sum(average) w.r.t. input:", g_avg.tolist())
print("gradient of sum(maximum) w.r.t. input:", g_max.tolist())
r = nn2.pooling()
print("lesson's item:", r["average_grad"], r["max_grad"])

# %% [markdown]
# **What to notice.** End entries sit in one window, middle entries in two, so the average gradient is a half at the ends and one in the middle. The max gradient counts wins: an entry that never wins gets zero and learns nothing from this pass.

# %% [markdown]
# ## Step 7 (§5): a residual connection, first as arithmetic
#
# A **residual block** computes `y = x + F(x)`: the input is added back to whatever the block computed. Take the simplest `F(x) = x / 4`. The derivative of `y` with respect to `x` is `1 + 1/4`: the `1` comes from the **skip path** and survives even if `F` contributes almost nothing.
# The lesson also compares one 5×5 convolution with two stacked 3×3 convolutions at `C` channels: the same span, fewer weights.
#
# **Say it aloud:** `y = x + branch(x)` is "output equals input plus the branch's correction".
#
# **Predict first:** with `x = (2, -1)`, what is `y`? What is the gradient of `sum(y)` with respect to each entry of `x`?

# %%
xr = torch.tensor([2., -1.], requires_grad=True)     # <- edit me
branch_scale = 0.25                                  # <- edit me
C = 16                                               # <- edit me (channels)

yr = xr + branch_scale * xr
gr = torch.autograd.grad(yr.sum(), xr)[0]
print("y = x + F(x) =", yr.tolist(), "| d sum(y) / dx =", gr.tolist())
print(f"one 5x5 conv, {C}->{C} channels, no bias: 25*C*C = {25 * C * C}")
print(f"two 3x3 convs, {C}->{C} channels, no bias: 2*9*C*C = {2 * 9 * C * C}")
print("span of two stacked 3x3:", nn2.receptive_field([(3, 1, 1), (3, 1, 1)])[0], "| span of one 5x5:", nn2.receptive_field([(5, 1, 1)])[0])
r = nn2.history()
print("lesson's item:", r["residual"], r["gradient"], r["conv5_weights"], r["two_conv3_weights"])

# %% [markdown]
# **What to notice.** The gradient is one plus the branch's slope. Without the `x +`, it would be the branch's slope alone, and a product of many small slopes shrinks towards zero. That is the next measurement.

# %% [markdown]
# ## Step 8 (§5): the lesson's `VisionBlock`, stacked deep, with and without the skip
#
# `nn2.VisionBlock(width, residual, bn)` is conv 3×3 → (norm) → ReLU → conv 3×3 → (norm), then `relu(branch(x) + x)` if `residual` else `relu(branch(x))`. We stack `depth` freshly initialised blocks **without** normalisation, push one random image through, and measure two things: the size of the output, and the size of the gradient that reaches the input.
#
# **Say it aloud:** `x.grad.norm()` is "the length of the gradient vector that arrived back at the input".
#
# **Predict first:** as depth grows, what happens to the input gradient without the skip? With it?

# %%
depths = [1, 2, 4, 8, 16]               # <- edit me
width = 8                               # <- edit me

rows = []
for residual in [False, True]:
    for depth in depths:
        torch.manual_seed(0)
        stack = nn.Sequential(*[nn2.VisionBlock(width, residual=residual, bn=False) for _ in range(depth)])
        torch.manual_seed(1)
        xin = torch.randn(1, width, 8, 8, requires_grad=True)     # B,C,H,W
        out = stack(xin)
        out.sum().backward()
        rows.append((residual, depth, out.abs().mean().item(), xin.grad.norm().item()))
        print(f"residual={str(residual):5}  depth {depth:2d}: output shape {tuple(out.shape)}  "
              f"mean |output| = {rows[-1][2]:.3e}   |d sum(out) / d input| = {rows[-1][3]:.3e}")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
for residual, style in [(False, "o--"), (True, "s-")]:
    ax.semilogy(depths, [r_[3] for r_ in rows if r_[0] == residual], style, label=f"residual={residual}")
ax.set_xlabel("number of blocks"); ax.set_ylabel("gradient norm at the input (log)"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The output shape equals the input shape at every depth: that is what makes `branch(x) + x` legal. Without the skip, both the signal and the gradient shrink by a roughly constant factor per block (a straight line going down on the log plot): the deep plain stack starts out nearly deaf to its input. With the skip, the identity path keeps a route open and the gradient does not vanish; here it grows slowly with depth instead, which is one reason real residual networks also normalise (next step).

# %% [markdown]
# ## Step 9 (§6): batch normalisation: training mode versus evaluation mode
#
# **BatchNorm** subtracts a mean and divides by a standard deviation, per channel. In **training** mode it uses the statistics of the current batch (variance with divisor `N`, the *biased* estimate). It also stores running statistics, and for the stored variance PyTorch uses divisor `N - 1` (the *unbiased* estimate). In **evaluation** mode it uses the stored numbers. With `momentum = 1` the stored value is simply replaced by this batch's.
#
# **Say it aloud:** `(x - mean) / sqrt(var + eps)` is "x minus the mean, over the standard deviation": how many standard deviations x is from the mean.
#
# **Predict first:** for the four numbers `(1, 3, 5, 7)`, what are the mean, the divisor-4 variance and the divisor-3 variance? Will train and eval outputs be equal on this same input?

# %%
batch_values = [1., 3., 5., 7.]         # <- edit me (two images, one channel, 1x2 pixels)
xb = torch.tensor(batch_values).view(2, 1, 1, 2)     # B,C,H,W

mean = xb.mean().item()
dev2 = [(v - mean) ** 2 for v in batch_values]
var_b, var_u = sum(dev2) / len(dev2), sum(dev2) / (len(dev2) - 1)
print(f"mean = {mean:g}; squared deviations {dev2} sum to {sum(dev2):g}")
print(f"biased variance  = {sum(dev2):g}/{len(dev2)} = {var_b:.6f}   unbiased variance = {sum(dev2):g}/{len(dev2) - 1} = {var_u:.6f}")
bn = nn.BatchNorm2d(1, momentum=1., affine=False)
train_out = bn(xb)                      # a new module starts in training mode
bn.eval()
eval_out = bn(xb)
eps = bn.eps
print("train mode :", [round(v, 6) for v in train_out.flatten().tolist()],
      "| by hand:", [round((v - mean) / math.sqrt(var_b + eps), 6) for v in batch_values])
print("eval mode  :", [round(v, 6) for v in eval_out.flatten().tolist()],
      "| by hand:", [round((v - mean) / math.sqrt(var_u + eps), 6) for v in batch_values])
print("stored running mean, variance:", bn.running_mean.item(), bn.running_var.item())
r = nn2.batchnorm()
print("lesson's item:", [round(v, 6) for v in r["train"]], [round(v, 6) for v in r["evaluation"]])

# %% [markdown]
# **What to notice.** The same module gives two different outputs for the same input, depending on a mode flag. Forgetting `model.eval()` before testing (or `model.train()` before training) is one of the most common silent bugs. The difference here is entirely the two variance divisors.

# %% [markdown]
# ## Step 10 (beyond the lesson's §6): four normalisation layers, compared by the axes they average over
#
# The lesson treats BatchNorm; Chapter 7's Transformer uses LayerNorm. All of these compute `(x - mean) / std`; they differ only in **which entries share one mean**. For a tensor shaped `(B, C, H, W)`:
# BatchNorm: one mean per channel, over batch and space, axes `(0, 2, 3)`. LayerNorm: one per example, over `(1, 2, 3)`. InstanceNorm: one per example and channel, over `(2, 3)`. GroupNorm: one per example and group of channels.
#
# **Say it aloud:** `x.mean((0, 2, 3), keepdim=True)` is "average over the batch axis and both spatial axes, keeping one number per channel".
#
# **Predict first:** which of the four gives a different answer for example 0 if you change example 1?

# %%
torch.manual_seed(0)
xn = torch.randn(2, 4, 3, 3)            # <- edit me: B,C,H,W


def normalise(x, axes):
    m = x.mean(axes, keepdim=True)
    v = x.var(axes, keepdim=True, unbiased=False)
    return (x - m) / torch.sqrt(v + 1e-5)


layers_n = {
    "BatchNorm    axes (0,2,3)": (nn.BatchNorm2d(4, affine=False), lambda x: normalise(x, (0, 2, 3))),
    "LayerNorm    axes (1,2,3)": (nn.LayerNorm([4, 3, 3], elementwise_affine=False), lambda x: normalise(x, (1, 2, 3))),
    "InstanceNorm axes (2,3)  ": (nn.InstanceNorm2d(4), lambda x: normalise(x, (2, 3))),
    "GroupNorm(2) axes (2,3) per channel pair": (nn.GroupNorm(2, 4, affine=False),
                                                lambda x: normalise(x.view(2, 2, 2, 3, 3), (2, 3, 4)).view(2, 4, 3, 3)),
}
x_changed = xn.clone(); x_changed[1] += 5.     # change example 1 only
for name, (layer, by_hand_fn) in layers_n.items():
    out = layer(xn)
    moved = (layer(x_changed)[0] - out[0]).abs().max().item()
    print(f"{name:42s} max |module - by hand| = {(out - by_hand_fn(xn)).abs().max().item():.1e}   "
          f"example 0 changes when example 1 changes: {moved > 1e-6} ({moved:.3f})")

# %% [markdown]
# **What to notice.** Each module matches a one-line mean and variance over the stated axes. Only BatchNorm couples the examples of a batch to each other; the other three treat every example alone, which is why they behave the same in training and evaluation and work at batch size one.

# %% [markdown]
# ## Step 11 (§7): trace shapes through the lesson's `TinyCNN`
#
# The lesson trains `nn2.TinyCNN` on CIFAR-10 on the GPU; that run stays in the lesson. Here we only push a random batch through an untrained model and print the shape after every stage, then count parameters for the four variants (residual on/off × BatchNorm on/off).
#
# **Say it aloud:** `x.mean((2, 3))` is "average over height and width": **global average pooling**, one number per channel.
#
# **Predict first:** a batch of two 32×32 RGB images: what is the shape after the stem, after the pooling, after the blocks, after the global average, after the head?

# %%
batch = 2                               # <- edit me
torch.manual_seed(0)
model = nn2.TinyCNN(residual=True, bn=True)
xi = torch.randn(batch, 3, 32, 32)      # B,C,H,W

h = model.stem(xi);            print("after stem (conv 3->24, padding 1):", tuple(h.shape))
h = F.avg_pool2d(F.relu(h), 2); print("after ReLU and 2x2 average pool   :", tuple(h.shape))
h = model.blocks(h);           print("after four VisionBlocks           :", tuple(h.shape))
h = h.mean((2, 3));            print("after global average over H, W    :", tuple(h.shape))
h = model.head(h);             print("after the linear head (logits)    :", tuple(h.shape))
print("same as model(x)?", torch.allclose(h, model(xi)))
for residual in [False, True]:
    for use_bn in [False, True]:
        m = nn2.TinyCNN(residual, use_bn)
        print(f"residual={str(residual):5} bn={str(use_bn):5}: {sum(p.numel() for p in m.parameters()):6d} parameters")

# %% [markdown]
# **What to notice.** Channels change only at the stem; resolution changes only at the pool. The four blocks keep `(24, 16, 16)`, so the identity additions are legal. The skip connection adds no parameters; BatchNorm adds two per channel per norm layer.

# %% [markdown]
# ## Step 12 (§8): transposed convolution: back to the input *shape*, not the input *values*
#
# A stride-two all-ones filter of length two maps four numbers to two (each output is a pair sum). The **transposed** convolution maps two numbers back to four positions. It is the transpose of the forward matrix, not its inverse: information lost in the sum stays lost.
#
# **Say it aloud:** `F.conv_transpose1d(y, k, stride=2)` is "paint each output value, times the kernel, back onto the input positions it was computed from".
#
# **Predict first:** forward on `(1, 2, 3, 4)` gives what? And the transpose applied to that?

# %%
xt = torch.tensor([1., 2., 3., 4.]).view(1, 1, 4)    # <- edit me
kt = torch.ones(1, 1, 2)

yt = F.conv1d(xt, kt, stride=2)
back = F.conv_transpose1d(yt, kt, stride=2)
A = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]])     # the forward map written as a matrix
print("forward:", yt.flatten().tolist(), "| as a matrix A @ x:", (A @ xt.flatten()).tolist())
print("transpose of the forward result:", back.flatten().tolist(), "| A.T @ y:", (A.T @ yt.flatten()).tolist())
lost = torch.tensor([1., -1., 0., 0.])
print("a change the forward map cannot see:", lost.tolist(), "-> A @ change =", (A @ lost).tolist())
r = nn2.transpose()
print("lesson's item:", r["forward"], r["transpose"], "| adjoint check <Ax, s> =", r["adjoint_left"], "= <x, A^T s> =", r["adjoint_right"])

# %% [markdown]
# **What to notice.** The round trip returns the right length with the wrong values: each pair sum is copied to both positions. Adding `(1, -1, 0, 0)` to the input changes nothing downstream, so no layer after the sum can recover it. U-Nets fix this by also passing the *pre-downsampling* features across (a skip connection again).

# %% [markdown]
# ## Step 13 (§9): a recurrent network, three time steps by hand
#
# A **recurrent** network reads a sequence one item at a time and keeps a **state** `h`. The same weights are used at every step. With the activation removed so the arithmetic is exact: `h_t = x_t + w * h_(t-1)`, starting from `h_0 = 0`.
# Going backwards (**backpropagation through time**, BPTT) from the last state: each earlier step's influence is multiplied by `w` once per step it has to travel.
#
# **Say it aloud:** `h = x_t + w * h` is "new state equals this input plus w times the old state".
#
# **Predict first:** with inputs `(1, 2, 0)` and `w = 0.5`, what are the three states? How much does the final state change per unit change in the *first* input?

# %%
xs_ = [1., 2., 0.]                      # <- edit me
w_val = 0.5                             # <- edit me

xs_t = torch.tensor(xs_, dtype=torch.float64, requires_grad=True)
w = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
h = torch.tensor(0., dtype=torch.float64)
states = [0.]
for t, xt_ in enumerate(xs_t, start=1):
    h = xt_ + w * h
    print(f"t={t}: h_{t} = x_{t} + w*h_{t - 1} = {xs_[t - 1]:g} + {w_val:g}*{states[-1]:g} = {h.item():g}")
    states.append(h.item())
gx, gw = torch.autograd.grad(h, (xs_t, w))
T = len(xs_)
print("d h_T / d x_t, by hand w**(T-t):", [w_val ** (T - t) for t in range(1, T + 1)], "| autograd:", gx.tolist())
contrib = [w_val ** (T - t) * states[t - 1] for t in range(1, T + 1)]
print("d h_T / d w: one contribution per use of w:", contrib, "sum", sum(contrib), "| autograd:", gw.item())
r = nn2.rnn()
print("lesson's item:", r["linear_states"], r["input_gradient"], r["shared_weight_gradient"])

# real tanh RNN: the lesson's manual BPTT against autograd
torch.manual_seed(0)
Tn, D, H = 5, 3, 4
xx = torch.randn(Tn, D, dtype=torch.float64, requires_grad=True)
wx = torch.randn(D, H, dtype=torch.float64, requires_grad=True)
wh = (0.5 * torch.randn(H, H, dtype=torch.float64)).requires_grad_()
bb = torch.zeros(H, dtype=torch.float64, requires_grad=True)
h0 = torch.zeros(H, dtype=torch.float64)
seeds = torch.randn(Tn, H, dtype=torch.float64)
st, (mgx, mgwx, mgwh, mgb, _) = nn2.rnn_manual(xx.detach(), wx.detach(), wh.detach(), bb.detach(), h0, seeds)
hh, outs_ = h0, []
for xt_ in xx:
    hh = torch.tanh(xt_ @ wx + hh @ wh + bb); outs_.append(hh)
auto_g = torch.autograd.grad((torch.stack(outs_) * seeds).sum(), (xx, wx, wh, bb))
print("tanh RNN, nn2.rnn_manual vs autograd, max error per gradient:",
      [f"{(a - b).abs().max().item():.1e}" for a, b in zip((mgx, mgwx, mgwh, mgb), auto_g)])

# %% [markdown]
# **What to notice.** The gradient to the input at step `t` is `w` raised to the number of steps between `t` and the end. The gradient of the shared weight is a **sum over time**, one term per use (the same rule as the shared filter in Step 4, with time in place of space). The lesson's hand-written BPTT for a real `tanh` network agrees with autograd to rounding error.

# %% [markdown]
# ## Step 14 (§9): the product that vanishes or explodes
#
# Through `T` steps the influence of the first state is a product of `T` per-step factors. If each factor is `a`, the product is `a**T`.
#
# **Say it aloud:** `a ** T` is "a to the power T": a multiplied by itself T times.
#
# **Predict first:** is `0.5**32` closer to a thousandth, a millionth or a ten-billionth? Is `1.1**32` closer to 3, 20 or 200?

# %%
factors = [0.5, 0.9, 1.0, 1.1]          # <- edit me
T_max = 32                              # <- edit me

steps_ = np.arange(0, T_max + 1)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for a in factors:
    print(f"a = {a}: a**{T_max} = {a ** T_max:.7e}")
    ax.semilogy(steps_, a ** steps_, label=f"a = {a}")
ax.set_xlabel("steps T"); ax.set_ylabel("a**T (log scale)"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print("lesson's item, zero-state products for 0.5 and 1.1 at 32 steps:", nn2.rnn()["zero_state_products"])

# %% [markdown]
# **What to notice.** On a log scale each factor is a straight line: below one it falls without limit (**vanishing gradient**: the early input cannot be learned from), above one it climbs (**exploding gradient**: fixed in practice by clipping). Only a factor of exactly one carries information unchanged, and that is the idea behind the LSTM's cell state.

# %% [markdown]
# ## Step 15 (§10): LSTM and GRU, gate by gate, then measured against a plain RNN
#
# A **gate** is a number between zero and one (a sigmoid output) that multiplies something. The LSTM keeps a **cell** `c`:
# `c = f * c_old + i * g` (forget gate `f` keeps old memory; input gate `i` admits the candidate `g`), then `h = o * tanh(c)` (output gate `o`).
# The GRU has one state: `h = z * h_old + (1 - z) * n`, where `z` is the retain gate and `n` the candidate.
# Then `nn2.gate_curves()` builds freshly initialised RNN, LSTM and GRU cells (width 16, three seeds) and measures how much the final state depends on the **first** input, for several lengths.
#
# **Say it aloud:** `c = f * c_old + i * g` is "new cell equals forget-gate times old cell, plus input-gate times candidate".
#
# **Predict first:** with `c_old = 1` and `f = i = o = g = 0.5`, what is `c`? Which of the three cell types will lose the first input fastest?

# %%
c_old, f_gate, i_gate, o_gate, g_cand = 1.0, 0.5, 0.5, 0.5, 0.5     # <- edit me (LSTM)
h_old, n_cand, z_gate = 0.5, -0.5, 0.25                              # <- edit me (GRU)

c_new = f_gate * c_old + i_gate * g_cand
h_new = o_gate * math.tanh(c_new)
print(f"LSTM: c = f*c_old + i*g = {f_gate}*{c_old} + {i_gate}*{g_cand} = {c_new}")
print(f"      h = o*tanh(c) = {o_gate}*tanh({c_new}) = {h_new}")
print(f"      d c / d c_old = f = {f_gate}: the cell's direct route back in time is multiplied by the forget gate only")
gru = z_gate * h_old + (1 - z_gate) * n_cand
print(f"GRU : h = z*h_old + (1-z)*n = {z_gate}*{h_old} + {1 - z_gate}*({n_cand}) = {gru}")
print(f"      if z were read as a WRITE gate instead: {(1 - z_gate) * h_old + z_gate * n_cand}")

rows = nn2.gate_curves()
lengths = sorted({r_["length"] for r_ in rows})
kinds = ["RNN", "LSTM", "GRU"]
med = {k: [float(np.median([r_["first_input_norm"] for r_ in rows if r_["kind"] == k and r_["length"] == t])) for t in lengths] for k in kinds}
print("\nmedian over three seeds of |d probe / d first input| (nn2.gate_curves):")
print("length " + "".join(f"{k:>14}" for k in kinds))
for j, t in enumerate(lengths):
    print(f"{t:6d} " + "".join(f"{med[k][j]:14.5e}" for k in kinds))
sig1 = torch.sigmoid(torch.tensor(1., dtype=torch.float64)).item()
print(f"a constant forget gate sigmoid(1) = {sig1:.4f} alone over {lengths[-1]} steps: {sig1 ** lengths[-1]:.7e}")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
for k in kinds:
    ax.semilogy(lengths, med[k], "o-", label=k)
ax.set_xlabel("sequence length"); ax.set_ylabel("gradient to the first input (log)"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** All three decay with length; these are *untrained* cells, so this is what optimisation starts from. The LSTM (its forget bias set to one by the lesson's code) decays far more slowly than the plain RNN, because its cell route is multiplied by a gate near one instead of by a squashed matrix product. The measured LSTM number is not the same as `sigmoid(1)**T`: the real gradient also flows through the gates and the hidden state. The table equals the one printed in the lesson's §10.

# %% [markdown]
# ## Step 16 (§11): a bidirectional RNN sees the future
#
# A **bidirectional** RNN runs one recurrent pass left to right and another right to left, and concatenates the two states at each position. `nn2.bidirectional()` builds a two-layer one with width two per direction, feeds three time steps, then changes only the **last** input and measures how much the output at the **first** position moves.
#
# **Say it aloud:** an output shape `(1, 3, 4)` is "batch one, three time steps, four features: two forward plus two backward".
#
# **Predict first:** can the first output of an ordinary left-to-right RNN change when only the last input changes?

# %%
r = nn2.bidirectional()
print("output shape (B, T, 2*H):", r["output_shape"], "| final-state shape (layers*directions, B, H):", r["state_shape"])
print("change of the FIRST output when only the LAST input is altered:", [round(v, 6) for v in r["future_change"]])

torch.manual_seed(0)
one_way = nn.RNN(1, 2, num_layers=2, batch_first=True)
xq = torch.tensor([1., 2., 3.]).view(1, 3, 1)
xq2 = xq.clone(); xq2[:, 2] = 9
print("the same test on a one-directional RNN:", (one_way(xq2)[0][:, 0] - one_way(xq)[0][:, 0]).abs().flatten().tolist())

# %% [markdown]
# **What to notice.** Every component of the bidirectional first output moved; the one-directional output did not move at all. A model that must predict the next token cannot be bidirectional, because it would be reading the answer. That is why GPT-style models use a causal mask and BERT-style encoders do not.

# %% [markdown]
# ## Step 17 (§12): the fixed-vector bottleneck versus attention, on a copy task
#
# The lesson's `nn2.CopyNet` reads a sequence of token ids with a GRU **encoder** and must write the same sequence back with a GRU **decoder**. With `attention=False` the decoder is given only the encoder's **final state** (one fixed-size vector for the whole input). With `attention=True` it may look back at every encoder state at every output step.
# We train both for the lesson's settings (seed zero, Adam at 0.003, batches of 64, clipping at one, 450 updates at length 12), on the CPU, and test on fresh sequences of the training length and of twice that. **Teacher forcing** means the decoder is fed the correct previous token; **greedy** means it is fed its own previous guess.
#
# **Say it aloud:** `(pred.argmax(-1) == src).float().mean()` is "the fraction of positions where the most likely predicted token equals the source token".
#
# **Predict first:** which variant copies length-12 sequences? Does either copy sequences twice as long as it was trained on?

# %%
train_len = 12                          # <- edit me
n_updates = 450                         # <- edit me (the lesson uses 450)

t0 = time.time()
copy_rows, attn_example = [], None
for use_attention in [False, True]:
    torch.manual_seed(0)
    net = nn2.CopyNet(use_attention)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    gen = torch.Generator().manual_seed(70)
    for step in range(n_updates):
        src = torch.randint(1, 9, (64, train_len), generator=gen)       # ids 1..8; 0 is the decoder's start token
        opt.zero_grad(set_to_none=True)
        logits, _ = net(src)                                            # B,T,9
        loss = F.cross_entropy(logits.flatten(0, 1), src.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    net.eval()
    for length in [train_len, 2 * train_len]:
        gen.manual_seed(900 + length)
        src = torch.randint(1, 9, (256, length), generator=gen)
        with torch.no_grad():
            pred, maps = net(src, teacher=False)
            forced, _ = net(src, teacher=True)
        hits = pred.argmax(-1) == src
        copy_rows.append((use_attention, length, (forced.argmax(-1) == src).float().mean().item(),
                          hits.float().mean().item(), hits.all(-1).float().mean().item(), loss.item()))
        if use_attention and length == train_len:
            attn_example = (src[0].tolist(), pred.argmax(-1)[0].tolist(), maps[0].numpy())
print(f"chance accuracy with 8 tokens: {1 / 8:.3f}")
print("context             length  teacher-forced  greedy token  greedy exact  final train loss")
for use_attention, length, tf_acc, tok, exact, last in copy_rows:
    print(f"{'additive attention' if use_attention else 'fixed final vector':19s} {length:5d}  {tf_acc:14.6f}  {tok:12.6f}  {exact:12.6f}  {last:16.4f}")
print(f"trained and evaluated both variants in {time.time() - t0:.1f} s")

src0, pred0, amap = attn_example
fig, ax = plt.subplots(figsize=(4.6, 3.8))
im = ax.imshow(amap, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(len(src0)), src0); ax.set_yticks(range(len(pred0)), pred0)
ax.set_xlabel("source token (position left to right)"); ax.set_ylabel("output token (top to bottom)")
ax.set_title("attention weights, one held-out sequence", fontsize=10); fig.colorbar(im, ax=ax)
plt.tight_layout(); plt.show()
print("source    :", src0); print("prediction:", pred0)
print("largest weight in each output row sits at source position:", amap.argmax(-1).tolist())

# %% [markdown]
# **What to notice.** Same encoder, same data, same number of updates. The fixed-vector decoder is far from copying: one vector cannot hold a dozen arbitrary tokens after this little training, and its greedy accuracy is well below its teacher-forced accuracy (errors compound once it feeds on its own guesses). The attention decoder copies the training length, and its weight map is a diagonal: for output position `t` it retrieves source position `t`. At twice the training length neither variant gets a whole sequence right: attention fixed the bottleneck, not length extrapolation. (The lesson's table was produced on the Spark; this CPU run gives the same picture with slightly different digits for the fixed-vector rows.)

# %% [markdown]
# ## Step 18 (§13): one attention step by hand
#
# Attention turns **scores** (one per source position) into **weights** with softmax, then returns the weighted average of the source vectors (the **context**).
# With scores `(0, log 3)`: the exponentials are `1` and `3`, their sum is `4`, so the weights are `1/4` and `3/4`.
#
# **Say it aloud:** `alpha = scores.softmax(-1)` is "exponentiate each score and divide by the total, so the weights are positive and sum to one"; `alpha @ values` is "the weighted average of the value rows".
#
# **Predict first:** with value rows `(2, 0)` and `(0, 4)`, what is the context? If you raise the *first* score a little, does the sum of the context go up or down?

# %%
scores = torch.tensor([0., math.log(3.)], dtype=torch.float64, requires_grad=True)   # <- edit me
vals = torch.tensor([[2., 0.], [0., 4.]], dtype=torch.float64)                       # <- edit me (one row per source position)

e = [math.exp(s_) for s_ in scores.tolist()]
print("exp(scores) =", [round(v, 6) for v in e], "sum", round(sum(e), 6), "-> weights", [round(v / sum(e), 6) for v in e])
alpha = scores.softmax(-1)
context = alpha @ vals
print("context = alpha @ values =", context.tolist())
grad_s = torch.autograd.grad(context.sum(), scores)[0]
row_sums = vals.sum(-1)
by_hand_g = [(alpha[i] * (row_sums[i] - context.sum())).item() for i in range(len(row_sums))]
print("d sum(context) / d scores, by hand alpha_i * (g.h_i - g.c):", [round(v, 6) for v in by_hand_g], "| autograd:", grad_s.tolist())
r = nn2.attention()
print("lesson's item:", r["alpha"], r["context"], r["score_gradient"])

# additive (Bahdanau) scoring with the lesson's function: score_i = v . tanh(query @ Wq + key_i @ Wk)
torch.manual_seed(0)
query, keys = torch.randn(3, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64)
wq, wk, v_ = (torch.randn(3, 5, dtype=torch.float64), torch.randn(3, 5, dtype=torch.float64), torch.randn(5, dtype=torch.float64))
ctx, al = nn2.additive(query, keys, keys, wq, wk, v_)
print("nn2.additive on 4 random source states: weights", [round(a, 4) for a in al.tolist()], "sum", round(al.sum().item(), 6), "| context shape", tuple(ctx.shape))

# %% [markdown]
# **What to notice.** The two score gradients are equal and opposite: the weights share one denominator, so raising one score takes probability from the others. Attention *reallocates*. The first source row has the smaller total, so moving weight towards it lowers the context sum. `nn2.additive` is the same softmax-then-average with a small learned network producing the scores; Chapter 6 replaces that network with a dot product.

# %% [markdown]
# ## Step 19 (§14): a causal, dilated convolution over a sequence
#
# For sequences, **causal** means output `t` may read inputs at `t` and earlier, never later. `nn2.causal_conv` pads on the **left only**. With dilation 2 and width 3, output `t` reads positions `t`, `t-2`, `t-4`.
#
# **Say it aloud:** "pad `(K - 1) * d` zeros on the left, none on the right".
#
# **Predict first:** on `(1, ..., 8)` with all-ones weights, what is the fifth output? If you overwrite the last two inputs, which outputs can change?

# %%
dilation = 2                            # <- edit me
xc = torch.arange(1., 9.).view(1, 1, 8)
kc = torch.ones(1, 1, 3)

yc = nn2.causal_conv(xc, kc, dilation)
for t in [0, 1, 4]:
    read = [t - dilation * a for a in range(3) if t - dilation * a >= 0]
    print(f"output {t}: reads input positions {read} -> values {[xc[0, 0, i].item() for i in read]} -> {yc[0, 0, t].item():g}")
print("all outputs:", yc.flatten().tolist())
changed = xc.clone(); changed[..., 6:] = 100
diff = (nn2.causal_conv(changed, kc, dilation) - yc).abs().flatten()
print("after overwriting inputs 6 and 7, outputs that changed:", [i for i, v in enumerate(diff.tolist()) if v > 0],
      "| max change in outputs 0..5:", diff[:6].max().item())
stack_ = [(2, 1, 2 ** i) for i in range(5)]
print("five width-2 layers with dilations 1,2,4,8,16 -> span", nn2.receptive_field(stack_)[0])
r = nn2.temporal_conv()
print("lesson's item:", r["output"], r["future_leak"], r["five_layer_span"])

# %% [markdown]
# **What to notice.** No output before position 6 moved: no future leak. Doubling the dilation at each layer doubles the reach, so the span grows exponentially with depth while each layer stays cheap. This is the convolutional answer to long context (WaveNet, ConvS2S); attention's answer is to connect every pair directly.

# %% [markdown]
# ## Step 20 (§15 to §18): four small fixtures: skip-gram loss, a graph layer, cost terms, a state-space recurrence
#
# Four of the lesson's closing ideas, each as a few numbers.
# - **Skip-gram with negative sampling** (`nn2.sgns`): reward a high dot product with a true neighbour, a low one with random words.
# - **Graph layer** (`nn2.graph_mean`): each node becomes the mean of itself and its neighbours; relabelling the nodes only relabels the output.
# - **Leading cost terms** for sequence length `n`, width `d`, kernel `k`.
# - **State-space recurrence** `h = A*h + B*x` (the linear core of Mamba-style models).
#
# **Say it aloud:** `-log(sigmoid(score))` is "the penalty for a pair that should score high": near zero when the score is large, large when it is very negative.
#
# **Predict first:** in a chain of three nodes with features `(1, 2, 4)`, what does the middle node become?

# %%
center = torch.tensor([[1., 0.]]); positive = torch.tensor([[2., 1.]])
negatives = torch.tensor([[[-1., 0.], [0., 1.]]])                  # B,K,D
sc = [2., -1., 0.]
by_hand_loss = -(math.log(1 / (1 + math.exp(-sc[0]))) + math.log(1 / (1 + math.exp(sc[1]))) + math.log(1 / (1 + math.exp(sc[2]))))
print(f"skip-gram: scores {sc} -> loss by hand {by_hand_loss:.7f} | nn2.sgns {nn2.sgns(center, positive, negatives).item():.7f}")

feats = torch.tensor([[1.], [2.], [4.]])                           # <- edit me (one feature per node)
adj = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])     # a chain 0 - 1 - 2
out_g = nn2.graph_mean(feats, adj)
perm = torch.tensor([2, 0, 1])
print("graph mean (self + neighbours):", out_g.flatten().tolist(),
      "| relabelled nodes give relabelled output, error", (nn2.graph_mean(feats[perm], adj[perm][:, perm]) - out_g[perm]).abs().max().item())

n, d_model, k_width = 128, 64, 3                                   # <- edit me
print(f"cost terms at n={n}, d={d_model}, k={k_width}: recurrent n*d*d = {n * d_model * d_model}, "
      f"attention n*n*d + n*d*d = {n * n * d_model + n * d_model * d_model}, convolution k*n*d*d = {k_width * n * d_model * d_model}")
print(f"attention score entries n*n = {n * n}; a recurrent state holds d = {d_model} numbers")
print("lesson's comparison item:", nn2.comparison())

A_, B_, inputs = 0.5, 2.0, [1., 0., 3.]                            # <- edit me
h_, trace = 0., []
for x_ in inputs:
    h_ = A_ * h_ + B_ * x_; trace.append(h_)
z = nn2.zoo()
print("state-space states:", trace, "| lesson's item:", z["states"], "| composed affine map:", [round(v, 6) for v in z["affine_composition"]],
      "| expert weights stored/active:", z["expert_total_weights"], z["expert_active_weights"])

# %% [markdown]
# **What to notice.** The graph layer is "attention with a fixed, given pattern": who talks to whom is the architecture. The cost terms are counts of leading terms, not timings: attention pays `n*n` for letting every pair interact in one layer; recurrence pays in the number of sequential steps instead. No architecture wins on every axis, which is the lesson's closing point.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked number and re-run. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1 (§1).** A 3×3 convolution with padding 1 and stride 1 on a 32-wide image: what output width? With stride 2? With padding 0 and dilation 2?

# %%
for kwargs in [dict(kernel=3, stride=1, padding=1), dict(kernel=3, stride=2, padding=1), dict(kernel=3, stride=1, padding=0, dilation=2)]:
    size = nn2.out_size(32, **kwargs)
    check = nn.Conv2d(1, 1, kwargs["kernel"], stride=kwargs["stride"], padding=kwargs["padding"], dilation=kwargs.get("dilation", 1))(torch.zeros(1, 1, 32, 32)).shape[-1]
    print(kwargs, "-> nn2.out_size", size, "| nn.Conv2d output width", check)
print("padding 1 with a 3-wide kernel keeps the size; stride 2 halves it; dilation 2 makes the kernel span 5, losing 4.")

# %% [markdown]
# **Try it 2 (§4).** In Step 3, replace the filter by its transpose: every *column* is `(1, 0, -1)`. Predict every output. Then predict the output for a filter of all ones at the top-left position.

# %%
Kv = torch.tensor([[1., 0., -1.]] * 3, dtype=torch.float64).T
print("vertical-difference filter:\n", Kv)
print("output:\n", F.conv2d(X[None, None], Kv[None, None])[0, 0])
print("going down one row adds 5 to every entry, so each column gives a - (a + 10) = -10, three columns: -30")
ones = torch.ones(3, 3, dtype=torch.float64)
print("all-ones filter, top-left output:", F.conv2d(X[None, None], ones[None, None])[0, 0, 0, 0].item(), "= sum of", X[:3, :3].flatten().tolist())

# %% [markdown]
# **Try it 3 (§3).** In Step 6, change the values to `(2, 2, 5, 1)`. Predict the max-pool gradient. (Which entry wins the tied first window is a framework convention: check it.)

# %%
xq_ = torch.tensor([2., 2., 5., 1.], requires_grad=True)
mq = F.max_pool1d(xq_.view(1, 1, 4), 2, stride=1)
print("maxima:", mq.flatten().tolist(), "| gradient of their sum:", torch.autograd.grad(mq.sum(), xq_)[0].tolist())
print("5 wins the second and third windows (gradient 2); the tie in the first window sends its whole gradient to one of the two equal entries, not half to each.")

# %% [markdown]
# **Try it 4 (§9, §10).** How many steps until a per-step factor of 0.9 shrinks a gradient below one millionth? And a factor of `sigmoid(3)` (an LSTM forget gate with bias 3)?

# %%
for a in [0.9, torch.sigmoid(torch.tensor(3.)).item()]:
    T_needed = math.ceil(math.log(1e-6) / math.log(a))
    print(f"factor {a:.4f}: a**T < 1e-6 first at T = {T_needed}  (a**T = {a ** T_needed:.3e}, one step earlier {a ** (T_needed - 1):.3e})")
print("solve a**T = 1e-6 by taking logs: T = log(1e-6) / log(a). A gate nearer one stretches the memory a lot.")

# %% [markdown]
# **Try it 5 (§13).** In Step 18, set the scores to `(0, 0)` and then to `(0, 10)`. Predict the weights and the context each time. What does a very large score gap turn attention into?

# %%
for sc_ in [[0., 0.], [0., 10.]]:
    al_ = torch.tensor(sc_, dtype=torch.float64).softmax(-1)
    print(f"scores {sc_}: weights {[round(v, 6) for v in al_.tolist()]} -> context {[round(v, 6) for v in (al_ @ vals).tolist()]}")
print("equal scores give a plain average; a large gap gives (almost) a lookup of one row: attention ranges between averaging and selecting.")

# %% [markdown]
# **Try it 6 (§12).** In Step 17, set `train_len = 4` and re-run (a few seconds). Predict: does the fixed-vector decoder now copy? The cell below runs that experiment for the fixed-vector variant only, with fewer updates.

# %%
torch.manual_seed(0)
small = nn2.CopyNet(False)
opt = torch.optim.Adam(small.parameters(), lr=.003)
gen = torch.Generator().manual_seed(70)
for step in range(300):
    src = torch.randint(1, 9, (64, 4), generator=gen)
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(small(src)[0].flatten(0, 1), src.flatten())
    loss.backward(); nn.utils.clip_grad_norm_(small.parameters(), 1.); opt.step()
small.eval()
for length in [4, 12]:
    gen.manual_seed(900 + length)
    src = torch.randint(1, 9, (256, length), generator=gen)
    with torch.no_grad():
        hits = small(src, teacher=False)[0].argmax(-1) == src
    print(f"fixed vector trained on length 4, tested on length {length}: greedy token accuracy {hits.float().mean().item():.4f}, exact {hits.all(-1).float().mean().item():.4f}")
print("a short sequence fits in one vector; the bottleneck is about how much must pass through it, not about the GRU being unable to copy.")
