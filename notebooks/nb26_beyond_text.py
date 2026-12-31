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
# # Notebook 26: An image becomes a sentence of patches
#
# Companion to [Chapter 26: Beyond text](../tutorial/26_beyond_text.md), sections 26.2 to 26.6.
# The functions and the model come from `code/18_vision_transformer.py` (`patchify`, `unpatchify`,
# `patch_linear_as_conv`, `ViT`, `train_classifier`, `accuracy`). This notebook copies none of them.
#
# **This notebook downloads nothing.** The chapter trains on the MNIST digits, which must be fetched once.
# Here every image is drawn by a few lines of code in the notebook: a "7" made of two strokes, and bars at
# chosen places. The printed accuracies therefore describe these synthetic images, not MNIST; the chapter's
# own run gives the MNIST numbers.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the image: which strokes are drawn, where, and how much noise
# - the patch size: how many tokens an image becomes and how many numbers each token holds
# - the patch embedding width `d_model`, and the check that "linear layer on patches" equals a convolution
# - a tiny Vision Transformer: layers, heads, pooling, with or without position embeddings
# - a small training run on synthetic bars where position is the only clue
#
# **Run time:** about 10 seconds on a 4-thread laptop CPU. Everything stays on the CPU: the model has a few
# tens of thousands of parameters and the images are 28 by 28 pixels.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up
#
# The chapter's file is named `18_vision_transformer.py`. A Python name may not start with a digit, so
# `load_module` (from `nbhelpers.py`) imports the file by its path and returns it as `vt`. Importing it runs
# no training and loads no data: that only happens in the file's `main()`, which we never call.
#
# *Say it aloud:* "`vt` is the vision-transformer file, loaded as a module."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from nbhelpers import load_module

vt = load_module("18_vision_transformer.py")
torch.set_num_threads(4)
torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=130)
T_START = time.time()
# %matplotlib inline
print("loaded:", [n for n in ("patchify", "unpatchify", "patch_linear_as_conv", "ViT", "train_classifier") if hasattr(vt, n)])

# %% [markdown]
# ## 1. Draw an image
#
# To a computer a grey image is a table of numbers: one number per pixel, 0 for black, 1 for white. We make a
# table of 28 rows and 28 columns filled with 0 and set some entries to 1: a horizontal bar and a slanted
# stroke, which together look like a "7".
#
# PyTorch stores a batch of images as a tensor with four axes, `(B, C, H, W)`: how many images, how many
# colour channels (1 for grey, 3 for red-green-blue), height, width.
#
# *Say it aloud:* "The image tensor has shape B, C, H, W: batch, channels, height, width."
#
# *Predict first:* one grey image of 28 by 28 pixels. What is the shape of the tensor, and how many numbers
# does it hold?

# %%
SIDE = 28                                                 # <- edit me (keep it a multiple of the patch size below)


def draw_seven(bar_row=4, noise=0.0, seed=0):
    """A 'seven': a horizontal bar near the top and a slanted stroke down from its right end."""
    img = torch.zeros(SIDE, SIDE)
    img[bar_row:bar_row + 3, 6:22] = 1.0                  # the bar: 3 rows thick, columns 6..21
    for r in range(bar_row + 3, SIDE - 3):
        c = int(20 - 0.6 * (r - bar_row - 3))             # the stroke moves left as it goes down
        img[r, c - 1:c + 2] = 1.0
    if noise:
        img = (img + noise * torch.randn(SIDE, SIDE, generator=torch.Generator().manual_seed(seed))).clamp(0, 1)
    return img


image = draw_seven(bar_row=4, noise=0.0)                  # <- edit me
x = image[None, None]                                     # add the batch axis and the channel axis
print("image table:", tuple(image.shape), " as a batch tensor:", tuple(x.shape), "= (B, C, H, W)")
print("numbers in the image:", x.numel(), " of which white:", int((image > 0.5).sum()))
fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(image, cmap="gray", vmin=0, vmax=1)
ax.set(title="a synthetic 28 x 28 image", xlabel="column (W)", ylabel="row (H)")
plt.show()

# %% [markdown]
# **What to notice.** The image is nothing more than its numbers. A Transformer reads a *sequence of vectors*;
# the next sections turn this table into one.

# %% [markdown]
# ## 2. Cut the image into patches, by hand (§26.2)
#
# Choose a patch size `P`. Cut the image into squares of `P` by `P` pixels that do not overlap. With a side of
# 28 and `P = 7` there are 4 patches per row and 4 rows of patches.
#
# We number the patches in *raster order*: left to right along the top row of patches, then the next row, as
# you read a page. Patch `n` sits in grid row `n // 4` and grid column `n % 4`. Slicing cuts it out:
# `image[row*P:(row+1)*P, col*P:(col+1)*P]`.
#
# *Say it aloud:* "Patch n is rows r P up to r plus one P, and columns c P up to c plus one P."
#
# *Predict first:* how many patches are there, and how many numbers are in one patch?

# %%
P = 7                                                     # <- edit me: patch size (SIDE must be a multiple of it)
GRID = SIDE // P                                          # patches per side
N = GRID * GRID                                           # number of patches = number of tokens

by_hand = []
for n in range(N):
    row, col = n // GRID, n % GRID
    by_hand.append(image[row * P:(row + 1) * P, col * P:(col + 1) * P])
print(f"side {SIDE}, patch {P} -> {GRID} x {GRID} grid = {N} patches of {P} x {P} = {P * P} numbers each")

SHOW = 1                                                  # <- edit me: which patch to print (0 .. N-1)
print(f"\npatch {SHOW} (grid row {SHOW // GRID}, grid column {SHOW % GRID}) as a {P} x {P} table:")
print(by_hand[SHOW])
flat = by_hand[SHOW].reshape(-1)                          # row after row, into one long vector
print(f"\nflattened to one vector of {flat.numel()} numbers (row 0 first, then row 1, ...):")
print(flat)

fig, axes = plt.subplots(GRID, GRID, figsize=(3.4, 3.4))
for n, a in enumerate(np.atleast_1d(axes).ravel()):
    a.imshow(by_hand[n], cmap="gray", vmin=0, vmax=1)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(str(n), fontsize=7, pad=1)
fig.suptitle("the image as a grid of numbered patches", fontsize=9)
plt.show()

# %% [markdown]
# **What to notice.** Each small picture is one future *token*. Flattening a patch reads it like text: the
# first `P` numbers are its top row, the next `P` its second row. Many patches are entirely black: they are
# tokens that say "nothing here".

# %% [markdown]
# ## 3. The same thing in one call: `patchify`
#
# The chapter's `patchify(x, p)` does all of this at once for a whole batch, with one `view`, one `permute`
# and one `reshape`. It returns shape `(B, N, C*P*P)`: for each image, `N` tokens, each a vector of `C*P*P`
# numbers. That is the shape of a batch of sentences: `(batch, sequence length, vector size)`.
#
# The cell follows the three steps and prints the shape after each, then compares with our hand-cut patches.
#
# *Say it aloud:* "Patchify turns B, C, H, W into B, N, C times P squared."
#
# *Predict first:* what shape does `patchify` return for our one image?

# %%
B, C, H, W = x.shape
step1 = x.view(B, C, H // P, P, W // P, P)                # split height into (grid row, pixel row), width likewise
step2 = step1.permute(0, 2, 4, 1, 3, 5)                   # bring the two grid axes to the front
step3 = step2.reshape(B, (H // P) * (W // P), C * P * P)  # merge grid axes into N, the rest into one vector
print("x                  ", tuple(x.shape), "= (B, C, H, W)")
print("after view         ", tuple(step1.shape), "= (B, C, grid rows, P, grid columns, P)")
print("after permute      ", tuple(step2.shape), "= (B, grid rows, grid columns, C, P, P)")
print("after reshape      ", tuple(step3.shape), "= (B, N, C*P*P)")

patches = vt.patchify(x, P)
print("vt.patchify(x, P)  ", tuple(patches.shape))
print("equal to the three steps above:", torch.equal(patches, step3))
print("equal to the patches cut by hand:", all(torch.equal(patches[0, n], by_hand[n].reshape(-1)) for n in range(N)))
print("unpatchify gives the image back:", torch.equal(vt.unpatchify(patches, P), x))

# %% [markdown]
# **What to notice.** The image is now `N` vectors in a row. No number was changed or lost: `unpatchify`
# rebuilds the image exactly. The only thing that happened is a regrouping.

# %% [markdown]
# ## 4. The patch embedding (§26.2)
#
# A word becomes a vector by looking up a row of the embedding table. A patch is already a vector of `P*P`
# numbers, so no table is needed. One linear layer maps it to the model's width: `nn.Linear(P*P, d_model)`.
# The *same* layer is applied to every patch.
#
# *Say it aloud:* "The patch embedding is one linear layer from P squared numbers to d-model numbers, shared
# by all patches."
#
# *Predict first:* two patches that are both entirely black: do they get the same embedding?

# %%
D_MODEL = 16                                              # <- edit me
torch.manual_seed(0)
patch_embed = nn.Linear(C * P * P, D_MODEL)
with torch.no_grad():
    tokens = patch_embed(patches)                         # (B, N, P*P) -> (B, N, D_MODEL)
print("patches      ", tuple(patches.shape))
print("weight matrix", tuple(patch_embed.weight.shape), "= (d_model, P*P);  bias", tuple(patch_embed.bias.shape))
print("patch tokens ", tuple(tokens.shape), "= (B, N, d_model)")
black = [n for n in range(N) if float(patches[0, n].abs().sum()) == 0]
print("entirely black patches:", black)
if len(black) >= 2:
    print(f"embeddings of patches {black[0]} and {black[1]} are equal:", torch.equal(tokens[0, black[0]], tokens[0, black[1]]),
          "| and equal to the bias alone:", torch.allclose(tokens[0, black[0]], patch_embed.bias))

# %% [markdown]
# **What to notice.** Equal patches get equal embeddings, wherever they are in the image (for an all-zero
# patch the result is just the bias). So after this step the model cannot tell *where* a patch came from.
# Section 6 fixes that with position embeddings.
#
# ### A linear layer on patches is a convolution
#
# A convolution with a `P` by `P` kernel that moves `P` pixels at a time visits each patch exactly once and
# computes a weighted sum of its pixels: the same arithmetic. `vt.patch_linear_as_conv` builds that
# convolution from our linear layer's numbers.
#
# *Predict first:* will the two computations agree exactly, or only roughly?

# %%
conv = vt.patch_linear_as_conv(patch_embed, P)
with torch.no_grad():
    via_conv = conv(x)                                    # (B, d_model, GRID, GRID)
    via_conv_tokens = via_conv.flatten(2).transpose(1, 2) # -> (B, N, d_model), raster order
print("conv weight  ", tuple(conv.weight.shape), "= (d_model, C, P, P): the linear weights, reshaped")
print("conv output  ", tuple(via_conv.shape), "-> as tokens", tuple(via_conv_tokens.shape))
print(f"largest difference linear vs convolution: {float((tokens - via_conv_tokens).abs().max()):.1e}")

# %% [markdown]
# **What to notice.** The two agree to float rounding. Libraries usually write the patch embedding as a
# convolution because it skips the reshaping; it is the same layer.

# %% [markdown]
# ## 5. `[CLS]` and position embeddings (§26.2)
#
# Two additions finish the input sequence. Both are learned vectors of size `d_model`.
#
# 1. **`[CLS]`**: one extra token placed in front of the patch tokens. After the encoder, its output is used
#    as the summary of the whole image.
# 2. **Position embeddings**: one learned vector per position (`N + 1` of them), added to the tokens, so that
#    equal patches at different places are no longer equal.
#
# We build the chapter's `ViT` and follow its `tokens_from_patches` step by step.
#
# *Say it aloud:* "The sequence is CLS followed by the N patch tokens, plus one position vector each."
#
# *Predict first:* how long is the sequence that enters the encoder?

# %%
N_LAYERS, N_HEADS, D_FF, N_CLASSES = 2, 4, 32, 4          # <- edit me
torch.manual_seed(0)
vit = vt.ViT(image_size=SIDE, patch=P, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF,
             n_classes=N_CLASSES, pool="cls", use_pos=True).eval()
with torch.no_grad():
    t_patch = vit.patch_embed(patches)                                   # (B, N, D)
    t_cls = torch.cat([vit.cls.expand(B, -1, -1), t_patch], dim=1)       # (B, 1+N, D)
    t_in = t_cls + vit.pos                                               # (B, 1+N, D)
print("patch tokens          ", tuple(t_patch.shape))
print("[CLS] parameter       ", tuple(vit.cls.shape))
print("after prepending [CLS]", tuple(t_cls.shape), "= (B, 1 + N, d_model)")
print("position table        ", tuple(vit.pos.shape))
print("encoder input         ", tuple(t_in.shape))
print("equals vit.tokens(x):", torch.equal(t_in, vit.tokens(x)))
if len(black) >= 2:
    a, b = black[0] + 1, black[1] + 1                                    # +1: position 0 is [CLS]
    print(f"black patches {black[0]} and {black[1]}: equal before positions: {torch.equal(t_cls[0, a], t_cls[0, b])},"
          f" equal after: {torch.equal(t_in[0, a], t_in[0, b])}")

# %% [markdown]
# **What to notice.** The sequence has `N + 1` positions: the patches and `[CLS]`. After the position
# vectors are added, two identical patches are different tokens. From here on the model is the encoder of
# Chapter 7, unchanged: it never learns that its input was an image.

# %% [markdown]
# ## 6. A tiny ViT forward pass (§26.3)
#
# The rest is the chapter's model, called one stage at a time: encoder, pick the `[CLS]` row, classification
# head. The head is one linear layer from `d_model` to the number of classes.
#
# *Say it aloud:* "The logits are the head applied to the encoder's output at position zero."
#
# *Predict first:* what is the shape of the attention weights in the last layer?

# %%
with torch.no_grad():
    h = vit.encoder(t_in, None)                           # None = no mask: every patch may look at every patch
    cls_row = h[:, 0]
    logits = vit.head(cls_row)
print("images               ", tuple(x.shape))
print("patchify             ", tuple(patches.shape))
print("patch_embed          ", tuple(t_patch.shape))
print("+ [CLS], + positions ", tuple(t_in.shape))
print(f"encoder x{N_LAYERS}           ", tuple(h.shape), "  attention weights per layer:", tuple(vit.last_attention().shape))
print("[CLS] row            ", tuple(cls_row.shape))
print("head                 ", tuple(logits.shape), "= (B, classes)")
with torch.no_grad():
    print("equals vit(x):", torch.equal(logits, vit(x)))
print("logits (untrained, so meaningless):", logits[0])

print("\nparameters by part:")
parts = {"patch_embed": vit.patch_embed, "encoder": vit.encoder, "head": vit.head}
for name, module in parts.items():
    print(f"  {name:12s} {sum(p.numel() for p in module.parameters()):7,d}")
print(f"  {'[CLS]':12s} {vit.cls.numel():7,d}")
print(f"  {'positions':12s} {vit.pos.numel():7,d}   = (1 + N) * d_model = {1 + N} * {D_MODEL}")
print(f"  {'total':12s} {vt.count_parameters(vit):7,d}")
default_vit = vt.ViT()
print(f"\nthe chapter's default ViT (patch 7, d_model 64, 3 layers): {vt.count_parameters(default_vit):,} parameters;"
      f" patch embedding {sum(p.numel() for p in default_vit.patch_embed.parameters()):,}, positions {default_vit.pos.numel():,}")

# %% [markdown]
# **What to notice.** This is the chapter's shape trace (§26.3) with our smaller numbers. Almost all
# parameters sit in the encoder; the parts that are specific to images (patch embedding, `[CLS]`, positions)
# are small. The last line builds the chapter's default model, so you can compare its count with the one
# §26.3 breaks down.

# %% [markdown]
# ## 7. Without positions a ViT sees a bag of patches (§26.6)
#
# Attention by itself ignores order. If we leave the position embeddings out and shuffle the patches, the
# `[CLS]` output cannot change. With position embeddings it does change.
#
# The cell shuffles the patches of our image with a fixed random permutation, shows the shuffled image, and
# feeds both versions to two untrained models.
#
# *Say it aloud:* "Without positions, the logits of the shuffled image equal the logits of the original."
#
# *Predict first:* how large is the change in the logits for the model without positions: exactly 0, about
# 1e-7, or about 0.1?

# %%
perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))    # <- edit me: the seed picks the shuffle
shuffled = vt.unpatchify(patches[:, perm], P)                           # an image made of the same patches, moved
fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.8))
ax[0].imshow(x[0, 0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("original", fontsize=9)
ax[1].imshow(shuffled[0, 0], cmap="gray", vmin=0, vmax=1); ax[1].set_title("same patches, shuffled", fontsize=9)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.show()

for use_pos in (False, True):
    torch.manual_seed(0)
    m = vt.ViT(image_size=SIDE, patch=P, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF,
               n_classes=N_CLASSES, use_pos=use_pos).eval()
    with torch.no_grad():
        change = float((m(x) - m(shuffled)).abs().max())
    print(f"untrained ViT {'with' if use_pos else 'without'} position embeddings: shuffle the {N} patches"
          f" -> max |change in logits| = {change:.2e}")

# %% [markdown]
# **What to notice.** Without positions the change is at the level of float rounding: the model receives the
# same set of tokens and only the order of some additions differs. With positions the change is many orders
# of magnitude larger. The chapter prints the same two lines for an MNIST digit (§26.6).

# %% [markdown]
# ## 8. A task where position is the only clue
#
# The test above used untrained models. Does position matter for *learning*? We make a small dataset where it
# must. Every image holds one bright bar on a noisy background:
#
# - class 0: a horizontal bar in the **top** half; class 1: a horizontal bar in the **bottom** half;
# - class 2: a vertical bar in the **left** half; class 3: a vertical bar in the **right** half.
#
# A bar in the top half and the same bar moved 14 pixels down are built from the same patches. Only *where*
# the patches are differs.
#
# *Say it aloud:* "Top and bottom contain the same patches in different places."
#
# *Predict first:* a model without position embeddings can tell horizontal from vertical. Can it tell top
# from bottom? What accuracy do you expect from it on four equally frequent classes?

# %%
CLASS_NAMES = ["bar top", "bar bottom", "bar left", "bar right"]
NOISE = 0.15                                              # <- edit me


def make_bars(n, seed):
    """n images (n, 1, 28, 28) in [0, 1] and their labels 0..3."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 4, (n,), generator=g)
    xs = torch.zeros(n, 1, SIDE, SIDE)
    for i in range(n):
        offset = int(torch.randint(2, 9, (1,), generator=g))            # where in its half the bar sits
        start = int(torch.randint(2, 7, (1,), generator=g))             # where along its length it begins
        pos = offset + (SIDE // 2 if int(y[i]) in (1, 3) else 0)        # bottom / right: moved by half the image
        if int(y[i]) < 2:
            xs[i, 0, pos:pos + 3, start:start + 20] = 1.0               # horizontal
        else:
            xs[i, 0, start:start + 20, pos:pos + 3] = 1.0               # vertical
    xs = (xs + NOISE * torch.randn(xs.shape, generator=g)).clamp(0, 1)
    return xs, y


x_train, y_train = make_bars(1024, seed=0)                # <- edit me: how many training images
x_test, y_test = make_bars(512, seed=1)
print("train", tuple(x_train.shape), " test", tuple(x_test.shape), " images per class in test:",
      torch.bincount(y_test, minlength=4).tolist())
fig, ax = plt.subplots(1, 4, figsize=(8, 2.3))
for c, a in enumerate(ax):
    a.imshow(x_test[(y_test == c).nonzero()[0, 0], 0], cmap="gray", vmin=0, vmax=1)
    a.set_title(f"class {c}: {CLASS_NAMES[c]}", fontsize=9); a.set_xticks([]); a.set_yticks([])
plt.show()

# %% [markdown]
# Now train two tiny ViTs with the chapter's `train_classifier` (AdamW, warmup, cosine decay): one with
# position embeddings, one without. Everything else is equal, including the random seed.

# %%
STEPS = 150                                               # <- edit me
results, models = {}, {}
for use_pos in (True, False):
    torch.manual_seed(0)
    m = vt.ViT(image_size=SIDE, patch=7, d_model=32, n_layers=2, n_heads=4, d_ff=64, n_classes=4, use_pos=use_pos)
    label = "with positions" if use_pos else "no positions"
    results[label] = vt.train_classifier(m, x_train, y_train, x_test, y_test, steps=STEPS, batch=64, lr=2e-3,
                                         eval_every=STEPS // 3, label=label)
    models[label] = m.eval()

print()
for label, r in results.items():
    with torch.no_grad():
        pred = models[label](vt.normalize(x_test)).argmax(-1)
    per_class = [float((pred[y_test == c] == c).float().mean()) for c in range(4)]
    is_horizontal = (pred < 2) == (y_test < 2)
    print(f"{label:15s} test accuracy {r['test_acc']:.3f} | per class {[round(a, 2) for a in per_class]}"
          f" | horizontal-vs-vertical right: {float(is_horizontal.float().mean()):.3f} | {r['seconds']:.1f} s")

fig, ax = plt.subplots(figsize=(6, 2.8))
for label, r in results.items():
    ax.plot([s for s, _, _ in r["history"]], [l for _, l, _ in r["history"]], label=label)
ax.axhline(np.log(2), color="gray", ls="--", lw=0.8, label="ln 2: knows the bar's direction, guesses the half")
ax.set(xlabel="training step", ylabel="training loss", title="same model, same data, with and without positions")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# **What to notice.** Compare the two printed rows. Both models get the bar's direction right (the
# "horizontal-vs-vertical" column): direction is visible in the *content* of the patches. Only the model with
# position embeddings can also tell which half the bar is in. The model without them is left guessing between
# two classes, so its loss settles near `ln 2`, the loss of a fair coin flip, and its accuracy near one half.
# No amount of training can fix that: for this model the two images are the same input.

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** Change the patch size. For a 28 by 28 grey image, predict the number of tokens, the numbers
# per token, and the number of entries in one attention matrix (tokens plus `[CLS]`, squared) for patch sizes
# 2, 4, 7, 14 and 28. Then do the same for the real ViT-B/16 setting: a 224 by 224 colour image, patch 16.

# %%
print(f"{'image':>12s} {'patch':>6s} {'tokens N':>9s} {'numbers per token':>18s} {'attention entries (1+N)^2':>26s}")
for p in (2, 4, 7, 14, 28):
    shape = tuple(vt.patchify(x, p).shape)
    print(f"{'1x28x28':>12s} {p:6d} {shape[1]:9d} {shape[2]:18d} {(1 + shape[1]) ** 2:26,d}")
big = vt.patchify(torch.zeros(1, 3, 224, 224), 16)
print(f"{'3x224x224':>12s} {16:6d} {big.shape[1]:9d} {big.shape[2]:18d} {(1 + big.shape[1]) ** 2:26,d}")
print("all the same pixels:", [vt.patchify(x, p).numel() for p in (2, 4, 7, 14, 28)])

# %% [markdown]
# *Answer.* Halving the patch size gives four times the tokens and about sixteen times the attention entries. The
# total number of pixels never changes; the patch size only decides how they are grouped. Small patches see
# fine detail and cost a great deal of attention; one patch as large as the image is a single token and
# leaves attention nothing to do. The last row is the chapter's "real sizes" example (§26.2).
#
# **Try it 2.** What happens when the image side is not a multiple of the patch size? Predict, then try
# patch size 5 on the 28 by 28 image.

# %%
try:
    vt.patchify(x, 5)
except AssertionError as err:
    print("AssertionError:", err)
print("28 / 5 =", 28 / 5, "-> the last patch of each row would be incomplete")

# %% [markdown]
# *Answer.* `patchify` refuses: it asserts that the side is a multiple of the patch size. Real pipelines
# resize or crop the image first so that the grid fits.
#
# **Try it 3.** Mean pooling instead of `[CLS]`. Build the ViT with `pool="mean"` and predict: does the
# sequence length change? Which rows of the encoder output feed the head?

# %%
torch.manual_seed(0)
vit_mean = vt.ViT(image_size=SIDE, patch=P, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF,
                  n_classes=N_CLASSES, pool="mean").eval()
with torch.no_grad():
    feats = vit_mean.features(x)
    pooled = vit_mean.pooled(x)
print("encoder output", tuple(feats.shape), " pooled", tuple(pooled.shape))
print("pooled equals the mean of rows 1..N (the patch rows):", torch.allclose(pooled, feats[:, 1:].mean(dim=1)))
print("pooled equals row 0 (the [CLS] row):", torch.allclose(pooled, feats[:, 0]))

# %% [markdown]
# *Answer.* The sequence is the same; the `[CLS]` token is still there. Only the summary changes: the head
# reads the average of the patch rows instead of row 0. The chapter measures both poolings on MNIST (§26.4).
#
# **Try it 4.** Where does the trained model look? Take the trained model with positions from section 8,
# feed it one "bar bottom" image, and plot the last layer's attention from `[CLS]` to the patches. Predict
# which patches get the most attention.

# %%
m_pos = models["with positions"]
idx = int((y_test == 1).nonzero()[0, 0])                  # <- edit me: change the class (0..3)
with torch.no_grad():
    pred = int(m_pos(vt.normalize(x_test[idx:idx + 1])).argmax(-1))
att = m_pos.last_attention()[0].mean(dim=0)[0, 1:]        # mean over heads, [CLS] row, drop the [CLS] column
grid = att.reshape(m_pos.grid, m_pos.grid)
print(f"true class: {CLASS_NAMES[int(y_test[idx])]}, predicted: {CLASS_NAMES[pred]}")
print("attention from [CLS] to each patch (rows and columns of the patch grid):")
print(grid)
print(f"sum over the patches: {float(att.sum()):.2f} (the rest goes to [CLS] itself)")
fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.6))
ax[0].imshow(x_test[idx, 0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("input", fontsize=9)
ax[1].imshow(grid, cmap="viridis"); ax[1].set_title("[CLS] attention per patch", fontsize=9)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.show()

# %% [markdown]
# *Answer.* Compare the printed grid with the picture. The attention from `[CLS]` is a weighted vote over
# the patches; in a small model trained for a few steps it need not sit exactly on the bar, because the
# earlier layer has already mixed information between patches. Read it as "where the summary was gathered
# from", not as an explanation of the decision (Chapter 20 treats that distinction).

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
