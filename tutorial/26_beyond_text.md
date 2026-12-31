# Chapter 26: Beyond text: Vision Transformers, audio, and multimodal models

> **Level:** 301. Assumes Chapters 7, 9, 11, 19.
> **Goal:** See that a Transformer is a general set/sequence processor: turn images into token sequences and train a Vision Transformer on real handwritten digits on your CPU in under a minute; derive and implement CLIP-style contrastive alignment of images and text and use it for zero-shot classification; build a vision-language model in miniature by plugging a frozen image encoder into the Chapter 19 GPT; and know how speech (Whisper), diffusion transformers and protein models reuse the same block.
> **Code:** `code/18_vision_transformer.py` (every number and figure in this chapter; about 3.5 minutes on 4 CPU threads; `--quick` runs smaller budgets in about 1.5 minutes and writes its figures as `*_quick.png`) and `code/test_vision_transformer.py`. · notebook: [notebooks/nb26_beyond_text.ipynb](../notebooks/nb26_beyond_text.ipynb)

---

## 26.1 One block, many modalities

Chapter 12.13 ended with a sentence that this chapter unpacks: the Transformer is a general **set/sequence processor**, so anything you can cut into tokens works. The authors already said so in their conclusion: "We plan to extend the Transformer to problems involving input and output modalities other than text and to investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video" (§7).

Why is that true? Look back at what the encoder of Chapter 7.5 needs from its input: a tensor of shape $(B, T, d_\text{model})$ and, optionally, a mask. Nothing in multi-head attention or the position-wise feed-forward network knows what a token *is*. The word embedding table of Chapter 7.3 is the only text-specific part, and it is a lookup that turns an integer into a vector. Replace it with anything else that produces a sequence of vectors and the rest of the stack runs unchanged. That is the whole trick, and this chapter shows it four times:

| Modality | How it becomes tokens | Which family (Chapter 11.1) | Section |
|---|---|---|---|
| images | cut into patches, flatten, one linear layer | encoder-only (ViT) | 26.2–26.7 |
| image + caption | two encoders, one shared embedding space | two encoders, contrastive (CLIP) | 26.8 |
| audio | log-mel spectrogram, 1-D convolutions over time | encoder–decoder (Whisper) | 26.9 |
| image + text generation | image encoder tokens prepended to text tokens | decoder-only (LLaVA) | 26.10 |

Every model in this chapter is built from `code/transformer.py`'s `Encoder` (pre-norm, Chapter 7.12) or from `code/lab_gpt/my_gpt.py`'s `GPT` (Chapter 19). No new attention code is written.

**Data.** The experiments use MNIST: 60,000 training and 10,000 test images of handwritten digits, 28×28 grey pixels each. The script downloads it once (about 12 MB compressed) with `torchvision` into `~/.cache/tutorial_data` (override with `--data-root` or the `TUTORIAL_DATA` environment variable); it never goes into the repository. If `torchvision` is missing, the script falls back to downloading the four raw IDX files and parsing them with NumPy (`load_mnist_idx`, about 15 lines). Install the CPU build with

```bash
uv pip install --python .venv/bin/python torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 🧠 Think: the question behind this chapter

What spatial information must image tokenization preserve? [Dosovitskiy and colleagues](../paper/explainers/dosovitskiy_vit_2010.11929.md) asked whether a standard Transformer could classify patch sequences; convolutional models already encoded locality and translation structure. A positional table gives a ViT access to arrangement, but classification accuracy alone does not reveal whether it uses that access. Predict whether a ViT without positions can exceed chance on balanced images whose opposite labels have exactly the same bag of patches.

Prediction: ____ (write it in your log before continuing)

---

## 26.2 Images as sequences: the patch trick

### Simple version
A sentence is a list of words. An image is a grid of pixels. To feed an image to a Transformer, cut the grid into small square **patches**, flatten each patch into a vector, and treat that list of vectors as the "sentence". A 28×28 digit cut into 7×7 patches gives a 4×4 grid, so 16 patches, each 49 numbers. The image is now a sequence of 16 tokens.

### Worked example with real pixels
Test image 0 of MNIST is a 7. Its patch 5 (row 1, column 1 of the 4×4 grid, pixels `[7:14, 7:14]`) as 0–255 integers, printed by `stage_patches`:

```
image (1, 1, 28, 28) -> patches (1, 16, 49)  (N = 16 tokens of 49 numbers each)
test image 0 has label 7. Patch 5 (grid row 1, col 1, pixels [7:14, 7:14]) as 0-255 integers:
   185 159 151  60  36   0   0
   254 254 254 254 241 198 198
   114  72 114 163 227 254 225
     0   0   0   0  17  66  14
     0   0   0   0   0   0   0
     0   0   0   0   0   0   0
     0   0   0   0   0   0   0
flattened to one 49-vector (first 14 of 49 entries, scaled to [0,1]): 0.73 0.62 0.59 0.24 0.14 0.00 0.00 1.00 1.00 1.00 1.00 0.95 0.78 0.78
non-zero pixels per patch (raster order): [0, 0, 0, 0, 3, 22, 32, 4, 0, 3, 25, 0, 0, 20, 7, 0]
```

The horizontal bar of the 7 runs through this patch (rows 0–2); the rest is background. Flattening is row-major: the 49-vector starts with row 0 (185/255 = 0.73, 159/255 = 0.62, …), then row 1 (254/255 = 1.00, …). The last line shows that the top four patches and most of the right column are empty: a digit touches only about half of the 16 tokens.

the patch trick (not included in public edition)

### The code
`patchify` is one `view`, one `permute`, one `reshape`:

```python
def patchify(x, p):
    """(B, C, H, W) -> (B, N, C*p*p): non-overlapping p x p patches in raster order."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // p, p, W // p, p)                          # (B, C, H/p, p, W/p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)                                 # (B, H/p, W/p, C, p, p)
    return x.reshape(B, (H // p) * (W // p), C * p * p)             # (B, N, C*p*p)
```

Then one `nn.Linear(49, d_model)` maps every patch to a $d_\text{model}$-vector. That is the **patch embedding**, the image analogue of the word-embedding table. It is applied to every patch with the same weights, exactly like the position-wise FFN of Chapter 7.5 is applied to every position.

**Linear on patches = convolution with kernel = stride = patch size.** A `Conv2d(1, d, kernel_size=7, stride=7)` slides a 7×7 window over the image in steps of 7, so each output position sees exactly one patch and computes a dot product of that patch with the kernel plus a bias. That is the same arithmetic as `nn.Linear` on the flattened patch, with the kernel reshaped from $(d, 1, 7, 7)$ to $(d, 49)$. `patch_linear_as_conv` copies the weights across and the script checks:

```
linear-on-patches vs Conv2d(kernel=stride=7): max |diff| = 0.00e+00
```

Zero to the last bit (`test_patch_linear_equals_conv2d_with_kernel_equal_stride`). Real ViT code uses the convolution because it is faster; the tutorial uses the linear layer because it makes the "patches are tokens" idea literal.

### [CLS] and position embeddings
Two more tokens-worth of parameters finish the input:

1. **A learned `[CLS]` token.** One trainable vector of size $d_\text{model}$ is prepended to the 16 patch tokens, so the sequence has 17 positions. After the encoder, the output at position 0 is used as the summary of the whole image and goes to the classification head. This is BERT's `[CLS]` idea (Chapter 11.1) and it is what the ViT paper does: "Similar to BERT's [class] token, we prepend a learnable embedding to the sequence of embedded patches" (Dosovitskiy et al. 2021, §3.1).

2. **Learned position embeddings.** Attention is order-blind (Chapter 7.4; proved in Chapter 8.6; measured again in §26.6 below). The Chapter 7 model adds sinusoids; ViT adds a learned table $E_\text{pos}\in\mathbb R^{(N+1)\times d}$ with one row per grid cell plus one for `[CLS]`, in raster order. The ViT paper calls these "standard learnable 1D position embeddings" and reports in Appendix D.4 (Table 8) that a factorised 2-D version (separate row and column embeddings concatenated) did no better: 0.642 vs 0.640 ImageNet 5-shot linear accuracy for ViT-B/16, with no position embeddings at 0.614. Our table has 17 rows; since each row belongs to a known (row, column) cell of the grid, it *is* a 2-D position embedding stored in a 1-D table.

In the paper's notation (its Eq. 1):
$$z_0 = [x_\text{class};\; x^1_p E;\; x^2_p E;\; \dots;\; x^N_p E] + E_\text{pos},\qquad E\in\mathbb R^{(P^2 C)\times d},\quad E_\text{pos}\in\mathbb R^{(N+1)\times d}.$$

### The real sizes
ViT-B/16 means the "Base" model (12 layers, $d_\text{model}=768$, 86M parameters, the paper's Table 1) with 16×16 patches. On a 224×224 RGB image: $(224/16)^2 = 196$ patches, each $16\cdot16\cdot3 = 768$ numbers, so the patch embedding is a $768\times768$ matrix plus bias, 590,592 parameters, and the encoder sees 197 tokens. Our digit model: 16 patches of 49 numbers, a $49\times64$ embedding of 3,200 parameters, 17 tokens. The script prints both.

### Why ViT needs more data than a CNN *(literature, not measured here until §26.7)*
A convolution looks at a small neighbourhood and uses the same weights everywhere, so **locality** and **translation equivariance** are built into every layer. The ViT paper says this plainly: "In CNNs, locality, two-dimensional neighborhood structure, and translation equivariance are baked into each layer throughout the whole model. In ViT, only MLP layers are local and translationally equivariant, while the self-attention layers are global" and "the position embeddings at initialization time carry no information about the 2D positions of the patches and all spatial relations between the patches have to be learned from scratch" (§3.1). The consequence, from its introduction: trained on ImageNet alone, ViT lands "a few percentage points below ResNets of comparable size", but "large scale training trumps inductive bias": pre-trained on ImageNet-21k (14M images) or JFT-300M (303M images) and then fine-tuned, ViT matched or beat the best CNNs. Figure 4 of the paper shows the mechanism: "Vision Transformers overfit more than ResNets with comparable computational cost on smaller datasets." Two later fixes, both pointers only: **DeiT** (Touvron et al. 2021) trained ViT-B on ImageNet-1k alone to 81.8% (83.4% with distillation from a CNN teacher) using heavy data augmentation and a "distillation token"; **MAE** (He et al. 2022) pre-trains a ViT with BERT-style masked reconstruction. Both are described in §26.7.

---

## 26.3 Build a ViT from the tutorial's own encoder

`ViT` wraps `Encoder` from `code/transformer.py` with `pre_norm=True` (the modern choice; Chapter 7.12 and 18 explain why it trains without the Noam warmup ritual):

```python
class ViT(nn.Module):
    def __init__(self, image_size=28, patch=7, in_ch=1, d_model=64, n_layers=3, n_heads=4,
                 d_ff=128, n_classes=10, dropout=0.0, pool="cls", use_pos=True):
        super().__init__()
        self.patch, self.pool = patch, pool                          # used by tokens() and pooled()
        self.grid = image_size // patch                              # patches per side
        self.n_patches = self.grid ** 2                              # N
        self.patch_embed = nn.Linear(in_ch * patch * patch, d_model)  # the "patch trick"
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))          # learned [CLS] token
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.n_patches, d_model)) if use_pos else None
        nn.init.normal_(self.cls, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos, std=0.02)
        cfg = TransformerConfig(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                                d_ff=d_ff, dropout=dropout, pre_norm=True)
        self.encoder = Encoder(cfg)                                  # from code/transformer.py
        self.head = nn.Linear(d_model, n_classes)

    def tokens(self, x):
        B = x.size(0)
        t = self.patch_embed(patchify(x, self.patch))                # (B, N, D)
        t = torch.cat([self.cls.expand(B, -1, -1), t], dim=1)        # (B, 1+N, D)
        if self.pos is not None:
            t = t + self.pos                                         # (B, 1+N, D)
        return t

    def features(self, x):
        return self.encoder(self.tokens(x), None)                    # (B, 1+N, D), no mask needed

    def pooled(self, x):
        h = self.features(x)
        return h[:, 0] if self.pool == "cls" else h[:, 1:].mean(dim=1)  # (B, D)

    def forward(self, x):
        return self.head(self.pooled(x))                             # (B, n_classes)
```

Three things to notice. The mask argument is `None`: every patch may look at every patch, the bidirectional encoder of Chapter 11.1. `pool` chooses between the `[CLS]` row and the mean of the patch rows (global average pooling, what CNNs do); §26.4 measures both. And the parameter count, 105,546, is almost all encoder: patch embedding 3,200 + `[CLS]` 64 + positions 17·64 = 1,088 + three layers of 33,472 (attention 4·(64·64+64) = 16,640, FFN 64·128+128+128·64+64 = 16,576, two LayerNorms 256) + final LayerNorm 128 + head 650.

Shape trace for one batch of 128 digits:

```
images        (128, 1, 28, 28)
patchify      (128, 16, 49)
patch_embed   (128, 16, 64)
+ [CLS], +pos (128, 17, 64)
encoder x3    (128, 17, 64)      attention weights per layer: (128, 4, 17, 17)
[CLS] row     (128, 64)
head          (128, 10)          logits, softmax + cross-entropy as in Chapter 3
```

---

## 26.4 Train it: ViT vs CNN vs logistic regression

### Setup
All four models get the same budget and optimizer: 3 epochs over the 60,000 training images in batches of 128 (1,404 steps), AdamW with learning rate $3\cdot10^{-3}$, weight decay 0.05, $\beta=(0.9, 0.98)$, 10% linear warmup then cosine decay to a tenth of the peak (Chapter 18.4), gradient clipping at norm 1. Pixels are scaled to $[0,1]$ and standardised with the usual MNIST mean 0.1307 and standard deviation 0.3081. No data augmentation. The comparison models:

- **Logistic regression:** `Flatten` then `Linear(784, 10)`, 7,850 parameters. A linear classifier on raw pixels, the baseline that tells you how much of MNIST is "easy".
- **Small CNN:** three 3×3 convolutions (16, 32, 64 channels) each followed by ReLU and 2×2 max-pooling (28→14→7→3), then `Linear(576, 128)`, ReLU, `Linear(128, 10)`; 98,442 parameters, chosen to match the ViT's 105,546.
- **ViT** with `[CLS]` pooling and with mean pooling, $d_\text{model}=64$, 4 heads, 3 layers, $d_\text{ff}=128$, patch 7.

[Chapter 0 §0.5](00_foundations_ai_ml_deep_learning.md#05-why-deep-and-what-changed-in-2012) trained the logistic-regression and MLP baselines on the same digits.

[Chapter 35 §35.15](35_reasoning_agents_rag_moe.md#3515-the-platonic-representation-hypothesis-with-a-toy-measurement) asks whether vision and language models converge on the same representation, with a toy measurement.

### Measured
```
| model | params | train time (s) | test accuracy |
|---|---|---|---|
| ViT ([CLS]) | 105,546 | 25.7 | 97.93% |
| ViT (mean pool) | 105,546 | 25.6 | 97.82% |
| small CNN | 98,442 | 13.4 | 99.24% |
| logistic regression | 7,850 | 0.4 | 92.44% |
```

![training curves](figures/vit_training_curves.png)

What the table says, honestly:

- The ViT works. 97.93% on 10,000 held-out digits after 26 seconds of CPU training, built from the Chapter 7 encoder with a 49→64 linear layer in front. The paper's claim that a "standard Transformer directly to images, with the fewest possible modifications" classifies images is reproduced in miniature.
- The CNN is better *and* faster at this size and data scale: 99.24% in 13 seconds. On the curves the CNN is at 96.4% after 175 steps when the ViT is at 80.5%. This is the inductive-bias story of §26.2 in one plot; §26.7 makes it sharper by shrinking the data.
- Logistic regression at 92.4% is the floor: it misclassifies 7.6% of the test digits, and the ViT makes about a quarter as many errors (2.1%).
- `[CLS]` vs mean pooling: 97.93% vs 97.82%, a difference of 11 test images, inside the noise of a single seed. The ViT paper found the same (Appendix D.3): both work, they just want different learning rates.

**Sensitivity, so you do not over-read 97.93%.** The learning rate matters more than the pooling. In a sweep run while developing this chapter (`[CLS]` model, same recipe otherwise): 2 epochs at $10^{-3}$ gave 95.10%, 3 epochs at $10^{-3}$ 96.48%, 3 epochs at $2\cdot10^{-3}$ 97.84%, 3 epochs at $3\cdot10^{-3}$ 97.93%, 5 epochs at $3\cdot10^{-3}$ 98.17% (57 s). The chapter uses 3 epochs at $3\cdot10^{-3}$ for every model to stay within budget; the CNN was not tuned separately, so its margin is if anything understated. One seed each; expect ±0.2 points between seeds.

---

## 26.5 Looking at `[CLS]` attention

The `[CLS]` output is a weighted sum (through the residual stream) of what `[CLS]` attended to. `fig_cls_attention` takes the last layer's attention from `[CLS]` to the 16 patches, averaged over the 4 heads, and paints it over the digit:

CLS attention (not included in this public edition)

Describing only what is there: all 8 digits are classified correctly; the darkest cells sit on the ink (the loop of the 0, the diagonal of the 1, the junction of the 4, the top bar of the 7), and the empty corner patches are nearly white. Two numbers back this up (printed by the script): the Pearson correlation between `[CLS]` attention and the fraction of inked pixels per patch is 0.70, 0.79, 0.56, 0.59, 0.80, 0.61, 0.69, 0.73 for the eight images, and the mean attention on the four corner patches is 0.010 versus 0.151 on the four centre patches (uniform would be 1/16 = 0.0625). The largest single weight is 0.47 (the 3). That is as far as the picture goes. Chapter 20 is the warning: an attention map shows where information was read, not what was done with it, and the FFN and the two earlier layers also shape the `[CLS]` vector. The ViT paper's Figure 6 shows the same qualitative picture on ImageNet and draws the same modest conclusion ("the model attends to image regions that are semantically relevant for classification").

---

## 26.6 Test: no positions means a bag of patches

Chapter 8.6 proved that self-attention without position information is permutation-**equivariant**: permute the input rows and the output rows permute the same way. The `[CLS]` row is not permuted (it stays at position 0), so its output is permutation-**invariant**, and so are the logits. `stage_patches` and `test_vit_without_positions_is_permutation_invariant_and_with_positions_is_not` check this on an untrained model by shuffling the 16 patches with a fixed random permutation:

```
untrained ViT without position embeddings: shuffle the 16 patches -> max |change in logits| = 2.38e-07
untrained ViT with position embeddings:    shuffle the 16 patches -> max |change in logits| = 5.55e-02
```

$2\cdot10^{-7}$ is float32 rounding (the sums happen in a different order); $5.5\cdot10^{-2}$ is a real change. The test also checks the equivariance of the patch rows: output row $j$ of the shuffled input equals output row $\pi(j)$ of the original to $10^{-5}$. Without positions, a ViT is a **bag of patches**: it can count how many patches look like "a horizontal bar" but cannot know whether the bar is at the top (a 7) or the bottom (a 2). The ViT paper's Table 8 quantifies the cost on ImageNet (0.614 vs 0.642); the position table is 1,088 of our 105,546 parameters and is not optional.

**Where this leaves the 🧠 question.** The question was what spatial information image tokenization must preserve. This test answers half of it, for an *untrained* model: without positions, shuffling patches cannot change the logits, so no position-free ViT can tell two arrangements of the same patches apart. It does not show that a ViT *with* positions learns to use them. MNIST cannot show that either, because most digits can be recognized from patch contents alone. The 🔬 Do block builds a task where arrangement is the only signal for the label.

---

## 26.7 Little data: the inductive-bias story, measured

Train both the ViT and the CNN on only **1,000 images** (100 per class, a fixed stratified sample), 400 steps of batch 64 (about 26 passes over the subset), same optimizer, and test on the full 10,000:

```
vit_cls on 1,000 images: train acc 100.00%  test acc 82.66%  (5.8s)
cnn on 1,000 images:     train acc 100.00%  test acc 95.87%  (3.9s)
CNN minus ViT test accuracy with 1,000 images: +13.21 points
```

Both models memorise the 1,000 training images perfectly. The CNN still generalises to 95.9%; the ViT falls to 82.7%. With 60,000 images the gap was 1.3 points; with 1,000 it is 13.2. That is the ViT paper's Figure 4 in miniature: the convolution's built-in assumption that nearby pixels matter and that a stroke means the same thing wherever it appears is worth a lot when there is little data to learn it from. With 60× more data the ViT learns most of it; the ViT paper's claim is that with 300M images it learns all of it and more.

Read as evidence, this measurement supports "the CNN's locality assumption helps when data is scarce" (one seed per model, so the 13.21-point gap has no error bar). It does not show *how* the ViT classifies: 82.66% could come from patch contents alone, with positions barely used. Separating content from arrangement needs a controlled dataset, which is the research move of the 🔬 Do block.

Three responses from the literature, each one paragraph, as pointers rather than things measured here:

**DeiT: augmentation plus distillation through attention** (Touvron et al. 2021). DeiT keeps the ViT architecture and changes only the training: strong data augmentation (RandAugment, Mixup, CutMix, random erasing, repeated augmentation; its Table 8 shows removing them costs several points) and a second special token, the **distillation token**, which plays the same role as `[CLS]` except that its target is the hard label predicted by a teacher network. With a convolutional teacher (RegNetY-16GF) the student reaches 83.4% on ImageNet-1k with no external data, versus 81.8% without distillation; the paper's explanation is that the student inherits the convolutional inductive bias "in a soft way" through the teacher's labels. Trained on one 8-GPU node in two to three days.

**Swin: put locality back** (Liu et al. 2021). Swin starts with 4×4 patches (48 numbers each), computes attention only inside non-overlapping 7×7-patch windows, and **shifts** the window grid between consecutive layers so that information crosses window borders. Between consecutive stages it **merges** 2×2 neighbouring tokens into one with twice the channels, so the token count falls 4× and the feature map becomes a pyramid like a CNN's. Attention cost is then linear in image size instead of quadratic, which is what detection and segmentation at high resolution need. A learned relative position bias inside each window replaces absolute position embeddings.

**MAE: BERT for images** (He et al. 2022). Mask 75% of the patches at random, run the encoder on the 25% that remain (no mask tokens in the encoder, which makes it 3× cheaper), then let a small decoder reconstruct the pixel values of the missing patches with a mean-squared-error loss computed on the masked patches only. The masking ratio is five times BERT's 15% because pixels are redundant: a missing patch can often be filled in from its neighbours, and the task has to be hard enough to force the model to understand the object. After pre-training the decoder is thrown away and the encoder is fine-tuned; a ViT-Huge reached 87.8% on ImageNet-1k with no external data.

---

## 26.8 CLIP: aligning two modalities with a contrastive loss

### Simple version
Instead of teaching an image model "this is class 7", give it pairs of (image, caption) and ask it to tell which caption belongs to which image. Two encoders map images and texts into the same vector space; matching pairs should land close together, non-matching pairs far apart. After training you get a classifier for free: embed the sentence "a photo of the digit seven" and see which images land nearest. No class index, no classification head, and the classes can be changed at test time by writing new sentences. This is **zero-shot classification**, and it is how CLIP (Radford et al. 2021) was trained on 400 million (image, text) pairs from the web.

### Deriving the loss from Chapter 16
Take a batch of $N$ pairs. Let $u_i\in\mathbb R^E$ be the L2-normalised embedding of image $i$ and $v_j$ that of text $j$, so $u_i^\top v_j$ is their cosine similarity in $[-1,1]$. Divide by a **temperature** $\tau$ to get logits $s_{ij} = u_i^\top v_j/\tau$ (Chapter 16.9: a smaller $\tau$ makes the softmax sharper).

Now pose a classification problem: *for image $i$, which of the $N$ texts in the batch is its caption?* The model's answer is a softmax over the row,
$$p(j\mid i) = \frac{\exp(s_{ij})}{\sum_{k=1}^N \exp(s_{ik})},$$
and the correct answer is $j=i$. Maximum likelihood (Chapter 16.4) says: maximise the probability of the right answers, i.e. minimise the cross-entropy $-\log p(i\mid i)$ averaged over the batch. That is the image-to-text loss. The same question asked the other way, *for text $j$, which image?*, uses the columns of the same matrix and gives the text-to-image loss. CLIP averages the two:
$$\mathcal L = \frac12\Big[\frac1N\sum_i -\log\frac{e^{s_{ii}}}{\sum_k e^{s_{ik}}} + \frac1N\sum_j -\log\frac{e^{s_{jj}}}{\sum_k e^{s_{kj}}}\Big].$$
The paper's §2.3 calls this a "symmetric cross entropy loss over these similarity scores" and notes it is the InfoNCE loss of contrastive representation learning. Its Figure 3 pseudocode is exactly what the tutorial implements:

```python
def clip_loss(img_emb, txt_emb, scale):
    logits = scale * img_emb @ txt_emb.t()                           # (B, B) cosine / tau
    labels = torch.arange(logits.size(0), device=logits.device)      # pair i matches i
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
```

Two consequences you can read off the formula. First, by Chapter 3's softmax-plus-cross-entropy gradient ($p-y$), the gradient pulls $u_i$ toward $v_i$ with weight $1-p(i\mid i)$ and pushes it away from every other $v_k$ with weight $p(k\mid i)$: the negatives that currently look most like a match are pushed hardest. Second, the **loss floor**. At initialisation all similarities are near 0, every row is uniform and the loss is $\ln N = \ln 128 = 4.852$ (the script prints the first step at 5.042, close). But the loss cannot reach 0 here: MNIST has 10 classes, so a batch of 128 contains about 12.8 images of each digit, and their captions are drawn from the same handful of templates. An image embedding that depends only on the class cannot distinguish "which seven" its caption is, so the best it can do on row $i$ is to spread probability evenly over the $n_i$ same-class items, giving $\ln n_i$. The script computes this **same-class floor** for every batch:

```
  [clip] step    1/800  loss 5.042  (floor for this batch 2.583)  temperature 0.0700  (0.0s)
  [clip] step  160/800  loss 3.315  (floor for this batch 2.594)  temperature 0.0773  (5.5s)
  [clip] step  320/800  loss 2.995  (floor for this batch 2.620)  temperature 0.0840  (12.7s)
  [clip] step  480/800  loss 2.825  (floor for this batch 2.631)  temperature 0.0866  (21.2s)
  [clip] step  640/800  loss 2.679  (floor for this batch 2.582)  temperature 0.0871  (29.6s)
  [clip] step  800/800  loss 2.682  (floor for this batch 2.576)  temperature 0.0870  (38.0s)
CLIP params 181,259; trained in 38.0s; final loss 2.700 vs same-class floor 2.583 (ln 128 = 4.852 at start); learned temperature 0.0870 (init 0.07)
```

A loss of 2.70 looks terrible next to the 0.04 of §26.4 until you know the floor is 2.58. Web-scale CLIP does not have this problem to the same degree because almost every caption in a batch of 32,768 is unique; it is a property of our 10-class toy, and the floor is the honest baseline to compare against.

**The learned temperature.** CLIP does not fix $\tau$; it learns $\log(1/\tau)$ as a parameter, "initialized to the equivalent of 0.07" and "clipped to prevent scaling the logits by more than 100" (§2.5). The tutorial does the same (`logit_scale`, initial value $\ln(1/0.07)$, clamped at $\ln 100$). Ours drifted from 0.070 to 0.087 in 800 steps; with same-class collisions a slightly softer softmax costs less.

### The two encoders
- **Image encoder:** a fresh `ViT` (same shape as §26.3) trained from scratch by the contrastive loss, `[CLS]` output, then a linear projection to $E=32$ dimensions and L2 normalisation.
- **Text encoder:** `TextEncoder`, a 2-layer pre-norm `Encoder` over **characters** (vocabulary: space, a–z, 0–9, pad, `[CLS]`; 39 ids), learned position embeddings, a `[CLS]` token in front, padding masked with `make_pad_mask`, then the same linear projection and normalisation. CLIP's real text encoder is a 12-layer, 512-wide Transformer over byte-pair tokens with the `[EOS]` position as the sentence vector (§2.4); ours is a Chapter 19 (Step 8) character tokenizer and the Chapter 7 encoder.
- CLIP's §2.3 notes they use "only a linear projection" from each encoder into the joint space, not an MLP; so do we.

Captions are generated from the label with one of five templates, chosen at random per example: `"a photo of the digit {name}"`, `"{name}"`, `"{d}"`, `"the number {name}"`, `"a handwritten {name}"`. Three more templates are **never shown during training** and test whether the text encoder generalises: `"an image of the number {name}"`, `"this is a {name}"`, `"digit {d}"`. Training: 800 steps of batch 128, AdamW at $2\cdot10^{-3}$, 38 seconds.

### Zero-shot classification
`zero_shot_classify` embeds the ten prompts of a template, embeds the test images, and predicts the class whose prompt has the largest cosine similarity. For several templates it averages the normalised text embeddings first; CLIP calls this **prompt ensembling** and does it "over the embedding space instead of probability space" so the cost at test time is unchanged (§3.1.4, where 80 ImageNet prompts gave +3.5%).

```
  zero-shot with template 'a photo of the digit {name}'        (train   ): 96.02%
  zero-shot with template '{name}'                             (train   ): 96.03%
  zero-shot with template '{d}'                                (train   ): 95.97%
  zero-shot with template 'the number {name}'                  (train   ): 95.98%
  zero-shot with template 'a handwritten {name}'               (train   ): 96.05%
  zero-shot with template 'an image of the number {name}'      (HELD-OUT): 88.67%
  zero-shot with template 'this is a {name}'                   (HELD-OUT): 81.62%
  zero-shot with template 'digit {d}'                          (HELD-OUT): 80.10%
  zero-shot, ensemble of the 5 training templates: 96.03%
  zero-shot, ensemble of the 3 held-out templates: 90.87%
```

Read this carefully. **96.0% zero-shot** means: the image/text encoders trained on these same digit classes, but no separate classifier was fitted on test images; writing the ten class names into a sentence and taking the nearest one classifies 96% of the test digits. The five training templates are indistinguishable (all 96.0 ± 0.05%), which does not by itself isolate the image encoder as the limit.

**Does it generalise to prompts it never saw? Partly.** The three held-out templates score 88.7%, 81.6% and 80.1%, a drop of 7 to 16 points, and ensembling them recovers to 90.9%. The pattern is informative: `"an image of the number {name}"` shares the word "number" and the sentence shape with a training template and does best; `"digit {d}"` puts the digit character at position 7 of the string, whereas in training `"{d}"` was always at position 1, and a character-level encoder with *learned absolute* position embeddings (§26.2) has never seen a digit there. Real CLIP sees 400M captions in every conceivable shape; our text encoder saw five. The honest summary: the shared space is real and the class names carry the meaning, but a text encoder trained on five sentence shapes is not a language model, and the prompt-engineering sensitivity CLIP reports (+1.3% on ImageNet from "A photo of a {label}." over the bare label, §3.1.4) is a mild version of what we measure.

![CLIP similarity](figures/clip_similarity.png)

The figure is the 10×10 matrix of cosine similarities between the prompts "a photo of the digit {name}" and the **class-mean** image embedding of the test set (mean of the normalised embeddings of all test images of each class, renormalised). The diagonal averages 0.917, the off-diagonal 0.233, and the argmax of every row is on the diagonal (10/10). The largest off-diagonal entries are 0.46 (the prompt "four" against images of 9), 0.44 ("seven" against 2 and "nine" against 7) and 0.43 ("nine" against 5, "three" against 2); 4–9 and 7–9 are the usual MNIST confusables, the others less so, and the gap to the diagonal (0.89–0.94) is wide enough that none of them flips a class-mean decision.

---

## 26.9 Audio: Whisper is the paper's encoder–decoder with a spectrogram in front

A waveform is one number per sample, 16,000 per second. Attention over raw samples would be absurdly long, so speech models first make a **spectrogram**: slide a short window along the signal, take a Fourier transform of each window, and get one column of frequency energies per time step. Whisper (Radford et al. 2022, §2.2) is specific: "All audio is re-sampled to 16,000 Hz, and an 80-channel log-magnitude Mel spectrogram representation is computed on 25-millisecond windows with a stride of 10 milliseconds." (*Mel* means the frequency axis is warped so that equal steps are equally audible; 80 triangular filters sum the Fourier bins into 80 bands.) The result is a 2-D array, 80 bands × one column per 10 ms: an "image" whose horizontal axis is time. Unlike ViT it is not cut into square patches; it is **tokenized along time**. Whisper's encoder begins with "a small stem consisting of two convolution layers with a filter width of 3 and the GELU activation function where the second convolution layer has a stride of two. Sinusoidal position embeddings are then added to the output of the stem after which the encoder Transformer blocks are applied" (§2.2). A 30-second window is 3,000 frames, and the stride-2 convolution halves that to 1,500 encoder tokens.

The script builds the whole pipeline on a synthetic signal (no training; the point is the shapes). `log_mel_spectrogram` is 15 lines on top of `torch.stft` with a hand-built mel filterbank; `AudioEncoderStem` is the two convolutions; `WhisperShaped` is the tutorial's `Encoder` plus the tutorial's `Decoder`, `Embeddings`, `PositionalEncoding` and `make_tgt_mask`, exactly the Chapter 7 encoder–decoder with the source embedding table replaced by the stem:

```
waveform: 16000 samples (1.0 s at 16000 Hz) -> STFT n_fft=400 (25 ms), hop=160 (10 ms) -> 201 frequency bins x 101 frames -> 80 mel bins x 101 frames
log-mel spectrogram shape: (80, 101)  (n_mels, frames)  min -0.035 max 1.965
encoder input tokens after the stride-2 conv stem: (1, 51, 64)  (B, frames/2, D)
decoder output logits: (1, 6, 64)  (B, T_text, vocab)
Whisper's real sizes: 30 s -> 3000 frames -> 1500 encoder positions; this toy: 101 -> 51
parameters of the toy encoder-decoder: 203,712
```

log-mel spectrogram (not included in this public edition)

The signal is 440 + 880 + 1320 Hz sines, quieter in the first half; the three horizontal bands are the three tones and the vertical stripes at frames 0, 50 and 100 are the onset, the volume step and the end. The encoder turns 101 frames into 51 tokens of $d_\text{model}$; the decoder attends to them through cross-attention (Chapter 7.6) and emits **text tokens**: speech recognition is translation from audio tokens to text tokens, which is why Whisper is in the encoder–decoder row of Chapter 11.1's table.

**Tasks as special tokens.** Whisper does transcription, translation into English, language identification and timestamps with one model by making the decoder's prompt a sequence of special tokens (§2.3): `<|startoftranscript|>`, then a language token (one of 99), then `<|transcribe|>` or `<|translate|>`, then `<|notimestamps|>` or interleaved timestamp tokens quantised to 20 ms, then the text, then the end-of-transcript token (`<|endoftext|>` in the released tokenizer). The same trick as Chapter 5.2's `<bos>`/`<eos>`: the task is just more tokens in the sequence. The largest Whisper is 32 encoder and 32 decoder layers, width 1280, 1.55B parameters (its Table 1); the audio-to-token idea is the same as our 203,712-parameter toy.

---

## 26.10 Multimodal LLMs: a vision-language model in miniature

### The recipe
A modern vision-language model (LLaVA, Liu et al. 2023; Flamingo, Alayrac et al. 2022; and the multimodal versions of production LLMs) is three parts:

1. a **vision encoder**, usually a CLIP-pre-trained ViT, frozen or lightly tuned, that turns an image into patch features;
2. a **projector** (the "connector") that maps those features into the LLM's embedding space: a single linear layer in LLaVA-1, a two-layer MLP in LLaVA-1.5 (§3.3 of that paper), or a small cross-attention "resampler" (Flamingo's Perceiver Resampler, BLIP-2's Q-Former) that compresses the patches into a fixed number of tokens;
3. a **decoder-only LLM** that receives the projected image tokens *prepended to the text tokens* and is trained with the ordinary next-token loss on the text.

Nothing about the LLM changes except that some of the vectors entering its first layer come from the projector instead of the embedding table. Training is staged. In LLaVA's terms: stage 1, **feature alignment**, trains only the projector on image-caption pairs so that image features land where the LLM's word embeddings are (LLaVA-1.5 uses 558K pairs, learning rate $10^{-3}$); stage 2, **visual instruction tuning**, unfreezes the LLM and trains projector + LLM on 665K multimodal instruction examples at $2\cdot10^{-5}$ (its Table 9). The token budget is real: LLaVA-1.5 uses CLIP ViT-L/14 at 336×336 pixels, which is $(336/14)^2 = 576$ patch tokens per image before the text even starts (the 576 follows from the stated encoder and resolution; the paper does not print the number itself). That is why resamplers exist and why high-resolution variants tile the image.

### The toy: frozen ViT → linear projector → Chapter 19 GPT
`stage_vlm` builds exactly this with the pieces already on disk:

- **Vision encoder:** the `[CLS]` ViT trained in §26.4, frozen. `features(x)` gives 17 tokens of 64 dims per image.
- **Projector:** `nn.Linear(64, 128)`, applied to every token (8,320 parameters). Two variants: all 17 tokens, or the `[CLS]` token only (a one-token "resampler").
- **LLM:** the Chapter 19 `GPT` (RMSNorm, RoPE, GQA, SwiGLU; $d_\text{model}=128$, 4 layers, 743,552 parameters) with a 40-character tokenizer. Stage 0 pre-trains it **on text only** (200 steps, 29 s) on 4,000 generated lines such as `"7 this digit is seven."`, `"the digit 7 is called seven."`, `"i see a 7, which is seven."`: it learns how digit characters map to digit names, the way an LLM knows words before it ever sees a pixel. Check: given `"<d> this digit is "` it writes the right name for 10/10 digits.

The one piece of new code is a forward pass that accepts embeddings in front of the token ids:

```python
def gpt_forward_with_prefix(gpt, prefix, idx):
    """GPT.forward, but with `prefix` (B, K, D) embeddings in front of the text tokens."""
    B, T = idx.shape
    x = torch.cat([prefix, gpt.embed(idx)], dim=1)                     # (B, K+T, D)
    K = prefix.size(1)
    cos, sin = gpt.cos[: K + T], gpt.sin[: K + T]
    for block in gpt.blocks:
        x = block(x, cos, sin, None)
    return gpt.head(gpt.norm(x))                                       # (B, K+T, vocab)
```

(`test_prefix_forward_equals_plain_forward_when_prefix_is_the_embedding` checks that feeding the first three tokens' own embeddings as the prefix reproduces `GPT.forward` to $10^{-5}$.) The training sequence is `[image tokens] + " this digit is " + "seven."`, with the loss computed only on the characters of the answer (`vlm_batch` sets the prompt targets to $-100$, which `cross_entropy` ignores). Evaluation is **generation**: feed the image tokens and `" this digit is "`, decode greedily until a `.`, and count the output as correct only if it is the exact name.

### Measured
```
| visual tokens | untrained | stage 1: projector only | stage 2: + GPT |
|---|---|---|---|
| all | 1.05% | 90.70% | 94.30% |
| cls | 3.60% | 78.30% | 96.10% |
```
(2,000 test images; stage 1 = 200 steps training the 8,320 projector weights only, 10 s; stage 2 = 150 more steps with the GPT unfrozen at $3\cdot10^{-4}$, 9 s. Sample generations for test images 0–7: `7->'seven', 2->'two', 1->'one', 0->'zero', 4->'four', 1->'one', 4->'four', 9->'nine'`.)

Three things to take from this table:

- **Stage 1 alone works: 90.7%.** The GPT never saw an image and none of its 743,552 weights moved. An 8,320-parameter linear map was enough to translate the ViT's features into vectors that the frozen language model reads as "this is a seven". That is LLaVA's feature-alignment stage, and it is the whole idea of a vision-language model: the image encoder speaks, the projector translates, the LLM answers in words.
- **Unfreezing the LLM helps: 94.3% / 96.1%.** Stage 2 lets the GPT adapt to the new kind of input. With a single visual token the frozen LLM struggles (78.3%; one vector has to carry everything, and a random linear map of the `[CLS]` vector is a poor prompt) but after stage 2 it is the best variant.
- **The frozen encoder’s classifier scored 97.9%.** This is a useful baseline, not an upper bound on a different classifier or VLM reading its features; the VLM measured 94–96% on all test images.

This is the entire architecture of a production multimodal assistant with every dimension divided by a factor of tens to thousands: a CLIP ViT-L/14 for our 105k-parameter ViT, a 7B–70B LLM for our 0.7M GPT, 576 tokens per image for our 17, and 558K captions plus 665K instructions for our 200 + 150 steps.

---

## 26.11 Other modalities, one paragraph each *(descriptions, not measured here)*

**Diffusion transformers (DiT; Peebles & Xie 2023).** A diffusion model learns to remove noise from a noised image, step by step. DiT replaces the usual convolutional U-Net with a ViT: the input is the noised **latent** of an image (a 32×32×4 array from a pre-trained VAE for a 256×256 image), "patchified" with patch size 2 into $(32/2)^2 = 256$ tokens, run through standard pre-norm blocks, and decoded linearly back to a noise prediction per patch. The key design choice is **conditioning on the noise level and the class**: the embeddings of timestep $t$ and label $c$ are fed into an "adaLN-Zero" block that *regresses the LayerNorm scale and shift* (and a zero-initialised gate before each residual add) from them, which beat both cross-attention and extra conditioning tokens in their ablation (their Figure 5). Sample quality tracked the Transformer's FLOPs (more layers, or smaller patches), reaching FID 2.27 on ImageNet 256×256. Sora-style video models are the same idea with space-time patches ([OpenAI's technical report](https://openai.com/index/video-generation-models-as-world-simulators/)).

**Proteins: AlphaFold 2's Evoformer** (Jumper et al., *Nature* 2021, ["Highly accurate protein structure prediction with AlphaFold"](https://www.nature.com/articles/s41586-021-03819-2); the Evoformer is its Figure 3 and Supplementary §1.6). The input is not one sequence but a *multiple sequence alignment* (many related proteins stacked) and a *pair representation*, one vector for every pair of residues $(i,j)$. The Evoformer block runs attention along the rows and along the columns of the alignment, and updates the pair representation with **triangle updates**: the edge $(i,j)$ is refined using the edges $(i,k)$ and $(k,j)$ for all $k$, a built-in reminder that distances must satisfy the triangle inequality. Attention over residues is then biased by the pair representation. This is the paper's §7 prediction coming true in a domain with no words at all: the "tokens" are amino acids and residue pairs.

**Graphs and sets.** Chapter 8.9 showed that self-attention is message passing on a complete graph with learned, input-dependent edge weights. A graph Transformer keeps that view and adds the graph: mask attention to the edges, or add a learned bias per edge type or per shortest-path distance (Graphormer), or inject node-position features such as Laplacian eigenvectors in place of sinusoids. For unordered **sets** (point clouds, the objects in a scene), the permutation equivariance of §26.6 is the feature rather than the bug: omit the position embeddings and the model is a set function for free.

**Time series and tabular data.** A time series is already a sequence; the choices are what a token is (one time step, or a patch of consecutive steps, as in PatchTST, which is the ViT trick along one axis) and whether to forecast with an encoder plus regression head or a decoder that predicts the next patch. For tables, each column becomes a token: a numeric cell through a small linear map, a categorical cell through an embedding, and attention mixes the columns of one row (FT-Transformer). The honest state of the literature is that on small tabular datasets gradient-boosted trees remain hard to beat; the Transformer's advantage appears with pre-training across many tables.

**World models and robotics.** An agent's experience is a sequence of (observation, action, reward) and can be tokenised as such: images through a ViT or a learned discrete codebook, actions and rewards quantised into bins, and a decoder-only Transformer predicting the next token (Decision Transformer, Gato, the RT series). Discretised actions are then *generated* like text, and conditioning on a desired return or a language instruction is just more tokens in the prompt, the same move as Whisper's task tokens in §26.9.

---

## 26.12 What to remember

1. The Transformer block consumes $(B, T, d_\text{model})$. Everything modality-specific is in the **tokenizer**: patches + linear layer for images, spectrogram + convolutions for audio, a projector for cross-modal tokens.
2. Patch embedding is a linear layer, equal to a convolution with kernel = stride = patch (measured difference 0.00). ViT = that + `[CLS]` + learned positions + the Chapter 7 encoder.
3. Without positions a ViT is a bag of patches ($2\cdot10^{-7}$ change under shuffling); with them it is not ($5.5\cdot10^{-2}$).
4. On MNIST with 60k images: ViT 97.9%, CNN 99.2%, linear 92.4%. With 1k images the CNN leads by 13 points: convolutions carry an inductive bias the ViT must learn from data. DeiT, Swin and MAE are three ways to pay for that.
5. CLIP's loss is cross-entropy over a batch of pairs, both ways, with a learned temperature. Zero-shot = nearest class prompt. Ours: 96.0% with training templates, 80–89% on unseen ones, floor-limited loss 2.70 vs 2.58.
6. A multimodal LLM is image tokens prepended to text tokens. A frozen 0.7M-parameter GPT plus an 8,320-parameter linear projector named the digit in 90.7% of images; unfreezing the GPT gave 94–96%.

---

### 🔬 Do: an experiment, end to end

**Research move: a constructed control dataset, with a negative control that must sit exactly at chance.** MNIST cannot separate "uses arrangement" from "uses content", so build data where content carries no label information: each image has an opposite-label partner made of exactly the same patches, swapped. Then a model without positions *cannot* do better than chance, and a model with positions can only do better by using arrangement.

**Hypothesis:** positions enable a spatial distinction that content-only pooling cannot represent. **Prediction:** your 🧠 answer (can the position-free ViT exceed chance?), plus a threshold for the position-enabled ViT before running, for example "test accuracy at least 0.9 in every seed". Write both in `work/chapters/ch26/log.md`.

**Design.** Reuse `ViT` and `unpatchify` from `18_vision_transformer.py`. Generate noisy four-patch images: brighten the top-left patch, then swap it with bottom-right to create an opposite-label partner with the same patch multiset. Use 32 training pairs and 64 fresh test pairs (data seeds 100 and 101), so test accuracy moves in steps of 1/128. Train width-32, two-layer, four-head, FFN-64 ViTs with and without positions for 150 full-batch AdamW updates at 0.003, decay 0.01, model seeds 0–2. Deep-copy one initialization per seed; remove only the position parameter for the baseline. Dropout is zero. This constructed task isolates arrangement; it is not MNIST.

**Metrics:** train and test accuracy, and `paired_logit_gap`, the largest absolute logit difference between a test image and its patch-swapped partner (zero means the model cannot tell them apart). **Error bar and variance source:** three model seeds (initialization and therefore training trajectory); report the range of each metric per arm. For the position-free arm the expected value is exact, not statistical: identical logits for the two members of a pair mean exactly one of them is classified correctly, so accuracy is 0.5 (barring a near-tie at float32 rounding), and any other value is a bug or leakage, not noise.

**[run here]** on your CPU (about 2 s; no MNIST download needed, no GPU). Author evidence lives in `runs/research/reference/ch26/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch26_spatial_control.py --out work/chapters/ch26/my_run
```

Reference output **[run here]**: x86 CPU, four threads; complete rows, not a selected best seed (`runs/research/reference/ch26/reference/raw.txt`):

```text
seed | positions | train_acc | test_acc | paired_logit_gap
0 | False | 0.5 | 0.5 | 2.086e-07
0 | True | 1.0 | 1.0 | 8.013e+00
1 | False | 0.5 | 0.5 | 1.192e-07
1 | True | 1.0 | 1.0 | 7.533e+00
2 | False | 0.5 | 0.5 | 1.788e-07
2 | True | 1.0 | 1.0 | 7.183e+00
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Does the no-position baseline remain invariant after training, not merely at initialization (§26.6 tested only an untrained model)? Are test pairs truly new noise samples?

**What would change your mind:** above-chance accuracy, or a paired-logit gap well above float32 rounding (say $10^{-4}$), in any position-free row would refute the implementation's invariance and trigger a leakage or permutation audit before any claim of discovery. A position-enabled ViT that failed to beat chance in any seed would refute "positions enable the distinction" for this training budget. **What this does not show:** a general advantage over CNNs, MNIST accuracy, or spatial *generalization*: the marker always sits in the same two corners, so the model may have learned a fixed-location detector.

### 🛠 Build: the artefact

Keep a spatial control dataset recipe and a paired train/test accuracy table with an invariance audit in `work/chapters/ch26/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, plus `results.md` (the recipe in five lines, the six rows with per-arm ranges, and an **invariance** paragraph explaining why the position-free arm must score exactly 0.5) and `abstract.md`. Link the driver rather than copying code; compare with `runs/research/reference/ch26/reference/`, which is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch26/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch26; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "
import json
r = json.load(open('$d/my_run/results.json'))
assert {(x['seed'], x['positions']) for x in r} == {(s, p) for s in (0, 1, 2) for p in (False, True)}
assert all(x['test_acc'] == 0.5 and float(x['paired_logit_gap']) < 1e-4 for x in r if not x['positions'])" \
  && grep -qi 'invarian' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** run, filling this skeleton: **claim**: "on paired images with identical patch contents and opposite labels, a ViT with positions reached ___ test accuracy in all three seeds, and without positions it stayed at exactly 0.5." **Why**: without positions the `[CLS]` output is invariant to patch order (§26.6), so partners get identical logits. **Evidence**: your accuracy rows and paired-logit gaps for both arms. **Caveat**: a constructed task with a fixed marker location; this shows a capability, not general spatial understanding.

**Whiteboard, from memory:** draw two differently arranged images with the same patch multiset; trace which information is erased by invariant pooling. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch26/my_run/abstract.md` from your rows. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We tested whether positional embeddings enable a ViT to learn distinctions absent from a bag of patches. Each synthetic image was paired with an opposite-label image obtained by swapping two patches, preserving all patch contents. Training and test sets used independent noise, and positional and content-only models shared initial non-positional parameters. Across three model seeds, both training and test accuracy reached 1.0 with positions and remained 0.5 without them. Content-only paired-logit differences reached 2.086e-07 at most (rounded), consistent with numerical permutation invariance. The experiment supplies both an architectural negative control and a learnable spatial task. It does not reproduce the chapter’s MNIST scores or establish general image understanding. Its narrow construction deliberately excludes content cues, augmentation and natural-image variability. Extending the test to new marker locations would distinguish learned coordinate associations from broader spatial generalization. The negative control also checks that the training procedure has not accidentally introduced label leakage.

- “Why not use random labels as the negative control?” *Random labels test memorization. Paired opposite labels test a specific architectural invariance and make its limit identifiable.*
- “Could the result establish image understanding?” *No. The task is a simple positional marker; natural images require broader tests and stronger baselines.*

**The senior-researcher follow-up question:** “Your position-enabled ViT scores 1.0, but the bright patch only ever appears in two places. What has it actually learned, and how would you find out?” *A good answer says the cheapest explanation is a fixed-location detector ("is the top-left patch bright?"), which needs positions but no general notion of arrangement. The test is to move the marker to locations never seen in training (train on some corners, test on others) and to vary the image size. If accuracy collapses on new locations, the model learned coordinates, not spatial relations, and the claim must say so.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch26/log.md`: date/timezone; question above; prediction and threshold recorded before execution; setup (command, hashes, data seeds, model seeds); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against your rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted the position-free ViT would stay at chance *and* your threshold for the position-enabled ViT held in every seed; **near** if you predicted "near chance" without seeing that it must be *exactly* 0.5, or your threshold missed; **miss** if you predicted that a position-free ViT could learn the distinction with enough training. Add one sentence on why.

Open questions (real ones; the chapter does not settle them):

- [Can locality reduce the amount of spatial learning required?](../paper/explainers/liu_swin_2103.14030.md)
- [What changes when image and text embeddings are aligned?](../paper/explainers/radford_clip_2103.00020.md)
- [Do learned 2-D position embeddings generalize to marker locations never seen in training?](../paper/explainers/dosovitskiy_vit_2010.11929.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch26/log.md ABSTRACT=work/chapters/ch26/my_run/abstract.md RESULTS=work/chapters/ch26/my_run/results.md RAW=work/chapters/ch26/my_run/raw.txt > work/chapters/ch26/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch26/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. A 224×224 RGB image with 16×16 patches: how many tokens, and how many numbers per token before projection? *(196 tokens; 16·16·3 = 768 numbers each. With the `[CLS]` token the encoder sees 197 positions.)*
2. Why does `nn.Linear(49, d)` on flattened 7×7 patches equal `Conv2d(1, d, 7, stride=7)`? *(With kernel = stride the convolution evaluates each 7×7 window exactly once with no overlap, computing kernel·patch + bias, which is the linear layer applied to the flattened patch; the weights are the same numbers reshaped from (d, 1, 7, 7) to (d, 49). Measured max difference 0.)*
3. You remove the position embeddings from a ViT and shuffle the patches of a test image. What happens to the `[CLS]` logits, and why? *(They do not change, up to float rounding, measured 2.4·10⁻⁷. Self-attention without positions is permutation-equivariant (Chapter 8.6) and `[CLS]` stays at index 0, so its output is invariant. The model has become a bag of patches.)*
4. In the 1,000-image experiment both models reach 100% training accuracy. Why does the CNN generalise better (95.9% vs 82.7%)? *(Locality and translation equivariance are built into convolutions, so the CNN does not need data to learn that neighbouring pixels belong together and that a stroke means the same thing anywhere; the ViT's global attention and learned positions must learn those facts from the 1,000 images. With 60,000 images the gap shrinks to 1.3 points.)*
5. Write the symmetric InfoNCE loss and say which Chapter 16 principle it is an instance of. *(With logits $s_{ij} = u_i^\top v_j/\tau$: $\mathcal L = \tfrac12[\text{CE over rows} + \text{CE over columns}]$ with target $i$ for row/column $i$, i.e. $-\log \text{softmax}_j(s_{ij})_{j=i}$ averaged, plus the transpose. It is maximum likelihood (Chapter 16.4) for the classification problem "which of the N captions belongs to image i", and symmetrically for texts.)*
6. Our CLIP training loss stalls near 2.7. Is training broken? *(No. With 10 classes and batch 128, about 12.8 items per batch share a class and near-identical captions; an embedding that depends only on the class can at best spread probability over them, giving a floor of about ln 12.8 ≈ 2.55; measured 2.58. The loss is 0.12 above the floor, and zero-shot accuracy is 96%.)*
7. In LLaVA-style training, what is trained in stage 1 and stage 2, and what did our toy measure for each? *(Stage 1 trains only the projector with the vision encoder and LLM frozen (feature alignment): 90.7% with 17 visual tokens. Stage 2 unfreezes the LLM (instruction tuning): 94.3%, or 96.1% with a single `[CLS]` token.)*
8. Why does Whisper's encoder use a stride-2 convolution before the Transformer blocks, and how many tokens does a 30-second window produce? *(The log-mel spectrogram has one frame per 10 ms, 3,000 frames for 30 s; attention cost is quadratic in length, so the stride-2 convolution halves it to 1,500 tokens while the width-3 convolutions let each token summarise its neighbours. In our toy 101 frames became 51 tokens.)*

## Sources

All URLs were opened on 2026-12-08. Each paper was read from its arXiv PDF (the Nature article from the publisher's page) and the quoted phrases are recorded in `runs/review_20261208/cite-e/sources_checked_26_beyond_text.md` (local/historical artifact omitted). No factual correction was needed in this chapter. The chapter's own measurements were not re-checked: they are the repository's recorded results.

**Primary sources**

1. A. Vaswani and seven co-authors, “Attention Is All You Need”, NeurIPS 2017, <https://arxiv.org/abs/1706.03762> (the sentence of §7 on other modalities; §26.1, §26.11).
2. A. Dosovitskiy and eleven co-authors, “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale”, ICLR 2021, <https://arxiv.org/abs/2010.11929> (the `[class]` token and the 1-D position embeddings of §3.1; Eq. 1; Table 1, ViT-Base: 12 layers, width 768, 86M parameters; the inductive-bias paragraph; ImageNet-21k with 14M images and JFT with 303M; Figure 4 and Figure 6; Appendix D.3 on the class token against average pooling; Appendix D.4 and Table 8: 0.61382 with no position embedding, 0.64206 with 1-D, 0.64001 with 2-D; §26.2, §26.4 to §26.7).
3. H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles and H. Jégou, “Training data-efficient image transformers & distillation through attention”, 2020, <https://arxiv.org/abs/2012.12877> (DeiT-B at 81.8% and 83.4% with the distillation token; the RegNetY-16GF teacher; hard-label distillation; “in a soft way”; the augmentation ablation of its Table 8; one 8-GPU node for two to three days; §26.2, §26.7).
4. Z. Liu and seven co-authors, “Swin Transformer: Hierarchical Vision Transformer using Shifted Windows”, 2021, <https://arxiv.org/abs/2103.14030> (4 × 4 patches of 48 numbers, windows of $M=7$, shifted windows, merging of 2 × 2 neighbours into $2C$ channels, linear complexity, relative position bias; §26.7).
5. K. He, X. Chen, S. Xie, Y. Li, P. Dollár and R. Girshick, “Masked Autoencoders Are Scalable Vision Learners”, 2021, <https://arxiv.org/abs/2111.06377> (75% masking, the encoder without mask tokens, “3× or more”, mean squared error on masked patches only, BERT's 15%, ViT-Huge at 87.8%; §26.7).
6. A. Radford, J. W. Kim and ten co-authors, “Learning Transferable Visual Models From Natural Language Supervision”, 2021, <https://arxiv.org/abs/2103.00020> (400 million pairs; §2.3: the symmetric cross-entropy loss, InfoNCE, the linear projection, the pseudocode of Figure 3; §2.4: the 12-layer, 512-wide text encoder read at `[EOS]`; §2.5: the temperature initialised to 0.07 and clipped at 100, minibatch 32,768; §3.1.4: +1.3% from the prompt template, +3.5% from 80 prompts ensembled in embedding space; §26.8).
7. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever, “Robust Speech Recognition via Large-Scale Weak Supervision”, 2022, <https://arxiv.org/abs/2212.04356> (§2.2: 16,000 Hz, 80 mel channels, 25 ms windows, 10 ms stride, the two-convolution stem; §2.3: the task tokens, 99 languages, timestamps to the nearest 20 ms; Table 1: Large with 32 layers, width 1280, 1550M parameters; §26.9), and the released tokenizer, [`whisper/tokenizer.py`](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py) (`<|endoftext|>` as the end token; the file now lists 100 languages, one more than the paper).
8. H. Liu, C. Li, Q. Wu and Y. J. Lee, “Visual Instruction Tuning”, NeurIPS 2023, <https://arxiv.org/abs/2304.08485> (LLaVA: the linear projection, stage 1 feature alignment with only the projection trained, stage 2 end to end with the vision encoder frozen; §26.10), and H. Liu, C. Li, Y. Li and Y. J. Lee, “Improved Baselines with Visual Instruction Tuning”, CVPR 2024, <https://arxiv.org/abs/2310.03744> (LLaVA-1.5: the two-layer MLP of its §3.3, CLIP ViT-L at 336 px, 558K and 665K examples, learning rates 1e-3 and 2e-5 in its Table 9; §26.10).
9. J.-B. Alayrac and twenty-six co-authors, “Flamingo: a Visual Language Model for Few-Shot Learning”, NeurIPS 2022, <https://arxiv.org/abs/2204.14198> (the Perceiver Resampler; §26.10), and J. Li, D. Li, S. Savarese and S. Hoi, “BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models”, 2023, <https://arxiv.org/abs/2301.12597> (the Querying Transformer; §26.10).
10. W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers”, 2022, <https://arxiv.org/abs/2212.09748> (latents of shape 32 × 32 × 4 for 256 × 256 images, patch size 2, adaLN-Zero against cross-attention and in-context conditioning in its Figure 5, FID 2.27; §26.11), and OpenAI, “Video generation models as world simulators”, 2024, <https://openai.com/index/video-generation-models-as-world-simulators/> (“Sora is a diffusion transformer”; spacetime patches; §26.11).
11. J. Jumper and thirty-three co-authors, “Highly accurate protein structure prediction with AlphaFold”, *Nature* 596, 2021, pp. 583–589, <https://www.nature.com/articles/s41586-021-03819-2> (the Evoformer of its Figures 1e and 3a, the MSA and pair representations, the triangle inequality and the triangle multiplicative update, Supplementary Methods 1.6; §26.11).
12. Y. LeCun, C. Cortes and C. J. C. Burges, *The MNIST database of handwritten digits*, dataset card at <https://huggingface.co/datasets/ylecun/mnist> (28 × 28 images, 60,000 for training and 10,000 for testing; §26.1), and PyTorch Foundation, [`examples/mnist/main.py`](https://github.com/pytorch/examples/blob/main/mnist/main.py) (the normalisation constants 0.1307 and 0.3081; §26.4).
13. Papers named in §26.11 whose arXiv records were opened for title, authors and venue only: C. Ying and seven co-authors, “Do Transformers Really Perform Bad for Graph Representation?” (Graphormer), NeurIPS 2021, <https://arxiv.org/abs/2106.05234>; Y. Nie, N. H. Nguyen, P. Sinthong and J. Kalagnanam, “A Time Series is Worth 64 Words: Long-term Forecasting with Transformers” (PatchTST), ICLR 2023, <https://arxiv.org/abs/2211.14730>; Y. Gorishniy, I. Rubachev, V. Khrulkov and A. Babenko, “Revisiting Deep Learning Models for Tabular Data” (FT-Transformer), NeurIPS 2021, <https://arxiv.org/abs/2106.11959>; L. Chen, K. Lu and seven co-authors, “Decision Transformer: Reinforcement Learning via Sequence Modeling”, 2021, <https://arxiv.org/abs/2106.01345>; S. Reed and nineteen co-authors, “A Generalist Agent” (Gato), TMLR 2022, <https://arxiv.org/abs/2205.06175>; A. Brohan and fifty co-authors, “RT-1: Robotics Transformer for Real-World Control at Scale”, 2022, <https://arxiv.org/abs/2212.06817>.

**Secondary sources to expand with**

- S. Khan, M. Naseer, M. Hayat, S. W. Zamir, F. S. Khan and M. Shah, “Transformers in Vision: A Survey”, *ACM Computing Surveys*, 2021, <https://arxiv.org/abs/2101.01169>: the vision models of §26.2 to §26.7 and many relatives in one taxonomy.
- L. Grinsztajn, E. Oyallon and G. Varoquaux, “Why do tree-based models still outperform deep learning on tabular data?”, 2022, <https://arxiv.org/abs/2207.08815>: the benchmark behind the remark on tabular data in §26.11.
- Stanford CS231n, *Deep Learning for Computer Vision*, <https://cs231n.stanford.edu/>: lectures on attention and Transformers and on self-supervised learning from the vision side.
- S. J. D. Prince, *Understanding Deep Learning*, <https://udlbook.github.io/udlbook/>: a textbook with its own site; only the site's title could be read here (the page is rendered by JavaScript), so its chapter list was not checked.
- OpenAI, “Introducing Whisper”, <https://openai.com/index/whisper/>: the authors' short description of the model in §26.9.

**Unverified claims**

- The one-line descriptions in §26.11 of Graphormer (bias per shortest-path distance), PatchTST (patches of consecutive steps), FT-Transformer (one token per column), Decision Transformer, Gato and the RT series: only each paper's arXiv record was opened (source 13), not its text.
- “On small tabular datasets gradient-boosted trees remain hard to beat; the Transformer's advantage appears with pre-training across many tables” (§26.11): the first half is the title claim of Grinsztajn et al. (opened as an abstract only); no source was opened for the second half.
- “Real ViT code uses the convolution because it is faster” (§26.2): no implementation was opened to confirm either the practice or the reason.
- “Almost every caption in a batch of 32,768 is unique” (§26.8): an inference from the dataset's size; the CLIP paper does not state it.
- MNIST is “about 12 MB compressed” (§26.1): the four files in this machine's cache add up to 11,594,722 bytes; no documentation page states a size.
- The ViT paper's claim “with 300M images it learns all of it and more” (§26.7) is the lesson's paraphrase of “large scale training trumps inductive bias”; the paper does not use those words.

Next: [Chapter 27: Linux and SSH for working on a remote GPU machine →](27_linux_and_ssh.md)
