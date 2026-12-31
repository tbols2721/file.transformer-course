"""
18_vision_transformer.py -- Chapter 26: beyond text.

Everything quoted in tutorial/26_beyond_text.md comes from running this file:

    OMP_NUM_THREADS=4 python code/18_vision_transformer.py            # ~3.5 min on CPU
    OMP_NUM_THREADS=4 python code/18_vision_transformer.py --quick    # ~1 min, smaller runs
    OMP_NUM_THREADS=4 python code/18_vision_transformer.py --stage vit  # one stage only

Stages (--stage, default "all"):
    patches  : the patch trick on one real digit, Linear == Conv2d check, permutation test
    vit      : ViT ([CLS] vs mean pooling) vs CNN vs logistic regression on MNIST, curves,
               [CLS]-attention figure
    lowdata  : ViT vs CNN trained on 1,000 images only
    clip     : CLIP-style contrastive image/text training + zero-shot classification
    audio    : a Whisper-shaped encoder-decoder on a synthetic log-mel spectrogram
    vlm      : a miniature vision-language model: frozen ViT -> projector -> lab GPT

Data: MNIST (about 12 MB compressed) is downloaded by torchvision into
$TUTORIAL_DATA (default ~/.cache/tutorial_data), never into the repository.
If torchvision is missing, the raw IDX files are fetched and parsed with NumPy.

Shape letters as in the rest of the tutorial: B batch, N number of patches,
P patch side, D d_model, H heads, T sequence length, E embedding (CLIP) dim.
"""

import argparse
import copy
import gzip
import importlib
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # code/transformer.py
sys.path.insert(0, str(HERE / "lab_gpt"))      # code/lab_gpt/my_gpt.py
from transformer import (Decoder, Embeddings, Encoder, PositionalEncoding,   # noqa: E402
                         TransformerConfig, count_parameters, make_pad_mask,
                         make_tgt_mask)
from my_gpt import GPT, GPTConfig                                             # noqa: E402

FIG_DIR = HERE.parent / "tutorial" / "figures"
FIG_SUFFIX = ""                                 # "--quick" writes <name>_quick.png, never the chapter's PNGs


def fig_path(name):
    stem, ext = name.rsplit(".", 1)
    return FIG_DIR / f"{stem}{FIG_SUFFIX}.{ext}"
DATA_ROOT = Path(os.environ.get("TUTORIAL_DATA", "~/.cache/tutorial_data")).expanduser()
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081          # the usual MNIST pixel statistics
DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# Figure palette (fixed order; one colour per model family, never recycled).
COLORS = {"vit_cls": "#2a78d6", "vit_mean": "#eb6834", "cnn": "#1baf7a", "logreg": "#eda100"}


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. Data: MNIST, cached outside the repo
# ---------------------------------------------------------------------------
def _load_idx(path):
    """Parse one MNIST IDX file (optionally gzipped) with NumPy. ~10 lines."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF
        shape = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
    return torch.from_numpy(data.copy())


def load_mnist_idx(root=DATA_ROOT):
    """Fallback without torchvision: download the 4 raw IDX files and parse them."""
    raw = Path(root) / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    mirror = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    names = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    for n in names:
        if not (raw / n).exists():
            print(f"downloading {mirror + n} -> {raw / n}")
            urllib.request.urlretrieve(mirror + n, raw / n)
    xtr, ytr, xte, yte = (_load_idx(raw / n) for n in names)
    return (xtr, ytr), (xte, yte)


def load_mnist(root=DATA_ROOT):
    """Returns ((x_train, y_train), (x_test, y_test)); x is (N, 1, 28, 28) float in [0, 1]."""
    try:
        import torchvision
        tr = torchvision.datasets.MNIST(str(root), train=True, download=True)
        te = torchvision.datasets.MNIST(str(root), train=False, download=True)
        (xtr, ytr), (xte, yte) = (tr.data, tr.targets), (te.data, te.targets)
        source = "torchvision"
    except ImportError:
        (xtr, ytr), (xte, yte) = load_mnist_idx(root)
        source = "raw IDX files parsed with NumPy"
    prep = lambda x: x.float().div_(255.0).unsqueeze(1)          # (N, 1, 28, 28) in [0, 1]
    print(f"MNIST loaded via {source} from {root}: train {tuple(xtr.shape)}, test {tuple(xte.shape)}")
    return (prep(xtr), ytr.long()), (prep(xte), yte.long())


def normalize(x):
    return (x - MNIST_MEAN) / MNIST_STD                            # roughly zero mean, unit std


# ---------------------------------------------------------------------------
# 2. Images as sequences: the patch trick
# ---------------------------------------------------------------------------
def patchify(x, p):
    """(B, C, H, W) -> (B, N, C*p*p): non-overlapping p x p patches in raster order."""
    B, C, H, W = x.shape
    assert H % p == 0 and W % p == 0, "image side must be a multiple of the patch size"
    x = x.view(B, C, H // p, p, W // p, p)                          # (B, C, H/p, p, W/p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)                                 # (B, H/p, W/p, C, p, p)
    return x.reshape(B, (H // p) * (W // p), C * p * p)             # (B, N, C*p*p)


def unpatchify(patches, p, C=1):
    """Inverse of patchify: (B, N, C*p*p) -> (B, C, H, W) for a square grid."""
    B, N, _ = patches.shape
    g = int(round(math.sqrt(N)))
    x = patches.view(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5)    # (B, C, g, p, g, p)
    return x.reshape(B, C, g * p, g * p)


def patch_linear_as_conv(linear, p, C=1):
    """Build the Conv2d(kernel=stride=p) that computes exactly what `linear` does on patches."""
    d = linear.out_features
    conv = nn.Conv2d(C, d, kernel_size=p, stride=p)
    with torch.no_grad():
        conv.weight.copy_(linear.weight.view(d, C, p, p))            # same numbers, reshaped
        conv.bias.copy_(linear.bias)
    return conv


class ViT(nn.Module):
    """A Vision Transformer built from the tutorial's own pre-norm Encoder.

    image (B, C, H, W) -> patches (B, N, C*P*P) -> linear -> (B, N, D)
    -> prepend [CLS] -> add learned position embeddings -> Encoder -> pool -> logits
    """

    def __init__(self, image_size=28, patch=7, in_ch=1, d_model=64, n_layers=3, n_heads=4,
                 d_ff=128, n_classes=10, dropout=0.0, pool="cls", use_pos=True):
        super().__init__()
        assert pool in ("cls", "mean")
        self.patch, self.in_ch, self.pool = patch, in_ch, pool
        self.grid = image_size // patch                              # patches per side
        self.n_patches = self.grid ** 2                              # N
        self.patch_embed = nn.Linear(in_ch * patch * patch, d_model)  # the "patch trick"
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))          # learned [CLS] token
        # One learned vector per grid cell (+1 for [CLS]); stored as (1, 1+N, D) in raster
        # order, which is exactly the ViT paper's learned 1-D table over the 2-D grid.
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.n_patches, d_model)) if use_pos else None
        nn.init.normal_(self.cls, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos, std=0.02)
        cfg = TransformerConfig(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                                d_ff=d_ff, dropout=dropout, pre_norm=True)
        self.encoder = Encoder(cfg)                                  # from code/transformer.py
        self.head = nn.Linear(d_model, n_classes)

    def tokens_from_patches(self, patches):
        B = patches.size(0)
        t = self.patch_embed(patches)                                # (B, N, D)
        t = torch.cat([self.cls.expand(B, -1, -1), t], dim=1)        # (B, 1+N, D)
        if self.pos is not None:
            t = t + self.pos                                         # (B, 1+N, D)
        return t

    def tokens(self, x):
        return self.tokens_from_patches(patchify(x, self.patch))     # (B, 1+N, D)

    def features(self, x):
        return self.encoder(self.tokens(x), None)                    # (B, 1+N, D)

    def pooled(self, x):
        h = self.features(x)
        return h[:, 0] if self.pool == "cls" else h[:, 1:].mean(dim=1)  # (B, D)

    def forward(self, x):
        return self.head(self.pooled(x))                             # (B, n_classes)

    def last_attention(self):
        return self.encoder.layers[-1].self_attn.attn                # (B, H, 1+N, 1+N)


class SmallCNN(nn.Module):
    """Three 3x3 conv + pool stages, then an MLP. ~98k parameters, like the ViT."""

    def __init__(self, n_classes=10, width=16):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(1, w, 3, padding=1)                   # (B, 16, 28, 28)
        self.conv2 = nn.Conv2d(w, 2 * w, 3, padding=1)               # (B, 32, 14, 14)
        self.conv3 = nn.Conv2d(2 * w, 4 * w, 3, padding=1)           # (B, 64, 7, 7)
        self.fc1 = nn.Linear(4 * w * 3 * 3, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)                   # (B, 16, 14, 14)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)                   # (B, 32, 7, 7)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)                   # (B, 64, 3, 3)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))              # (B, n_classes)


def logistic_regression():
    return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))       # 7,850 parameters


# ---------------------------------------------------------------------------
# 3. A generic classifier training loop: AdamW + linear warmup + cosine decay
# ---------------------------------------------------------------------------
def lr_at(step, total, lr, warmup, min_lr_frac=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def accuracy(model, x, y, batch=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x), batch):
        correct += (model(normalize(x[i:i + batch])).argmax(-1) == y[i:i + batch]).sum().item()
    return correct / len(x)


def train_classifier(model, xtr, ytr, xte, yte, steps, batch=128, lr=1e-3, wd=0.05,
                     warmup_frac=0.1, eval_every=None, seed=0, label=""):
    """Returns dict(history=[(step, loss, test_acc|None)], test_acc, seconds, params)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
    warmup = max(1, int(warmup_frac * steps))
    eval_every = eval_every or max(1, steps // 8)
    history, t0, n = [], time.time(), len(xtr)
    perm, ptr = torch.randperm(n, generator=g), 0
    for step in range(steps):
        if ptr + batch > n:                                          # new epoch: reshuffle
            perm, ptr = torch.randperm(n, generator=g), 0
        idx = perm[ptr:ptr + batch]
        ptr += batch
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, warmup)
        model.train()
        loss = F.cross_entropy(model(normalize(xtr[idx])), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc = None
        if (step + 1) % eval_every == 0 or step == steps - 1:
            acc = accuracy(model, xte, yte)
            print(f"  [{label}] step {step + 1:4d}/{steps}  loss {loss.item():.3f}  "
                  f"test acc {acc:.4f}  ({time.time() - t0:.1f}s)")
        history.append((step + 1, loss.item(), acc))
    secs = time.time() - t0
    return dict(history=history, test_acc=accuracy(model, xte, yte), seconds=secs,
                params=count_parameters(model))


# ---------------------------------------------------------------------------
# 4. CLIP-style contrastive alignment of images and captions
# ---------------------------------------------------------------------------
TRAIN_TEMPLATES = ["a photo of the digit {name}", "{name}", "{d}",
                   "the number {name}", "a handwritten {name}"]
HELDOUT_TEMPLATES = ["an image of the number {name}", "this is a {name}", "digit {d}"]
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}                 # 0 is <pad>
TEXT_MAX_LEN = 32


def caption(label, template):
    return template.format(name=DIGIT_NAMES[label], d=str(label))


def encode_text(captions, max_len=TEXT_MAX_LEN):
    """List of strings -> (B, T) int ids, 0-padded; id 1+ are characters."""
    ids = torch.zeros(len(captions), max_len, dtype=torch.long)
    for i, c in enumerate(captions):
        toks = [CHAR_TO_ID[ch] for ch in c.lower() if ch in CHAR_TO_ID][: max_len - 1]
        ids[i, 0] = len(CHARS) + 1                                   # a [CLS] id in front
        ids[i, 1:1 + len(toks)] = torch.tensor(toks)
    return ids


class TextEncoder(nn.Module):
    """Char-level pre-norm Transformer encoder; the [CLS] output is the sentence vector."""

    def __init__(self, vocab=len(CHARS) + 2, d_model=64, n_layers=2, n_heads=4, d_ff=128,
                 max_len=TEXT_MAX_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        cfg = TransformerConfig(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                                d_ff=d_ff, dropout=0.0, pre_norm=True)
        self.encoder = Encoder(cfg)

    def forward(self, ids):
        mask = make_pad_mask(ids, pad_idx=0)                         # (B, 1, 1, T): True = keep
        h = self.embed(ids) + self.pos[:, : ids.size(1)]             # (B, T, D)
        return self.encoder(h, mask)[:, 0]                           # (B, D) the [CLS] row


class CLIP(nn.Module):
    """Two encoders, two projections to a shared E-dim space, one learned temperature."""

    def __init__(self, image_encoder, text_encoder, d_image, d_text, embed_dim=32,
                 init_temperature=0.07):
        super().__init__()
        self.image_encoder, self.text_encoder = image_encoder, text_encoder
        self.image_proj = nn.Linear(d_image, embed_dim, bias=False)
        self.text_proj = nn.Linear(d_text, embed_dim, bias=False)
        # CLIP learns log(1/tau), initialised at 1/0.07, and clips it at log(100).
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temperature)))

    def encode_image(self, x):
        return F.normalize(self.image_proj(self.image_encoder.pooled(x)), dim=-1)  # (B, E)

    def encode_text(self, ids):
        return F.normalize(self.text_proj(self.text_encoder(ids)), dim=-1)         # (B, E)

    def forward(self, x, ids):
        scale = self.logit_scale.clamp(max=math.log(100)).exp()
        return self.encode_image(x), self.encode_text(ids), scale


def clip_loss(img_emb, txt_emb, scale):
    """Symmetric InfoNCE: cross-entropy over the batch, images->texts and texts->images."""
    logits = scale * img_emb @ txt_emb.t()                           # (B, B) cosine / tau
    labels = torch.arange(logits.size(0), device=logits.device)      # pair i matches i
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def same_class_floor(labels):
    """Lower bound on InfoNCE when embeddings can depend on the class only:
    each row can at best spread its probability over the batch items of its own class."""
    counts = (labels[:, None] == labels[None, :]).sum(1).float()     # (B,)
    return counts.log().mean().item()


@torch.no_grad()
def zero_shot_classify(model, x, templates, batch=1000):
    """Nearest class prompt in cosine similarity. Prompt ensembling = mean of the
    normalised text embeddings of all templates for a class (as CLIP does)."""
    model.eval()
    txt = torch.stack([model.encode_text(encode_text([caption(c, t) for t in templates]))
                       .mean(0) for c in range(10)])                 # (10, E)
    txt = F.normalize(txt, dim=-1)
    preds = []
    for i in range(0, len(x), batch):
        preds.append((model.encode_image(normalize(x[i:i + batch])) @ txt.t()).argmax(-1))
    return torch.cat(preds)


def train_clip(xtr, ytr, steps, batch=128, lr=1e-3, seed=0, d_model=64, embed_dim=32):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    image_encoder = ViT(d_model=d_model, n_layers=3, n_heads=4, d_ff=2 * d_model, pool="cls")
    text_encoder = TextEncoder(d_model=d_model)
    model = CLIP(image_encoder, text_encoder, d_model, d_model, embed_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.98))
    warmup = max(1, steps // 10)
    t0, losses, floors = time.time(), [], []
    for step in range(steps):
        idx = torch.randint(len(xtr), (batch,), generator=g)
        labels = ytr[idx]
        caps = [caption(int(l), TRAIN_TEMPLATES[rng.integers(len(TRAIN_TEMPLATES))]) for l in labels]
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, warmup)
        model.train()
        img, txt, scale = model(normalize(xtr[idx]), encode_text(caps))
        loss = clip_loss(img, txt, scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        floors.append(same_class_floor(labels))
        if (step + 1) % max(1, steps // 5) == 0 or step == 0:
            print(f"  [clip] step {step + 1:4d}/{steps}  loss {loss.item():.3f}  "
                  f"(floor for this batch {floors[-1]:.3f})  temperature "
                  f"{1 / model.logit_scale.exp().item():.4f}  ({time.time() - t0:.1f}s)")
    return model, dict(losses=losses, floors=floors, seconds=time.time() - t0,
                       params=count_parameters(model))


# ---------------------------------------------------------------------------
# 5. Audio: log-mel spectrogram and a Whisper-shaped encoder-decoder (no training)
# ---------------------------------------------------------------------------
def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_mels=80, n_fft=400, sample_rate=16000, f_min=0.0, f_max=8000.0):
    """(n_mels, n_fft//2 + 1) triangular filters, equally spaced on the mel scale."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0, sample_rate / 2, n_freqs)          # Hz of each STFT bin
    mel_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = torch.tensor([mel_to_hz(m.item()) for m in mel_pts])    # (n_mels + 2,)
    fb = torch.zeros(n_mels, n_freqs)
    for m in range(n_mels):
        lo, ctr, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = torch.clamp(torch.minimum((fft_freqs - lo) / (ctr - lo),
                                          (hi - fft_freqs) / (hi - ctr)), min=0)
    return fb


def log_mel_spectrogram(wave, n_fft=400, hop=160, n_mels=80, sample_rate=16000):
    """wave (L,) -> (n_mels, frames). 25 ms window / 10 ms hop at 16 kHz, like Whisper."""
    window = torch.hann_window(n_fft)
    spec = torch.stft(wave, n_fft, hop_length=hop, window=window, return_complex=True)
    power = spec.abs() ** 2                                          # (n_fft/2+1, frames)
    mel = mel_filterbank(n_mels, n_fft, sample_rate) @ power         # (n_mels, frames)
    log_mel = torch.log10(torch.clamp(mel, min=1e-10))
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)            # Whisper's dynamic-range clamp
    return (log_mel + 4.0) / 4.0


class AudioEncoderStem(nn.Module):
    """Whisper's stem: two 1-D convs (width 3, GELU), the second with stride 2."""

    def __init__(self, n_mels, d_model):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d_model, 3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, 3, stride=2, padding=1)

    def forward(self, mel):                                          # (B, n_mels, frames)
        x = F.gelu(self.conv1(mel))                                  # (B, D, frames)
        x = F.gelu(self.conv2(x))                                    # (B, D, frames/2)
        return x.transpose(1, 2)                                     # (B, frames/2, D) = tokens


class WhisperShaped(nn.Module):
    """Encoder-decoder exactly in the paper's shape: audio tokens in, text tokens out."""

    def __init__(self, n_mels=80, d_model=64, n_layers=2, n_heads=4, d_ff=128, vocab=64):
        super().__init__()
        cfg = TransformerConfig(src_vocab=vocab, tgt_vocab=vocab, d_model=d_model,
                                n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
                                dropout=0.0, pre_norm=True)
        self.stem = AudioEncoderStem(n_mels, d_model)
        self.pe = PositionalEncoding(d_model, dropout=0.0)           # sinusoidal, Chapter 7.4
        self.encoder = Encoder(cfg)
        self.tgt_embed = Embeddings(vocab, d_model)
        self.decoder = Decoder(cfg)
        self.out = nn.Linear(d_model, vocab)

    def forward(self, mel, tgt):
        memory = self.encoder(self.pe(self.stem(mel)), None)         # (B, frames/2, D)
        h = self.decoder(self.pe(self.tgt_embed(tgt)), memory, None, make_tgt_mask(tgt))
        return self.out(h), memory                                   # (B, T, vocab), memory


# ---------------------------------------------------------------------------
# 6. A miniature vision-language model: frozen ViT -> projector -> lab GPT
# ---------------------------------------------------------------------------
GPT_CHARS = " .,abcdefghijklmnopqrstuvwxyz0123456789\n"
TEXT_FORMATS = ["{d} this digit is {name}.", "the digit {d} is called {name}.",
                "i see a {d}, which is {name}.", "{d} = {name}.", "written out, {d} is {name}."]
VLM_PROMPT = " this digit is "


class VLMTokenizer:
    """Chapter 19's CharTokenizer, fixed to GPT_CHARS."""

    def __init__(self):
        self.chars = list(GPT_CHARS)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    vocab_size = property(lambda self: len(self.chars))

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def make_text_corpus(n_lines, seed=0):
    rng = np.random.default_rng(seed)
    lines = [TEXT_FORMATS[rng.integers(len(TEXT_FORMATS))].format(d=d, name=DIGIT_NAMES[d])
             for d in rng.integers(10, size=n_lines)]
    return "\n".join(lines) + "\n"


def pretrain_gpt(tok, steps, seed=0, d_model=128, n_layers=4, seq_len=48, batch=64, lr=3e-3):
    """Stage 0 of LLaVA: a text-only language model. It has never seen a pixel."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=d_model, n_layers=n_layers, n_heads=4,
                    n_kv_heads=2, d_ff=352, max_seq_len=128)
    gpt = GPT(cfg)
    data = torch.tensor(tok.encode(make_text_corpus(4000, seed)), dtype=torch.long)
    opt = torch.optim.AdamW(gpt.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for step in range(steps):
        ix = torch.randint(len(data) - seq_len - 1, (batch,), generator=g)
        x = torch.stack([data[i:i + seq_len] for i in ix])             # (B, T)
        y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])     # (B, T)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, max(1, steps // 10))
        loss = F.cross_entropy(gpt(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
        opt.step()
        if (step + 1) % max(1, steps // 4) == 0:
            print(f"  [gpt text-only] step {step + 1}/{steps}  loss {loss.item():.3f}  "
                  f"({time.time() - t0:.1f}s)")
    return gpt, time.time() - t0


def gpt_forward_with_prefix(gpt, prefix, idx):
    """GPT.forward, but with `prefix` (B, K, D) embeddings in front of the text tokens.
    This is the only change a decoder-only LM needs to become multimodal."""
    B, T = idx.shape
    x = torch.cat([prefix, gpt.embed(idx)], dim=1)                     # (B, K+T, D)
    K = prefix.size(1)
    cos, sin = gpt.cos[: K + T], gpt.sin[: K + T]
    for block in gpt.blocks:
        x = block(x, cos, sin, None)
    return gpt.head(gpt.norm(x))                                       # (B, K+T, vocab)


class MiniVLM(nn.Module):
    """LLaVA in miniature: frozen ViT features -> projector -> visual tokens -> GPT."""

    def __init__(self, vit, gpt, visual_tokens="all", projector="linear"):
        super().__init__()
        self.vit, self.gpt, self.visual_tokens = vit, gpt, visual_tokens
        d_vit, d_gpt = vit.head.in_features, gpt.cfg.d_model
        if projector == "linear":
            self.projector = nn.Linear(d_vit, d_gpt)
        else:                                                          # LLaVA-1.5 style 2-layer MLP
            self.projector = nn.Sequential(nn.Linear(d_vit, d_gpt), nn.GELU(), nn.Linear(d_gpt, d_gpt))

    def image_tokens(self, x):
        with torch.no_grad():
            feats = self.vit.features(x)                               # (B, 1+N, D_vit), frozen
        if self.visual_tokens == "cls":
            feats = feats[:, :1]                                       # (B, 1, D_vit)
        return self.projector(feats)                                   # (B, K, D_gpt)

    def forward(self, x, idx):
        return gpt_forward_with_prefix(self.gpt, self.image_tokens(x), idx)


def vlm_batch(tok, labels, prompt=VLM_PROMPT):
    """Text part of each training example: prompt + answer, padded to equal length.
    Returns (ids (B, T), targets (B, T) with -100 everywhere except the answer)."""
    seqs, tgts = [], []
    for l in labels.tolist():
        p = tok.encode(prompt)
        a = tok.encode(DIGIT_NAMES[l] + ".")
        seqs.append(p + a)
        tgts.append([-100] * len(p) + a)
    T = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)                  # pad with ' ' (id 0)
    tg = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (s, t) in enumerate(zip(seqs, tgts)):
        ids[i, : len(s)] = torch.tensor(s)
        tg[i, : len(t)] = torch.tensor(t)
    return ids, tg


def vlm_loss(vlm, tok, x, labels):
    ids, tg = vlm_batch(tok, labels)
    logits = vlm(x, ids)                                               # (B, K+T, V)
    K = logits.size(1) - ids.size(1)
    pred = logits[:, K:-1]                                             # predicts ids[:, 1:]
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), tg[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def vlm_generate(vlm, tok, x, max_new=6, prompt=VLM_PROMPT):
    """Greedy generation after '<image tokens> this digit is '; stops at '.'."""
    vlm.eval()
    B = x.size(0)
    ids = torch.tensor(tok.encode(prompt)).repeat(B, 1)              # (B, T0)
    prefix = vlm.image_tokens(x)
    for _ in range(max_new):
        nxt = gpt_forward_with_prefix(vlm.gpt, prefix, ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    outs = []
    for row in ids[:, len(tok.encode(prompt)):].tolist():
        s = tok.decode(row)
        outs.append(s.split(".")[0] if "." in s else s)
    return outs


@torch.no_grad()
def vlm_accuracy(vlm, tok, x, y, batch=1000):
    correct = 0
    for i in range(0, len(x), batch):
        outs = vlm_generate(vlm, tok, normalize(x[i:i + batch]))
        correct += sum(o == DIGIT_NAMES[l] for o, l in zip(outs, y[i:i + batch].tolist()))
    return correct / len(x)


def train_vlm(vlm, tok, xtr, ytr, steps, params, lr, batch=64, seed=0, label=""):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(len(xtr), (batch,), generator=g)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, max(1, steps // 10))
        vlm.train()
        loss = vlm_loss(vlm, tok, normalize(xtr[idx]), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % max(1, steps // 4) == 0:
            print(f"  [{label}] step {step + 1}/{steps}  loss {loss.item():.3f}  ({time.time() - t0:.1f}s)")
    return time.time() - t0


# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#898781", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b"})
    return plt


def fig_patches(x, label, patch=7, name="vit_patches.png"):
    plt = _plt()
    g = 28 // patch
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1]})
    axes[0].imshow(x[0, 0], cmap="Blues", vmin=0, vmax=1)
    for k in range(1, g):
        axes[0].axhline(k * patch - 0.5, color="#eb6834", lw=1)
        axes[0].axvline(k * patch - 0.5, color="#eb6834", lw=1)
    axes[0].set_title(f"test digit (label {label}), {g}x{g} patches of {patch}x{patch}", fontsize=9)
    axes[0].set_xticks([]), axes[0].set_yticks([])
    patches = patchify(x, patch)[0]                                   # (N, 49)
    axes[1].imshow(patches, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axes[1].set_xlabel(f"flattened pixel index (0..{patch * patch - 1})")
    axes[1].set_ylabel("patch index (raster order)")
    axes[1].set_title(f"as a sequence: {g * g} tokens x {patch * patch} numbers", fontsize=9)
    fig.suptitle("the patch trick: an image becomes a short sequence", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path(name), dpi=150)
    plt.close(fig)


def fig_curves(results, name="vit_training_curves.png"):
    plt = _plt()
    labels = {"vit_cls": "ViT, [CLS] pooling", "vit_mean": "ViT, mean pooling",
              "cnn": "small CNN", "logreg": "logistic regression"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for key, r in results.items():
        steps = np.array([h[0] for h in r["history"]])
        loss = np.array([h[1] for h in r["history"]])
        w = 20                                                        # moving average
        sm = np.convolve(loss, np.ones(w) / w, mode="valid")
        axes[0].plot(steps[w - 1:], sm, color=COLORS[key], lw=1.5, label=labels[key])
        ev = [(s, a) for s, _, a in r["history"] if a is not None]
        axes[1].plot([s for s, _ in ev], [100 * a for _, a in ev], color=COLORS[key], lw=1.5,
                     marker="o", ms=3, label=labels[key])
    axes[0].set_xlabel("optimizer step"), axes[0].set_ylabel("training loss (20-step mean)")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("optimizer step"), axes[1].set_ylabel("test accuracy (%)")
    axes[1].set_ylim(85, 100)
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("MNIST, same optimizer and budget for every model", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path(name), dpi=150)
    plt.close(fig)


@torch.no_grad()
def fig_cls_attention(vit, x, y, name="vit_cls_attention.png"):
    """[CLS] -> patch attention of the last layer, averaged over heads, over the digit."""
    plt = _plt()
    vit.eval()
    logits = vit(normalize(x))
    A = vit.last_attention()                                          # (B, H, 1+N, 1+N)
    cls_to_patch = A[:, :, 0, 1:].mean(1)                             # (B, N) head-averaged
    g = vit.grid
    n = x.size(0)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    for i in range(n):
        axes[0, i].imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=1)
        axes[0, i].set_title(f"label {y[i].item()}, pred {logits[i].argmax().item()}", fontsize=8)
        heat = cls_to_patch[i].view(g, g).repeat_interleave(vit.patch, 0).repeat_interleave(vit.patch, 1)
        axes[1, i].imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=1)
        axes[1, i].imshow(heat, cmap="Blues", alpha=0.65, vmin=0, vmax=cls_to_patch[i].max().item())
        axes[1, i].set_title(f"max {cls_to_patch[i].max().item():.2f}", fontsize=8)
        for ax in axes[:, i]:
            ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_ylabel("input"), axes[1, 0].set_ylabel("[CLS] attention")
    fig.suptitle("last-layer attention from [CLS] to the 16 patches (mean over heads)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path(name), dpi=150)
    plt.close(fig)
    return cls_to_patch


def fig_similarity(sim, template, name="clip_similarity.png"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.imshow(sim, cmap="Blues", vmin=-0.1, vmax=1)
    ax.set_xticks(range(10)), ax.set_xticklabels([f"{d}" for d in range(10)])
    ax.set_yticks(range(10)), ax.set_yticklabels([f'"{caption(c, template)}"' for c in range(10)], fontsize=7)
    ax.set_xlabel("class-mean image embedding of test digits")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if sim[i, j] > 0.5 else "#0b0b0b")
    fig.colorbar(im, ax=ax, label="cosine similarity", shrink=0.8)
    ax.set_title("text prompts vs class-mean image embeddings", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path(name), dpi=150)
    plt.close(fig)


def fig_mel(mel, name="whisper_logmel.png"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    im = ax.imshow(mel, origin="lower", aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_xlabel("frame (10 ms hop)"), ax.set_ylabel("mel bin (80)")
    ax.set_title("log-mel spectrogram of a synthetic 1 s signal: the encoder's 'image'", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(fig_path(name), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Stages
# ---------------------------------------------------------------------------
def stage_patches(data):
    banner("STAGE patches: the patch trick on one real digit")
    (xtr, ytr), (xte, yte) = data
    x, label = xte[:1], yte[0].item()                                  # one test digit
    p = 7
    patches = patchify(x, p)                                           # (1, 16, 49)
    print(f"image {tuple(x.shape)} -> patches {tuple(patches.shape)}  (N = {patches.size(1)} tokens "
          f"of {patches.size(2)} numbers each)")
    k = 5                                                              # row 1, col 1 of the 4x4 grid
    raw = (x[0, 0, 7:14, 7:14] * 255).round().int()
    print(f"test image 0 has label {label}. Patch {k} (grid row 1, col 1, pixels [7:14, 7:14]) as 0-255 integers:")
    for row in raw.tolist():
        print("   " + " ".join(f"{v:3d}" for v in row))
    print("flattened to one 49-vector (first 14 of 49 entries, scaled to [0,1]):",
          " ".join(f"{v:.2f}" for v in patches[0, k, :14].tolist()))
    assert torch.equal(patches[0, k].view(7, 7), x[0, 0, 7:14, 7:14])
    assert torch.equal(unpatchify(patches, p), x)
    nz = (patches[0] > 0).sum(1)
    print("non-zero pixels per patch (raster order):", nz.tolist())

    torch.manual_seed(0)
    lin = nn.Linear(49, 64)
    conv = patch_linear_as_conv(lin, p)
    a = lin(patches)                                                   # (1, 16, 64)
    b = conv(x).flatten(2).transpose(1, 2)                             # (1, 64, 4, 4) -> (1, 16, 64)
    print(f"linear-on-patches vs Conv2d(kernel=stride=7): max |diff| = {(a - b).abs().max().item():.2e}")
    print(f"patch embedding parameters: {sum(p.numel() for p in lin.parameters())} "
          f"(49*64 + 64); ViT-B/16 on 224x224: patches = (224/16)^2 = {(224 // 16) ** 2}, "
          f"each 16*16*3 = {16 * 16 * 3} numbers, embedding = 768*768 + 768 = {768 * 768 + 768}")

    torch.manual_seed(0)
    vit_nopos = ViT(use_pos=False)
    vit_pos = ViT(use_pos=True)
    vit_nopos.eval(), vit_pos.eval()
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for name, m in [("without position embeddings", vit_nopos), ("with position embeddings", vit_pos)]:
            out0 = m.head(m.encoder(m.tokens_from_patches(patches), None)[:, 0])
            out1 = m.head(m.encoder(m.tokens_from_patches(patches[:, perm]), None)[:, 0])
            print(f"untrained ViT {name}: shuffle the 16 patches -> max |change in logits| = "
                  f"{(out0 - out1).abs().max().item():.2e}")
    fig_patches(x, label, p)
    print(f"figure written: {fig_path('vit_patches.png')}")


def stage_vit(data, quick):
    banner("STAGE vit: ViT vs CNN vs logistic regression on full MNIST (60,000 images)")
    (xtr, ytr), (xte, yte) = data
    epochs = 1 if quick else 3
    steps = epochs * (len(xtr) // 128)
    lr = 3e-3
    print(f"budget: {epochs} epoch(s) = {steps} steps of batch 128, AdamW lr {lr}, wd 0.05, "
          f"10% warmup + cosine, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}")
    models = {
        "vit_cls": lambda: ViT(pool="cls"),
        "vit_mean": lambda: ViT(pool="mean"),
        "cnn": lambda: SmallCNN(),
        "logreg": lambda: logistic_regression(),
    }
    results, trained = {}, {}
    for key, make in models.items():
        torch.manual_seed(0)
        m = make()
        print(f"\n{key}: {count_parameters(m):,} parameters")
        r = train_classifier(m, xtr, ytr, xte, yte, steps, lr=lr, label=key)
        results[key], trained[key] = r, m
        print(f"{key}: test accuracy {100 * r['test_acc']:.2f}%  in {r['seconds']:.1f}s")
    print("\n| model | params | train time (s) | test accuracy |")
    print("|---|---|---|---|")
    names = {"vit_cls": "ViT ([CLS])", "vit_mean": "ViT (mean pool)", "cnn": "small CNN",
             "logreg": "logistic regression"}
    for key, r in results.items():
        print(f"| {names[key]} | {r['params']:,} | {r['seconds']:.1f} | {100 * r['test_acc']:.2f}% |")
    fig_curves(results)
    print(f"figure written: {fig_path('vit_training_curves.png')}")

    vit = trained["vit_cls"]
    pick = torch.tensor([3, 2, 1, 18, 4, 8, 11, 0])                   # a few test digits of different classes
    cls_to_patch = fig_cls_attention(vit, xte[pick], yte[pick])
    print(f"figure written: {fig_path('vit_cls_attention.png')}")
    ink = (patchify(xte[pick], 7) > 0).float().mean(-1)               # (8, 16) fraction of inked pixels per patch
    corr = [np.corrcoef(cls_to_patch[i].numpy(), ink[i].numpy())[0, 1] for i in range(len(pick))]
    print("[CLS] attention (last layer, head mean) vs fraction of inked pixels per patch, "
          "Pearson r per image:", " ".join(f"{c:.2f}" for c in corr))
    print(f"mean attention on the 4 corner patches {cls_to_patch[:, [0, 3, 12, 15]].mean().item():.3f} "
          f"vs the 4 centre patches {cls_to_patch[:, [5, 6, 9, 10]].mean().item():.3f} (uniform would be 1/16 = 0.0625)")
    return vit


def stage_lowdata(data, quick):
    banner("STAGE lowdata: ViT vs CNN on only 1,000 training images")
    (xtr, ytr), (xte, yte) = data
    g = torch.Generator().manual_seed(0)
    idx = torch.cat([torch.nonzero(ytr == c).flatten()[torch.randperm((ytr == c).sum().item(), generator=g)[:100]]
                     for c in range(10)])                              # 100 per class, stratified
    xs, ys = xtr[idx], ytr[idx]
    steps = 200 if quick else 400                                      # 400 steps of 64 = ~26 epochs over 1,000
    print(f"subset: {len(xs)} images (100 per class); budget {steps} steps of batch 64")
    out = {}
    for key, make in [("vit_cls", lambda: ViT(pool="cls")), ("cnn", lambda: SmallCNN())]:
        torch.manual_seed(0)
        m = make()
        r = train_classifier(m, xs, ys, xte, yte, steps, batch=64, lr=3e-3, label=f"{key}/1k")
        train_acc = accuracy(m, xs, ys)
        out[key] = (r, train_acc)
        print(f"{key} on 1,000 images: train acc {100 * train_acc:.2f}%  test acc "
              f"{100 * r['test_acc']:.2f}%  ({r['seconds']:.1f}s)")
    gap = out["cnn"][0]["test_acc"] - out["vit_cls"][0]["test_acc"]
    print(f"CNN minus ViT test accuracy with 1,000 images: {100 * gap:+.2f} points")
    return out


def stage_clip(data, quick):
    banner("STAGE clip: contrastive image-text alignment and zero-shot classification")
    (xtr, ytr), (xte, yte) = data
    steps = 200 if quick else 800
    print(f"training templates: {TRAIN_TEMPLATES}")
    print(f"held-out templates: {HELDOUT_TEMPLATES}")
    print(f"budget: {steps} steps of batch 128 (image, caption) pairs")
    model, info = train_clip(xtr, ytr, steps, lr=2e-3)
    print(f"CLIP params {info['params']:,}; trained in {info['seconds']:.1f}s; final loss "
          f"{np.mean(info['losses'][-10:]):.3f} vs same-class floor {np.mean(info['floors'][-10:]):.3f} "
          f"(ln 128 = {math.log(128):.3f} at start); learned temperature "
          f"{1 / model.logit_scale.exp().item():.4f} (init 0.07)")
    rows = []
    for t in TRAIN_TEMPLATES + HELDOUT_TEMPLATES:
        acc = (zero_shot_classify(model, xte, [t]) == yte).float().mean().item()
        kind = "train" if t in TRAIN_TEMPLATES else "HELD-OUT"
        rows.append((t, kind, acc))
        print(f"  zero-shot with template {t!r:36} ({kind:8}): {100 * acc:.2f}%")
    acc_ens = (zero_shot_classify(model, xte, TRAIN_TEMPLATES) == yte).float().mean().item()
    acc_ens_h = (zero_shot_classify(model, xte, HELDOUT_TEMPLATES) == yte).float().mean().item()
    print(f"  zero-shot, ensemble of the 5 training templates: {100 * acc_ens:.2f}%")
    print(f"  zero-shot, ensemble of the 3 held-out templates: {100 * acc_ens_h:.2f}%")
    # 10x10 similarity: class prompts vs class-mean image embeddings (test set)
    with torch.no_grad():
        img = torch.cat([model.encode_image(normalize(xte[i:i + 1000])) for i in range(0, len(xte), 1000)])
        means = F.normalize(torch.stack([img[yte == c].mean(0) for c in range(10)]), dim=-1)
        txt = model.encode_text(encode_text([caption(c, TRAIN_TEMPLATES[0]) for c in range(10)]))
        sim = (txt @ means.t()).numpy()                                # (10 prompts, 10 classes)
    fig_similarity(sim, TRAIN_TEMPLATES[0])
    print(f"figure written: {fig_path('clip_similarity.png')}")
    print(f"similarity matrix: diagonal mean {np.mean(np.diag(sim)):.3f}, off-diagonal mean "
          f"{(sim.sum() - np.trace(sim)) / 90:.3f}, argmax on the diagonal for "
          f"{int((sim.argmax(1) == np.arange(10)).sum())}/10 prompts")
    return model


def stage_audio():
    banner("STAGE audio: a Whisper-shaped model on a synthetic log-mel spectrogram (no training)")
    sr, dur = 16000, 1.0
    t = torch.arange(int(sr * dur)) / sr
    wave = sum(a * torch.sin(2 * math.pi * f * t) for f, a in [(440, 1.0), (880, 0.5), (1320, 0.25)])
    wave[: sr // 2] *= 0.3                                             # quieter first half
    mel = log_mel_spectrogram(wave)                                    # (80, frames)
    frames = mel.size(1)
    print(f"waveform: {wave.numel()} samples ({dur} s at {sr} Hz) -> STFT n_fft=400 (25 ms), hop=160 (10 ms)"
          f" -> {400 // 2 + 1} frequency bins x {frames} frames -> 80 mel bins x {frames} frames")
    print(f"log-mel spectrogram shape: {tuple(mel.shape)}  (n_mels, frames)  min {mel.min():.3f} max {mel.max():.3f}")
    torch.manual_seed(0)
    model = WhisperShaped()
    tgt = torch.randint(1, 64, (1, 6))                                 # 6 fake text tokens (sot, lang, task, ...)
    with torch.no_grad():
        logits, memory = model(mel[None], tgt)
    print(f"encoder input tokens after the stride-2 conv stem: {tuple(memory.shape)}  (B, frames/2, D)")
    print(f"decoder output logits: {tuple(logits.shape)}  (B, T_text, vocab)")
    print(f"Whisper's real sizes: 30 s -> 3000 frames -> 1500 encoder positions; this toy: "
          f"{frames} -> {memory.size(1)}")
    print(f"parameters of the toy encoder-decoder: {count_parameters(model):,}")
    fig_mel(mel.numpy())
    print(f"figure written: {fig_path('whisper_logmel.png')}")


def stage_vlm(data, vit, quick):
    banner("STAGE vlm: frozen ViT -> projector -> lab GPT, trained to name the digit")
    (xtr, ytr), (xte, yte) = data
    tok = VLMTokenizer()
    for p in vit.parameters():
        p.requires_grad_(False)
    vit.eval()
    # Stage 0: text-only GPT (LLaVA's starting point is an off-the-shelf LLM).
    gpt_steps = 100 if quick else 200
    gpt, secs = pretrain_gpt(tok, gpt_steps)
    print(f"GPT: {gpt.num_params():,} params, text-only pretraining {gpt_steps} steps in {secs:.1f}s")
    # Text-only check: does "7 this digit is " -> "seven"?
    gpt.eval()
    ok = 0
    with torch.no_grad():
        for d in range(10):
            ids = torch.tensor([tok.encode(f"{d} this digit is ")])
            for _ in range(7):
                ids = torch.cat([ids, gpt(ids)[:, -1].argmax(-1, keepdim=True)], dim=1)
            out = tok.decode(ids[0, len(tok.encode(f"{d} this digit is ")):].tolist()).split(".")[0]
            ok += out == DIGIT_NAMES[d]
    print(f"text-only GPT: '<d> this digit is ' -> correct name for {ok}/10 digits")
    gpt_state = copy.deepcopy(gpt.state_dict())
    n_eval = 1000 if quick else 2000
    results = {}
    for vt in ["all", "cls"]:
        torch.manual_seed(0)
        vlm = MiniVLM(vit, gpt, visual_tokens=vt)
        for p in gpt.parameters():
            p.requires_grad_(False)
        K = 17 if vt == "all" else 1
        print(f"\nvisual tokens = {vt} ({K} tokens of {gpt.cfg.d_model} dims per image); "
              f"projector params {sum(p.numel() for p in vlm.projector.parameters()):,}")
        acc0 = vlm_accuracy(vlm, tok, xte[:n_eval], yte[:n_eval])
        print(f"  before training the projector: accuracy {100 * acc0:.2f}% (random prefix)")
        # Stage 1 (LLaVA "feature alignment"): only the projector trains; ViT and GPT frozen.
        s1 = 100 if quick else 200
        secs1 = train_vlm(vlm, tok, xtr, ytr, s1, list(vlm.projector.parameters()), lr=3e-3,
                          label=f"stage1/{vt}")
        acc1 = vlm_accuracy(vlm, tok, xte[:n_eval], yte[:n_eval])
        print(f"  stage 1 (projector only, {s1} steps, {secs1:.1f}s): generated-name accuracy "
              f"{100 * acc1:.2f}% on {n_eval} test images")
        # Stage 2 (LLaVA "end-to-end"): unfreeze the GPT too, small lr.
        for p in gpt.parameters():
            p.requires_grad_(True)
        s2 = 75 if quick else 150
        secs2 = train_vlm(vlm, tok, xtr, ytr, s2, list(vlm.projector.parameters()) + list(gpt.parameters()),
                          lr=3e-4, label=f"stage2/{vt}")
        acc2 = vlm_accuracy(vlm, tok, xte[:n_eval], yte[:n_eval])
        print(f"  stage 2 (projector + GPT, {s2} steps, {secs2:.1f}s): generated-name accuracy "
              f"{100 * acc2:.2f}%")
        samples = vlm_generate(vlm, tok, normalize(xte[:8]))
        print("  sample generations for test images 0-7:",
              ", ".join(f"{l}->{s!r}" for l, s in zip(yte[:8].tolist(), samples)))
        results[vt] = (acc0, acc1, acc2)
        gpt.load_state_dict(gpt_state)                                 # back to the text-only GPT
        gpt.eval()
    print("\n| visual tokens | untrained | stage 1: projector only | stage 2: + GPT |")
    print("|---|---|---|---|")
    for vt, (a0, a1, a2) in results.items():
        print(f"| {vt} | {100 * a0:.2f}% | {100 * a1:.2f}% | {100 * a2:.2f}% |")
    return results


def main():
    global DATA_ROOT, FIG_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "patches", "vit", "lowdata", "clip", "audio", "vlm"])
    ap.add_argument("--quick", action="store_true", help="smaller budgets (~1 min total)")
    ap.add_argument("--data-root", default=str(DATA_ROOT), help="where MNIST is cached (outside the repo)")
    args = ap.parse_args()
    DATA_ROOT = Path(args.data_root).expanduser()
    FIG_SUFFIX = "_quick" if args.quick else ""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    t_all = time.time()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, quick={args.quick}")
    data = load_mnist(DATA_ROOT)
    s = args.stage
    vit = None
    if s in ("all", "patches"):
        stage_patches(data)
    if s in ("all", "vit", "vlm"):
        vit = stage_vit(data, args.quick)
    if s in ("all", "lowdata"):
        stage_lowdata(data, args.quick)
    if s in ("all", "clip"):
        stage_clip(data, args.quick)
    if s in ("all", "audio"):
        stage_audio()
    if s in ("all", "vlm"):
        stage_vlm(data, vit, args.quick)
    print(f"\ntotal wall time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
