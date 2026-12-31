"""
test_vision_transformer.py -- Tests for Chapter 26 (code/18_vision_transformer.py).

No downloads: everything runs on synthetic 28x28 tensors and tiny models.

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_vision_transformer.py -q
"""

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
vt = importlib.import_module("18_vision_transformer")

torch.manual_seed(0)


def fake_images(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, 28, 28, generator=g)                      # (B, 1, 28, 28) in [0, 1]


# --- the patch trick ----------------------------------------------------------
def test_patchify_shapes_and_roundtrip():
    x = fake_images(3)
    p = vt.patchify(x, 7)
    assert p.shape == (3, 16, 49)
    assert torch.equal(vt.unpatchify(p, 7), x)
    # patch 5 is grid row 1, col 1 -> pixels [7:14, 7:14], flattened row-major
    assert torch.equal(p[0, 5].view(7, 7), x[0, 0, 7:14, 7:14])


def test_patch_linear_equals_conv2d_with_kernel_equal_stride():
    x = fake_images(2)
    lin = nn.Linear(49, 16)
    conv = vt.patch_linear_as_conv(lin, 7)
    a = lin(vt.patchify(x, 7))                                        # (2, 16, 16)
    b = conv(x).flatten(2).transpose(1, 2)                            # (2, 16, 16)
    assert torch.allclose(a, b, atol=1e-6)


# --- permutation invariance without positions (Chapter 8.6) --------------------
def test_vit_without_positions_is_permutation_invariant_and_with_positions_is_not():
    torch.manual_seed(0)
    patches = vt.patchify(fake_images(2), 7)                          # (2, 16, 49)
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(1))
    nopos, withpos = vt.ViT(use_pos=False, d_model=32, n_layers=2, n_heads=4, d_ff=64), \
        vt.ViT(use_pos=True, d_model=32, n_layers=2, n_heads=4, d_ff=64)
    for m in (nopos, withpos):
        m.eval()
    with torch.no_grad():
        def logits(m, pt):
            return m.head(m.encoder(m.tokens_from_patches(pt), None)[:, 0])
        d_nopos = (logits(nopos, patches) - logits(nopos, patches[:, perm])).abs().max()
        d_pos = (logits(withpos, patches) - logits(withpos, patches[:, perm])).abs().max()
        # equivariance of the patch rows too: output row j of the permuted input == row perm[j]
        h0 = nopos.encoder(nopos.tokens_from_patches(patches), None)[:, 1:]
        h1 = nopos.encoder(nopos.tokens_from_patches(patches[:, perm]), None)[:, 1:]
    assert d_nopos < 1e-5
    assert d_pos > 1e-3
    assert torch.allclose(h1, h0[:, perm], atol=1e-5)


def test_vit_forward_shapes():
    m = vt.ViT(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    x = fake_images(5)
    assert m.tokens(x).shape == (5, 17, 32)
    assert m.features(x).shape == (5, 17, 32)
    assert m(x).shape == (5, 10)
    assert m.last_attention().shape == (5, 4, 17, 17)
    assert vt.ViT(pool="mean", d_model=32, n_layers=1, n_heads=4, d_ff=64)(x).shape == (5, 10)


# --- CLIP: symmetric InfoNCE ----------------------------------------------------
def test_clip_loss_is_mean_of_cross_entropy_both_ways():
    g = torch.Generator().manual_seed(0)
    img = F.normalize(torch.randn(6, 8, generator=g), dim=-1)
    txt = F.normalize(torch.randn(6, 8, generator=g), dim=-1)
    scale = torch.tensor(10.0)
    loss = vt.clip_loss(img, txt, scale)
    logits = scale * img @ txt.t()
    labels = torch.arange(6)
    manual = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    assert torch.allclose(loss, manual)
    # by hand for one row: -log softmax(row)[i]
    row = logits[0]
    ce_row0 = -(row[0] - torch.logsumexp(row, 0))
    assert torch.allclose(F.cross_entropy(logits, labels, reduction="none")[0], ce_row0)


def test_clip_loss_is_zero_for_perfectly_aligned_orthogonal_pairs_at_high_scale():
    eye = torch.eye(4)                                                # 4 orthonormal embeddings
    loss = vt.clip_loss(eye, eye, torch.tensor(100.0))
    assert loss.item() < 1e-3                                         # exp(-100) off-diagonal


def test_same_class_floor():
    labels = torch.tensor([0, 0, 1, 2])
    # rows: 2 same-class items for the two zeros -> ln 2; singletons -> ln 1 = 0
    assert vt.same_class_floor(labels) == pytest.approx((2 * math.log(2)) / 4)


def test_zero_shot_classifier_picks_nearest_prompt_on_constructed_embeddings():
    class FakeCLIP:
        """Text embedding = one-hot of the digit named in the caption; image embedding = one-hot."""
        def eval(self):
            pass

        def encode_text(self, ids):
            # recover the class from the caption string we encoded (digit names are unique)
            out = []
            for row in ids.tolist():
                s = "".join(vt.CHARS[i - 1] for i in row[1:] if 1 <= i <= len(vt.CHARS))
                c = next(k for k, name in enumerate(vt.DIGIT_NAMES) if name in s or str(k) == s.strip())
                out.append(F.one_hot(torch.tensor(c), 10).float())
            return torch.stack(out)

        def encode_image(self, x):
            return self.cls

    fake = FakeCLIP()
    y = torch.tensor([3, 7, 0, 9])
    fake.cls = F.one_hot(y, 10).float()
    preds = vt.zero_shot_classify(fake, torch.zeros(4, 1, 28, 28), ["a photo of the digit {name}"])
    assert torch.equal(preds, y)


def test_text_encoder_and_clip_shapes():
    te = vt.TextEncoder(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    ids = vt.encode_text(["seven", "a photo of the digit two"])
    assert ids.shape == (2, vt.TEXT_MAX_LEN) and ids[0, 0] == len(vt.CHARS) + 1
    assert te(ids).shape == (2, 32)
    clip = vt.CLIP(vt.ViT(d_model=32, n_layers=1, n_heads=4, d_ff=64), te, 32, 32, embed_dim=8)
    img, txt, scale = clip(fake_images(2), ids)
    assert img.shape == (2, 8) and txt.shape == (2, 8)
    assert torch.allclose(img.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert scale.item() == pytest.approx(1 / 0.07, rel=1e-4)


# --- audio ----------------------------------------------------------------------
def test_log_mel_and_whisper_shapes():
    wave = torch.sin(2 * math.pi * 440 * torch.arange(16000) / 16000)
    mel = vt.log_mel_spectrogram(wave)
    assert mel.shape == (80, 101)
    fb = vt.mel_filterbank()
    assert fb.shape == (80, 201) and torch.all(fb >= 0)
    model = vt.WhisperShaped(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    logits, memory = model(mel[None], torch.randint(1, 64, (1, 5)))
    assert memory.shape == (1, 51, 32)                                # stride-2 stem halves the frames
    assert logits.shape == (1, 5, 64)


# --- mini VLM -------------------------------------------------------------------
def small_vlm(visual_tokens="all"):
    torch.manual_seed(0)
    tok = vt.VLMTokenizer()
    vit = vt.ViT(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    gpt = vt.GPT(vt.GPTConfig(vocab_size=tok.vocab_size, d_model=48, n_layers=1, n_heads=4,
                              n_kv_heads=2, d_ff=96, max_seq_len=64))
    return tok, vt.MiniVLM(vit, gpt, visual_tokens=visual_tokens)


def test_projector_output_matches_gpt_embedding_dim():
    tok, vlm = small_vlm("all")
    x = fake_images(3)
    toks = vlm.image_tokens(x)
    assert toks.shape == (3, 17, 48)                                  # 17 visual tokens of d_gpt
    assert vlm.gpt.embed.weight.shape[1] == 48
    tok, vlm1 = small_vlm("cls")
    assert vlm1.image_tokens(x).shape == (3, 1, 48)
    ids = torch.tensor(tok.encode(vt.VLM_PROMPT)).repeat(3, 1)
    assert vlm(x, ids).shape == (3, 17 + ids.size(1), tok.vocab_size)


def test_prefix_forward_equals_plain_forward_when_prefix_is_the_embedding():
    tok, vlm = small_vlm()
    gpt = vlm.gpt
    ids = torch.tensor([tok.encode("7 this digit is seven.")])
    plain = gpt(ids)
    split = vt.gpt_forward_with_prefix(gpt, gpt.embed(ids[:, :3]), ids[:, 3:])
    assert torch.allclose(plain, split, atol=1e-5)


def test_vlm_batch_masks_the_prompt():
    tok = vt.VLMTokenizer()
    ids, tg = vt.vlm_batch(tok, torch.tensor([7, 0]))
    assert ids.shape == tg.shape
    n_prompt = len(tok.encode(vt.VLM_PROMPT))
    assert torch.all(tg[:, :n_prompt] == -100)
    assert tok.decode(tg[0, n_prompt:n_prompt + 6].tolist()) == "seven."


def test_one_training_step_reduces_vlm_loss():
    tok, vlm = small_vlm()
    x, y = fake_images(8), torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    params = list(vlm.projector.parameters()) + list(vlm.gpt.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    before = vt.vlm_loss(vlm, tok, x, y)
    opt.zero_grad()
    before.backward()
    opt.step()
    after = vt.vlm_loss(vlm, tok, x, y)
    assert after.item() < before.item()


def test_one_training_step_reduces_classifier_loss():
    torch.manual_seed(0)
    m = vt.ViT(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    x, y = fake_images(16), torch.arange(16) % 10
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    before = F.cross_entropy(m(x), y)
    opt.zero_grad()
    before.backward()
    opt.step()
    assert F.cross_entropy(m(x), y).item() < before.item()


def test_lr_schedule_warmup_then_cosine():
    assert vt.lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert vt.lr_at(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert vt.lr_at(100, 100, 1.0, 10) == pytest.approx(0.1, abs=1e-6)   # min_lr_frac * lr
