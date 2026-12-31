"""Tests for "The Transformer, line by line, part 1" (configuration, embeddings, positions).

They can fail: the lesson's listings must equal the file, every owned line must be quoted,
every Python block and transcript in the lesson must be in step with part1.py, every hand
computation must equal the model's tensors, and every stated ablation effect is asserted.
"""
import math
import re
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import part1  # noqa: E402
from transformer import (Embeddings, PositionalEncoding, Transformer,  # noqa: E402
                         TransformerConfig, count_parameters)

ROOT = common.ROOT
LESSON = part1.LESSON
TEXT = LESSON.read_text(encoding="utf-8")
ITEMS = part1.lesson_items(TEXT)
PAPER = (ROOT / "paper" / "attention_is_all_you_need.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- listings and coverage
def test_listings_match_the_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted_and_nothing_else():
    covered = common.covered_lines([LESSON], "code/transformer.py")
    owned = {n for a, b in part1.OWNED for n in range(a, b + 1)}
    assert len(owned) == 23 + 35 + 16
    assert owned - covered == set()
    assert covered - owned == set(), "this lesson quotes lines owned by another part"


def test_listings_are_small():
    sizes = [b - a + 1 for path, a, b, _ in common.parse_listings(TEXT)]
    assert sizes and max(sizes) <= 6


# ---------------------------------------------------------------- transcripts in step
def test_every_item_is_in_the_lesson_once():
    names = [n for n, _ in ITEMS]
    assert sorted(names) == sorted(part1.BY_NAME)


@pytest.mark.parametrize("name", list(part1.BY_NAME))
def test_block_and_transcript_in_step(name):
    blocks = dict(ITEMS)[name]
    (lang_py, code, *_), (lang_txt, shown, *_) = blocks
    assert lang_py == "python" and lang_txt == "text"
    assert code == part1.block_source(name), "the lesson's Python block drifted from part1.py"
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    common.assert_transcript(shown, part1.transcript(name), f"the lesson's transcript for block {name}")


def test_every_python_block_is_a_listing_or_an_item():
    """So that 'every Python block was executed as written' is the same statement as the test above."""
    n_python = len(re.findall(r"^```python$", TEXT, flags=re.M))
    assert n_python == len(common.parse_listings(TEXT)) + len(ITEMS)


def test_cli_prints_the_transcript_from_another_directory(tmp_path):
    r = subprocess.run([sys.executable, str(HERE / "part1.py"), "pe_by_hand"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0
    assert r.stdout.rstrip("\n") == dict((n, b[1][1]) for n, b in ITEMS)["pe_by_hand"]
    assert list(tmp_path.iterdir()) == []


def test_experiment_table_in_lesson_and_evidence():
    out = part1.experiment()
    assert out in TEXT
    assert (ROOT / "runs/transformer_lbl_20261208/part1/experiment.txt").read_text().rstrip("\n") == out


def test_import_writes_nothing(tmp_path):
    before = sorted(p.name for p in HERE.iterdir() if p.suffix != ".pyc" and p.name != "__pycache__")
    r = subprocess.run([sys.executable, "-B", "-c", "import part1"], cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == ""
    after = sorted(p.name for p in HERE.iterdir() if p.suffix != ".pyc" and p.name != "__pycache__")
    assert before == after


# ---------------------------------------------------------------- configuration
def test_config_matches_table_3():
    base, big = TransformerConfig(), TransformerConfig.big()
    assert re.search(r"base\s+6\s+512\s+2048\s+8\s+64\s+64\s+0\.1\s+0\.1\s+100K\s+4\.92\s+25\.8\s+65", PAPER)
    assert re.search(r"big\s+6\s+1024\s+4096\s+16\s+0\.3\s+300K\s+4\.33\s+26\.4\s+213", PAPER)
    assert (base.n_layers, base.d_model, base.d_ff, base.n_heads, base.dropout) == (6, 512, 2048, 8, 0.1)
    assert (big.n_layers, big.d_model, big.d_ff, big.n_heads, big.dropout) == (6, 1024, 4096, 16, 0.3)
    assert base.d_model // base.n_heads == 64 == big.d_model // big.n_heads
    assert len(fields(TransformerConfig)) == 11
    assert "about 37000 tokens" in PAPER
    assert "dropout rate Pdrop = 0.1, instead of 0.3" in PAPER


def test_config_mistakes_are_real():
    with pytest.raises(TypeError, match="multiple values for keyword argument 'd_model'"):
        TransformerConfig.big(d_model=256)
    assert TransformerConfig(512).src_vocab == 512 and TransformerConfig(512).d_model == 512
    assert TransformerConfig(d_model="512").d_model == "512"
    with pytest.raises(AssertionError, match="divisible"):
        Transformer(TransformerConfig(src_vocab=8, tgt_vocab=8, d_model=6, n_heads=4))
    assert TransformerConfig.big(n_layers=2).d_ff == 4096

    class NoDecorator:
        d_model: int = 512
    with pytest.raises(TypeError, match="takes no arguments"):
        NoDecorator(d_model=4)


# ---------------------------------------------------------------- embeddings
def test_lookup_is_row_selection_and_one_hot_product():
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    W = model.src_embed.lut.weight.detach()
    out = model.src_embed.lut(src)
    assert out.shape == (1, 4, 4)
    for s, v in enumerate(src[0].tolist()):
        assert torch.equal(out[0, s], W[v])
    onehot = torch.nn.functional.one_hot(src, 8).float()
    assert torch.equal(onehot @ W, out.detach())
    assert f"{W[3, 0]:.4f}" == "0.1905" and f"{W[6, 0]:.4f}" == "0.8672" and f"{W[6, 3]:.4f}" == "-0.7009"
    assert model.tgt_embed.lut(tgt_in).shape == (1, 3, 4)


def test_scaling_by_hand():
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    x = model.src_embed(src).detach()
    assert torch.equal(x, model.src_embed.lut(src).detach() * 2.0)
    assert f"{x[0, 0, 0]:.4f}" == "0.3810" and f"{x[0, 1, 0]:.4f}" == "-0.0335"
    assert f"{model.src_embed(torch.tensor([[6]]))[0, 0, 3].item():.4f}" == "-1.4018"


def test_variance_before_and_after_scaling():
    torch.manual_seed(0)
    W = torch.empty(37000, 512)
    nn.init.normal_(W, mean=0.0, std=512 ** -0.5)
    assert abs(W.var().item() - 1 / 512) < 1e-5
    assert abs((W * math.sqrt(512)).var().item() - 1.0) < 2e-3
    # the initialisation the lesson describes is what the model really does
    torch.manual_seed(0)
    m = Transformer(TransformerConfig(src_vocab=2000, tgt_vocab=2000, d_model=64, n_layers=1, n_heads=2, d_ff=8))
    assert abs(m.src_embed.lut.weight.std().item() - 64 ** -0.5) < 2e-3


def test_scaling_ablation_token_vs_position_length():
    torch.manual_seed(0)
    emb = Embeddings(1000, 512)
    nn.init.normal_(emb.lut.weight, mean=0.0, std=512 ** -0.5)
    pe = PositionalEncoding(512, 0.0, 64).pe[0]
    assert torch.allclose(pe.norm(dim=-1), torch.full((64,), 16.0), atol=1e-4)      # sqrt(D/2) exactly
    ids = torch.arange(1, 1000)
    unscaled = emb.lut(ids).norm(dim=-1).mean().item() / 16.0
    scaled = emb(ids).norm(dim=-1).mean().item() / 16.0
    assert 0.05 < unscaled < 0.075          # the token would be about one sixteenth of the position
    assert 1.3 < scaled < 1.5               # with the scaling the token is the larger part


def test_padding_idx_gradient():
    ids = torch.tensor([[3, 5, 4, 0]])
    fresh = nn.Embedding(8, 4, padding_idx=0)
    assert torch.equal(fresh.weight[0], torch.zeros(4))
    fresh(ids).sum().backward()
    assert fresh.weight.grad.sum(dim=1).tolist() == [0, 0, 0, 4, 4, 4, 0, 0]
    plain = nn.Embedding(8, 4)
    plain(ids).sum().backward()
    assert plain.weight.grad.sum(dim=1).tolist() == [4, 0, 0, 4, 4, 4, 0, 0]
    model = common.tiny_model()
    W = model.src_embed.lut.weight
    assert W[0].abs().sum().item() > 0.1                 # _init_weights refilled the pad row
    model.src_embed(ids).sum().backward()
    assert W.grad.sum(dim=1).tolist() == [0, 0, 0, 8, 8, 8, 0, 0]
    W.grad = None
    src, tgt_in, _ = common.tiny_batch()
    model(src, tgt_in).sum().backward()
    assert W.grad[0].norm().item() > 1.0                 # the tied generator uses row 0
    assert model.generator.weight is W


def test_embedding_mistakes():
    emb = common.tiny_model().src_embed
    with pytest.raises(RuntimeError, match="Long, Int"):
        emb(torch.tensor([[3.0]]))
    with pytest.raises(IndexError, match="index out of range in self"):
        emb(torch.tensor([[8]]))

    class Bad(nn.Module):
        def __init__(self):
            self.t = nn.Embedding(3, 2)
    with pytest.raises(AttributeError, match=r"before Module.__init__\(\) call"):
        Bad()


# ---------------------------------------------------------------- positional encoding
def test_div_term_identity():
    for D in (4, 512):
        div = torch.exp(torch.arange(0, D, 2).float() * (-math.log(10000.0) / D)).double()
        direct = torch.tensor([1 / 10000 ** (2 * i / D) for i in range(D // 2)], dtype=torch.float64)
        assert ((div - direct).abs() / direct).max().item() < 1e-6
    assert abs(math.log(10000.0) - 9.210340) < 1e-6
    assert abs(math.exp(2 * (-math.log(10000.0) / 4)) - 0.01) < 1e-12
    assert abs(math.exp(1 * (-math.log(10000.0) / 4)) - 0.1) < 1e-12      # the arange(0, D//2) mistake
    assert abs(math.exp(-0.035978) - 0.964662) < 1e-6 and math.log10(10000.0) == 4


def test_table_equals_the_paper_formula_entry_by_entry():
    pe = common.tiny_model().pos_enc.pe
    assert pe.shape == (1, 16, 4)
    for pos in range(16):
        for col in range(4):
            angle = pos / 10000 ** (2 * (col // 2) / 4)
            want = math.sin(angle) if col % 2 == 0 else math.cos(angle)
            assert abs(pe[0, pos, col].item() - want) < 1e-6
    hand = [0.141120, -0.989992, 0.0299955, 0.99955]       # the lesson's calculator values for pos = 3
    assert torch.allclose(pe[0, 3], torch.tensor(hand), atol=2e-6)
    assert [f"{v:.4f}" for v in pe[0, 1].tolist()] == ["0.8415", "0.5403", "0.0100", "0.9999"]


def test_wavelengths():
    lam = [2 * math.pi * 10000 ** (2 * i / 512) for i in range(256)]
    assert abs(lam[0] - 2 * math.pi) < 1e-12
    assert f"{lam[-1]:.2f}" == "60611.48" and lam[-1] < 10000 * 2 * math.pi
    assert f"{lam[1] / lam[0]:.6f}" == "1.036633"
    assert abs(10000 * 2 * math.pi / (lam[1] / lam[0]) - lam[-1]) < 1e-6


@pytest.mark.parametrize("k", [1, 3, 7])
def test_shift_is_a_rotation_independent_of_pos(k):
    pe = PositionalEncoding(8, 0.0, 64).pe[0].double()
    D = 8
    M = torch.zeros(D, D, dtype=torch.float64)
    for i in range(D // 2):
        w = 1 / 10000 ** (2 * i / D)
        c, s = math.cos(k * w), math.sin(k * w)
        M[2 * i, 2 * i], M[2 * i, 2 * i + 1], M[2 * i + 1, 2 * i], M[2 * i + 1, 2 * i + 1] = c, s, -s, c
    for pos in range(64 - k):
        assert torch.allclose(M @ pe[pos], pe[pos + k], atol=1e-5)
    assert torch.allclose(M.T @ M, torch.eye(D, dtype=torch.float64))
    assert abs(torch.linalg.det(M).item() - 1) < 1e-12


def test_buffer_saved_not_trained():
    model = common.tiny_model()
    assert list(model.pos_enc.parameters()) == []
    assert "pos_enc.pe" in model.state_dict()
    assert model.pos_enc.pe.requires_grad is False
    src, tgt_in, _ = common.tiny_batch()
    model(src, tgt_in).sum().backward()
    assert model.pos_enc.pe.grad is None and model.src_embed.lut.weight.grad is not None
    assert model.double().pos_enc.pe.dtype == torch.float64


def test_forward_adds_sliced_table_and_broadcasts():
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    x = model.src_embed(src).detach()
    out = model.pos_enc(x)
    assert torch.equal(out, x + model.pos_enc.pe[:, :4])
    assert f"{out[0, 1, 0]:.4f}" == "0.8080"
    assert abs(float(x[0, 1, 0]) + math.sin(1.0) - float(out[0, 1, 0])) < 1e-6
    two = torch.cat([x, torch.zeros_like(x)])
    assert torch.equal(model.pos_enc(two)[1], model.pos_enc.pe[0, :4])
    with pytest.raises(RuntimeError, match=r"tensor a \(17\) must match the size of tensor b \(16\)"):
        model.pos_enc(torch.zeros(1, 17, 4))
    with pytest.raises(RuntimeError):
        PositionalEncoding(5, 0.0, 8)                    # odd d_model: line 238 cannot fill the slots


def test_dropout_on_the_sum():
    torch.manual_seed(0)
    pos_enc = PositionalEncoding(4, 0.5, 16).train()
    x = common.tiny_model().src_embed(common.tiny_batch()[0]).detach()
    full = x + pos_enc.pe[:, :4]
    out = pos_enc(x)
    assert bool(((out == 0) | torch.isclose(out, 2 * full)).all())
    assert torch.equal(pos_enc.eval()(x), full)


def test_no_position_ablation():
    model = common.tiny_model()
    src = torch.tensor([[3, 5, 4, 6]])
    perm = [2, 0, 3, 1]
    mask = torch.ones(1, 1, 1, 4, dtype=torch.bool)
    with torch.no_grad():
        assert (model.encode(src[:, perm], mask) - model.encode(src, mask)[:, perm]).abs().max() > 0.5
        model.pos_enc.pe.zero_()
        assert (model.encode(src[:, perm], mask) - model.encode(src, mask)[:, perm]).abs().max() < 1e-5


# ---------------------------------------------------------------- counting
def hand_count(V, D, F, N):
    mha = 4 * (D * D + D)
    ffn = (D * F + F) + (F * D + D)
    ln = 2 * D
    return V * D + N * (mha + ffn + 2 * ln) + N * (2 * mha + ffn + 3 * ln)


def test_tiny_count_by_hand():
    model = common.tiny_model()
    assert hand_count(8, 4, 8, 1) == 464 == count_parameters(model)
    assert len(list(model.named_parameters())) == 43
    untied = Transformer(replace(common.tiny_config(), share_embeddings=False))
    assert count_parameters(untied) == 528
    assert count_parameters(Transformer(replace(common.tiny_config(), n_layers=2))) == 896 == hand_count(8, 4, 8, 2)
    assert sum(p.numel() for m in (model.src_embed, model.tgt_embed, model.generator) for p in m.parameters()) == 96
    model.src_embed.lut.weight.requires_grad_(False)
    assert count_parameters(model) == 432


def test_base_and_big_counts():
    assert hand_count(37000, 512, 2048, 6) == 63_082_496
    assert hand_count(37000, 1024, 4096, 6) == 214_245_376
    assert count_parameters(Transformer(TransformerConfig())) == 63_082_496
    assert 65_000_000 - 63_082_496 == 1_917_504
    assert f"{63_082_496 / 1e6:.1f}" == "63.1" and f"{214_245_376 / 1e6:.1f}" == "214.2"
    ch21 = (ROOT / "tutorial" / "21_the_annotated_paper.md").read_text(encoding="utf-8")
    assert "63,082,496" in ch21 and "unresolved" in ch21
    assert "unresolved" in TEXT.split("## L1.14")[1].split("## L1.15")[0].lower()


def test_main_block_output():
    out = dict((n, b[1][1]) for n, b in ITEMS)["main_block"]
    assert out.splitlines() == [
        "Transformer (base): 63.1M parameters (paper, Table 3: 65M)",
        "Transformer (big):  214.2M parameters (paper, Table 3: 213M)",
        "logits shape: (2, 7, 37000) = (batch, tgt_len, vocab)",
        "exit status: 0",
    ]


# ---------------------------------------------------------------- the Build block's check
def test_check_pe_accepts_only_the_right_table(monkeypatch, capsys):
    # Keep synthetic reader contents in memory, including when pytest's temp root is under runs/.
    good = ROOT / "synthetic_pe.txt"
    rows = []
    for pos in range(10):
        row = []
        for col in range(6):
            angle = pos / 10000 ** (2 * (col // 2) / 6)
            row.append(math.sin(angle) if col % 2 == 0 else math.cos(angle))
        rows.append(" ".join(f"{v:.6f}" for v in row))
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: "\n".join(rows) + "\n")
    assert part1.check_pe(str(good)) == 0
    rows = rows[:9] + [rows[0]]
    assert part1.check_pe(str(good)) == 1
    rows = [" ".join(f"{v:.4f}" for v in r) for r in common.tiny_model().pos_enc.pe[0].tolist()]
    assert part1.check_pe(str(good)) == 1             # rejects the lesson's 16 x 4 table
    def missing(*a, **kw):
        raise FileNotFoundError("synthetic missing file")
    monkeypatch.setattr(Path, "read_text", missing)
    assert part1.check_pe(str(good)) == 1
    assert part1.check_pe(str(ROOT / "runs" / "x" / "my_pe.txt")) == 2
    capsys.readouterr()


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "1e1000"])
@pytest.mark.parametrize("base", ["correct", "zeros", "all_invalid"])
def test_check_pe_rejects_nonfinite_entries(monkeypatch, capsys, value, base):
    rows = [[str(v) for v in row] for row in PositionalEncoding(6, 0.0, 10).pe[0].tolist()]
    if base != "correct":
        rows = [["0" if base == "zeros" else value] * 6 for _ in range(10)]
    rows[0][0] = value
    text = "\n".join(" ".join(row) for row in rows)
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: text)
    assert part1.check_pe(str(ROOT / "synthetic_pe.txt")) == 1
    assert "finite numbers" in capsys.readouterr().out


@pytest.mark.parametrize("offset, status", [(0.00049, 0), (0.00051, 1)])
def test_check_pe_tolerance_still_rejects_finite_errors(monkeypatch, offset, status):
    rows = PositionalEncoding(6, 0.0, 10).pe[0].tolist()
    rows[0][0] += offset
    text = "\n".join(" ".join(map(str, row)) for row in rows)
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: text)
    assert part1.check_pe(str(ROOT / "synthetic_pe.txt")) == status


def test_lesson_has_five_blocks_and_sources():
    for emoji in "🧠🔬🛠🗣📓":
        assert re.search(rf"^### {emoji}", TEXT, flags=re.M)
    assert "## Sources" in TEXT and "**Primary sources**" in TEXT and "**Unverified claims**" in TEXT
    for bad in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert bad not in TEXT
