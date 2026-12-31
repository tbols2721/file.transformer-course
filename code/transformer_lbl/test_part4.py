"""Tests for "The Transformer, line by line", Part 4 (code/transformer.py lines 110-175).

They can fail: the lesson's listings must equal the file, every owned line must be
quoted, every transcript in the lesson must equal what part4.py prints today, every
Python block in the lesson must run and print what the lesson shows, every hand
computation must equal the model's tensors, and every ablation's stated effect is
asserted. Run:

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_part4.py -q -p no:cacheprovider
"""
from __future__ import annotations

import copy
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import part4  # noqa: E402
from transformer import (Encoder, EncoderLayer, PositionwiseFeedForward,  # noqa: E402
                         SublayerConnection, make_pad_mask)

LESSON = part4.LESSON
# Off the recorded machine (common.RECORDED_ON) two transcripts need more than the default tolerance:
OFF_MACHINE = {
    # 12 encoder layers with the normalisation removed: the activations grow about 1000 times, and
    # the rounding difference grows with them. The largest printed value differs by 4.2e-5 of itself
    # (1356.568 on x86_64, 1356.511 on aarch64); the LayerNorm rows agree to the last digit.
    "scale": {"rtol": 2e-4},
    # torch words this shape error differently from version to version (2.15.0 adds "addmm: ").
    # test_mistakes_produce_the_quoted_errors checks the part of the message the lesson relies on.
    "mistakes": {"not_compared": ((r"^\s+RuntimeError: .*mat1 and mat2 shapes cannot be multiplied",
                                   "a torch error message, worded differently by other torch versions"),)},
}
TEXT = LESSON.read_text(encoding="utf-8") if LESSON.exists() else ""


@pytest.fixture(scope="module")
def t():
    return part4.trace()


# --------------------------------------------------------------------------- the lesson file
def test_lesson_exists_and_listings_match_the_source():
    assert LESSON.exists()
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], "code/transformer.py")
    assert [n for n in part4.OWNED if n not in covered] == []
    assert list(part4.OWNED) == list(range(110, 176))


def test_listings_are_small_pieces():
    sizes = [b - a + 1 for path, a, b, _ in common.parse_listings(TEXT)]
    assert sizes and max(sizes) <= 6


def _transcripts():
    """(item, text block) for every `part4.py ITEM` command in the lesson."""
    out = []
    for m in re.finditer(r"```bash\n[^`]*?part4\.py (\w+)[^`]*?```", TEXT):
        nxt = re.compile(r"```text\n(.*?)\n```", re.S).search(TEXT, m.end())
        assert nxt, m[1]
        out.append((m[1], nxt[1]))
    return out


def test_lesson_quotes_many_transcripts():
    names = {n for n, _ in _transcripts()}
    assert len(names) >= 20
    assert names <= set(part4.ITEMS)


@pytest.mark.parametrize("name,block", _transcripts(), ids=[n for n, _ in _transcripts()])
def test_transcript_in_step_with_cli(name, block):
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    notes = common.assert_transcript(block, part4.transcript(name), f"the lesson's transcript of part4.py {name}",
                                     **OFF_MACHINE.get(name, {}))
    common.skip_if_notes(notes)


def _python_blocks():
    """Non-listing ```python blocks with the ```text block that follows each."""
    out = []
    lines = TEXT.split("\n")
    for m in re.finditer(r"```python\n((?:(?!```).)*?)\n```\n\n```text\n(.*?)\n```", TEXT, re.S):
        before = TEXT[:m.start()].rstrip("\n").split("\n")[-1]
        if common.MARKER.search(before):
            continue
        out.append((m[1], m[2]))
    assert lines
    return out


def test_every_python_fence_is_a_listing_or_has_an_output():
    fences = re.findall(r"```python\n", TEXT)
    listings = common.parse_listings(TEXT)
    assert len(fences) == len(listings) + len(_python_blocks())
    assert len(_python_blocks()) >= 3


@pytest.mark.parametrize("code,expected", _python_blocks())
def test_python_block_runs_as_written(code, expected):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip() == expected


def test_cli_prints_the_same_as_transcript():
    r = subprocess.run([sys.executable, str(HERE / "part4.py"), "ffn_hand"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip("\n") == part4.transcript("ffn_hand")
    r = subprocess.run([sys.executable, str(HERE / "part4.py"), "--list"], capture_output=True, text=True)
    assert r.stdout.split() == list(part4.ITEMS)
    assert subprocess.run([sys.executable, str(HERE / "part4.py"), "nonsense"], capture_output=True).returncode == 2


def test_importing_and_printing_write_nothing(tmp_path):
    def snapshot():
        out = set()
        for d in ("code/transformer_lbl", "tutorial/figures", "work", "runs/transformer_lbl_20261208"):
            base = common.ROOT / d
            if base.exists():
                out |= {p for p in base.rglob("*") if "__pycache__" not in p.parts}
        return out

    before = snapshot()
    r = subprocess.run([sys.executable, "-B", str(HERE / "part4.py"), "all"], capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Warning" not in r.stderr
    assert snapshot() == before
    assert list(tmp_path.iterdir()) == []


def test_experiment_writes_only_where_told_and_refuses_runs(tmp_path):
    r = subprocess.run([sys.executable, str(HERE / "part4.py"), "experiment", "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["results.json"]
    bad = common.ROOT / "runs" / "transformer_lbl_20261208" / "part4" / "should_not_exist"
    r = subprocess.run([sys.executable, str(HERE / "part4.py"), "experiment", "--out", str(bad)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and not bad.exists()


# --------------------------------------------------------------------------- the trace
def test_step_by_step_trace_equals_the_model(t):
    assert torch.equal(t["x2"], t["memory"])
    assert t["memory"].shape == (1, 4, 4)
    assert t["h"].shape == (1, 4, 8) and t["mask"].shape == (1, 1, 1, 4)
    layer_out = t["layer"](t["x0"], t["mask"])
    assert torch.equal(layer_out, t["memory"])


def test_tiny_model_is_the_paper_arrangement(t):
    model = t["model"]
    assert model.cfg.pre_norm is False and model.cfg.dropout == 0.0
    assert isinstance(model.encoder.norm, nn.Identity)
    assert isinstance(model.encoder.layers, nn.ModuleList) and len(model.encoder.layers) == 1


# --------------------------------------------------------------------------- feed-forward
def test_ffn_by_hand_equals_the_code_at_every_position(t):
    ffn = t["layer"].ffn
    args = (ffn.w_1.weight.detach(), ffn.w_1.bias.detach(), ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
    for p in range(4):
        pre, hid, out = part4.ffn_by_hand(t["x1"][0, p], *args)
        assert torch.allclose(torch.tensor(pre), t["h_pre"][0, p], atol=1e-6)
        assert torch.allclose(torch.tensor(hid), t["h"][0, p], atol=1e-6)
        assert torch.allclose(torch.tensor(out), t["f"][0, p], atol=1e-6)
    pre, hid, _ = part4.ffn_by_hand(t["x1"][0, 0], *args)
    assert [j for j in range(8) if hid[j] > 0] == [1, 4, 7]           # the lesson's "units that stay on"
    _, hid1, _ = part4.ffn_by_hand(t["x1"][0, 1], *args)
    assert [j for j in range(8) if hid1[j] == 0] == [3, 5, 7]         # Check yourself 3


def test_lesson_hand_arithmetic_for_the_first_hidden_unit(t):
    # the four rounded products written out in the lesson, and their sum
    products = [0.3566 * 0.9367, 0.1001 * 1.0409, 0.6016 * -0.7843, 0.0951 * -1.1933]
    assert [round(p, 4) for p in products] == [0.3340, 0.1042, -0.4718, -0.1135]
    by_hand = sum(round(p, 4) for p in products) - 0.0577
    assert abs(by_hand - float(t["h_pre"][0, 0, 0])) < 2e-4


def test_weight_layout_is_the_transpose_of_the_paper(t):
    ffn = t["layer"].ffn
    assert ffn.w_1.weight.shape == (8, 4) and ffn.w_2.weight.shape == (4, 8)
    x = t["x1"][0, 0]
    paper = torch.relu(x @ ffn.w_1.weight.T + ffn.w_1.bias) @ ffn.w_2.weight.T + ffn.w_2.bias   # Eq. 2
    assert torch.allclose(paper, t["f"][0, 0], atol=1e-6)


def test_positionwise(t):
    ffn, x1 = t["layer"].ffn, t["x1"]
    with torch.no_grad():
        whole = ffn(x1)
        for p in range(4):
            assert torch.allclose(ffn(x1[0, p]), whole[0, p], atol=1e-6)
        perm = [2, 0, 3, 1]
        assert torch.allclose(ffn(x1[:, perm]), whole[:, perm], atol=1e-6)
        other = x1.clone()
        other[0, 1:] = 100.0
        assert torch.allclose(ffn(other)[0, 0], whole[0, 0], atol=1e-6)
        # the contrast: attention is NOT position-wise
        a = t["layer"].self_attn(t["x0"], t["x0"], t["x0"], t["mask"])
        x_other = t["x0"].clone()
        x_other[0, 1] = 5.0
        a2 = t["layer"].self_attn(x_other, x_other, x_other, t["mask"])
        assert (a2[0, 0] - a[0, 0]).abs().max() > 1e-3


def test_parameter_count_formula(t):
    assert part4.ffn_count(4, 8) == 76 == sum(p.numel() for p in t["layer"].ffn.parameters())
    assert part4.ffn_count(512, 2048) == 2_099_712 == sum(
        p.numel() for p in PositionwiseFeedForward(512, 2048).parameters())
    assert part4.ffn_count(1024, 4096) == 8_393_728
    assert sum(p.numel() for p in t["layer"].parameters()) == 172 == 80 + 76 + 16
    cfg = common.tiny_config()
    cfg.n_layers = 3
    assert sum(p.numel() for p in Encoder(cfg).parameters()) == 516
    shared = EncoderLayer(common.tiny_config())
    shared.sub2 = shared.sub1                                   # the "reuse one wrapper" mistake
    assert sum(p.numel() for p in shared.parameters()) == 164


def test_without_relu_two_linear_layers_are_one(t):
    ffn, x1 = t["layer"].ffn, t["x1"][0]
    with torch.no_grad():
        M = ffn.w_2.weight @ ffn.w_1.weight
        c = ffn.w_2.weight @ ffn.w_1.bias + ffn.w_2.bias
        one = x1 @ M.T + c
        assert torch.allclose(ffn.w_2(ffn.w_1(x1)), one, atol=1e-6)        # collapse
        assert (ffn(x1) - one).abs().max() > 1.0                            # ReLU prevents it
    assert "= 1.3015" in part4.transcript("relu")
    assert F.relu(torch.tensor([-2.0, 0.0, 3.0])).tolist() == [0.0, 0.0, 3.0]


def test_dropout_position_and_modes():
    torch.manual_seed(0)
    drop = nn.Dropout(0.5).train()
    y = drop(torch.ones(1000))
    assert set(y.tolist()) == {0.0, 2.0}                     # zero, or scaled by 1 / (1 - p)
    assert torch.equal(drop.eval()(torch.ones(8)), torch.ones(8))
    ffn = PositionwiseFeedForward(4, 8, dropout=0.5)
    seen = []
    ffn.dropout.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].shape))
    ffn(torch.ones(1, 3, 4))
    assert seen == [(1, 3, 8)]                               # dropout acts on the hidden vector
    assert (seen and ffn.dropout.p == 0.5)


# --------------------------------------------------------------------------- layer norm
def test_layer_norm_by_hand_equals_the_code(t):
    for s_key, x_key, norm in (("s1", "x1", t["layer"].sub1.norm), ("s2", "x2", t["layer"].sub2.norm)):
        for p in range(4):
            r = part4.layer_norm_by_hand(t[s_key][0, p], norm.weight, norm.bias)
            assert torch.allclose(torch.tensor(r["y"]), t[x_key][0, p], atol=1e-5)
    r = part4.layer_norm_by_hand(t["s1"][0, 0])
    assert abs(r["mean"] - (-0.2925)) < 1e-4 and abs(r["var"] - 0.8106) < 1e-4 and abs(r["std"] - 0.9003) < 1e-4


def test_layer_norm_defaults_and_properties():
    ln = nn.LayerNorm(4)
    assert ln.eps == 1e-5 and ln.elementwise_affine
    assert ln.weight.tolist() == [1.0] * 4 and ln.bias.tolist() == [0.0] * 4
    v = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
    biased = (v - v.mean()) / (v.var(unbiased=False) + 1e-5).sqrt()
    unbiased = (v - v.mean()) / (v.var(unbiased=True) + 1e-5).sqrt()
    assert torch.allclose(ln(v), biased, atol=1e-6)
    assert not torch.allclose(ln(v), unbiased, atol=1e-3)
    assert torch.equal(ln(torch.full((1, 4), 5.0)), torch.zeros(1, 4))      # eps: no division by zero
    assert torch.allclose(ln(10 * v), ln(v), atol=1e-5)                      # scale discarded to tolerance here
    r = part4.layer_norm_by_hand([2.0, 4.0, 4.0, 6.0])
    assert r["mean"] == 4.0 and r["var"] == 2.0
    assert torch.allclose(torch.tensor(r["y"]), torch.tensor([-1.4142, 0.0, 0.0, 1.4142]), atol=1e-4)


@pytest.mark.parametrize("scale", [1.0, 0.001])
def test_variance_divisor_factor_includes_epsilon(scale):
    v = scale * torch.tensor([1., 2., 3., 6.], dtype=torch.float64)
    variance = v.var(correction=0)
    correct = (v - v.mean()) / (variance + part4.EPS).sqrt()
    wrong = (v - v.mean()) / (v.var(correction=1) + part4.EPS).sqrt()
    factor = ((variance + part4.EPS) / (4 * variance / 3 + part4.EPS)).sqrt()
    assert torch.allclose(wrong, factor * correct, atol=1e-14, rtol=0)
    if scale == 0.001:
        assert not torch.allclose(wrong, (3 / 4) ** 0.5 * correct, atol=1e-3)


def test_second_layer_norm_changes_learned_affine_output():
    ln = nn.LayerNorm(4, dtype=torch.float64)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([2., 2., 0.5, 1.]))
        ln.bias.copy_(torch.tensor([1., 0., 0., -1.]))
        first = ln(torch.tensor([1., 2., 3., 6.], dtype=torch.float64))
        second = nn.LayerNorm(4, dtype=torch.float64)(first)
    assert (second - first).abs().max().item() == pytest.approx(0.7635, abs=5e-5)
    assert not torch.allclose(first, second)


def test_layer_norm_ignores_the_batch_and_batch_norm_does_not():
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0], [0.0, 4.0, 4.0, 0.0], [5.0, 0.0, -1.0, 2.0]])
    x2 = x.clone()
    x2[2] = torch.tensor([50.0, -20.0, 7.0, 9.0])
    ln = nn.LayerNorm(4)
    assert torch.equal(ln(x)[0], ln(x2)[0])
    assert not torch.allclose(nn.BatchNorm1d(4).train()(x)[0], nn.BatchNorm1d(4).train()(x2)[0], atol=1e-2)
    assert torch.allclose(ln(x).mean(dim=1), torch.zeros(3), atol=1e-6)
    assert torch.allclose(nn.BatchNorm1d(4).train()(x).mean(dim=0), torch.zeros(4), atol=1e-6)
    assert list(ln.state_dict()) == ["weight", "bias"]
    assert "running_mean" in nn.BatchNorm1d(4).state_dict()


def test_scale_through_a_deep_stack():
    for seed in (0, 1, 2):
        with_norm = part4.scale_through_stack(seed, 12, True)
        without = part4.scale_through_stack(seed, 12, False)
        assert all(abs(v - 1.0) < 1e-3 for v in with_norm[1:])
        assert without[12] > 400 and without[12] > 100 * without[0]
        assert all(b > a for a, b in zip(without, without[1:]))             # grows at every layer


# --------------------------------------------------------------------------- the wrapper
def test_both_branches_of_sublayer_connection():
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])

    def double(y):
        return 2 * y

    post, pre = SublayerConnection(4, 0.0, False), SublayerConnection(4, 0.0, True)
    with torch.no_grad():
        assert torch.equal(post(x, double), post.norm(x + double(x)))        # line 143
        assert torch.equal(pre(x, double), x + double(pre.norm(x)))          # line 142
        assert torch.allclose(post(x, double), post.norm(x), atol=1e-5)      # norm(3x) approximately norm(x)
        assert abs(float(pre(x, double)[0, 0]) - (-1.1381)) < 1e-4
        assert abs(float(post(x, double).var(unbiased=False)) - 1.0) < 1e-4
        assert float(pre(x, double).var(unbiased=False)) > 10
    assert sum(p.numel() for p in post.parameters()) == 8


def test_sublayer_receives_the_normed_tensor_in_pre_ln():
    seen = []
    pre = SublayerConnection(4, 0.0, True)
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
    with torch.no_grad():
        pre(x, lambda y: seen.append(y) or y)
        assert torch.equal(seen[0], pre.norm(x))
        post = SublayerConnection(4, 0.0, False)
        post(x, lambda y: seen.append(y) or y)
        assert torch.equal(seen[1], x)


def test_gradient_profile_post_vs_pre():
    rows = part4.experiment_rows()
    post_d = [r["decoder_ratio_L6_over_L1"] for r in rows if r["variant"] == "post-LN"]
    pre_d = [r["decoder_ratio_L6_over_L1"] for r in rows if r["variant"] == "pre-LN"]
    post_e = [r["encoder_ratio_L6_over_L1"] for r in rows if r["variant"] == "post-LN"]
    pre_e = [r["encoder_ratio_L6_over_L1"] for r in rows if r["variant"] == "pre-LN"]
    assert len(post_d) == len(pre_d) == 5
    assert min(post_d) > 2 > 1 > max(pre_d)                  # decoder: clear separation
    assert min(post_e) > max(pre_e)                          # encoder: ranges do not overlap
    assert min(post_e) < 1                                   # ... but one seed goes the other way
    for phrase in ("6.84 to 7.69", "0.65 to 0.78", "0.77 to 1.72", "0.41 to 0.57"):
        assert phrase in TEXT
        a, b = phrase.split(" to ")
    out = part4.transcript("experiment")
    for phrase in ("from 6.84 to 7.69", "from 0.65 to 0.78", "from 0.77 to 1.72", "from 0.41 to 0.57"):
        assert phrase in out


# --------------------------------------------------------------------------- encoder layer and stack
def test_one_entry_by_hand_through_the_layer(t):
    s1 = t["x0"][0, 0] + t["a"][0, 0]
    r1 = part4.layer_norm_by_hand(s1)
    ffn = t["layer"].ffn
    _, _, f = part4.ffn_by_hand(r1["y"], ffn.w_1.weight.detach(), ffn.w_1.bias.detach(),
                                ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
    s2 = [a + b for a, b in zip(r1["y"], f)]
    r2 = part4.layer_norm_by_hand(s2)
    assert torch.allclose(torch.tensor(r2["y"]), t["memory"][0, 0], atol=1e-5)
    assert abs(r2["y"][0] - 0.5286) < 1e-4
    # the pencil check written in the lesson for the second normalisation
    v = [0.6967, 1.3329, -0.0040, -1.3264]
    mean = sum(v) / 4
    var = sum((q - mean) ** 2 for q in v) / 4
    assert round(mean, 4) == 0.1748 and round(var, 4) == 0.9748
    assert abs((v[0] - mean) / (var + 1e-5) ** 0.5 - 0.5286) < 2e-4


def test_mask_and_self_attention_arguments(t):
    attn = t["layer"].self_attn.attn
    assert attn.shape == (1, 2, 4, 4)
    assert float(attn[..., 3].abs().max()) == 0.0            # nobody reads the padding


def test_lambda_and_closure_behaviour():
    out = part4.transcript("lambda")
    assert "attend(x, x, x, MASK)" in out and "attend(x, x, x, NEW MASK)" in out
    assert "('attend', 'mask')" in out


def test_mistakes_produce_the_quoted_errors():
    out = part4.transcript("mistakes")
    for msg in ("cannot assign module before Module.__init__() call",
                "mat1 and mat2 shapes cannot be multiplied (4x8 and 4x4)",
                "'Tensor' object is not callable",
                "missing 2 required positional arguments: 'key' and 'value'",
                "Given normalized_shape=[8], expected input with shape [*, 8]",
                "smallest output entry = 0.0000"):
        assert msg in out
        assert msg in TEXT


def test_plain_list_hides_parameters():
    class WithList(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(4, 4) for _ in range(2)]

    m = WithList()
    assert list(m.parameters()) == [] and m.state_dict() == {}
    m.double()
    assert m.layers[0].weight.dtype == torch.float32
    with pytest.raises(ValueError, match="empty parameter list"):
        torch.optim.SGD(m.parameters(), lr=0.1)
    shared = nn.ModuleList([nn.Linear(4, 4)] * 3)            # list multiplication repeats references
    assert sum(p.numel() for p in shared.parameters()) == 20


def test_deepcopy_facts():
    cfg = common.tiny_config()
    torch.manual_seed(0)
    one = EncoderLayer(cfg)
    a, b = copy.deepcopy(one), copy.deepcopy(one)
    assert torch.equal(a.ffn.w_1.weight, b.ffn.w_1.weight) and a.ffn.w_1.weight is not b.ffn.w_1.weight
    with torch.no_grad():
        a.ffn.w_1.weight[0, 0] += 1.0
    assert not torch.equal(a.ffn.w_1.weight, b.ffn.w_1.weight)
    cfg.n_layers = 2
    torch.manual_seed(0)
    enc = Encoder(cfg)
    assert not torch.equal(enc.layers[0].ffn.w_1.weight, enc.layers[1].ffn.w_1.weight)   # fresh per layer
    torch.manual_seed(0)
    plain = nn.ModuleList([EncoderLayer(cfg) for _ in range(2)])
    assert all(torch.equal(p, q) for p, q in zip(enc.layers.parameters(), plain.parameters()))


def test_final_norm_depends_on_pre_norm():
    cfg = common.tiny_config()
    assert isinstance(Encoder(cfg).norm, nn.Identity)
    cfg.pre_norm = True
    assert isinstance(Encoder(cfg).norm, nn.LayerNorm)
    out = part4.transcript("final_norm")
    assert "from 2.1645 to 13.9133" in out and "from 2.1645 to 13.9133" in TEXT.replace("variances from", "from")
    t = torch.tensor([1.0, 2.0])
    assert nn.Identity()(t) is t


def test_encoder_output_rows_are_normalised(t):
    m = t["memory"][0]
    assert torch.allclose(m.mean(dim=-1), torch.zeros(4), atol=1e-6)
    assert torch.allclose(m.var(dim=-1, unbiased=False), torch.ones(4), atol=1e-4)
    assert part4.f4(m[0, 0]) == "0.5286"


def test_permutation_equivariance_without_positions_only():
    for seed in (0, 1, 2):
        e = part4.equivariance_errors(seed)
        assert e["no_positions"] < 1e-5
        assert e["with_positions"] > 0.1
    e = part4.equivariance_errors(0)
    assert part4.f4(e["with_positions"]) == "2.0103"
    # the transfer question: a mask that is NOT permuted with the tokens breaks equivariance
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    perm = [2, 0, 3, 1]
    with torch.no_grad():
        y = model.encoder(model.src_embed(src), make_pad_mask(src))
        y_bad = model.encoder(model.src_embed(src[:, perm]), make_pad_mask(src))
    assert (y_bad - y[:, perm]).abs().max() > 1e-3
