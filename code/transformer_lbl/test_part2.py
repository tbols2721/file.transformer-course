"""Tests for "The Transformer, line by line 2: attention and masks".

They can fail: the lesson's listings must equal the file, every owned line must be quoted,
every transcript and every Python block in the lesson must be in step with what the code
prints today, every hand computation must equal the model's tensors, and every ablation the
lesson states must hold.

Run:  OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_part2.py -q -p no:cacheprovider
"""
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import part2  # noqa: E402
from transformer import (make_causal_mask, make_pad_mask, make_tgt_mask,  # noqa: E402
                         scaled_dot_product_attention)

LESSON = part2.LESSON
TEXT = LESSON.read_text(encoding="utf-8")
FMIN = torch.finfo(torch.float32).min


@pytest.fixture(scope="module")
def enc():
    return part2.enc_call()


# ------------------------------------------------------------------ the lesson's listings
def test_listings_match_the_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], "code/transformer.py")
    assert sorted(part2.OWNED - covered) == []


def test_owned_range_is_the_function_and_the_mask_builders():
    src = common.read_lines("code/transformer.py")
    assert src[48].startswith("def scaled_dot_product_attention(")
    assert src[68].strip() == "return attn @ v, attn"
    assert src[248].startswith("def make_pad_mask(") and src[259].startswith("def make_tgt_mask(")


def test_listings_are_small_except_the_one_recap():
    sizes = [(b - a + 1) for path, a, b, _ in common.parse_listings(TEXT)]
    assert sorted(sizes)[-1] == 21 and sorted(sizes)[-2] <= 6


# ------------------------------------------------------------------ transcripts in step
RUN_BLOCK = re.compile(r"<!-- run:part2:(\w+) -->\n```text\n(.*?)\n```", re.S)
PY_BLOCK = re.compile(r"<!-- py:part2 -->\n```python\n(.*?)```\n\n<!-- pyout:part2 -->\n```text\n(.*?)\n```", re.S)


def test_every_item_is_quoted_and_every_quote_is_an_item():
    quoted = [m[0] for m in RUN_BLOCK.findall(TEXT)]
    assert set(quoted) == set(part2.ITEMS)


@pytest.mark.parametrize("name", list(part2.ITEMS))
def test_transcript_in_step(name):
    quoted = dict(RUN_BLOCK.findall(TEXT))
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    # `threeways` prints the installed torch version, so that line must name this machine's version.
    common.assert_transcript(common.for_this_torch(quoted[name]), part2.run_item(name).rstrip("\n"),
                             f"the lesson's transcript of part2.py {name}")


def test_cli_prints_the_same_as_run_item():
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, str(HERE / "part2.py"), "dot"], capture_output=True,
                         text=True, env=env, check=True).stdout
    assert out == part2.run_item("dot")


def test_every_python_block_runs_and_prints_what_the_lesson_shows(monkeypatch):
    monkeypatch.chdir(common.ROOT)
    blocks = PY_BLOCK.findall(TEXT)
    assert len(blocks) >= 7
    for code, shown in blocks:
        buf = io.StringIO()
        saved = list(sys.path)
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<lesson block>", "exec"), {"__name__": "__lesson__"})
        finally:
            sys.path[:] = saved
        assert buf.getvalue().rstrip("\n") == shown, code


def test_no_python_block_escapes_the_checks():
    fences = re.findall(r"(<!--[^\n]*-->)?\n```python\n", TEXT)
    assert fences and all(f.startswith("<!-- lbl:") or f == "<!-- py:part2 -->" for f in fences)


@pytest.mark.parametrize("number,item", [
    ("0.7822", "returns"), ("0.9038", "returns"), ("0.430955", "future"), ("0.185166", "future"),
    ("0.191821", "future"), ("0.007687", "future"), ("0.999852", "future"), ("+0.3761", "scores"),
    ("+3.3809", "scores"), ("-4.2169", "scores"), ("0.5040", "softmax"), ("0.9128", "softmax"),
    ("0.4886", "dropout"), ("1.2642", "dropout"), ("+0.2660", "mistakes"), ("2.4e-07", "scores"),
])
def test_prose_numbers_come_from_the_transcripts(number, item):
    prose = RUN_BLOCK.sub("", TEXT)
    assert number.replace("-", "−").lstrip("+") in prose.replace("+", "") or number in prose
    assert number in common.transcript_for_prose(dict(RUN_BLOCK.findall(TEXT))[item], lambda: part2.run_item(item))


# ------------------------------------------------------------------ hand computations
def test_tiny_shapes(enc):
    assert tuple(enc["q"].shape) == tuple(enc["k"].shape) == tuple(enc["v"].shape) == (1, 2, 4, 2)
    assert tuple(enc["mask"].shape) == (1, 1, 1, 4) and enc["mask"].dtype == torch.bool
    assert enc["mask"][0, 0, 0].tolist() == [True, True, True, False]
    assert enc["q"].size(-1) == 2


def test_capture_restores_the_function_and_orders_calls():
    import transformer
    before = transformer.scaled_dot_product_attention
    calls, _ = part2.capture()
    assert transformer.scaled_dot_product_attention is before
    assert [tuple(c["attn"].shape) for c in calls] == [(1, 2, 4, 4), (1, 2, 3, 3), (1, 2, 3, 4)]


def test_scores_by_hand_equal_the_tensor(enc):
    q, k = enc["q"], enc["k"]
    raw = q @ k.transpose(-2, -1)
    for h in range(2):
        for i in range(4):
            for j in range(4):
                hand = sum(float(q[0, h, i, c]) * float(k[0, h, j, c]) for c in range(2))
                assert abs(hand - float(raw[0, h, i, j])) < 1e-6
    assert abs(float(raw[0, 0, 0, 1]) - (-0.4501)) < 5e-5
    assert torch.equal(k.transpose(-2, -1), k.permute(0, 1, 3, 2))


def test_softmax_and_mixture_by_hand_equal_the_tensors(enc):
    s = (enc["q"] @ enc["k"].transpose(-2, -1) / math.sqrt(2))[0, 0, 0].tolist()
    exps = [math.exp(x) for x in s[:3]] + [0.0]
    w = [e / sum(exps) for e in exps]
    assert max(abs(a - b) for a, b in zip(w, enc["attn"][0, 0, 0].tolist())) < 1e-6
    assert [round(x, 4) for x in w] == [0.504, 0.2517, 0.2443, 0.0]
    v = enc["v"][0, 0].tolist()
    out = [sum(w[j] * v[j][c] for j in range(4)) for c in range(2)]
    assert max(abs(a - b) for a, b in zip(out, enc["out"][0, 0, 0].tolist())) < 1e-6
    assert [round(x, 4) for x in out] == [-0.0419, 0.3992]


def test_three_ways_agree(enc):
    q, k, v, mask = enc["q"], enc["k"], enc["v"], enc["mask"]
    out, attn = scaled_dot_product_attention(q, k, v, mask)
    assert torch.equal(out, enc["out"]) and torch.equal(attn, enc["attn"])
    keep = mask.expand(1, 2, 4, 4)
    for h in range(2):
        o, w = part2.attention_loops(q[0, h].tolist(), k[0, h].tolist(), v[0, h].tolist(), keep[0, h].tolist())
        assert (torch.tensor(o) - out[0, h]).abs().max() < 1e-6
        assert (torch.tensor(w) - attn[0, h]).abs().max() < 1e-6
    assert (F.scaled_dot_product_attention(q, k, v, attn_mask=mask) - out).abs().max() < 1e-6
    # no mask at all
    o, w = part2.attention_loops(q[0, 0].tolist(), k[0, 0].tolist(), v[0, 0].tolist())
    o2, w2 = scaled_dot_product_attention(q, k, v)
    assert (torch.tensor(o) - o2[0, 0]).abs().max() < 1e-6


def test_multiplication_count(enc):
    count = [0]
    part2.attention_loops(enc["q"][0, 0].tolist(), enc["k"][0, 0].tolist(), enc["v"][0, 0].tolist(), count=count)
    assert count[0] == 4 * 4 * 2
    for n in (8, 16):
        x = [[1.0, 2.0]] * n
        c = [0]
        part2.attention_loops(x, x, x, count=c)
        assert c[0] == n * n * 2


# ------------------------------------------------------------------ stated effects
def test_variance_of_dot_product_is_dk():
    for dk, mean, var, svar in part2.variance_table():
        assert abs(var / dk - 1) < 0.05 and abs(svar - 1) < 0.05
        assert abs(mean) < 4 * math.sqrt(dk / 20000)


def test_unscaled_scores_saturate_and_scaled_do_not():
    rows = part2.saturation_table()
    unscaled_w = [r[1] for r in rows]
    unscaled_j = [r[2] for r in rows]
    assert unscaled_w == sorted(unscaled_w) and unscaled_w[-1] > 0.95
    assert unscaled_j == sorted(unscaled_j, reverse=True) and unscaled_j[-1] < 0.05
    assert all(0.33 < r[3] < 0.38 and 0.34 < r[4] < 0.38 for r in rows)


def test_softmax_jacobian_formula():
    s = torch.tensor([3.0, 1.0, -0.5], dtype=torch.float64, requires_grad=True)
    p = s.softmax(-1)
    p[0].backward()
    pl = p.tolist()
    want = [pl[0] * (1 - pl[0]), -pl[0] * pl[1], -pl[0] * pl[2]]
    assert max(abs(a - b) for a, b in zip(s.grad.tolist(), want)) < 1e-12


def test_mask_blocks_the_pad_key_and_removing_it_does_not(enc):
    assert bool((enc["attn"][..., 3] == 0).all())
    assert torch.allclose(enc["attn"].sum(-1), torch.ones(1, 2, 4))
    _, open_attn = scaled_dot_product_attention(enc["q"], enc["k"], enc["v"])
    assert bool((open_attn[..., 3] > 0).all())
    assert round(float(open_attn[0, 0, 3, 3]), 4) == 0.9038


def test_fill_values(enc):
    s = torch.tensor([[2.0, 1.0, 0.5], [2.0, 1.0, 0.5]])
    keep = torch.tensor([[True, True, False], [False, False, False]])
    zero = s.masked_fill(~keep, 0.0).softmax(-1)
    assert zero[0, 2] > 0.05                                    # zero does not block
    inf = s.masked_fill(~keep, float("-inf")).softmax(-1)
    assert inf[0, 2] == 0 and bool(inf[1].isnan().all())        # -inf: NaN on a blocked row
    fmin = s.masked_fill(~keep, FMIN).softmax(-1)
    assert fmin[0, 2] == 0 and torch.allclose(fmin[1], torch.full((3,), 1 / 3))
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.tensor([1.0], dtype=torch.float16).masked_fill(torch.tensor([True]), -1e9)
    blocked = torch.zeros(1, 1, 1, 4, dtype=torch.bool)
    out, attn = scaled_dot_product_attention(enc["q"], enc["k"], enc["v"], blocked)
    assert not attn.isnan().any() and torch.allclose(attn, torch.full_like(attn, 0.25))
    assert torch.allclose(out[0, 0, 0], enc["v"][0, 0].mean(0))
    assert math.isnan(float("-inf") - float("-inf"))


def test_masked_fill_returns_a_new_tensor_and_tilde_equals_eq_zero(enc):
    scores = enc["q"] @ enc["k"].transpose(-2, -1)
    filled = scores.masked_fill(~enc["mask"], FMIN)
    assert scores[0, 0, 0, 3] != FMIN and filled[0, 0, 0, 3] == FMIN
    assert torch.equal(~enc["mask"], enc["mask"] == 0)


def test_finite_fill_does_not_exclude_a_key_when_allowed_score_equals_fill():
    q = torch.full((1, 1, 1, 1), torch.finfo(torch.float16).min, dtype=torch.float16)
    k = torch.ones(1, 1, 2, 1, dtype=torch.float16)
    v = torch.tensor([[[[2.0], [8.0]]]], dtype=torch.float16)
    mask = torch.tensor([[[[True, False]]]])
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    assert torch.isfinite(q @ k.transpose(-2, -1)).all()
    assert weights.flatten().tolist() == [0.5, 0.5]
    assert out.item() == 5.0


def test_left_padding_fallback_can_leak_and_input_padding_does_not_mask_loss():
    from transformer import label_smoothed_loss
    model = common.tiny_model(0)
    src = common.tiny_batch()[0]
    a, b = torch.tensor([[0, 1, 6]]), torch.tensor([[0, 1, 5]])
    assert not make_tgt_mask(a)[0, 0, 0].any()
    with torch.no_grad():
        sm = make_pad_mask(src)
        memory = model.encode(src, sm)
        out_a = model.decode(a, memory, sm, make_tgt_mask(a))
        weights = model.decoder.layers[0].self_attn.attn.clone()
        out_b = model.decode(b, memory, sm, make_tgt_mask(b))
    assert torch.allclose(weights[0, :, 0], torch.full((2, 3), 1 / 3))
    assert (out_a - out_b)[0, 0].abs().max() > 0.1
    logits = model.generator(out_a).detach().requires_grad_()
    target = torch.tensor([[1, 6, 2]])
    label_smoothed_loss(logits, target).backward()
    assert bool((logits.grad.abs().sum(-1) > 0).all())


def test_softmax_overflow_and_stability():
    with pytest.raises(OverflowError):
        part2.softmax_naive([1000.0, 999.0, 998.0])
    a, b = part2.softmax_stable([1000.0, 999.0, 998.0]), part2.softmax_naive([2.0, 1.0, 0.0])
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12 and abs(sum(a) - 1) < 1e-12
    t = torch.tensor([1000.0, 999.0, 998.0])
    assert bool((t.exp() / t.exp().sum()).isnan().all())


def test_wrong_softmax_axis_normalises_columns(enc):
    s = (enc["q"] @ enc["k"].transpose(-2, -1) / math.sqrt(2)).masked_fill(~enc["mask"], FMIN)
    wrong = s.softmax(dim=-2)
    assert torch.allclose(wrong.sum(-2), torch.ones(1, 2, 4))
    assert not torch.allclose(wrong.sum(-1), torch.ones(1, 2, 4), atol=1e-3)


def test_dropout_on_weights(enc):
    assert torch.equal(torch.nn.Dropout(0.0)(enc["attn"]), enc["attn"])
    torch.manual_seed(0)
    drop = torch.nn.Dropout(0.5).train()
    d = drop(enc["attn"])
    kept = d != 0
    assert torch.allclose(d[kept], 2 * enc["attn"][kept])
    assert not torch.allclose(d.sum(-1), torch.ones(1, 2, 4))
    out, attn = scaled_dot_product_attention(enc["q"], enc["k"], enc["v"], enc["mask"], drop.eval())
    assert torch.equal(attn, enc["attn"])


def test_active_dropout_can_exceed_the_only_allowed_value():
    q = torch.ones(1, 1, 1, 1)
    k = torch.ones(1, 1, 2, 1)
    v = torch.tensor([[[[2.0], [8.0]]]])
    mask = torch.tensor([[[[True, False]]]])
    baseline, _ = scaled_dot_product_attention(q, k, v, mask)
    assert baseline.item() == 2.0
    outputs = []
    for seed in range(8):
        torch.manual_seed(seed)
        out, weights = scaled_dot_product_attention(q, k, v, mask, torch.nn.Dropout(0.5))
        assert weights.flatten().tolist() in ([0.0, 0.0], [2.0, 0.0])
        outputs.append(out.item())
    assert set(outputs) == {0.0, 4.0}


def test_the_real_error_messages(enc):
    q, k, v, mask = enc["q"], enc["k"], enc["v"], enc["mask"]
    with pytest.raises(RuntimeError, match="batch2"):
        q @ k
    with pytest.raises(RuntimeError, match="only supports boolean masks"):
        scaled_dot_product_attention(q, k, v, mask.long())
    with pytest.raises(RuntimeError, match="ambiguous"):
        bool(make_pad_mask(torch.tensor([[1, 6, 7]])) and make_causal_mask(3))
    _, w = scaled_dot_product_attention(q, k, v, ~mask)
    assert w[0, 0, 0].tolist() == [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(AttributeError, match="'tuple' object has no attribute 'shape'"):
        scaled_dot_product_attention(q, k, v).shape


# ------------------------------------------------------------------ the mask builders
def test_pad_mask():
    src = common.tiny_batch()[0]
    m = make_pad_mask(src)
    assert tuple(m.shape) == (1, 1, 1, 4) and m.dtype == torch.bool
    assert torch.equal(m, (src != 0).unsqueeze(1).unsqueeze(2))
    assert tuple((src != 0).unsqueeze(1).shape) == (1, 1, 4)
    assert make_pad_mask(torch.tensor([[3, 7, 7]]), pad_idx=7).tolist() == [[[[True, False, False]]]]


def test_broadcasting_of_the_pad_mask(enc):
    assert torch.broadcast_shapes((1, 2, 4, 4), (1, 1, 1, 4)) == (1, 2, 4, 4)
    e = enc["mask"].expand(1, 2, 4, 4)
    assert all(e[0, h, i].tolist() == [True, True, True, False] for h in range(2) for i in range(4))
    with pytest.raises(RuntimeError, match="non-singleton dimension 2"):
        torch.zeros(3, 2, 4, 4).masked_fill(torch.ones(3, 4, dtype=torch.bool), -1.0)
    assert tuple(torch.zeros(4, 2, 4, 4).masked_fill(torch.ones(4, 4, dtype=torch.bool), -1.0).shape) == (4, 2, 4, 4)


def test_causal_mask():
    m = make_causal_mask(3)
    assert tuple(m.shape) == (1, 1, 3, 3) and m.dtype == torch.bool
    assert all(bool(m[0, 0, i, j]) == (j <= i) for i in range(3) for j in range(3))
    assert int(make_causal_mask(4).sum()) == 10


def test_tgt_mask():
    tgt = common.tiny_batch()[1]
    assert tuple(make_tgt_mask(tgt).shape) == (1, 1, 3, 3)
    assert torch.equal(make_tgt_mask(tgt), make_causal_mask(3))
    padded = torch.tensor([[1, 6, 7], [1, 6, 0]])
    m = make_tgt_mask(padded)
    assert tuple(m.shape) == (2, 1, 3, 3)
    assert not m[1, 0, :, 2].any() and torch.equal(m[1, 0, :, :2], make_causal_mask(3)[0, 0, :, :2])
    assert make_tgt_mask(torch.tensor([[1, 0, 0]]))[0, 0].tolist() == [[True, False, False]] * 3
    dec = part2.capture()[0][1]
    assert bool((dec["attn"][0, :, 0, 0] == 1).all()) and bool((dec["attn"].triu(1) == 0).all())


# ------------------------------------------------------------------ the future experiment
def test_mask_hides_the_future_bit_for_bit():
    masked = part2.future_experiment(masked=True)
    assert masked[0] == 0.0 and masked[1] == 0.0 and masked[2] > 0.1
    opened = part2.future_experiment(masked=False)
    assert opened[0] > 1e-3 and opened[1] > 1e-3


def test_full_experiment_summary():
    s = part2.experiment_summary(part2.experiment_rows())
    assert s["masked"] == dict(interventions=60, min=0.0, max=0.0, exactly_zero=60)
    assert s["unmasked"]["interventions"] == 60 and s["unmasked"]["exactly_zero"] == 0
    assert s["unmasked"]["min"] > 1e-3


# ------------------------------------------------------------------ files and folders
def test_importing_writes_nothing(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4")
    before = sorted(p.name for p in HERE.iterdir())
    subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import part2"],
                   cwd=tmp_path, env=env, check=True)
    assert list(tmp_path.iterdir()) == []
    assert sorted(p.name for p in HERE.iterdir()) == before


def test_experiment_refuses_runs_and_check_can_fail(tmp_path, capsys, monkeypatch):
    with pytest.raises(SystemExit):
        part2.cmd_experiment(common.ROOT / "runs" / "transformer_lbl_20261208" / "part2" / "x", [0])
    assert not (common.ROOT / "runs" / "transformer_lbl_20261208" / "part2" / "x").exists()
    # Test the allowed writes in an isolated root even if pytest's base temp is under runs/.
    # The production-root refusal above remains real; the reference-copy check stays unchanged.
    monkeypatch.setattr(part2, "ROOT", tmp_path)
    d = tmp_path / "mine"
    assert part2.check_dir(d)                                   # nothing there yet
    assert part2.cmd_experiment(d, [0, 1, 2, 3, 4]) == 0
    capsys.readouterr()
    assert json.loads((d / "results.json").read_text())["summary"]["masked"]["max"] == 0.0
    problems = part2.check_dir(d)
    assert any("my_attention.py" in p for p in problems) and any("log.md" in p for p in problems)
    (d / "log.md").write_text("Prediction score: hit / near / miss\n")
    assert any("log.md" in p for p in part2.check_dir(d))       # the blank template is refused
    (d / "log.md").write_text("Prediction score: near\n")
    (d / "my_attention.py").write_text("def my_attention(q, k, v, mask):\n    return v, mask\n")
    assert any("my_attention" in p for p in part2.check_dir(d))  # a wrong function is refused
    (d / "my_attention.py").write_text(
        "import sys\nsys.path.insert(0, %r)\nfrom part2 import attention_loops as my_attention\n" % str(HERE))
    assert part2.check_dir(d) == []
    ref = part2.REFERENCE / "results.json"
    if ref.is_file():
        (d / "results.json").write_bytes(ref.read_bytes())
        assert any("byte copy" in p for p in part2.check_dir(d))
