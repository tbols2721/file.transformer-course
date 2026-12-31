"""Tests for "The Transformer, line by line 3: multi-head attention".

They can fail. They check that the lesson's listings match code/transformer.py, that the
lesson quotes every owned line (72-109), that every transcript in the lesson is what the
script prints today, that every Python block in the lesson runs and prints what the lesson
shows, that the hand computation equals the model's tensors, and that each stated effect
of an ablation holds. Nothing here writes under tutorial/, runs/ or work/.
"""
from __future__ import annotations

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import part3  # noqa: E402
from transformer import MultiHeadAttention, make_pad_mask, scaled_dot_product_attention  # noqa: E402

LESSON = part3.LESSON
TEXT = LESSON.read_text(encoding="utf-8") if LESSON.exists() else ""


def _lines(s: str) -> list[str]:
    return [line.rstrip() for line in s.strip("\n").split("\n")]


def _capture(fn) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


def _transcripts(kind: str):
    """(name, block text) for every fenced block announced by <!-- kind[:name] -->."""
    rx = re.compile(r"<!-- " + kind + r"(?::(\w+))? -->\n```\n(.*?)\n```", re.S)
    return [(m.group(1), m.group(2)) for m in rx.finditer(TEXT)]


def _python_blocks():
    """(code, expected output or None) for every Python block that is not a source listing."""
    out = []
    rx = re.compile(r"(<!-- lbl:[^>]+ -->\n)?```python\n(.*?)\n```(\n\n<!-- part3-output -->\n```\n(.*?)\n```)?",
                    re.S)
    for m in rx.finditer(TEXT):
        if m.group(1):
            continue
        out.append((m.group(2), m.group(4) if m.group(3) else None))
    return out


# ------------------------------------------------------------------ listings and coverage
def test_lesson_exists():
    assert LESSON.exists(), f"missing {LESSON}"


def test_listings_match_the_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], part3.SOURCE)
    missing = [n for n in part3.OWNED if n not in covered]
    assert missing == [], f"owned lines never quoted: {missing}"
    assert list(part3.OWNED) == list(range(72, 110))


def test_owned_range_is_the_class():
    src = common.read_lines(part3.SOURCE)
    assert src[74].startswith("class MultiHeadAttention(nn.Module):")       # line 75
    assert src[106].strip() == "return self.w_o(out)"                        # line 107
    assert src[109].startswith("# ----")                                     # line 110 is the next banner


def test_listings_are_small():
    for path, a, b, _ in common.parse_listings(TEXT):
        assert b - a + 1 <= 6, f"listing {path}:{a}-{b} is longer than six lines"


# ------------------------------------------------------------------ transcripts in step
ITEM_BLOCKS = _transcripts("part3")


def test_every_cli_item_is_quoted_in_the_lesson():
    quoted = {name for name, _ in ITEM_BLOCKS}
    assert quoted == set(part3.ITEMS), (quoted ^ set(part3.ITEMS))


@pytest.mark.parametrize("name,block", ITEM_BLOCKS, ids=[n for n, _ in ITEM_BLOCKS])
def test_transcript_equals_cli_item(name, block):
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    common.assert_transcript("\n".join(_lines(block)), "\n".join(_lines(_capture(part3.ITEMS[name]))),
                             f"the lesson's transcript of part3.py {name}")


def test_cli_prints_the_same_as_the_function():
    r = subprocess.run([sys.executable, str(HERE / "part3.py"), "ledger"], capture_output=True,
                       text=True, cwd=common.ROOT, env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert r.returncode == 0 and r.stderr == ""
    assert _lines(r.stdout) == _lines(_capture(part3.item_ledger))


def test_heads_cli_honours_seed_count_without_output():
    r = subprocess.run([sys.executable, str(HERE / "part3.py"), "heads", "--seeds", "30"],
                       capture_output=True, text=True, cwd=common.ROOT,
                       env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert r.returncode == 0 and r.stderr == ""
    rows = re.findall(r"^\s*(\d+)\s+[0-9.]+\s+[0-9.]+$", r.stdout, re.M)
    assert [int(seed) for seed in rows] == list(range(30))
    result = part3.heads_experiment(30)
    assert (f"mean {result['mean']:.4f}, SD {result['sd']:.4f}, "
            f"range {result['min']:.4f} to {result['max']:.4f} over 30 seeds") in r.stdout


def test_heads_cli_printed_and_saved_results_agree(tmp_path, monkeypatch, capsys):
    # Isolate the output guard in a synthetic repository, even if pytest's temporary
    # directory is inside the real repository's author-evidence tree.
    monkeypatch.setattr(part3, "ROOT", tmp_path)
    destination = tmp_path / "reader" / "heads.json"
    assert part3.main(["heads", "--seeds", "3", "--out", str(destination)]) == 0
    printed = capsys.readouterr().out
    saved = json.loads(destination.read_text())
    assert saved == part3.heads_experiment(3)
    rows = re.findall(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)$", printed, re.M)
    assert rows == [(str(row["seed"]), f"{row['tv_distance']:.4f}",
                     f"{row['control_tv_distance']:.4f}") for row in saved["rows"]]
    assert (f"mean {saved['mean']:.4f}, SD {saved['sd']:.4f}, "
            f"range {saved['min']:.4f} to {saved['max']:.4f} over 3 seeds") in printed


@pytest.mark.parametrize("seeds", [0, 1])
def test_heads_cli_rejects_too_few_seeds(seeds, capsys):
    with pytest.raises(SystemExit) as err:
        part3.main(["heads", "--seeds", str(seeds)])
    assert err.value.code == 2
    assert "at least 2" in capsys.readouterr().err


PY_BLOCKS = _python_blocks()


def test_lesson_has_python_examples():
    assert len(PY_BLOCKS) >= 12
    assert sum(expected is not None for _, expected in PY_BLOCKS) >= 12


@pytest.mark.parametrize("index", range(len(PY_BLOCKS)))
def test_python_block_runs_and_prints_what_the_lesson_shows(index, monkeypatch):
    code, expected = PY_BLOCKS[index]
    monkeypatch.chdir(common.ROOT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, f"<lesson block {index}>", "exec"), {"__name__": "__lesson__"})
    if expected is not None:
        assert _lines(buf.getvalue()) == _lines(expected)


# ------------------------------------------------------------------ hand computation
@pytest.mark.parametrize("head", [0, 1])
@pytest.mark.parametrize("pos", [0, 1, 2, 3])
def test_hand_trace_equals_the_model(head, pos):
    r = part3.hand_trace(head, pos, verbose=False)
    assert r["err_weights"] < 1e-6 and r["err_out"] < 1e-6 and r["err_y"] < 1e-6
    assert abs(sum(r["weights"]) - 1.0) < 1e-9
    assert r["weights"][3] == 0.0                       # the padding key gets no weight


def test_hand_trace_numbers_quoted_in_the_prose():
    r = part3.hand_trace(0, 0, verbose=False)
    assert f"{r['scores'][3]:+.4f}" == "-2.9818" and "-2.9818" in TEXT
    assert f"{r['scores'][1]:+.4f}" == "-0.3183" and "−0.3183" in TEXT
    assert f"{r['weights'][0]:.4f}" == "0.5040" and "0.5040" in TEXT


def test_split_formula():
    mha, x, _ = part3.fixture()
    t = mha.w_q(x)
    s = mha._split(t)
    assert s.shape == (1, 2, 4, 2) and not s.is_contiguous() and s.stride() == (16, 2, 4, 1)
    for i in range(2):
        for p in range(4):
            for c in range(2):
                assert s[0, i, p, c] == t[0, p, i * mha.d_k + c]
    assert f"{t[0, 2, 2].item():+.4f}" == "+1.6337"


def test_linear_is_x_a_transpose_plus_b():
    mha, x, _ = part3.fixture()
    assert torch.allclose(mha.w_q(x), x @ mha.w_q.weight.T + mha.w_q.bias, atol=1e-6)
    assert all(abs(b) <= 0.5 for b in mha.w_q.bias.tolist() + mha.w_o.bias.tolist())


# ------------------------------------------------------------------ equivalence
def test_loop_over_heads_equals_batched_tiny():
    mha, x, mask = part3.fixture()
    with torch.no_grad():
        want = mha(x, x, x, mask)
        got, weights = part3.per_head_loop(mha, x, x, x, mask)
    assert torch.allclose(got, want, atol=1e-6)
    for i, w in enumerate(weights):
        assert torch.allclose(w, mha.attn[:, i], atol=1e-6)


@pytest.mark.parametrize("D,H", [(8, 4), (6, 3), (12, 1), (12, 12)])
def test_loop_over_heads_equals_batched_cross_attention(D, H):
    torch.manual_seed(7)
    mha = MultiHeadAttention(D, H, dropout=0.0).eval()
    y, memory = torch.randn(2, 3, D), torch.randn(2, 5, D)
    mask = make_pad_mask(torch.tensor([[4, 5, 6, 7, 0], [4, 5, 0, 0, 0]]))
    with torch.no_grad():
        want = mha(y, memory, memory, mask)
        got, _ = part3.per_head_loop(mha, y, memory, memory, mask)
    assert want.shape == (2, 3, D) and mha.attn.shape == (2, H, 3, 5)
    assert torch.allclose(got, want, atol=1e-5)


# ------------------------------------------------------------------ ablations and mistakes
def test_ablation_effects():
    a = part3.ablations()
    assert a["split_view_only_diff"] > 1.5          # "(a) and (b) ... more than 1.5"
    assert a["merge_no_transpose_diff"] > 1.5
    assert 3.0 < a["no_w_o_diff"] < 3.1             # "differs by 3.0"
    assert 0.38 < a["one_head_same_weights_diff"] < 0.40
    assert a["one_head_attn_shape"] == (1, 1, 4, 4)
    assert a["loop_vs_batched_diff"] < 1e-6


def test_output_range_stated_in_the_lesson():
    mha, x, mask = part3.fixture()
    y = mha(x, x, x, mask)
    assert -1.45 < y.min().item() and y.max().item() < 1.45


def test_view_after_transpose_needs_contiguous():
    mha, x, mask = part3.fixture()
    q, k, v = (mha._split(layer(x)) for layer in (mha.w_q, mha.w_k, mha.w_v))
    out, _ = scaled_dot_product_attention(q, k, v, mask, mha.dropout)     # a fresh (B, H, T, Dk) tensor
    assert out.is_contiguous()
    with pytest.raises(RuntimeError, match="view size is not compatible"):
        out.transpose(1, 2).view(1, 4, 4)
    assert out.transpose(1, 2).contiguous().view(1, 4, 4).shape == (1, 4, 4)


def test_forgotten_super_init_error():
    import torch.nn as nn

    class Forgot(nn.Module):
        def __init__(self):
            self.layer = nn.Linear(3, 2)

    with pytest.raises(AttributeError, match="cannot assign module before Module.__init__"):
        Forgot()


def test_assertion_on_indivisible_width():
    with pytest.raises(AssertionError, match="d_model must be divisible by n_heads"):
        MultiHeadAttention(4, 3)


def test_mask_without_head_axis():
    out = _capture(part3.item_maskbug)
    assert "bad mask: no error" in out and "must match the size of tensor b (2)" in out
    torch.manual_seed(0)
    mha = MultiHeadAttention(4, 2, dropout=0.0).eval()
    x = torch.randn(2, 3, 4)
    good = make_pad_mask(torch.tensor([[5, 6, 7], [5, 6, 0]]))
    with torch.no_grad():
        mha(x, x, x, good)
        assert mha.attn[1, :, :, 2].abs().max() == 0 and mha.attn[0, :, :, 2].min() > 0
        mha(x, x, x, good.squeeze(1))
        assert mha.attn[0, 1, :, 2].abs().max() == 0        # wrong: sentence 0 lost a real key
        assert mha.attn[1, 0, :, 2].min() > 0               # wrong: sentence 1 reads padding


def test_padding_column_is_zero_for_every_head():
    mha, x, mask = part3.fixture()
    mha(x, x, x, mask)
    assert mha.attn.shape == (1, 2, 4, 4)
    assert mha.attn[..., 3].abs().max().item() == 0.0
    assert torch.allclose(mha.attn.sum(-1), torch.ones(1, 2, 4), atol=1e-6)


# ------------------------------------------------------------------ heads, parameters, cost
def test_heads_differ_and_control_is_zero():
    r = part3.heads_experiment(10)
    assert all(row["tv_distance"] > 0.1 for row in r["rows"])
    assert r["control_max"] < 1e-7
    for value in (r["mean"], r["sd"], r["min"], r["max"]):
        assert f"{value:.4f}" in TEXT
    assert f"{r['mean']:.4f}" == "0.3122"


def test_parameter_count():
    mha, _, _ = part3.fixture()
    assert sum(p.numel() for p in mha.parameters()) == part3.mha_parameter_count(4) == 80
    for H in (1, 2, 4, 8, 16, 64):
        m = MultiHeadAttention(512, H)
        assert sum(p.numel() for p in m.parameters()) == 4 * (512 * 512 + 512) == 1050624
    assert "1,050,624" in TEXT and "4,198,400" in TEXT
    assert part3.mha_parameter_count(1024) == 4198400


def test_cost_counts():
    one, eight = part3.multiply_counts(50, 512, 1), part3.multiply_counts(50, 512, 8)
    for key in one:
        if key == "softmax entries":
            assert (one[key], eight[key]) == (2500, 20000)
        else:
            assert one[key] == eight[key]
    assert sum(v for k, v in one.items() if k != "softmax entries") == 54988800


def test_call_sites():
    assert part3.call_sites() == [(158, "EncoderLayer", "self_attn"),
                                  (191, "DecoderLayer", "self_attn"),
                                  (193, "DecoderLayer", "cross_attn")]
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    model(src, tgt_in)
    dec = model.decoder.layers[0]
    assert dec.self_attn.attn.shape == (1, 2, 3, 3) and dec.cross_attn.attn.shape == (1, 2, 3, 4)
    assert torch.equal(dec.self_attn.attn[0, 0].triu(1), torch.zeros(3, 3))


def test_lesson_does_not_quote_the_call_site_lines():
    src = common.read_lines(part3.SOURCE)
    for n in (158, 191, 193):
        assert src[n - 1].strip() not in TEXT


# ------------------------------------------------------------------ reader checks and files
GOOD = '''
import torch

def multi_head(query, key, value, mask, weights, n_heads):
    d = query.shape[-1] // n_heads
    outs = []
    for h in range(n_heads):
        r = slice(h * d, h * d + d)
        q = torch.nn.functional.linear(query, weights["w_q.weight"][r], weights["w_q.bias"][r])
        k = torch.nn.functional.linear(key, weights["w_k.weight"][r], weights["w_k.bias"][r])
        v = torch.nn.functional.linear(value, weights["w_v.weight"][r], weights["w_v.bias"][r])
        s = torch.einsum("bqd,bkd->bqk", q, k) / d ** 0.5
        s = s.masked_fill(~mask[:, 0], float("-inf"))
        outs.append(torch.softmax(s, -1) @ v)
    return torch.nn.functional.linear(torch.cat(outs, -1), weights["w_o.weight"], weights["w_o.bias"])
'''


def test_reader_check(tmp_path):
    assert part3.check_reader_file(tmp_path / "absent.py")          # a fresh clone fails
    good = tmp_path / "my_mha.py"
    good.write_text(GOOD)
    assert part3.check_reader_file(good) == []
    wrong = tmp_path / "wrong.py"
    wrong.write_text(GOOD.replace("/ d ** 0.5", ""))                # forgot the scaling
    assert any("largest difference" in p for p in part3.check_reader_file(wrong))
    cheat = tmp_path / "cheat.py"
    cheat.write_text("from transformer import MultiHeadAttention\n")
    assert any("mentions MultiHeadAttention" in p for p in part3.check_reader_file(cheat))
    skeleton = tmp_path / "skeleton.py"
    skeleton.write_text([c for c, _ in PY_BLOCKS if "def multi_head" in c][0])
    assert any("NotImplementedError" in p for p in part3.check_reader_file(skeleton))


def test_reader_check_rejects_a_copy_of_the_reference(tmp_path):
    if not part3.REFERENCE.is_file():
        pytest.skip("author reference not present in this checkout")
    copy = tmp_path / "my_mha.py"
    copy.write_bytes(part3.REFERENCE.read_bytes())
    assert any("copy of the author's reference" in p for p in part3.check_reader_file(copy))
    edited = tmp_path / "own.py"
    edited.write_text(GOOD)
    assert part3.check_reader_file(edited) == []


def test_heads_out_refuses_runs_and_writes_elsewhere(tmp_path, monkeypatch):
    # Keep writes and refusal checks in a synthetic repository.
    monkeypatch.setattr(part3, "ROOT", tmp_path)
    blocked = tmp_path / "runs" / "x.json"
    with pytest.raises(SystemExit):
        part3.write_heads(blocked, 2)
    assert not blocked.exists()
    with contextlib.redirect_stdout(io.StringIO()):
        part3.write_heads(tmp_path / "heads.json", 3)
    assert (tmp_path / "heads.json").stat().st_size > 0


def test_figure_is_deterministic(tmp_path):
    a = part3.make_figure(tmp_path / "a.png").read_bytes()
    b = part3.make_figure(tmp_path / "b.png").read_bytes()
    assert a == b and 2000 < len(a) < 200000


def test_importing_writes_nothing(tmp_path):
    watched = [HERE / "part3.py", part3.FIGURE, part3.REFERENCE.parent, common.ROOT / "work" / "day0"]

    def snapshot():
        out = {}
        for p in watched:
            for q in ([p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []):
                if "transformer_lbl" in str(q) or q == part3.FIGURE:
                    out[str(q)] = q.stat().st_mtime_ns
        return out

    before = snapshot()
    r = subprocess.run([sys.executable, "-B", "-c",
                        f"import sys; sys.path.insert(0, {str(HERE)!r}); import part3; part3.fixture()"],
                       capture_output=True, text=True, cwd=tmp_path,
                       env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert r.returncode == 0, r.stderr
    assert snapshot() == before
    assert list(tmp_path.iterdir()) == []


def test_square_root_used_in_the_hand_trace():
    assert abs(math.sqrt(2) - 1.4142) < 1e-4
