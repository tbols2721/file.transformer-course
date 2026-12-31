"""Tests for part 5 of "The Transformer, line by line" (decoder and full model).

They can fail: the lesson's listings must equal code/transformer.py, every owned line must
be quoted, every quoted transcript must equal what part5.py prints today, every hand
computation must equal the model's tensors, and every ablation's stated effect is asserted.

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_part5.py -q -p no:cacheprovider
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import part5  # noqa: E402
import transformer as tr  # noqa: E402

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_5_decoder_and_full_model.md"
OWNED = set(range(176, 211)) | set(range(265, 315))
TEXT = LESSON.read_text(encoding="utf-8")

TRANSCRIPT = re.compile(r"<!-- tlbl5:([\w-]+) -->\n```text\n(.*?)\n```", re.S)
PY_BLOCK = re.compile(r"<!-- tlbl5:py -->\n```python\n(.*?)\n```\n\n<!-- tlbl5:pyout -->\n```text\n(.*?)\n```", re.S)


@pytest.fixture(scope="module")
def steps():
    model, src, tgt_in, tgt_out = part5.setup()
    return model, src, tgt_in, tgt_out, part5.unfolded(model, src, tgt_in)


# ------------------------------------------------------------------ listings and coverage
def test_listings_match_the_source_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], "code/transformer.py")
    assert sorted(OWNED - covered) == []


def test_listings_are_small_and_stay_inside_the_owned_lines():
    listings = common.parse_listings(TEXT)
    assert len(listings) >= 30
    for path, a, b, block in listings:
        assert path == "code/transformer.py" and block is not None
        assert b - a + 1 <= 6, f"listing {a}-{b} is longer than six lines"
        assert set(range(a, b + 1)) <= OWNED, f"listing {a}-{b} quotes lines another lesson owns"


# ------------------------------------------------------------------ transcripts in step
QUOTED = [(m[1], m[2]) for m in TRANSCRIPT.finditer(TEXT) if m[1] not in ("py", "pyout")]


def test_every_item_is_quoted_and_every_quote_names_an_item():
    assert {name for name, _ in QUOTED} == set(part5.ITEMS)


@pytest.mark.parametrize("name,quoted", QUOTED, ids=[n for n, _ in QUOTED])
def test_transcript_in_step(name, quoted):
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    common.assert_transcript(quoted, part5.run(name), f"the lesson's transcript of part5.py {name}")


def test_cli_prints_the_same_text_and_lists_every_item():
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    exe = [sys.executable, str(HERE / "part5.py")]
    listed = subprocess.run(exe + ["--list"], capture_output=True, text=True, env=env, check=True).stdout.split()
    assert listed == list(part5.ITEMS)
    out = subprocess.run(exe + ["cross-row-by-hand"], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.rstrip("\n") == dict(QUOTED)["cross-row-by-hand"]
    assert out.stderr == ""
    assert subprocess.run(exe + ["no-such-item"], capture_output=True, text=True, env=env).returncode == 2


PY_BLOCKS = PY_BLOCK.findall(TEXT)


def test_the_lesson_has_python_blocks_and_none_is_unpaired():
    assert len(PY_BLOCKS) >= 6
    assert TEXT.count("<!-- tlbl5:py -->") == TEXT.count("<!-- tlbl5:pyout -->") == len(PY_BLOCKS)


@pytest.mark.parametrize("code,expected", PY_BLOCKS, ids=[f"py{i}" for i in range(len(PY_BLOCKS))])
def test_python_block_runs_as_written(code, expected):
    r = subprocess.run([sys.executable, "-W", "error", "-c", code], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip() == expected


# ------------------------------------------------------------------ the decoder layer
def test_unfolded_forward_equals_the_model_exactly(steps):
    model, src, tgt_in, _, s = steps
    with torch.no_grad():
        assert torch.equal(model(src, tgt_in), s["logits"])
        assert torch.equal(model.encode(src, s["src_mask"]), s["memory"])
        assert torch.equal(model.decode(tgt_in, s["memory"], s["src_mask"], s["tgt_mask"]), s["dec_out"])
        layer = model.decoder.layers[0]
        assert torch.equal(layer(s["tgt_pos"], s["memory"], s["src_mask"], s["tgt_mask"]), s["dec0_after_sub3"])


def test_shape_ledger(steps):
    *_, s = steps
    B, S, T, D, H, V = 1, 4, 3, 4, 2, 8
    assert s["src_mask"].shape == (B, 1, 1, S) and s["tgt_mask"].shape == (B, 1, T, T)
    assert s["memory"].shape == (B, S, D)
    for key in ("tgt_pos", "dec0_self_attn", "dec0_after_sub1", "dec0_cross_attn", "dec0_after_sub2",
                "dec0_ffn", "dec0_after_sub3", "dec_out"):
        assert s[key].shape == (B, T, D), key
    assert s["dec0_self_weights"].shape == (B, H, T, T)
    assert s["dec0_cross_weights"].shape == (B, H, T, S)
    assert s["logits"].shape == (B, T, V)
    assert len(part5.LEDGER) == 21


def test_self_attention_never_looks_ahead_and_rows_sum_to_one(steps):
    *_, s = steps
    w = s["dec0_self_weights"][0]
    upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    assert bool((w[:, upper] == 0).all())
    assert torch.allclose(w.sum(-1), torch.ones(2, 3), atol=1e-6)
    assert bool((w[:, 0, 0] == 1).all())


def test_padded_source_column_gets_exactly_zero_weight(steps):
    *_, s = steps
    w = s["dec0_cross_weights"][0]
    assert bool((w[:, :, 3] == 0).all())
    assert bool((w[:, :, :3] > 0).all())
    assert torch.allclose(w.sum(-1), torch.ones(2, 3), atol=1e-6)


def test_cross_attention_row_by_hand(steps):
    model, *_, s = steps
    _, hand, model_row = part5.cross_row_by_hand(model, s, head=0, t=1)
    assert hand[3] == 0.0
    assert max(abs(h - float(m)) for h, m in zip(hand, model_row)) < 1e-3
    assert abs(sum(hand) - 1.0) < 1e-12


def test_teacher_forcing_table():
    _, _, tgt_in, tgt_out = part5.setup()
    whole = torch.tensor([[1, 6, 7, 2]])
    assert torch.equal(whole[:, :-1], tgt_in) and torch.equal(whole[:, 1:], tgt_out)
    mask = tr.make_tgt_mask(tgt_in, 0)[0, 0]
    assert mask.tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_ablation_causal_mask(steps):
    model, src, tgt_in, _, s = steps
    changed = tgt_in.clone()
    changed[0, 2] = 5
    d = (part5.unfolded(model, src, changed)["logits"] - s["logits"]).abs().amax(-1)[0]
    assert d[0] == 0 and d[1] == 0 and d[2] > 1e-3          # as written: the past cannot see the future
    free = tr.make_pad_mask(tgt_in, 0).expand(-1, -1, 3, -1)
    a = part5.unfolded(model, src, tgt_in, tgt_mask=free)["logits"]
    b = part5.unfolded(model, src, changed, tgt_mask=free)["logits"]
    d = (a - b).abs().amax(-1)[0]
    assert d[0] > 1e-3 and d[1] > 1e-3                        # mask removed: it leaks


def test_ablation_source_mask(steps):
    model, src, tgt_in, _, s = steps
    torch.manual_seed(1)
    poisoned = s["memory"].clone()
    poisoned[0, 3] = torch.randn(4) * 5
    assert torch.equal(part5.unfolded(model, src, tgt_in, memory_override=poisoned)["logits"], s["logits"])
    all_true = torch.ones_like(s["src_mask"])
    a = part5.unfolded(model, src, tgt_in, cross_mask=all_true)
    b = part5.unfolded(model, src, tgt_in, cross_mask=all_true, memory_override=poisoned)
    assert float(a["dec0_cross_weights"][0, :, :, 3].min()) > 1e-3
    assert float((a["logits"] - b["logits"]).abs().max()) > 1e-3


def test_ablation_without_cross_attention_the_source_is_invisible(steps):
    model, src, tgt_in, _, s = steps
    other = torch.tensor([[7, 6, 3, 4]])
    assert float((part5.unfolded(model, other, tgt_in)["logits"] - s["logits"]).abs().max()) > 1e-3
    a = part5.unfolded(model, src, tgt_in, skip_cross=True)["logits"]
    b = part5.unfolded(model, other, tgt_in, skip_cross=True)["logits"]
    assert torch.equal(a, b)


def test_wrong_mask_and_swapped_arguments_raise(steps):
    model, *_, s = steps
    layer = model.decoder.layers[0]
    with pytest.raises(RuntimeError, match="must match the size"), torch.no_grad():
        layer.cross_attn(s["dec0_after_sub1"], s["memory"], s["memory"], s["tgt_mask"])
    with pytest.raises(RuntimeError, match="must match the size"), torch.no_grad():
        layer(s["memory"], s["tgt_pos"], s["src_mask"], s["tgt_mask"])


# ------------------------------------------------------------------ the stack
def test_decoder_stack_variants():
    model, *_ = part5.setup()
    assert isinstance(model.decoder.layers, torch.nn.ModuleList) and len(model.decoder.layers) == 1
    assert isinstance(model.decoder.norm, torch.nn.Identity)
    assert part5.numel(model.decoder) == 260 and part5.numel(model.decoder.layers[0]) == 260
    two = tr.Decoder(dataclasses.replace(common.tiny_config(), n_layers=2))
    assert part5.numel(two) == 520 and two.layers[0] is not two.layers[1]
    assert not torch.equal(two.layers[0].self_attn.w_q.weight, two.layers[1].self_attn.w_q.weight)
    pre = tr.Decoder(dataclasses.replace(common.tiny_config(), pre_norm=True))
    assert isinstance(pre.norm, torch.nn.LayerNorm) and part5.numel(pre) == 268


# ------------------------------------------------------------------ the full model
def test_parameter_count_reconciles():
    model, *_ = part5.setup()
    rows = part5.parameter_table(model)
    assert sum(n for _, _, n in rows) == tr.count_parameters(model) == 464
    assert part5.numel(model.encoder) == 172 and part5.numel(model.decoder) == 260
    assert tr.count_parameters(part5.untied_twin()) == 528


def test_generator_is_a_bias_free_linear_layer(steps):
    model, *_, s = steps
    g = model.generator
    assert g.bias is None and g.weight.shape == (8, 4)
    assert torch.equal((s["dec_out"] @ g.weight.T).detach(), s["logits"])


def test_tying_is_object_identity():
    model, *_ = part5.setup()
    e = model.src_embed.lut.weight
    assert model.tgt_embed.lut.weight is e and model.generator.weight is e
    names = [n for n, _ in model.named_parameters()]
    assert "src_embed.lut.weight" in names
    assert "tgt_embed.lut.weight" not in names and "generator.weight" not in names
    u = part5.untied_twin()
    assert len({id(u.src_embed.lut.weight), id(u.tgt_embed.lut.weight), id(u.generator.weight)}) == 3


def test_tied_gradient_is_the_sum_of_the_three_roles_and_a_step_moves_all_names():
    model, loss, u, loss_u = part5.tied_gradients()
    assert float(loss.detach()) == pytest.approx(float(loss_u.detach()), abs=1e-6)
    g = model.src_embed.lut.weight.grad
    assert model.generator.weight.grad is g
    gs, gt, gg = u.src_embed.lut.weight.grad, u.tgt_embed.lut.weight.grad, u.generator.weight.grad
    assert torch.allclose(g, gs + gt + gg, atol=1e-6)
    nonzero = lambda t: [i for i in range(8) if bool((t[i] != 0).any())]   # noqa: E731
    assert nonzero(gs) == [3, 4, 5] and nonzero(gt) == [1, 6, 7] and nonzero(gg) == list(range(8))
    before = model.src_embed.lut.weight.detach().clone()
    with torch.no_grad():
        model.generator.weight -= 0.1 * model.generator.weight.grad
    assert not torch.equal(before, model.src_embed.lut.weight)
    assert torch.equal(model.tgt_embed.lut.weight, model.generator.weight)


def test_logit_by_hand(steps):
    model, *_, s = steps
    _, hand = part5.logit_by_hand(model, s, t=0, v=6)
    assert hand == pytest.approx(float(s["logits"][0, 0, 6]), abs=1e-3)
    e = model.src_embed.lut.weight.detach()
    assert float(s["dec_out"][0, 0] @ e[6]) == pytest.approx(float(s["logits"][0, 0, 6]), abs=1e-6)


def test_tying_mistakes():
    with pytest.raises(AssertionError, match="tying needs a shared vocab"):
        tr.Transformer(dataclasses.replace(common.tiny_config(), tgt_vocab=10))
    model, *_ = part5.setup()
    with pytest.raises(TypeError, match="cannot assign"):
        model.generator.weight = torch.zeros(8, 4)
    model.generator.weight = torch.nn.Parameter(model.src_embed.lut.weight.clone())
    assert tr.count_parameters(model) == 496


# ------------------------------------------------------------------ initialisation
def test_named_parameters_before_tying():
    u = part5.untied_twin()
    params = list(u.named_parameters())
    assert len(params) == 45
    assert sum(1 for _, p in params if p.dim() > 1) == 19
    assert [n for n, p in params if p.dim() > 1 and "lut" in n] == ["src_embed.lut.weight", "tgt_embed.lut.weight"]


def test_xavier_bound_holds_for_every_matrix():
    rows = part5.xavier_rows(part5.untied_twin())
    assert len(rows) == 17
    for name, fan_out, fan_in, bound, largest in rows:
        assert bound == pytest.approx(math.sqrt(6 / (fan_in + fan_out)))
        assert largest <= bound, name
    assert {round(r[3], 4) for r in rows} == {0.866, 0.7071}


def test_xavier_derivation_numerically():
    r = part5.xavier_statistics()
    assert r["uniform_var"] == pytest.approx(0.25 / 3, rel=0.01)
    assert r["sq_var"] == pytest.approx(2 / 1024, rel=0.02) and r["sq_max"] <= r["sq_bound"]
    assert r["sq_forward"] == pytest.approx(1.0, rel=0.03) and r["sq_backward"] == pytest.approx(1.0, rel=0.03)
    assert r["rect_forward"] == pytest.approx(0.4, rel=0.03) and r["rect_backward"] == pytest.approx(1.6, rel=0.03)


def test_xavier_refuses_a_vector():
    model, *_ = part5.setup()
    with pytest.raises(ValueError, match="fewer than 2 dimensions"):
        torch.nn.init.xavier_uniform_(model.decoder.layers[0].ffn.w_1.bias)


def test_initialisation_runs_before_tying():
    model, *_ = part5.setup()
    u = part5.untied_twin()
    assert torch.equal(model.src_embed.lut.weight, u.src_embed.lut.weight)      # the survivor
    assert not torch.equal(u.tgt_embed.lut.weight, u.src_embed.lut.weight)      # a discarded draw
    assert float(u.generator.weight.detach().abs().max()) <= math.sqrt(6 / 12)           # the twin's generator is Xavier
    assert float(model.generator.weight.detach().abs().max()) > math.sqrt(6 / 12)        # the tied one is not
    um, mm = dict(u.named_parameters()), dict(model.named_parameters())
    assert all(torch.equal(mm[n], um[n]) for n in mm)
    assert not bool((model.src_embed.lut.weight[0] == 0).all())                 # the pad row is overwritten


# ------------------------------------------------------------------ the output
def test_softmax_by_hand_and_what_forward_leaves_out(steps):
    model, src, tgt_in, tgt_out, s = steps
    _, probs = part5.softmax_by_hand(s["logits"], t=0)
    assert max(abs(a - float(b)) for a, b in zip(probs, s["logits"][0, 0].softmax(-1))) < 1e-4
    assert max(range(8), key=lambda v: probs[v]) == 7
    assert not torch.allclose(s["logits"][0].sum(-1), torch.ones(3))             # logits, not probabilities
    whole = torch.cat([tgt_in, tgt_out[:, -1:]], dim=1)
    with torch.no_grad():
        unshifted = model(src, whole)
    assert unshifted.shape == (1, 4, 8) and torch.equal(unshifted[:, :3], s["logits"])


# ------------------------------------------------------------------ the experiment and file hygiene
def test_experiment_masked_arm_is_exactly_zero_for_every_seed():
    for src in (part5.DEFAULT_SRC, (3, 5, 0, 0), (3, 0, 0, 0)):
        for r in part5.do_experiment(src_ids=src):
            assert r["pad_weight_masked"] == 0.0 and r["logit_change_masked"] == 0.0
            assert r["pad_weight_unmasked"] > 1e-3 and r["logit_change_unmasked"] > 1e-3
    with pytest.raises(ValueError):
        part5.do_experiment(src_ids=(3, 5, 4, 6))


def test_experiment_cli_writes_only_where_told_and_check_rejects_the_reference(tmp_path):
    # A miniature repository lets the CLI exercise its real output guard without
    # writing to this checkout's reader portfolio or author evidence. It also works
    # when pytest's temporary directory is inside this checkout's runs/ folder.
    root = tmp_path / "repo"
    helper_dir = root / "code" / "transformer_lbl"
    helper_dir.mkdir(parents=True)
    for name in ("part5.py", "common.py"):
        shutil.copyfile(HERE / name, helper_dir / name)
    shutil.copyfile(ROOT / "code" / "transformer.py", root / "code" / "transformer.py")
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    exe = [sys.executable, str(helper_dir / "part5.py"), "experiment"]
    mine = root / "mine"
    subprocess.run(exe + ["--src", "3", "5", "0", "0", "--out", str(mine)], capture_output=True, text=True, env=env, check=True)
    assert [p.name for p in mine.iterdir()] == ["results.json"]
    assert json.loads((mine / "results.json").read_text())["src"] == [3, 5, 0, 0]
    ok = subprocess.run(exe + ["--check", str(mine)], capture_output=True, text=True, env=env)
    assert ok.returncode == 0 and ok.stdout.strip() == "ok"
    copy = root / "copy"
    subprocess.run(exe + ["--out", str(copy)], capture_output=True, text=True, env=env, check=True)   # the lesson's own batch
    bad = subprocess.run(exe + ["--check", str(copy)], capture_output=True, text=True, env=env)
    assert bad.returncode == 1 and "source sentence of your own" in bad.stdout
    missing = subprocess.run(exe + ["--check", str(tmp_path / "nothing")], capture_output=True, text=True, env=env)
    assert missing.returncode == 1
    refused_path = root / "runs" / "tlbl5_refused"
    refused = subprocess.run(exe + ["--out", str(refused_path)], capture_output=True, text=True, env=env)
    assert refused.returncode != 0 and "refusing to write under runs/" in refused.stderr
    assert not refused_path.exists()


def test_importing_and_running_items_write_nothing(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); import part5; "
            "[part5.run(n) for n in ('batch', 'forward-ledger', 'tying-gradient')]") % str(HERE)
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and list(tmp_path.iterdir()) == []


def test_researcher_thread_scores_100():
    sys.path.insert(0, str(ROOT / "code" / "research"))
    import thread_audit
    result = thread_audit.score_file(LESSON)
    assert result["status"] == "five-block" and result["score"] == 100, result["missing"]
