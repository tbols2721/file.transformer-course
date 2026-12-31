"""Tests for lesson 9 of "The Transformer, line by line" (the backward pass, part 2).

They can fail: the lesson's listings must equal the source file, every owned line must be
quoted, every transcript and every Python block's output must be what the code prints now,
every hand computation must equal the model's arrays, and every ablation the lesson
describes must have the stated effect.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import part9  # noqa: E402

bp = part9.bp
LESSON = part9.LESSON
TEXT = LESSON.read_text(encoding="utf-8") if LESSON.exists() else ""


# ----------------------------------------------------------------------------- listings
def test_lesson_exists():
    assert LESSON.exists()


def test_listings_match_the_source_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted_and_nothing_else():
    covered = common.covered_lines([LESSON], part9.SOURCE)
    owned = {n for a, b in part9.OWNED for n in range(a, b + 1)}
    assert sorted(owned - covered) == []
    assert sorted(covered - owned) == [], "the lesson quotes lines that belong to another lesson"


# ----------------------------------------------------------------------------- transcripts
T_RE = re.compile(r"<!-- t9:(\w+) -->\n```text\n(.*?)\n```", re.S)
PY_RE = re.compile(r"<!-- py9:(\w+) -->\n```python\n(.*?)\n```", re.S)
PYOUT_RE = re.compile(r"<!-- py9out:(\w+) -->\n```text\n(.*?)\n```", re.S)


# Off the recorded machine (common.RECORDED_ON): in the eps table, below eps = 1e-10 the finite-difference
# error is cancellation noise (it grows ten times for each ten times smaller eps) and it is larger than
# the 1e-5 that common.py accepts as a rounding residue: x86_64 prints 8.35e-05 where aarch64 prints
# 5.35e-05. Those three rows are left out there and reported; the rows above them are compared.
OFF_MACHINE = {"eps_curve": {"not_compared": ((r"^\s+1e-1[123]\s", "below eps = 1e-10 the error is cancellation noise larger than 1e-5"),)}}


def test_every_item_is_quoted_once():
    quoted = [m[0] for m in T_RE.findall(TEXT)]
    assert sorted(quoted) == sorted(part9.ITEMS)


@pytest.mark.parametrize("name", sorted(part9.ITEMS))
def test_transcript_in_step_with_the_cli(name):
    quoted = dict(T_RE.findall(TEXT))
    # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
    notes = common.assert_transcript(quoted[name], part9.run(name), f"the lesson's transcript of part9.py {name}",
                                     **OFF_MACHINE.get(name, {}))
    common.skip_if_notes(notes)


def test_python_blocks_run_as_written_and_print_what_the_lesson_shows():
    blocks = dict(PY_RE.findall(TEXT))
    outs = dict(PYOUT_RE.findall(TEXT))
    assert set(blocks) == set(outs) and len(blocks) >= 6
    for name, code in blocks.items():
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=common.ROOT)
        assert r.returncode == 0, (name, r.stderr)
        assert r.stdout.rstrip() == outs[name], name


def test_every_bash_command_names_a_real_item():
    for name in re.findall(r"part9\.py (\w[\w-]*)", TEXT):
        assert name in part9.ITEMS or name in {"figure", "eps"} or name == "eps-sweep", name


def test_reference_sweep_in_the_lesson_matches_saved_measurement():
    # The shifted loss supersedes the earlier sweep; preserve that historical file.
    ref = common.ROOT / "runs/pqjob_sharedsrc/part9_eps_sweep.txt"
    if not ref.exists():
        pytest.skip("author evidence not present in this checkout")
    lines = [ln for ln in ref.read_text().splitlines() if ln.startswith(("seed", "best"))]
    assert "\n".join(lines) in TEXT


def test_prose_numbers_come_from_the_transcripts():
    quoted = dict(T_RE.findall(TEXT))
    out = {n: common.transcript_for_prose(quoted[n], lambda n=n: part9.run(n))
           for n in ("setup", "final", "ln_checks", "mask_backward", "mha_backward", "eps_curve", "depth")}
    assert "loss = 1.900145" in out["setup"] and "total parameters: 308" in out["setup"]
    assert "all 308 parameters: 1.4e-14" in out["final"]
    assert "|gradient| > 1e-6:   6.49e-12" in out["final"]
    assert "7.67e-13" in out["final"] and "3.78e-13" in out["final"]
    assert "(eps = 1e-5):           1.24e-07" in out["final"]
    assert "42.1250" in out["ln_checks"] and "-14.5366" in out["ln_checks"]
    assert "0.748357" in out["mask_backward"]
    assert "query path 0.1407   key path 0.1460   value path 0.8434" in out["mha_backward"]
    assert "smallest central error 3.20e-09 at eps = 1e-07" in out["eps_curve"]
    assert "smallest one-sided error 5.82e-07" in out["eps_curve"]
    assert "5.90e+00 / 8.79e+00 / 1.71e+01     1.96e-05 / 3.84e-03 / 2.70e-02" in out["depth"]


# ----------------------------------------------------------------------------- the trace
@pytest.fixture(scope="module")
def t():
    return part9.trace()


@pytest.fixture(scope="module")
def mirror(t):
    return part9.torch_mirror(t["model"], t["ids"], t["targets"])


def test_tiny_model_uses_the_shared_sizes_and_batch():
    model, ids, targets, _ = part9.tiny()
    cfg = common.tiny_config()
    assert (model.vocab, model.d, model.blocks[0].attn.H, len(model.blocks)) == (cfg.tgt_vocab, cfg.d_model, cfg.n_heads, cfg.n_layers)
    _, tgt_in, tgt_out = common.tiny_batch()
    assert ids.tolist() == tgt_in.tolist() and targets.tolist() == tgt_out.tolist()
    assert model.n_params() == 308


def test_step_by_step_trace_equals_model_backward(t):
    model, ids, targets, ce = part9.tiny()
    _, grads = part9.loss_and_grads(model, ids, targets, ce)
    for n in grads:
        assert np.array_equal(grads[n], t["grads"][n]), n


def test_every_gradient_equals_autograd(t, mirror):
    loss, pg, inter = mirror
    assert abs(loss - t["loss"]) < 1e-14
    for n, g in t["grads"].items():
        assert np.abs(g - pg[n]).max() < 1e-12, n
    pairs = {"dlogits": "logits", "dhf": "hf", "dy": "y", "dh": "h", "dx0": "x0", "d_merged": "merged",
             "dO": "O", "dA": "A", "dS": "S", "dQ": "Q", "dK": "K", "dV": "V",
             "d_ln1_out": "ln1_out", "d_ln2_out": "ln2_out"}
    for ours, theirs in pairs.items():
        assert np.abs(t[ours] - inter[theirs]).max() < 1e-12, ours


def test_every_parameter_passes_finite_differences():
    model, ids, targets, ce = part9.tiny()
    _, ana = part9.loss_and_grads(model, ids, targets, ce)
    num = part9.numeric_param_grads(model, ids, targets, ce, 1e-5)
    assert max(bp.rel_error(ana[n], num[n]) for n in ana) < 1e-6


def test_mirror_agrees_with_the_files_own_torch_reference(t, mirror):
    _, ref = bp.torch_reference(t["model"], t["ids"], t["targets"], -1)
    for n in ref:
        assert np.abs(ref[n] - mirror[1][n]).max() < 1e-13


# ----------------------------------------------------------------------------- sum rule, depth
def test_sum_rule_scalar():
    x, e = 3.0, 1e-5
    f = lambda v: v + v * v  # noqa: E731
    assert abs((f(x + e) - f(x - e)) / (2 * e) - 7.0) < 1e-8


def test_residual_keeps_the_gradient_and_its_removal_does_not():
    with_res = [r for d in (1, 8, 32) for r in part9.depth_ratios(bp.Block, d)]
    assert 1.0 < min(with_res) and max(with_res) < 20.0
    without = part9.depth_ratios(part9.NoResidualBlock, 32)
    assert max(without) < 0.05 and min(without) < 1e-4


def test_block_highways(t):
    assert np.allclose(t["dh"], t["dy"] + t["branch2"], atol=0, rtol=0)
    assert np.allclose(t["dx0"], t["dh"] + t["branch1"], atol=0, rtol=0)
    blk = t["model"].blocks[0]
    x = t["x0"].copy()
    num = bp.numerical_gradient(lambda: bp._objective(blk.forward(x, t["mask"]), t["dy"]), x)
    assert bp.rel_error(t["dx0"], num) < 1e-6
    assert bp.rel_error(t["branch1"], num) > 0.5          # 'dh +' forgotten


# ----------------------------------------------------------------------------- LayerNorm
def test_layernorm_hand_example_exact_fractions():
    ln = part9.ln_example(0.0)
    y = ln.forward(part9.LN_X)
    assert np.allclose(ln.xhat, [[-1, -1 / 3, -1 / 3, 5 / 3]])
    assert np.allclose(y, [[-2, -1 / 3, 2 / 3, 5 / 6]])
    ln.zero_grad()
    dx = ln.backward(part9.LN_DY)
    assert np.allclose(dx, [[7 / 6, -7 / 9, -7 / 9, 7 / 18]])
    assert np.allclose(ln.grads["gamma"], [-3, 0, 0, 10]) and np.allclose(ln.grads["beta"], [3, 0, 0, 6])
    assert abs(dx.sum()) < 1e-14 and abs(float(dx[0] @ ln.xhat[0])) < 1e-14


def test_layernorm_stages_equal_the_code_and_the_jacobian():
    for eps in (0.0, 1e-5):
        ln = part9.ln_example(eps)
        ln.forward(part9.LN_X)
        dx = ln.backward(part9.LN_DY)
        s = part9.ln_backward_staged(part9.LN_X, part9.LN_GAMMA, part9.LN_DY, eps)
        assert np.abs(s["dx"] - dx).max() < 1e-14
        assert np.allclose(s["dc"], s["dc_direct"] + s["dc_via_sigma"])
    ln = part9.ln_example(0.0)
    ln.forward(part9.LN_X)
    J = part9.ln_jacobian(ln.xhat[0], ln.rstd[0, 0])
    assert np.abs(J.T @ (part9.LN_DY[0] * part9.LN_GAMMA) - ln.backward(part9.LN_DY)[0]).max() < 1e-14
    assert np.abs(J.sum(axis=0)).max() < 1e-14 and (np.abs(J) > 1e-3).all()


def test_layernorm_in_the_tiny_model(t):
    blk = t["model"].blocks[0]
    s = part9.ln_backward_staged(t["x0"], blk.ln1.params["gamma"], t["d_ln1_out"], blk.ln1.eps)
    assert np.abs(s["dx"] - t["branch1"]).max() < 1e-12
    assert np.abs(t["branch1"].sum(axis=-1)).max() < 1e-12
    assert 42.0 < blk.ln1.rstd[0, 1, 0] < 42.3


def test_layernorm_wrong_formulas_fail_the_check():
    text = part9.run("ln_mistakes").splitlines()[1:]
    errs = [float(line.split()[-1]) for line in text]
    assert errs[0] < 1e-8                                  # correct
    assert all(e > 0.1 for e in errs[1:5])                 # each dropped path / forgotten gamma
    assert 1e-7 < errs[5] < 1e-4                           # stale cache: small but real


# ----------------------------------------------------------------------------- softmax
def test_softmax_jacobian_and_vjp_agree():
    sm = bp.Softmax()
    p = sm.forward(part9.SM_Z)
    J = np.diag(p) - np.outer(p, p)
    for i in range(3):
        for j in range(3):
            assert abs(J[i, j] - p[i] * ((i == j) - p[j])) < 1e-16
    dz = sm.backward(part9.SM_G)
    assert np.abs(J.T @ part9.SM_G - dz).max() < 1e-15
    assert abs(dz.sum()) < 1e-15
    assert np.allclose(dz, [0.282587, -0.140770, -0.141817], atol=5e-7)
    z = part9.SM_Z.copy()
    num = bp.numerical_gradient(lambda: bp._objective(sm.forward(z), part9.SM_G), z)
    assert np.abs(num - dz).max() < 1e-9
    assert bp.rel_error(p * part9.SM_G, num) > 0.5         # the "no sum term" mistake


def test_softmax_shift_and_saturation():
    assert np.allclose(bp.Softmax().forward(np.array([1000.0, 1001.0, 1002.0])), bp.Softmax().forward(np.array([0.0, 1.0, 2.0])))
    sat = bp.Softmax()
    p = sat.forward(np.array([40.0, 0.0, 0.0]))
    dz = sat.backward(part9.SM_G)
    assert np.all(p[1:] > 0)
    assert 0 < np.abs(dz[1:]).min() <= np.abs(dz).max() < 1e-15
    sat.forward(np.array([40.0, -np.inf, -np.inf]))
    assert np.array_equal(sat.backward(part9.SM_G), np.zeros(3))


# ----------------------------------------------------------------------------- attention + mask
def test_attention_hand_entries(t):
    h = part9.head0(t)
    sq = math.sqrt(2)
    assert abs(h["S_raw"][2, 1] - float(h["Q"][2] @ h["K"][1]) / sq) < 1e-15
    assert abs(h["O"][2, 0] - float(h["A"][2] @ h["V"][:, 0])) < 1e-15
    assert abs(h["dV"][2, 0] - h["A"][2, 2] * h["dO"][2, 0]) < 1e-15
    assert abs(h["dA"][0, 2] - float(h["dO"][0] @ h["V"][2])) < 1e-15
    for j in range(3):
        assert abs(h["dS"][2, j] - h["A"][2, j] * (h["dA"][2, j] - float(h["dA"][2] @ h["A"][2]))) < 1e-15
    assert abs(h["dQ"][2, 0] - float(h["dS"][2] @ h["K"][:, 0]) / sq) < 1e-15
    assert abs(h["dK"][0, 0] - float(h["dS"][:, 0] @ h["Q"][:, 0]) / sq) < 1e-15
    assert np.array_equal(h["A"][0], [1.0, 0.0, 0.0])


def test_attention_matrix_forms(t):
    A, V, Q, K, dO = t["A"], t["V"], t["Q"], t["K"], t["dO"]
    sw = lambda a: a.swapaxes(-1, -2)  # noqa: E731
    assert np.array_equal(t["dV"], sw(A) @ dO)
    assert np.array_equal(t["dA"], dO @ sw(V))
    assert np.array_equal(t["dQ"], t["dS"] @ K / math.sqrt(2))
    assert np.array_equal(t["dK"], sw(t["dS"]) @ Q / math.sqrt(2))


def test_mask_gives_exact_zero_gradient_and_blocks_the_future(t):
    upper = ~t["mask"][0, 0]
    assert np.abs(t["dS"][0][:, upper]).max() == 0.0
    assert np.abs(t["dA"][0][:, upper]).min() > 1e-3        # dA is NOT zero there
    assert np.abs(t["dS"][0][:, 0, :]).max() == 0.0          # query 0 is saturated
    assert np.abs(t["dS"].sum(axis=-1)).max() < 1e-15
    att = bp.Attention()
    Q, K, V = t["Q"].copy(), t["K"].copy(), t["V"].copy()
    base = att.forward(Q, K, V, t["mask"]).copy()
    K[0, :, 2] += 1.0
    V[0, :, 2] += 1.0
    moved = att.forward(Q, K, V, t["mask"]) - base
    assert np.abs(moved[0, :, :2]).max() == 0.0 and np.abs(moved[0, :, 2]).max() > 0.1
    att.forward(t["Q"], t["K"], t["V"], None)                # ablation: no mask
    dS = part9.softmax_vjp(att.A, t["dO"] @ t["V"].swapaxes(-1, -2))
    assert np.abs(dS[0][:, upper]).min() > 1e-3


def test_causal_mask_shape_and_values():
    m = bp.causal_mask(3)
    assert m.shape == (1, 1, 3, 3) and m.dtype == bool
    assert m[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]


# ----------------------------------------------------------------------------- split / merge
def test_split_merge_are_inverse_permutations():
    x = part9.labelled()
    s = bp.split_heads(x, 2)
    assert s.shape == (1, 2, 3, 2)
    assert s[0, 0].tolist() == [[0, 1], [10, 11], [20, 21]] and s[0, 1].tolist() == [[2, 3], [12, 13], [22, 23]]
    assert np.array_equal(bp.merge_heads(s), x)
    assert sorted(s.ravel().tolist()) == sorted(x.ravel().tolist())
    assert not np.array_equal(x.reshape(1, 2, 3, 2), s)      # the reshape-only mistake differs
    rng = np.random.default_rng(1)
    xr, R = rng.normal(size=x.shape), rng.normal(size=s.shape)
    assert abs((bp.split_heads(xr, 2) * R).sum() - (xr * bp.merge_heads(R)).sum()) < 1e-13
    num = bp.numerical_gradient(lambda: bp._objective(bp.split_heads(xr, 2), R), xr)
    assert np.abs(num - bp.merge_heads(R)).max() < 1e-9


# ----------------------------------------------------------------------------- MHA, model
def test_three_paths_add_and_each_is_needed(t):
    assert np.array_equal(t["d_ln1_out"], t["dx_q"] + t["dx_k"] + t["dx_v"])
    mha = t["model"].blocks[0].attn
    x = t["ln1_out"].copy()
    num = bp.numerical_gradient(lambda: bp._objective(mha.forward(x, t["mask"]), t["d_attn_out"]), x)
    assert bp.rel_error(t["d_ln1_out"], num) < 1e-6
    for dropped in ("dx_q", "dx_k", "dx_v"):
        assert bp.rel_error(t["d_ln1_out"] - t[dropped], num) > 0.5
    assert np.abs(t["dx_q"][0, 0]).max() == 0.0             # query 0 is saturated


def test_key_bias_gradient_is_zero_and_query_bias_is_not(t):
    assert np.abs(t["grads"]["blocks.0.attn.wk.b"]).max() < 1e-15
    assert np.abs(t["grads"]["blocks.0.attn.wq.b"]).max() > 1e-2


def test_embedding_rows_and_tied_contributions(t):
    gE = t["grads"]["embed.W"]
    assert np.flatnonzero(np.abs(gE).sum(axis=1)).tolist() == [1, 6, 7]
    assert np.array_equal(gE[1], t["dx0"][0, 0])
    tt = part9.trace(tie=True)
    _, pg, _ = part9.torch_mirror(tt["model"], tt["ids"], tt["targets"])
    total = tt["grads"]["embed.W"]
    assert np.abs(total - pg["embed.W"]).max() < 1e-12
    assert np.abs(tt["dE_from_output"] - pg["embed.W"]).max() > 1.0      # one contribution alone is wrong
    lookup = total - tt["dE_from_output"]
    assert np.flatnonzero(np.abs(lookup).sum(axis=1)).tolist() == [1, 6, 7]
    assert not hasattr(tt["model"], "head") and tt["model"].n_params() == 276


# ----------------------------------------------------------------------------- gradient checking
def test_taylor_orders():
    f, x, e = math.exp, 1.0, math.e
    for eps in (1e-2, 1e-3):
        cen = abs((f(x + eps) - f(x - eps)) / (2 * eps) - e)
        one = abs((f(x + eps) - f(x)) / eps - e)
        assert abs(cen / (eps * eps * e / 6) - 1) < 1e-3
        assert abs(one / (eps * e / 2) - 1) < 1e-2


def test_error_curve_is_u_shaped():
    rows = {r["eps"]: r for r in part9.eps_sweep(0)}
    best = min(rows.values(), key=lambda r: r["central_max_abs"])
    assert 1e-8 < best["eps"] < 1e-4 and best["central_max_abs"] < 1e-7
    assert rows[1e-3]["central_max_abs"] > 1e3 * best["central_max_abs"]     # truncation side
    assert rows[1e-12]["central_max_abs"] > 1e3 * best["central_max_abs"]    # round-off side
    ratio = rows[1e-4]["central_max_abs"] / rows[1e-5]["central_max_abs"]
    assert 80 < ratio < 120                                                  # the eps^2 law
    assert all(rows[e]["one_sided_max_abs"] >= rows[e]["central_max_abs"] for e in rows)
    assert rows[1e-5]["central_rel"] < 1e-6 and rows[1e-6]["central_rel"] == 1.0   # the noise-floor false alarm


def test_numerical_gradient_and_its_pitfalls():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    g = bp.numerical_gradient(lambda: float((x ** 2).sum()), x)
    assert np.abs(g - 2 * x).max() < 1e-9 and x.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    xi = np.array([[1, 2], [3, 4]])
    gi = bp.numerical_gradient(lambda: float((xi ** 2).sum()), xi)
    assert gi.dtype.kind == "i" and np.abs(gi - 2 * xi).min() > 1e4
    x32 = x.astype(np.float32)
    g32 = bp.numerical_gradient(lambda: float((x32 ** 2).sum()), x32)
    assert np.abs(g32 - 2 * x).max() > 1e-3


def test_rel_error_values():
    a = lambda v: np.array([v])  # noqa: E731
    assert abs(bp.rel_error(a(2.0), a(1.0)) - 1 / 3) < 1e-15
    assert abs(bp.rel_error(a(math.sqrt(2)), a(1.0)) - (math.sqrt(2) - 1) / (math.sqrt(2) + 1)) < 1e-15
    assert bp.rel_error(a(-1.0), a(1.0)) == 1.0
    assert bp.rel_error(a(0.0), a(2e-11)) == 0.0 and bp.rel_error(a(0.0), a(1e-6)) == 1.0
    assert abs(bp.rel_error(a(1.0), a(1.0000001)) - bp.rel_error(a(1e-3), a(1.0000001e-3))) < 1e-12


def test_suite_passes_and_the_bugs_fail():
    errs = bp.gradient_check_all(verbose=False, seed=0)
    assert len(errs) == 25 and max(errs.values()) < 1e-6
    lines = part9.run("suite_bugs").splitlines()[1:]
    for line in lines:
        err = float(line.split("max rel err")[1].split()[0])
        assert (err < 1e-8) if "(correct)" in line else (err > 0.5), line


# ----------------------------------------------------------------------------- hygiene
def test_importing_and_running_items_writes_nothing(tmp_path):
    fig = common.ROOT / "tutorial/figures/tlbl9_eps_curve.png"
    before = fig.stat().st_mtime_ns if fig.exists() else None
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import part9; part9.run('setup')"],
                       cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert list(tmp_path.iterdir()) == []
    assert (fig.stat().st_mtime_ns if fig.exists() else None) == before


def test_sweep_refuses_author_evidence_directory(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        part9.refuse_runs(common.ROOT / "runs" / "x.json")
    # Exercise a synthetic repository so the test also works when pytest's
    # temporary directory itself lives under the real repository's runs/.
    monkeypatch.setattr(part9, "ROOT", tmp_path)
    with pytest.raises(SystemExit):
        part9.refuse_runs(tmp_path / "runs" / "x.json")
    out = tmp_path / "sweep.json"
    with contextlib.redirect_stdout(io.StringIO()):
        part9.write_sweep(out, [5], allow_runs=False)
    assert out.exists()
