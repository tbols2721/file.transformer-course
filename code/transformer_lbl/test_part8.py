"""Tests for part 8 of "The Transformer, line by line": the backward pass, part 1.

They can fail. They prove that
  * every announced listing in the lesson matches the source file, and the lesson quotes
    every line it owns (1-171, 302-320, 347-380, 429-451 of 09_transformer_numpy_backprop.py);
  * every quoted transcript is what `part8.py <item>` prints now;
  * every Python block in the lesson runs as written and prints what the lesson shows;
  * every hand computation equals the code's tensors, every gradient equals central finite
    differences (< 1e-7) and PyTorch autograd (< 1e-10);
  * every stated effect of a mistake or an edge case is real;
  * importing the module writes nothing.

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_part8.py -q -p no:cacheprovider
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import part8  # noqa: E402

LESSON = common.ROOT / "tutorial" / "00_transformer_line_by_line_8_backward_pass_part_1.md"
SOURCE = "code/09_transformer_numpy_backprop.py"
OWNED = set(range(1, 172)) | set(range(302, 321)) | set(range(347, 381)) | set(range(429, 452))
TEXT = LESSON.read_text(encoding="utf-8")

TRANSCRIPT = re.compile(r"<!-- part8:(\w+) -->\n```\n(.*?)\n```", re.S)
PYBLOCK = re.compile(r"(?<!-->\n)```python\n((?:(?!```).)*?)\n```(?:\n\n<!-- out -->\n```\n(.*?)\n```)?", re.S)


@pytest.fixture(scope="module")
def results():
    """Run every item once (silently) and keep what each returns."""
    import contextlib
    import io
    out = {}
    for name, fn in part8.ITEMS.items():
        with contextlib.redirect_stdout(io.StringIO()):
            out[name] = fn()
    return out


# ------------------------------------------------------------------ listings and coverage
def test_listings_match_the_source_file():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], SOURCE)
    assert sorted(OWNED - covered) == []


def test_listings_are_small():
    sizes = [b - a + 1 for path, a, b, _ in common.parse_listings(TEXT) if path == SOURCE]
    assert sizes and max(sizes) <= 8


# ------------------------------------------------------------------ transcripts
QUOTED = TRANSCRIPT.findall(TEXT)


def test_lesson_quotes_every_item():
    assert {name for name, _ in QUOTED} == set(part8.ITEMS)


@pytest.mark.parametrize("name,quoted", QUOTED, ids=[n for n, _ in QUOTED])
def test_transcript_in_step_with_cli(name, quoted):
    now = part8.run(name).rstrip("\n")
    if name in ("hsweep", "float32"):
        # error sizes at the rounding floor may differ in their last digit on another machine
        strip = re.compile(r"\d\.\de[-+]\d\d")
        assert strip.sub("#", now) == strip.sub("#", quoted)
    else:
        assert now == quoted


def test_cli_runs_as_the_lesson_types_it():
    res = subprocess.run([sys.executable, str(HERE / "part8.py"), "chain"], capture_output=True, text=True,
                         cwd=common.ROOT)
    assert res.returncode == 0 and res.stderr == ""
    assert res.stdout.rstrip("\n") == dict(QUOTED)["chain"]
    listed = subprocess.run([sys.executable, str(HERE / "part8.py"), "--list"], capture_output=True, text=True)
    assert listed.stdout.split() == list(part8.ITEMS)


# ------------------------------------------------------------------ python blocks in the lesson
BLOCKS = [(m.group(1), m.group(2)) for m in PYBLOCK.finditer(TEXT)
          if not TEXT[:m.start()].rstrip("\n").endswith("-->")]


def test_lesson_has_python_examples():
    assert len(BLOCKS) >= 11


@pytest.mark.parametrize("code,expected", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_python_block_runs_as_written(code, expected):
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=common.ROOT)
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    if expected is not None:
        assert res.stdout.rstrip("\n") == expected


# ------------------------------------------------------------------ the referees
def test_every_gradient_matches_finite_differences(results):
    found = {f"{item}:{k}": v for item, r in results.items() if isinstance(r, dict)
             for k, v in r.items() if k.startswith("fd_")}
    assert len(found) >= 18
    bad = {k: v for k, v in found.items() if not v < part8.FD_TOL}
    assert bad == {}


def test_every_gradient_matches_pytorch_autograd(results):
    found = {f"{item}:{k}": v for item, r in results.items() if isinstance(r, dict)
             for k, v in r.items() if k.startswith("torch_") and not isinstance(v, bool)}
    assert len(found) >= 17
    bad = {k: v for k, v in found.items() if not v < part8.TORCH_TOL}
    assert bad == {}


def test_hand_computations_equal_the_code(results):
    hand = {f"{item}:{k}": v for item, r in results.items() if isinstance(r, dict)
            for k, v in r.items() if k.startswith("hand_")}
    assert len(hand) >= 7
    assert all(v < 1e-12 for v in hand.values()), hand


# ------------------------------------------------------------------ stated effects
def test_nudge_table(results):
    rows = results["nudge"]["rows"]
    assert rows[1][1] == pytest.approx(27.91) and rows[1][2] == pytest.approx(27.01)
    for h, fwd, cen in rows:
        assert fwd - 27 == pytest.approx(9 * h + h * h, abs=1e-6)       # 3xh + h^2 at x = 3
        assert cen - 27 == pytest.approx(h * h, abs=1e-6)


def test_chain_rule_example(results):
    r = results["chain"]
    assert (r["dw"], r["dx"]) == (28.0, 42.0)


def test_contract(results):
    r = results["contract"]
    assert r["names"] == ["w1.W", "w1.b", "w2.W", "w2.b"]
    assert r["n_params"] == 76 and r["accumulates"] and r["zeroed"]


def test_embedding_scatter_and_the_wrong_plus_equals(results):
    r = results["embedding"]
    d = r["dout"]
    assert np.allclose(r["G"][6], d[0, 0] + d[0, 2]) and np.allclose(r["G"][7], d[0, 1])
    assert not r["G"][:6].any()
    assert r["ret"] is None
    assert np.allclose(r["wrong"][6], d[0, 2])            # += kept only one occurrence
    assert r["wrong_vs_fd"] > 0.5                         # and the referee catches it


def test_embedding_backward_would_be_wrong_with_plus_equals_in_torch_terms():
    import torch
    ids = torch.tensor([[6, 7, 6]])
    E = torch.zeros(8, 4, dtype=torch.float64, requires_grad=True)
    E[ids].sum().backward()
    assert E.grad[6].tolist() == [2.0] * 4 and E.grad[7].tolist() == [1.0] * 4


def test_positional_encodings(results):
    r = results["posenc"]
    assert r["passthrough"] is True
    assert r["table"][1, 0] == pytest.approx(np.sin(1.0)) and r["table"][2, 3] == pytest.approx(np.cos(0.02))
    assert np.allclose(r["gradW"][:3], r["d2"].sum(axis=0)) and not r["gradW"][3:].any()


def test_linear_matches_chapter_15_example(results):
    r = results["linear_hand"]
    assert r["Y"].tolist() == [[5.0, 3.0], [11.0, 5.0]]
    assert r["dW"].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert r["db"].tolist() == [1.0, 1.0]
    assert r["dX"].tolist() == [[1.0, 2.0], [0.0, 1.0]]


def test_linear_mistakes(results):
    r = results["linear_mistakes"]
    assert r["wrong_db"] > 0.1 and r["doubles"]
    assert "ValueError: matmul" in dict(QUOTED)["linear_mistakes"]


def test_relu(results):
    r = results["relu"]
    assert r["n_on"] == 11 and r["at_zero"] == (0.0, 0.0)
    assert not r["mask"].reshape(-1, 8)[:, [1, 3]].any()          # units 1 and 3 are off everywhere


def test_feed_forward(results):
    r = results["ffn"]
    assert r["pieces_equal"] and r["dead_zero"]
    assert r["forward_vs_torch_module"] < part8.TORCH_TOL


def test_cross_entropy(results):
    r = results["xent"]
    assert r["ch15_loss"] == pytest.approx(0.4076, abs=5e-5)
    assert r["middle_zero"]
    assert "≈ 2.5372   (code: 2.5372)" in dict(QUOTED)["xent"] and "2.5372" in TEXT
    assert np.allclose(results["logsoftmax"]["p"], [0.6652, 0.2447, 0.0900], atol=5e-5)
    e = results["xent_edges"]
    assert e["all_ignored_loss"] == 0.0 and e["torch_all_ignored_nan"]
    assert not e["torch_all_ignored_grad_nan"] and e["torch_all_ignored_grad_max"] == 0.0
    assert e["raw_targets_same"] == {-1: True, 11: True}
    assert np.isinf(e["underflow_loss"])  # the deliberately unsafe probability-then-log route
    assert e["shared_extreme_loss"] == e["stable_extreme_loss"] == 1000.0


def test_float32_referee(results):
    r = results["float32"]
    assert r["float64"] < 1e-10          # 64-bit: about 12 digits survive the subtraction
    assert 1e-4 < r["float32"] < 1e-2    # 32-bit: only two or three digits survive


def test_adam(results):
    r = results["adam"]
    assert r["t"] == 5
    assert r["torch_adam_5_steps"] < part8.TORCH_TOL


def test_adam_first_step_is_one_learning_rate():
    lin, x, target = part8._adam_problem()
    before = {n: p.copy() for n, p, _ in lin.named_parameters()}
    y = lin.forward(x)
    lin.zero_grad()
    lin.backward(y - target)
    part8.bp.Adam(lin, lr=1e-3).step()
    for n, p, g in lin.named_parameters():
        assert np.allclose(before[n] - p, 1e-3 * np.sign(g), atol=1e-9)


def test_hsweep_shape(results):
    table = results["hsweep"]["table"]
    assert results["hsweep"]["best"] == 1e-5
    worst = [hi for _, _, hi in table]
    assert worst[0] > worst[1] > worst[2] < worst[3] < worst[4] < worst[5]
    assert 3e3 < worst[0] / worst[1] < 3e4                         # h**2: 100x in h, about 10,000x in error
    for (_, lo_a, hi_a), (_, lo_b, hi_b) in zip(table, table[1:]):
        assert hi_a < lo_b or hi_b < lo_a                          # neighbouring seed ranges do not overlap


# ------------------------------------------------------------------ the Build block's check
GOOD = '''
def linear_backward(x, W, dy):
    return x.T @ dy, dy.sum(axis=0), dy @ W.T
'''


def test_reader_check(tmp_path):
    missing = tmp_path / "my_backward.py"
    assert part8.check_reader_file(missing)                                   # fails on a fresh clone
    missing.write_text(GOOD)
    assert part8.check_reader_file(missing) == []
    bad = tmp_path / "bad.py"
    bad.write_text(GOOD.replace("dy.sum(axis=0)", "dy[0]"))
    assert any("db" in p for p in part8.check_reader_file(bad))
    lazy = tmp_path / "lazy.py"
    lazy.write_text("import part8\n" + GOOD)
    assert part8.check_reader_file(lazy)                                      # must be the reader's own code
    assert part8.main(["--check", str(missing)]) == 0 and part8.main(["--check", str(bad)]) == 1


@pytest.mark.parametrize("which,name", list(enumerate(("dW", "db", "dx"))))
@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_reader_check_rejects_nonfinite_entries(tmp_path, capsys, which, name, value):
    candidate = tmp_path / "nonfinite.py"
    candidate.write_text(f'''
def linear_backward(x, W, dy):
    results = [x.T @ dy, dy.sum(axis=0), dy @ W.T]
    results[{which}].flat[0] = float({value!r})
    return tuple(results)
''')
    problems = part8.check_reader_file(candidate)
    assert len(problems) == 3
    assert all(f"{name} must contain only finite numbers" in problem for problem in problems)
    assert part8.main(["--check", str(candidate)]) == 1
    assert "agrees with nudging" not in capsys.readouterr().out


def test_reader_check_rejects_all_nan_arrays(tmp_path):
    candidate = tmp_path / "all_nan.py"
    candidate.write_text('''import numpy as np
def linear_backward(x, W, dy):
    return np.full_like(W, np.nan), np.full(W.shape[1], np.nan), np.full_like(x, np.nan)
''')
    assert len(part8.check_reader_file(candidate)) == 9


@pytest.mark.parametrize("which,name", list(enumerate(("dW", "db", "dx"))))
def test_reader_check_rejects_wrong_shape(tmp_path, which, name):
    candidate = tmp_path / "wrong_shape.py"
    candidate.write_text(f'''
def linear_backward(x, W, dy):
    results = [x.T @ dy, dy.sum(axis=0), dy @ W.T]
    results[{which}] = results[{which}].reshape(-1, 1)
    return tuple(results)
''')
    assert all(f"{name} has shape" in problem for problem in part8.check_reader_file(candidate))
    assert part8.main(["--check", str(candidate)]) == 1


# ------------------------------------------------------------------ hygiene
def test_import_writes_nothing_and_prints_nothing(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import part8"
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0 and res.stdout == "" and res.stderr == ""
    assert list(tmp_path.iterdir()) == []


def test_lesson_contract_pieces():
    for heading in ("### 🧠 Think", "### 🔬 Do", "### 🛠 Build", "### 🗣 Speak", "### 📓 Act", "## Sources",
                    "**Primary sources**", "**Secondary sources to expand with**", "**Unverified claims**"):
        assert heading in TEXT, heading
    assert TEXT.count("**Say it aloud.**") >= 45
    assert TEXT.count("Check yourself") >= 10
    for stale in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert stale not in TEXT
    for sibling in ("00_transformer_line_by_line_9_backward_pass_part_2.md", "15_backprop_by_hand.md"):
        assert sibling in TEXT
