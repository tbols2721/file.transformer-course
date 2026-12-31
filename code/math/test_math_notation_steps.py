"""Tests for code/math/notation_steps.py and the Math 1E reading-notation lesson.

Three kinds of check:
1. The functions are correct: each loop version is cross-checked against NumPy, the
   standard library, closed forms, and (for the six paper formulas) this repository's
   own PyTorch implementation in code/transformer.py. Edge cases raise clear errors.
2. The lesson stays in step with the code: every `notation_steps.py` command quoted in
   the lesson prints exactly the pasted transcript, every Python block runs as written
   in a fresh interpreter and prints exactly its pasted output, and the Greek table and
   the lookup table in the lesson are the script's output, row for row.
3. The lesson keeps its teaching contract: seven parts per unit, Do and Act blocks,
   working anchors and links, a Sources section whose URLs were all checked, a full
   thread-audit score, and an import with no side effects.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import shlex
import subprocess
import sys
import unicodedata
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/notation_steps.py"
LESSON = ROOT / "tutorial/00_math_foundations_1e_reading_math_notation.md"
EVIDENCE = ROOT / "runs/math_notation_20261208"
TEXT = LESSON.read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("notation_steps_lesson_module", SCRIPT)
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```\n", re.M | re.S)
FENCES = list(FENCE.finditer(TEXT))
ENV = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
N_UNITS = 23


def _paired_blocks(language: str):
    """(code, pasted output, label text) for each `language` fence followed by a text fence."""
    pairs = []
    for i, fence in enumerate(FENCES):
        if fence.group(1) != language or i + 1 >= len(FENCES):
            continue
        nxt = FENCES[i + 1]
        if nxt.group(1) == "text":
            before = TEXT[FENCES[i - 1].end() if i else 0:fence.start()]
            pairs.append((fence.group(2), nxt.group(2),
                          TEXT[fence.end():nxt.start()] if language == "python" else before))
    return pairs


PYTHON_BLOCKS = _paired_blocks("python")
CLI_BLOCKS = [(code.strip(), out, label) for code, out, label in _paired_blocks("bash")
              if "code/math/notation_steps.py" in code]


def _cli(*args: str) -> str:
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), *args], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _transformer():
    """This repository's PyTorch implementation, for cross-checks."""
    torch = pytest.importorskip("torch")
    tspec = importlib.util.spec_from_file_location("transformer_for_notation", ROOT / "code/transformer.py")
    module = importlib.util.module_from_spec(tspec)
    tspec.loader.exec_module(module)
    return torch, module


# ============================================================ 1. correctness
def test_subscripts_are_one_based_and_reject_missing_entries():
    x = [5, 8, 2]
    assert [ns.entry(x, i) for i in (1, 2, 3)] == [5, 8, 2]
    for bad in (0, 4, -1):
        with pytest.raises(IndexError, match="subscript must run from 1 to 3"):
            ns.entry(x, bad)
    w = [[1, 2, 3], [4, 5, 6]]
    assert ns.entry2(w, 2, 3) == 6 and ns.entry2(w, 1, 2) == 2 and ns.entry2(w, 2, 1) == 4
    with pytest.raises(IndexError, match="rows run 1 to 2, columns 1 to 3"):
        ns.entry2(w, 3, 2)
    assert ns.shape_of(w) == (2, 3)
    with pytest.raises(ValueError, match="row 1 has 2 entries but row 0 has 3"):
        ns.shape_of([[1, 2, 3], [4, 5]])
    with pytest.raises(ValueError, match="at least one row"):
        ns.shape_of([])


def test_transpose_and_matmul_match_numpy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    assert np.array_equal(np.array(ns.transpose(a.tolist())), a.T)
    assert ns.transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert np.allclose(ns.matmul(a.tolist(), b.tolist()), a @ b, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="A has 4 columns but B has 3 rows"):
        ns.matmul(a.tolist(), [[1.0], [2.0], [3.0]])


def test_sigma_and_product_against_closed_forms_and_the_standard_library():
    for n in range(0, 60):
        assert ns.sigma(lambda i: i * i, 1, n) == n * (n + 1) * (2 * n + 1) // 6
        assert ns.sigma(lambda i: i, 1, n) == n * (n + 1) // 2 == sum(range(1, n + 1))
        assert ns.pi_product(lambda i: i, 1, n) == math.factorial(n) == math.prod(range(1, n + 1))
    assert ns.sigma(lambda i: i * i, 1, 4) == 30
    assert ns.sigma(lambda k: 2 * k, 2, 5) == 28               # Check yourself, N.5
    assert ns.pi_product(lambda k: 2 * k, 1, 3) == 48           # Check yourself, N.7
    assert ns.sigma(lambda i: i, 5, 4) == 0 and ns.pi_product(lambda i: i, 5, 4) == 1
    assert ns.sigma_terms(lambda i: i * i, 1, 4) == [(1, 1, 1), (2, 4, 5), (3, 9, 14), (4, 16, 30)]
    assert math.isclose(math.log(48), math.log(2) + math.log(4) + math.log(6), rel_tol=0, abs_tol=1e-14)
    assert math.prod([0.01] * 200) == 0.0


def test_double_sum_orders_agree_with_each_other_and_numpy():
    a = [[1, 2, 3], [4, 5, 6]]
    assert ns.double_sum_rows_first(a) == ns.double_sum_columns_first(a) == 21 == int(np.sum(a))
    assert np.sum(a, axis=1).tolist() == [6, 15] and np.sum(a, axis=0).tolist() == [5, 7, 9]
    c = [[1, 0], [2, 5], [3, 3]]                                # Check yourself, N.6
    assert ns.double_sum_rows_first(c) == ns.double_sum_columns_first(c) == 14
    assert np.sum(c, axis=1).tolist() == [1, 7, 6] and int(np.sum(c, axis=0)[1]) == 8
    rng = np.random.default_rng(2)
    m = rng.integers(-50, 50, size=(7, 9)).tolist()
    assert ns.double_sum_rows_first(m) == ns.double_sum_columns_first(m) == int(np.sum(m))
    assert sum(i * j for i in range(1, 4) for j in range(1, 3)) == 18  # final Check yourself 1


def test_max_and_argmax_match_builtins_and_numpy_including_ties():
    rng = np.random.default_rng(3)
    for _ in range(200):
        xs = rng.integers(-5, 5, size=int(rng.integers(1, 12))).tolist()
        assert ns.max_loop(xs) == max(xs) == int(np.max(xs))
        assert ns.argmax_loop(xs) == xs.index(max(xs)) == int(np.argmax(xs))
    assert (ns.max_loop([3, 9, 4]), ns.argmax_loop([3, 9, 4])) == (9, 1)
    assert ns.argmax_loop([7, 2, 7]) == 0
    assert ns.argmax_loop([0.1, 0.2, 0.6, 0.1]) == 2
    for function in (ns.max_loop, ns.argmax_loop):
        with pytest.raises(ValueError, match="empty list"):
            function([])


def test_indicator_kronecker_and_norms():
    assert [ns.indicator(v > 3) for v in [5, 8, 2]] == [1, 1, 0]
    grid = [[ns.kronecker(i, j) for j in range(1, 5)] for i in range(1, 5)]
    assert np.array_equal(grid, np.eye(4, dtype=int))
    x = [5, 8, 2]
    for i in range(1, 4):
        assert sum(ns.kronecker(i, j) * x[j - 1] for j in range(1, 4)) == x[i - 1]
    assert sum(ns.indicator(i % 2 == 0) * i for i in range(1, 5)) == 6
    assert ns.norm2([3, -4]) == 5.0 and ns.norm1([3, -4]) == 7.0
    assert ns.norm2([1, -2, 2]) == 3.0 and ns.norm1([1, -2, 2]) == 5.0
    rng = np.random.default_rng(4)
    v = rng.normal(size=20)
    assert math.isclose(ns.norm2(v.tolist()), float(np.linalg.norm(v)), rel_tol=1e-13)
    assert math.isclose(ns.norm1(v.tolist()), float(np.linalg.norm(v, 1)), rel_tol=1e-13)
    assert float(np.linalg.norm(np.array([3, -4]), np.inf)) == 4.0


def test_expectation_exact_and_by_sampling():
    values, probs = [1, 2, 3], [0.5, 0.3, 0.2]
    assert math.isclose(ns.expectation(values, probs), 1.7, abs_tol=1e-12)
    assert math.isclose(ns.expectation([v * v for v in values], probs), 3.5, abs_tol=1e-12)
    assert math.isclose(ns.expectation([0, 10], [0.9, 0.1]), 1.0, abs_tol=1e-12)
    assert math.isclose(ns.expectation([1 if v > 1 else 0 for v in values], probs), 0.5, abs_tol=1e-12)
    assert abs(ns.sample_mean(values, probs, 100000, 0) - 1.7) < 0.01
    assert ns.sample_mean(values, probs, 1000, 7) == ns.sample_mean(values, probs, 1000, 7)
    with pytest.raises(ValueError, match="sum to 1"):
        ns.expectation([1, 2], [0.5, 0.6])
    with pytest.raises(ValueError, match="same length"):
        ns.expectation([1, 2, 3], [0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        ns.expectation([1, 2, 3], [1.5, -0.25, -0.25])


def test_softmax_loop_numpy_and_torch_agree():
    torch, _ = _transformer()
    rng = np.random.default_rng(5)
    for _ in range(20):
        z = rng.normal(size=9) * 3
        loop = ns.softmax_loop(z.tolist())
        assert np.allclose(loop, ns.softmax_np(z), rtol=0, atol=1e-13)
        assert np.allclose(loop, torch.softmax(torch.tensor(z), dim=-1).numpy(), rtol=0, atol=1e-13)
        assert math.isclose(sum(loop), 1.0, abs_tol=1e-12)
    assert [round(v, 4) for v in ns.softmax_loop([2.0, 1.0, 0.0])] == [0.6652, 0.2447, 0.09]
    assert np.allclose(ns.softmax_loop([0.0, math.log(3.0)]), [0.25, 0.75], rtol=0, atol=1e-12)
    assert ns.softmax_loop([0.0, 0.0]) == [0.5, 0.5]
    rows = ns.softmax_np(np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), axis=1)
    assert np.allclose(rows.sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="at least one score"):
        ns.softmax_loop([])


def test_softmax_handles_large_offsets_and_normalizes_each_row():
    for scores in ([1000.0, 1000.0], [-1000.0, -1000.0]):
        assert ns.softmax_loop(scores) == [0.5, 0.5]
        np.testing.assert_array_equal(ns.softmax_np(np.array(scores)), [0.5, 0.5])
    scores = np.array([[1002.0, 1001.0, 1000.0], [-1000.0, -1000.0, -1000.0]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        actual = ns.softmax_np(scores, axis=1)
    np.testing.assert_allclose(actual[0], ns.softmax_loop([2.0, 1.0, 0.0]), atol=1e-15)
    np.testing.assert_allclose(actual[1], [1/3, 1/3, 1/3], atol=1e-15)
    np.testing.assert_allclose(actual.sum(axis=1), [1.0, 1.0], atol=1e-15)


def test_cross_entropy_keeps_finite_logs_when_probabilities_underflow():
    # exp(-1000) rounds to zero, but its log-probability is still representable.
    for correct, eps, expected in [(0, 0.0, 0.0), (1, 0.0, 1000.0), (0, 0.1, 100.0), (1, 0.1, 900.0)]:
        for logits in ([0.0, -1000.0], [1000.0, 0.0]):
            assert ns.smoothed_ce_loop(logits, correct, eps) == expected
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                assert ns.smoothed_ce_np(np.array(logits), correct, eps) == expected


def test_attention_loop_numpy_and_repository_implementation_agree():
    torch, transformer = _transformer()
    q, k, v = np.array(ns.ATT_Q), np.array(ns.ATT_K), np.array(ns.ATT_V)
    loop = ns.attention_loop(ns.ATT_Q, ns.ATT_K, ns.ATT_V)
    assert np.allclose(loop, ns.attention_np(q, k, v), rtol=0, atol=1e-12)
    assert np.round(loop, 4).tolist() == [[1.267, 1.0], [1.0, 1.4049]]
    assert (q @ k.T).tolist() == [[2.0, 0.0, 2.0], [0.0, 4.0, 4.0]]
    rng = np.random.default_rng(6)
    q, k, v = rng.normal(size=(5, 8)), rng.normal(size=(7, 8)), rng.normal(size=(7, 8))
    ours = ns.attention_loop(q.tolist(), k.tolist(), v.tolist())
    theirs, weights = transformer.scaled_dot_product_attention(
        torch.tensor(q)[None, None], torch.tensor(k)[None, None], torch.tensor(v)[None, None])
    assert np.allclose(ours, theirs[0, 0].numpy(), rtol=0, atol=1e-12)
    assert np.allclose(weights[0, 0].numpy().sum(axis=-1), 1.0)
    with pytest.raises(ValueError, match="queries have 4 entries but keys have 3"):
        ns.attention_loop(ns.ATT_Q, [[1.0, 0.0, 0.0]], [[1.0]])
    with pytest.raises(ValueError, match="3 keys but 2 values"):
        ns.attention_loop(ns.ATT_Q, ns.ATT_K, ns.ATT_V[:2])
    with pytest.raises(ValueError):
        q[:2, :4] @ k[:3, :4]                                   # the missing-transpose error of N.18


def test_ffn_loop_and_numpy_agree_and_match_the_hand_answers():
    args = (ns.FFN_W1, ns.FFN_B1, ns.FFN_W2, ns.FFN_B2)
    assert ns.ffn_loop(ns.FFN_X, *args) == [3.5, 0.0]
    assert ns.ffn_loop([0.0, 1.0], *args) == [14.5, 13.0]       # Check yourself, N.19
    rng = np.random.default_rng(7)
    x, w1, b1 = rng.normal(size=6), rng.normal(size=(6, 24)), rng.normal(size=24)
    w2, b2 = rng.normal(size=(24, 6)), rng.normal(size=6)
    loop = ns.ffn_loop(x.tolist(), w1.tolist(), b1.tolist(), w2.tolist(), b2.tolist())
    assert np.allclose(loop, ns.ffn_np(x, w1, b1, w2, b2), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="shapes do not chain"):
        ns.ffn_loop([1.0, 2.0, 3.0], *args)


def test_learning_rate_matches_the_repository_schedule_and_peaks_at_warmup():
    _, transformer = _transformer()
    for step in [1, 2, 10, 3999, 4000, 4001, 100000]:
        assert math.isclose(ns.lrate(step, 512, 4000), transformer.noam_lr(step, 512, 4000), rel_tol=1e-15)
    steps = np.arange(1, 9000)
    rates = ns.lrate_np(steps, 512, 4000)
    assert int(steps[np.argmax(rates)]) == 4000
    assert np.allclose(rates, [ns.lrate(int(s), 512, 4000) for s in steps], rtol=0, atol=1e-15)
    assert [ns.lrate(s, 4, 4) for s in (1, 2, 4, 16)] == [0.0625, 0.125, 0.25, 0.125]
    assert f"{ns.lrate(4000, 512, 4000):.3e}" == "6.988e-04"
    assert math.isclose(ns.lrate(4000, 512, 4000) / ns.lrate(100000, 512, 4000), 5.0, rel_tol=1e-12)
    with pytest.raises(ValueError, match="step_num starts at 1"):
        ns.lrate(0, 512, 4000)


def test_positional_encoding_matches_the_repository_module():
    _, transformer = _transformer()
    module = transformer.PositionalEncoding(16, dropout=0.0, max_len=50)
    theirs = module.pe[0].double().numpy()
    assert np.allclose(ns.positional_encoding_np(50, 16), theirs, rtol=0, atol=1e-5)  # theirs is float32
    assert np.allclose(ns.positional_encoding_loop(50, 16), ns.positional_encoding_np(50, 16), rtol=0, atol=1e-12)
    table = ns.positional_encoding_loop(3, 4)
    assert table[0] == [0.0, 1.0, 0.0, 1.0]
    assert [round(v, 4) for v in table[1]] == [0.8415, 0.5403, 0.01, 1.0]
    assert math.isclose(5 / 10000 ** (2 * 1 / 4), 0.05)         # Check yourself, N.20
    for function in (ns.positional_encoding_loop, ns.positional_encoding_np):
        assert np.asarray(function(1, 6))[0].tolist() == [0., 1., 0., 1., 0., 1.]
        with pytest.raises(ValueError, match="d_model must be even"):
            function(3, 5)
        for bad in (0, -2):
            with pytest.raises(ValueError, match="d_model must be positive"):
                function(3, bad)


def test_label_smoothed_loss_matches_the_repository_and_differs_from_the_builtin():
    torch, transformer = _transformer()
    loop = ns.smoothed_ce_loop(ns.LS_LOGITS, ns.LS_CORRECT, ns.LS_EPS)
    assert round(loop, 4) == 0.6669
    assert math.isclose(loop, ns.smoothed_ce_np(np.array(ns.LS_LOGITS), ns.LS_CORRECT, ns.LS_EPS), abs_tol=1e-12)
    logits = torch.tensor([ns.LS_LOGITS], dtype=torch.float64)
    target = torch.tensor([ns.LS_CORRECT])
    theirs = transformer.label_smoothed_loss(logits, target, eps=ns.LS_EPS, pad_idx=-1).item()
    assert math.isclose(loop, theirs, abs_tol=1e-12)
    builtin = torch.nn.functional.cross_entropy(logits, target, label_smoothing=ns.LS_EPS).item()
    assert abs(builtin - loop) > 1e-3                           # the other convention: 0.925 / 0.025
    assert ns.smoothed_target(4, 2, 0.1) == pytest.approx([0.1 / 3, 0.1 / 3, 0.9, 0.1 / 3])
    assert math.isclose(sum(ns.smoothed_target(4, 2, 0.1)), 1.0, abs_tol=1e-12)
    assert math.isclose(ns.smoothed_ce_loop(ns.LS_LOGITS, ns.LS_CORRECT, 0.0), -math.log(0.6), abs_tol=1e-12)
    p = [0.8, 0.1, 0.1]                                         # Check yourself, N.22
    check = -sum(t * math.log(q) for t, q in zip(ns.smoothed_target(3, 0, 0.1), p))
    assert round(check, 4) == 0.4311
    supplied_logs = [Decimal("-0.2231"), Decimal("-2.3026"), Decimal("-2.3026")]
    target = [Decimal("0.9"), Decimal("0.05"), Decimal("0.05")]
    loss = -sum(t * log_p for t, log_p in zip(target, supplied_logs))
    assert loss == Decimal("0.43105")
    assert loss.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP) == Decimal("0.4311")
    assert loss.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN) == Decimal("0.4310")
    with pytest.raises(IndexError, match="outside 0..3"):
        ns.smoothed_target(4, 4, 0.1)
    with pytest.raises(ValueError, match="at least two classes"):
        ns.smoothed_target(1, 0, 0.1)


@pytest.mark.parametrize("seed", range(8))
def test_experiment_differences_stay_below_the_falsifier_threshold(seed):
    differences = ns.experiment_differences(seed)
    assert set(differences) == set(ns.FORMULAS)
    assert all(0 <= d < 1e-12 for d in differences.values()), differences


def test_greek_names_come_from_unicodedata_and_cover_the_requested_letters():
    rows = ns.greek_rows()
    assert [r[0] for r in rows] == list("αβγδεηθλμσΣπΠτφ∂∇")
    for symbol, name, _, latex, _ in rows:
        assert name == unicodedata.name(symbol)
        assert latex.startswith("\\")
    assert sum(name.startswith("GREEK") for _, name, *_ in rows) == 15


# ============================================================ 2. lesson in step with code
def test_lesson_has_the_expected_blocks():
    assert len(PYTHON_BLOCKS) == N_UNITS
    assert len(CLI_BLOCKS) == 8                                 # sigma, six formulas, experiment
    python_fences = [f for f in FENCES if f.group(1) == "python"]
    assert len(python_fences) == len(PYTHON_BLOCKS)
    for _, _, label_text in PYTHON_BLOCKS + CLI_BLOCKS:
        assert "**[run here]**" in label_text


@pytest.mark.parametrize("index", range(N_UNITS))
def test_every_python_block_runs_as_written(index):
    code, pasted, between = PYTHON_BLOCKS[index]
    assert "[run here]" in between
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert proc.stdout == pasted


SMALL = re.compile(r"\d\.\de[-+]\d\d")


@pytest.mark.parametrize("index", range(8))
def test_every_quoted_cli_transcript_matches(index):
    command, pasted, _ = CLI_BLOCKS[index]
    words = shlex.split(command)
    assert words[:3] == ["OMP_NUM_THREADS=4", ".venv/bin/python", "code/math/notation_steps.py"]
    actual = _cli(*words[3:])
    if words[3] == "experiment":
        # Rounding-level differences depend on the machine and the NumPy build. The layout
        # and the verdict must match; each small number must stay below the 1e-12 threshold.
        assert SMALL.sub("X", actual) == SMALL.sub("X", pasted)
        assert all(float(token) < 1e-12 for token in SMALL.findall(actual))
        assert actual.endswith("every difference below 1e-12: True\n")
    else:
        assert actual == pasted


def test_do_block_command_is_the_one_read_later():
    do = TEXT.split("## 🔬 Do:", 1)[1].split("\n## ", 1)[0]
    command = re.search(r"```bash\n(.*?)\n```", do, re.S).group(1)
    assert command == "OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py experiment"
    assert any(code == command for code, _, _ in CLI_BLOCKS)


def test_greek_table_and_lookup_table_in_the_lesson_are_the_script_output():
    for name, minimum in (("greek", 17), ("lookup", 30)):
        out = _cli(name)
        rows = out.splitlines()
        assert len(rows) >= minimum + 2
        assert out.rstrip("\n") in TEXT, name                   # the whole table, contiguous
        for row in rows:
            assert row in TEXT, row
    # Every lookup row points at a unit that exists, and its Python cell is code.
    for unit, notation, _, python, numpy_call in ns.LOOKUP:
        assert re.fullmatch(r"N\.\d+", unit) and 1 <= int(unit[2:]) <= N_UNITS
        assert notation.startswith("$") and notation.endswith("$")
        assert "|" not in notation + python + numpy_call


def test_lookup_rows_compute_what_they_claim():
    x, n = [5, 8, 2], 3
    w = [[1, 2, 3], [4, 5, 6]]
    a = np.array(w)
    i, j = 2, 3
    assert x[i - 1] == ns.entry(x, i) and w[i - 1][j - 1] == a[i - 1, j - 1] == ns.entry2(w, i, j)
    assert [[w[r][c] for r in range(2)] for c in range(3)] == a.T.tolist()
    assert sum(x[k - 1] for k in range(1, n + 1)) == int(np.sum(x)) == 15
    assert [sum(row) for row in w] == np.sum(a, axis=1).tolist()
    assert sum(sum(row) for row in w) == int(np.sum(a))
    assert math.prod(x) == int(np.prod(x)) == 80
    assert x.index(max(x)) == int(np.argmax(x)) == 1
    assert int(np.eye(n)[i - 1, j - 1]) == ns.kronecker(i, j) and int(np.eye(n)[1, 1]) == 1
    assert math.sqrt(sum(v * v for v in x)) == pytest.approx(float(np.linalg.norm(x)))
    assert bool(np.isin(8, x)) is (8 in x) and bool(np.isin(9, x)) is (9 in x)
    assert 4 ** -0.5 == 0.5 and np.maximum(0, np.array([1, -2])).tolist() == [1, 0]


def test_lookup_softmax_entries_and_indicators_execute_the_printed_cells():
    rows = {notation: (python, numpy) for _, notation, _, python, numpy in ns.LOOKUP}
    python, numpy = rows[r"$\mathrm{softmax}(z)_i$"]
    z = [2.0, 1.0, 0.0]
    for i in (1, 2, 3):
        expected = ns.softmax_loop(z)[i - 1]
        assert eval(python.strip("`"), {"math": math, "z": z, "i": i}) == pytest.approx(expected)
        actual = eval(numpy.strip("`"), {"np": np, "z": np.array(z), "i": i})
        assert np.ndim(actual) == 0
        assert actual == pytest.approx(expected)
    python, numpy = rows[r"$\mathbb{1}[c]$"]
    for c in (True, False):
        assert eval(python.strip("`"), {"c": c}) == int(c)
        assert eval(numpy.strip("`"), {"np": np, "c": c}) == int(c)
    np.testing.assert_array_equal(
        eval(numpy.strip("`"), {"np": np, "c": np.array([False, True])}), [0, 1])


def test_review_hand_examples_match_their_calculations():
    q, k = np.eye(2), np.array([[1., 2.], [3., 4.]])
    assert (q @ k).shape == (q @ k.T).shape
    assert (q @ k)[0, 1] == 2 and (q @ k.T)[0, 1] == q[0] @ k[1] == 3
    assert list(zip([2, 5], [4., 3.])) == [(2, 4.), (5, 3.)]
    assert [round(w - 0.1*g, 2) for w, g in zip([2, 5], [4., 3.])] == [1.6, 4.7]
    assert Decimal("0.4223") * 1 + Decimal("0.1554") * 0 + Decimal("0.4223") * 2 == Decimal("1.2669")
    assert round(ns.attention_loop(ns.ATT_Q, ns.ATT_K, ns.ATT_V)[0][0], 7) == 1.2669564
    p_c = ns.softmax_loop(ns.LS_LOGITS)[ns.LS_CORRECT]
    assert round(1 / p_c, 4) == 1.6667
    assert round(math.exp(ns.smoothed_ce_loop(ns.LS_LOGITS, ns.LS_CORRECT, ns.LS_EPS)), 4) == 1.9482


def test_cli_rejects_bad_input_cleanly():
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "formula", "nope"], cwd=ROOT, env=ENV,
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "invalid choice" in proc.stderr
    assert "empty and equals 0" in _cli("sigma", "5", "4")


# ============================================================ 3. teaching contract
SECTIONS = re.split(r"^## N\.(\d+) ", TEXT, flags=re.M)
SECTION_BODIES = {int(SECTIONS[i]): SECTIONS[i + 1].split("\n## ", 1)[0] for i in range(1, len(SECTIONS), 2)}
LABELS = ["**Prerequisites.**", "**In plain words.**", "> **Mental model:**", "**Say it aloud.**",
          "**How to think.**", "**Worked by hand.**", "**Python, line by line.**",
          "**Common mistake", "### ✅ Check yourself", "<details><summary>Worked solution</summary>"]


def test_units_are_numbered_and_each_has_all_seven_parts():
    assert sorted(SECTION_BODIES) == list(range(1, N_UNITS + 1))
    for number, body in SECTION_BODIES.items():
        for label in LABELS:
            assert label in body, (number, label)
        assert "**[run here]**" in body, number
        assert "**Definition" in body, number
        positions = [body.index(label) for label in LABELS[1:2] + LABELS[3:9]]
        assert positions == sorted(positions), number


def test_six_formula_units_cite_the_paper_and_run_their_transcript():
    expected = {17: ("softmax", "§3.2.1"), 18: ("attention", "Eq. 1"), 19: ("ffn", "Eq. 2"),
                20: ("pe", "§3.5"), 21: ("lrate", "Eq. 3"), 22: ("smoothing", "§5.4")}
    for number, (name, citation) in expected.items():
        body = SECTION_BODIES[number]
        assert f"notation_steps.py formula {name}" in body, number
        assert citation in body, number
        assert "within absolute tolerance 1e-12: True" in body, number
    paper = (ROOT / "paper/attention_is_all_you_need.txt").read_text(encoding="utf-8")
    for phrase in ["FFN(x) = max(0, xW1 + b1 )W2 + b2", "Attention(Q, K, V ) = softmax(",
                   "P E(pos,2i) = sin(pos/100002i/dmodel )", "label smoothing of value ϵls = 0.1",
                   "the weights on the", "pos is the position and i is the dimension",
                   "β1 = 0.9, β2 = 0.98 and ϵ = 10−9", "O(n2 · d)", "O(n · d2 )"]:
        assert phrase in paper, phrase


def test_reading_route_and_anchors_resolve():
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', TEXT))
    for target in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert target in anchors, target
    route = TEXT.split("## Reading route", 1)[1].split("\n<a id=", 1)[0]
    assert len(re.findall(r"^- \[N\.\d+ ", route, re.M)) == N_UNITS


def test_local_links_and_their_anchors_exist():
    body = FENCE.sub("", TEXT)
    for target, anchor in re.findall(r"\]\(([^)#\s]+)(?:#([^)]*))?\)", body):
        if "://" in target:
            continue
        path = LESSON.parent / target
        assert path.exists(), target
        if anchor and path.suffix == ".md":
            assert f'id="{anchor}"' in path.read_text(encoding="utf-8"), (target, anchor)


def test_every_cited_url_was_opened_and_checked():
    checked = (EVIDENCE / "sources_checked.md").read_text(encoding="utf-8")
    assert "NOT FOUND" not in checked
    body = FENCE.sub("", TEXT)
    urls = set(re.findall(r"https?://[^\s)>]+", body))
    assert len(urls) > 40
    for url in urls:
        base = url.split("#", 1)[0].rstrip(".,")
        if base == "https://numpy.org/doc/stable/reference/generated/":
            continue                                           # the directory named in source 15
        assert base in checked, url
    sources = TEXT.split("## Sources", 1)[1]
    for heading in ["**Primary sources**", "**Secondary sources to expand with**", "**Unverified claims**"]:
        assert heading in sources
    assert "2026-12-08" in sources
    assert TEXT.count("[from docs](") >= 45


def test_header_and_required_topics():
    assert TEXT.startswith("# Math Foundations 1E: Reading math notation")
    for label in ["> **Level:**", "> **Goal:**", "> **Code:**", "> **Time:**"]:
        assert label in TEXT[:3000]
    for phrase in ["x sub i", "zero", "transpose", "the sum from i equals one to n", "axis=1",
                   "the log of a product is the sum of the logs", "a list of $d$ real numbers",
                   "f after g", "arg max", "Kronecker", "the norm of x", "is proportional to",
                   "is drawn from", "partial L partial w", "grad L with respect to theta",
                   "big O of n squared", "(my estimate;", "[from docs]"]:
        assert phrase in TEXT, phrase


def test_no_stale_wording():
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job",
                   "when available"]:
        assert phrase not in lowered, phrase


def test_thread_audit_scores_full_marks():
    audit_spec = importlib.util.spec_from_file_location("thread_audit_for_notation",
                                                        ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(audit_spec)
    audit_spec.loader.exec_module(audit)
    result = audit.score_file(LESSON)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_lesson_reader_gate_uses_the_do_prediction():
    reader_spec = importlib.util.spec_from_file_location("lesson_reader_for_notation",
                                                         ROOT / "code/research/lesson.py")
    reader = importlib.util.module_from_spec(reader_spec)
    reader_spec.loader.exec_module(reader)
    sections = reader.split_sections(TEXT)
    index, prompt = reader.prediction_prompt(sections)
    assert "🔬" in sections[index].title and prompt.startswith("Prediction:")
    assert reader.lesson_id(LESSON) == "day0/math_foundations_1e_reading_math_notation"


def test_import_has_no_side_effects(tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    code = ("import importlib.util, sys;"
            f"spec = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r});"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
            "print(m.sigma(lambda i: i * i, 1, 4))")
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=ENV,
                          capture_output=True, text=True, check=True)
    assert proc.stdout == "30\n" and proc.stderr == ""
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ["open(", "write_text", "write_bytes", "mkdir", "savefig"]:
        assert forbidden not in source, forbidden
