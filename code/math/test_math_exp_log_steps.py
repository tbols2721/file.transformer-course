"""Tests for Math 1D (exponents, roots and logarithms) and its script exp_log_steps.py.

Three kinds of check:
1. every Python block and every script command quoted in the lesson still prints exactly the
   pasted output (and matches the saved author evidence);
2. independent numeric checks of every quantity the prose quotes, cross-checked against the
   standard library, fractions and numpy rather than against the script's own output;
3. edge cases and lesson structure (seven parts per section, links, figure, no import side effects).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/exp_log_steps.py"
LESSON = ROOT / "tutorial/00_math_foundations_1d_exponents_and_logarithms.md"
EVIDENCE = ROOT / "runs/math_exp_log_20261208"
REPAIR_RECORD = json.loads((EVIDENCE / "review_fix_20261208_transcripts.json").read_text())
FIGURE = ROOT / "tutorial/figures/math1d_growth.png"
TEXT = LESSON.read_text()
FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```\n", re.M | re.S)

spec = importlib.util.spec_from_file_location("exp_log_steps", SCRIPT)
els = importlib.util.module_from_spec(spec)
spec.loader.exec_module(els)

ENV = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")


def _blocks():
    """(kind, code, pasted) for every Python block and every shell command with pasted output."""
    fences = list(FENCE.finditer(TEXT))
    out = []
    for i, f in enumerate(fences):
        lang, body = f.group(1), f.group(2)
        nxt = fences[i + 1] if i + 1 < len(fences) else None
        between = TEXT[f.end():nxt.start()] if nxt else ""
        if lang == "python":
            assert nxt is not None and nxt.group(1) == "text" and "[run here]" in between
            out.append(("python", body, nxt.group(2)))
        elif lang == "bash" and nxt is not None and nxt.group(1) == "text" and between.strip() == "":
            out.append(("cli", body.strip(), nxt.group(2)))
    return out


BLOCKS = _blocks()
PY_BLOCKS = [b for b in BLOCKS if b[0] == "python"]
CLI_BLOCKS = [b for b in BLOCKS if b[0] == "cli"]


# --------------------------------------------------------------------------- transcripts
def test_block_counts():
    assert len(PY_BLOCKS) == 19
    assert len(CLI_BLOCKS) == 9


@pytest.mark.parametrize("index", range(len(PY_BLOCKS)))
def test_python_block_output_is_pasted_and_saved(index):
    _, code, pasted = PY_BLOCKS[index]
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert proc.stdout == pasted
    saved = [r for r in REPAIR_RECORD if r["kind"] == "python"][index]
    assert saved["code"] == code
    assert saved["output"] == pasted


@pytest.mark.parametrize("index", range(len(CLI_BLOCKS)))
def test_shell_command_output_is_pasted_and_saved(index):
    _, command, pasted = CLI_BLOCKS[index]
    proc = subprocess.run(["bash", "-c", command], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=300)
    if "2>&1" not in command:
        assert proc.returncode == 0 and proc.stderr == ""
    assert proc.stdout == pasted
    saved = [r for r in REPAIR_RECORD if r["kind"] == "cli"][index]
    assert saved["code"] == command
    assert saved["output"] == pasted


def test_script_subcommands_match_functions_and_lesson():
    quoted = {re.search(r"exp_log_steps\.py (\w+)", c).group(1): p
              for _, c, p in CLI_BLOCKS if "exp_log_steps.py" in c}
    assert set(quoted) == set(els.SHOW) | {"experiment"}
    for name, show in els.SHOW.items():
        assert show() == quoted[name]
    assert els.show_experiment(els.EXPERIMENT_PS) == quoted["experiment"]


def test_traceback_transcript_is_real():
    proc = subprocess.run([sys.executable, "-c", "import math; math.log(0)"],
                          capture_output=True, text=True)
    assert proc.returncode == 1
    assert proc.stderr.strip().endswith("ValueError: math domain error")
    pasted = next(p for _, c, p in CLI_BLOCKS if "math.log(0)" in c)
    assert pasted == proc.stderr


def test_lesson_reader_sees_matching_run_blocks():
    path = ROOT / "code/research/lesson.py"
    rspec = importlib.util.spec_from_file_location("lesson_reader_1d", path)
    reader = importlib.util.module_from_spec(rspec)
    rspec.loader.exec_module(reader)
    blocks = list(reader.run_blocks(TEXT))
    with_output = [b for b in blocks if b.expected]
    assert len(with_output) == len(CLI_BLOCKS)
    for block in with_output:
        m = re.search(r"exp_log_steps\.py (\w+)$", block.command.strip())
        if m and m.group(1) in els.SHOW:
            assert block.expected == els.SHOW[m.group(1)]()
    assert reader.lesson_id(LESSON) == "day0/math_foundations_1d_exponents_and_logarithms"


# --------------------------------------------------------------------------- powers
@pytest.mark.parametrize("base,exponent", [(3, 4), (2, 5), (10, 3), (5, 0), (7, 1), (0, 3), (-2, 4), (-2, 3)])
def test_power_by_loop_matches_builtin(base, exponent):
    assert els.power_by_loop(base, exponent) == base ** exponent == pow(base, exponent)


@pytest.mark.parametrize("base,exponent", [(2, -3), (10, -3), (5, -2), (Fraction(2, 3), -2)])
def test_negative_exponent_is_repeated_division(base, exponent):
    value = els.power_by_loop(base, exponent)
    assert isinstance(value, Fraction)
    assert value == Fraction(1) / Fraction(base) ** (-exponent)
    assert math.isclose(float(value), float(base) ** exponent)


def test_power_by_loop_edge_cases():
    with pytest.raises(TypeError):
        els.power_by_loop(2, 0.5)
    with pytest.raises(TypeError):
        els.power_by_loop(2, True)
    with pytest.raises(ZeroDivisionError):
        els.power_by_loop(0, -1)


def test_pattern_rows_give_zero_and_negative_exponents():
    rows = dict(els.pattern_rows(2, 4, -3))
    assert rows[0] == 1 and rows[1] == 2 and rows[-1] == Fraction(1, 2) and rows[-3] == Fraction(1, 8)
    for exponent, value in els.pattern_rows(10, 3, -3):
        assert value == Fraction(10) ** exponent
    with pytest.raises(ZeroDivisionError):
        els.pattern_rows(0, 2, -1)
    with pytest.raises(ValueError):
        els.pattern_rows(2, -1, 2)


def test_exponent_rules_quoted_in_lesson():
    assert 2 ** 3 * 2 ** 4 == 2 ** 7 == 128
    assert 2 ** 3 + 2 ** 4 == 24 != 2 ** 7
    assert 2 ** 3 * 3 ** 4 == 648 and 6 ** 7 == 279936
    assert Fraction(2 ** 6, 2 ** 2) == 2 ** 4 == 16 != 2 ** 3
    assert Fraction(2 ** 2, 2 ** 5) == Fraction(1, 8)
    assert (2 ** 3) ** 2 == 64 and 2 ** (3 ** 2) == 512 == 2 ** 3 ** 2
    assert (2 * 5) ** 3 == 2 ** 3 * 5 ** 3 == 1000
    assert (2 + 3) ** 2 == 25 and 2 ** 2 + 3 ** 2 == 13
    assert -3 ** 2 == -9 and (-3) ** 2 == 9
    assert 2 ^ 3 == 1 and 2 ^ 10 == 8 and 3 ^ 1 == 2
    assert 10 ** -2 * 10 ** 5 == pytest.approx(1000)


def test_scientific_notation_numbers():
    assert f"{63082496:.2e}" == "6.31e+07"
    assert 3.3e18 == 3.3 * 10 ** 18
    assert len(str(int(3.3e18))) == 19
    assert int(1e23) == 99999999999999991611392 != 10 ** 23
    assert f"{3.3e18 / 9.8e13:.3e}" == "3.367e+04"
    assert round(3.3e18 / 9.8e13 / 3600, 1) == 9.4
    assert round(2.3e19 / 3.3e18, 2) == 6.97
    assert 0.1 + 0.2 != 0.3 and math.isclose(0.1 + 0.2, 0.3)


def test_bits_and_binary_prefixes():
    assert 2 ** 8 == 256 and 2 ** 10 == 1024
    assert round(2 ** 30 / 10 ** 9 - 1, 3) == 0.074
    assert round(16e9 / 2 ** 30, 2) == 14.9
    assert int("1010", 2) == 10 and bin(10) == "0b1010"
    bits = next(k for k in range(64) if 2 ** k >= 50257)
    assert bits == 16 == math.ceil(math.log2(50257))


def test_roots_and_fractional_exponents():
    assert math.isqrt(17) == 4 and 4 * 4 <= 17 < 5 * 5
    big = (10 ** 20 + 1) ** 2
    assert math.isqrt(big) == 10 ** 20 + 1 and int(math.sqrt(big)) == 10 ** 20
    assert Fraction(3) ** 2 == 9  # 27 ** (2/3) by exact cube root 3, then squared
    assert 27 ** (2 / 3) != 9 and math.isclose(27 ** (2 / 3), 9)
    assert 64 ** (1 / 3) != 4 and math.cbrt(64) == 4.0 and math.cbrt(-8) == -2.0
    assert isinstance((-8) ** (1 / 3), complex)
    assert 64 ** 1 / 3 == pytest.approx(21.3333333) and 16 ** 1 / 2 == 8.0
    assert math.sqrt(2) ** 2 != 2


# --------------------------------------------------------------------------- growth and e
def test_growth_table_and_crossovers_independently():
    rows = els.growth_rows(els.GROWTH_NS)
    for n, lin, quad, exp in rows:
        assert (lin, quad, exp) == (10 * n, n * n, 1 << n)
    assert [n for n in range(1, 30) if 2 ** n <= n * n] == [2, 3, 4]
    assert [n for n in range(1, 30) if 2 ** n <= 10 * n] == [1, 2, 3, 4, 5]
    assert els.first_n_where_exponential_stays_ahead(lambda m: m * m) == 5
    assert els.first_n_where_exponential_stays_ahead(lambda m: 10 * m) == 6
    with pytest.raises(ValueError):
        els.first_n_where_exponential_stays_ahead(lambda m: 3 ** m, limit=10)


def test_doubling_rows():
    rows = els.doubling_rows(10)
    assert rows[-1] == (10, 1024, 1)
    assert all(up * down == 1024 for _, up, down in rows)
    assert 1000 / 2 ** 10 < 1 < 1000 / 2 ** 9


def test_float_overflow_versus_int():
    assert len(str(2 ** 1000)) == 302 == math.floor(1000 * math.log10(2)) + 1
    with pytest.raises(OverflowError):
        math.exp(1000)
    with pytest.raises(OverflowError):
        math.exp(710)
    assert math.isfinite(math.exp(709))
    with pytest.raises(OverflowError):
        2.0 ** 1024


def test_compound_rows_converge_then_break():
    rows = {n: (offset, scaled, value) for n, offset, scaled, value in els.compound_rows(els.COMPOUND_NS)}
    assert rows[2][2] == 2.25
    assert Fraction(5, 4) ** 4 == Fraction(244140625, 100000000)
    assert Fraction(4, 3) ** 3 == Fraction(64, 27)
    for n in (10, 100, 1000, 10 ** 6):
        assert rows[n][2] < math.e
    # Exact (1 + 1/n)**n is below e for every n; at 10**9 the float result already overshoots,
    # because the stored offset exceeds 1e-9.
    assert Fraction(1001, 1000) ** 1000 < Fraction(math.e)
    assert rows[10 ** 9][0] > 1e-9 and rows[10 ** 9][2] > math.e
    assert 0 < rows[10 ** 9][2] - math.e < 1e-6
    # The breakdown, explained by the stored offset.
    assert rows[10 ** 15][0] == 5 * 2.0 ** -52
    assert math.isclose(rows[10 ** 15][2], math.exp(rows[10 ** 15][1]), rel_tol=1e-12)
    assert round(rows[10 ** 15][2], 3) == 3.035
    assert rows[10 ** 16] == (0.0, 0.0, 1.0)
    assert 1 + 1e-16 == 1.0 and 1e-16 < 2.0 ** -53
    # An accurate route agrees with e: exp(n * log1p(1/n)).
    assert math.isclose(math.exp(10 ** 16 * math.log1p(1e-16)), math.e, rel_tol=1e-12)


# --------------------------------------------------------------------------- logarithms
@pytest.mark.parametrize("base,y,lib", [(2.0, 10.0, math.log2(10)), (10.0, 2.0, math.log10(2)),
                                       (math.e, 10.0, math.log(10)), (3.0, 81.0, 4.0)])
def test_log_by_table_brackets_library_value(base, y, lib):
    estimate, trace = els.log_by_table(base, y, 3)
    assert float(estimate) <= lib + 1e-12 < float(estimate) + 0.001
    assert all(power <= y for _, power in trace)
    assert [x for x, _ in trace] == sorted(x for x, _ in trace)


def test_log_by_table_edge_cases():
    with pytest.raises(ValueError):
        els.log_by_table(1.0, 5.0, 2)
    with pytest.raises(ValueError):
        els.log_by_table(2.0, 0.5, 2)
    estimate, _ = els.log_by_table(2.0, 1.0, 3)
    assert estimate == 0


def test_log_rules_and_change_of_base():
    assert math.log2(8 * 32) == math.log2(8) + math.log2(32) == 8
    assert math.log2(8 ** 4) == 4 * math.log2(8) == 12
    assert math.isclose(math.log(6), math.log(2) + math.log(3))
    assert not math.isclose(math.log(5), math.log(2) + math.log(3))
    assert round(10 * math.log10(2), 4) == 3.0103
    assert math.isclose(math.log(10) / math.log(2), math.log2(10))
    assert math.log(1000, 10) == 2.9999999999999996 and int(math.log(1000, 10)) == 2
    assert math.log10(1000) == 3.0
    assert round(math.log10(5), 5) == round(1 - math.log10(2), 5) == 0.69897
    assert 2 ** 3.3 < 10 < 2 ** 3.4


def test_logs_below_one_and_domain_errors():
    assert math.log2(0.5) == -1 and math.log2(0.25) == -2 and math.log10(0.001) == -3
    assert math.log(1) == 0
    for bad in (0, -1, -4):
        with pytest.raises(ValueError, match="math domain error"):
            math.log(bad)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.array([0.0, -1.0]))
    assert out[0] == -np.inf and np.isnan(out[1])


def test_underflow_numbers_independently():
    probs = list(els.UNDERFLOW_GROUP) * 100
    products = els.running_product(probs)
    assert products[-1] == 0.0
    assert next(i for i, v in enumerate(products, 1) if v == 0.0) == 368
    total = els.sum_of_logs(probs)
    assert math.isclose(total, 100 * math.log(0.0003), rel_tol=1e-12)
    assert math.isclose(total, math.fsum(math.log(p) for p in probs), rel_tol=1e-12)
    assert round(total / math.log(10), 2) == -352.29
    assert round(100 * (math.log10(3) - 4), 3) == -352.288
    # numpy cross-check of the log sum
    assert math.isclose(float(np.log(np.array(probs)).sum()), total, rel_tol=1e-12)
    assert 5e-324 == 2.0 ** -1074 and 2.0 ** -1074 / 2 == 0.0
    with pytest.raises(ValueError):
        els.sum_of_logs([0.5, 0.0])


@pytest.mark.parametrize("p", [0.5, 0.3, 0.25, 0.1, 0.01, 0.001, 1e-10])
def test_log_prediction_matches_loop_for_small_p(p):
    observed, last = els.underflow_count(p)
    assert last == 0.0
    assert observed == els.predicted_underflow_count(p)
    # independent statement of the prediction: smallest k with k*log(1/p) >= 1075*log(2)
    k = next(k for k in range(1, 5000) if k * math.log(1 / p) >= 1075 * math.log(2) - 1e-9)
    assert k == observed


@pytest.mark.parametrize("p", [0.6, 0.9])
def test_large_p_sticks_at_a_subnormal(p):
    observed, last = els.underflow_count(p)
    assert observed is None and 0 < last < 1e-322
    assert last * p == last  # rounding returns the same float: the product can never move


def test_underflow_count_edge_cases():
    for bad in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            els.underflow_count(bad)
        with pytest.raises(ValueError):
            els.predicted_underflow_count(bad)


def test_experiment_distinguishes_iteration_cap_from_fixed_point():
    # Reaching the cap is not evidence that the product will never reach zero.
    _, last = els.underflow_count(0.99)
    assert last * 0.99 < last
    row = els.show_experiment([0.99])
    assert "not zero after 20000 factors; still decreasing" in row
    assert "never" not in row and "stuck" not in row
    for p in (0.6, 0.9):
        _, last = els.underflow_count(p)
        assert last * p == last
        assert "never" in els.show_experiment([p])
        assert "stuck" in els.show_experiment([p])


def test_loss_bits_nats_and_perplexity():
    rows = els.neg_log_rows(els.LOSS_PS)
    for p, nats, bits, ppl in rows:
        assert math.isclose(nats, bits * math.log(2))
        assert math.isclose(ppl, 1 / p)
    assert [round(r[1], 3) for r in rows] == [0.105, 0.693, 2.303, 4.605]
    losses = [-math.log(p) for p in els.LOSS_PS]
    mean = sum(losses) / 4
    assert round(math.exp(mean), 3) == 6.866
    assert math.isclose(math.exp(mean), (1 / math.prod(els.LOSS_PS)) ** 0.25)
    assert round(sum(1 / p for p in els.LOSS_PS) / 4, 1) == 28.3
    assert round(math.log(50257), 2) == 10.82
    assert round(1 / math.log(2), 4) == 1.4427 and round(3 * math.log(2), 4) == 2.0794
    assert round(0.75 / math.log(2), 2) == 1.08


def test_softmax_cross_entropy_and_learning_rate():
    z = np.array([2.0, 1.0, 0.0])
    p = np.exp(z) / np.exp(z).sum()
    assert np.allclose(np.round(p, 3), [0.665, 0.245, 0.090])
    torch = pytest.importorskip("torch")
    loss = torch.nn.functional.cross_entropy(torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([0]))
    assert math.isclose(loss.item(), -math.log(p[0]), rel_tol=1e-6)
    lrate = 512 ** -0.5 * min(4000 ** -0.5, 4000 * 4000 ** -1.5)
    assert math.isclose(lrate, 1 / math.sqrt(512 * 4000)) and f"{lrate:.3e}" == "6.988e-04"
    q = np.exp([0.0, math.log(3)])
    assert np.allclose(q / q.sum(), [0.25, 0.75])


# --------------------------------------------------------------------------- structure
SECTION_LABELS = ["**Prerequisites.**", "**In plain words.**", "> **Mental model:**", "**Say it aloud.**",
                  "**How to think.**", "**Worked by hand.**", "**Python, line by line.**",
                  "**What each line does.**", "**Predict, then run.**", "**Common mistake",
                  "### ✅ Check yourself", "<details><summary>Worked solution</summary>"]


def test_every_section_has_the_seven_parts_in_order():
    sections = re.split(r"^## L\.\d+ ", TEXT, flags=re.M)[1:]
    assert len(sections) == 19
    for number, section in enumerate(sections, 1):
        section = section.split("\n## ")[0]
        positions = [section.find(label) for label in SECTION_LABELS]
        assert all(p >= 0 for p in positions), (number, SECTION_LABELS[positions.index(-1)])
        assert positions == sorted(positions), number
        assert "**[run here]**" in section


def test_reading_route_anchors_and_internal_links_exist():
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', TEXT))
    for target in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert target in anchors, target
    for rel, frag in re.findall(r"\]\(((?:\.\./)?[^)#\s]+\.md)(?:#([^)]+))?\)", TEXT):
        path = (LESSON.parent / rel).resolve()
        assert path.is_file(), rel
        if frag:
            assert f'<a id="{frag}"' in path.read_text(), (rel, frag)


def test_figure_is_present_and_reproducible(tmp_path):
    assert FIGURE.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "figures/math1d_growth.png" in TEXT
    (made,) = els.make_figures(tmp_path)
    assert made.name == FIGURE.name and made.stat().st_size > 10_000


def test_import_has_no_side_effects(tmp_path):
    code = ("import importlib.util as u; s=u.spec_from_file_location('m', %r); "
            "m=u.module_from_spec(s); s.loader.exec_module(m)" % str(SCRIPT))
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=ENV, check=True)
    assert list(tmp_path.iterdir()) == []


def test_reader_text_has_no_stale_wording():
    for phrase in ("the owner", "this assignment", "executor", "the integrator", "another job",
                   "when available", "powerful", "elegant", "it's worth noting"):
        assert phrase not in TEXT.lower(), phrase
