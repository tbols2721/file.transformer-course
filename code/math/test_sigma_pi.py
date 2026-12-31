"""Exact arithmetic, boundary cases and executable teaching examples for Math 1F."""
import contextlib
from fractions import Fraction
import importlib.util
import io
from itertools import product
from math import isclose, log2, prod
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("sigma_pi", Path(__file__).with_name("sigma_pi.py"))
lesson = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lesson)


@pytest.mark.parametrize("lo,hi,expected", [(2, 4, [2, 3, 4]), (3, 3, [3]), (4, 3, []),
                                           (-3, -1, [-3, -2, -1]), (0, 0, [0]), (2, -4, [])])
def test_inclusive_bounds(lo, hi, expected):
    assert list(lesson.inclusive_indices(lo, hi)) == expected


@pytest.mark.parametrize("bad", [True, False, 1.0, "2", None, Fraction(1, 2)])
def test_invalid_bounds_do_not_silently_coerce(bad):
    with pytest.raises(TypeError):
        lesson.inclusive_indices(bad, 3)
    with pytest.raises(TypeError):
        lesson.inclusive_indices(1, bad)


@pytest.mark.parametrize("values", [[], [0], [4], [2, 3, 4], [-2, 0, 5], [-2, 3, -4],
                                    [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)]])
def test_every_prefix_has_the_claimed_invariant(values):
    sum_states = lesson.fold_trace(iter(values), "sum")
    product_states = lesson.fold_trace(iter(values), "product")
    assert sum_states == [sum(values[:k]) for k in range(len(values) + 1)]
    assert product_states == [prod(values[:k]) for k in range(len(values) + 1)]


def test_bad_operation_is_not_interpreted_as_a_product():
    with pytest.raises(ValueError):
        lesson.fold_trace([], "multiply")


def test_shift_preserves_terms_for_negative_single_and_empty_bounds():
    for lo, hi in product(range(-5, 6), repeat=2):
        original = [(i, i * i) for i in lesson.inclusive_indices(lo, hi)]
        shifted = [(j + lo, (j + lo) ** 2) for j in range(max(0, hi - lo + 1))]
        assert original == shifted
    assert sum(i * i for i in range(2, 5)) != sum(j * j for j in range(3))


def test_dependent_bound_swap_preserves_pairs_and_values():
    for n in range(9):
        rows = [(i, j) for i in range(1, n + 1) for j in range(1, i + 1)]
        columns = [(i, j) for j in range(1, n + 1) for i in range(j, n + 1)]
        assert len(rows) == len(set(rows)) == n * (n + 1) // 2
        assert set(rows) == set(columns)
        assert sum(10 * i + j for i, j in rows) == sum(10 * i + j for i, j in columns)
    assert sum([11, 21, 22, 31, 32, 33]) == 150
    assert sum(sum(row) for row in [[2, 5, 1], [4, 3, 6]]) == 21
    assert sum(sum(range(i)) for i in range(1, 5)) == 10


def test_constant_rules_and_counterexamples_with_exact_signed_values():
    for values in product(range(-2, 3), repeat=3):
        for c in range(-2, 3):
            assert sum(c * x for x in values) == c * sum(values)
            assert prod(c * x for x in values) == c ** len(values) * prod(values)
    assert sum(x ** 2 for x in [2, 3, 4]) == 29 != 81 == sum([2, 3, 4]) ** 2
    assert prod([2, 3]) + prod([5, 7]) == 41 != 70 == prod([7, 10])


def test_probability_identity_domain_and_empty_case():
    probabilities = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)]
    assert prod(probabilities) == Fraction(3, 32)
    assert isclose(sum(-log2(p) for p in probabilities), -log2(Fraction(3, 32)), abs_tol=1e-14)
    assert prod([Fraction(1, 3), Fraction(1), Fraction(1, 2)]) == Fraction(1, 6)
    assert -log2(1) == 0
    assert prod([]) == 1 and sum([]) == 0
    with pytest.raises(ValueError):
        log2(0)
    with pytest.raises(ZeroDivisionError):
        sum([]) / len([])


def test_explicit_float_loop_has_the_documented_order_effect():
    assert lesson.fold_trace([1e16, -1e16, 1.0], "sum")[-1] == 1.0
    assert lesson.fold_trace([1e16, 1.0, -1e16], "sum")[-1] == 0.0


def test_published_output_blocks_are_actual_example_output():
    text = (ROOT / "tutorial/00_math_foundations_1f_sigma_pi.md").read_text()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for name, example in lesson.EXAMPLES.items():
            print(f"=== {name} ===")
            example()
    for block in re.findall(r"```text\n(.*?)```", text, re.S):
        assert block.strip() in output.getvalue(), block


def test_python_teaching_fences_execute_as_one_reading_session():
    text = (ROOT / "tutorial/00_math_foundations_1f_sigma_pi.md").read_text()
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in re.findall(r"```python\n(.*?)```", text, re.S):
            exec(compile(block, "Math 1F teaching example", "exec"), namespace)
    assert namespace["total"] == 9
    assert namespace["product"] == 24
    assert namespace["original"] == namespace["shifted"] == [4, 9, 16]
    assert namespace["wrong"] == [0, 1, 4]
    assert namespace["row_totals"] == [8, 13]
    assert namespace["likelihood"] == Fraction(3, 32)


def test_new_lesson_is_catalogued_without_changing_existing_headings():
    hub = (ROOT / "tutorial/00_START_HERE.md").read_text()
    assert "](00_math_foundations_1f_sigma_pi.md)" in hub
    assert "](00_math_foundations_1f_sigma_pi.md)" in (ROOT / "tutorial/38_study_guide.md").read_text()
    assert "](00_math_foundations_1f_sigma_pi.md)" in (ROOT / "tutorial/00_cheat_sheet.md").read_text()
    assert "](tutorial/00_math_foundations_1f_sigma_pi.md)" in (ROOT / "README.md").read_text()
    assert (ROOT / "tutorial/figures/math/sigma_pi.png").is_file()


def test_thread_audit_scores_full_marks_and_reader_wording_is_current():
    spec = importlib.util.spec_from_file_location("thread_audit_for_sigma_pi",
                                                  ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    path = ROOT / "tutorial/00_math_foundations_1f_sigma_pi.md"
    result = audit.score_file(path)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]
    lowered = path.read_text().lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job",
                   "when available"]:
        assert phrase not in lowered, phrase
    assert "runs/" not in lowered, "reader paths belong under work/"


def test_terminal_reader_discovers_local_examples_with_complete_output_and_aligned_log():
    spec = importlib.util.spec_from_file_location("sigma_pi_reader", ROOT / "code/research/lesson.py")
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    path = ROOT / "tutorial/00_math_foundations_1f_sigma_pi.md"
    text = path.read_text()
    identifier = reader.lesson_id(path)
    assert identifier == "day0/math_foundations_1f_sigma_pi"
    assert reader.catalogue(ROOT)[identifier] == path
    assert f"{reader.work_path(ROOT, identifier).relative_to(ROOT)}/log.md" in text
    blocks = list(reader.run_blocks(text))
    expected_examples = []
    for block in blocks:
        assert not block.spark, "These CPU examples must not become remote SSH commands"
        assert reader.risk_reason(block) == "", "CPU examples must not ask for the GPU lock confirmation"
        if not block.expected:
            assert "-m pytest code/math/test_sigma_pi.py" in block.command
            continue
        name = block.command.rsplit("--example ", 1)[-1].strip()
        expected_examples.append(name)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print(f"=== {name} ===")
            lesson.EXAMPLES[name]()
        assert output.getvalue().strip() == block.expected.strip()
    assert set(expected_examples) == set(lesson.EXAMPLES)
