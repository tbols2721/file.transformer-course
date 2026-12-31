"""Verify every published example, CLI selection, and key mathematical controls."""
import ast
import contextlib
from fractions import Fraction as F
import importlib.util
import io
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/math1.py"
CHAPTER = ROOT / "tutorial/00_math_foundations_1_numbers_algebra_functions.md"
spec = importlib.util.spec_from_file_location("math1", SCRIPT)
math1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(math1)
TEXT = CHAPTER.read_text()
TICK = chr(96)
PATTERN = (
    r"\*\*In Python\.\*\* Item " + TICK + r"([^" + TICK + r"]+)" + TICK
    + r":\n\n" + TICK * 3 + r"python\n(.*?)\n" + TICK * 3
    + r"\n\n\*\*\[run here\]\*\*\n\n" + TICK * 3 + r"text\n(.*?)" + TICK * 3
)
EXAMPLES = {name: (code, output) for name, code, output in re.findall(PATTERN, TEXT, re.S)}


@pytest.mark.parametrize("name", list(math1.ITEMS))
def test_each_example_and_cli_match_published_output(name):
    code, expected = EXAMPLES[name]
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(code, f"textbook:{name}", "exec"), {})
    assert capture.getvalue() == expected
    assert math1.run_item(name) == expected
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--item", name],
                            capture_output=True, text=True, check=True)
    assert result.stdout == expected
    assert result.stderr == ""


def test_textbook_contract():
    assert set(EXAMPLES) == set(math1.ITEMS)
    assert len(EXAMPLES) == 32
    assert TEXT.count("<details><summary>Solutions</summary>") == 32
    assert len(re.findall(r"^\d\. ★", TEXT, re.M)) == 128
    labels = ["Definition.", "Why it exists / intuition.", "Worked example, by hand.",
              "In Python.", "Common mistakes.", "Where you will use this.", "Exercises."]
    for label in labels:
        assert TEXT.count("**" + label + "**") == 32
    for code, _ in EXAMPLES.values():
        assert ast.parse(code).body  # executable content, independent of line count
    # Each existing item must retain its own teaching stages. Aggregate counts
    # alone would allow a missing definition to be duplicated in another item.
    for name in math1.ITEMS:
        section = TEXT.split(f'<a id="{name}"></a>', 1)[1].split('<a id="', 1)[0]
        for label in labels:
            assert section.count("**" + label + "**") == 1, (name, label)
        assert "<details><summary>Solutions</summary>" in section
    assert "<!-- OUTPUT" not in TEXT
    assert "<!-- EXPERIMENT" not in TEXT
    assert TEXT.rstrip().endswith(
        "Next: [Math Foundations part 2 →](00_math_foundations_2_linear_algebra.md)")
    for name in EXAMPLES:
        assert f"](#{name})" in TEXT and f'<a id="{name}"></a>' in TEXT


# Independent exact arithmetic controls for the numeric exercises and examples.
# Proof exercises remain symbolic arguments in the textbook, not "proved by pytest".
@pytest.mark.parametrize("actual, expected", [
    (F(1, 10) + F(2, 10), F(3, 10)),
    (5*1000 + 0*100 + 8*10 + 3, 5083),
    (F(81, 10**6), F("0.000081")),
    (F(1, 2) + F(1, 8), F(5, 8)),
    (5 - (-4), 9), (-4**2, -16), (18/3*2, 12), (18/(3*2), 3),
    (F(54,72), F(3,4)), (F(3,8)+F(5,12), F(19,24)),
    (F(2,3)*F(3,4), F(1,2)), (F(3,8)*100, F("37.5")),
    (F("12.5")/100*240, 30), (F(7+45,10+90), F(13,25)),
    (3**2*3**4,729), (F(1,4)**F(1,2),0.5),
    ((3*10)**2/10**2,9), (math.sqrt(9+16),5), (math.sqrt(9)+math.sqrt(16),7),
    (2*(-2)**2-3*(-2)+1,15), ((26-5)/3,7),
    ((0**2,6**2), (6*0,6*6)), (math.floor(-7/3),-3), (math.ceil(-7/3),-2),
    (sorted({0,2,3}-{2,4}),[0,3]), (F(1,2)**2,F(1,4)),
    (sum(range(1,7)),21), (3*0-4,-4), (3*2-4,2),
    ((3-2)**2,1), ((10-4)/(3-1),3), (3*2+1,7),
    ((6+3,6-3),(9,3)), ((4+2*7)-2*7,4),
    ((-2)**2-4,0), ((5-5)**2-18,-18),
    ((4-2)**2,4), (abs(-4-6),10),
    (2**2,4), (1**2+1**2,2),
    (math.log2(32),5), (math.log10(0.01),-2),
    (math.log2(3-1)+math.log2(3+1),3),
    (-math.log2(F(1,8)),3), (-math.log(1),0),
    (sum(range(2,5)),9), (math.prod(range(2,5)),24),
    (sum(3*2**k for k in range(6)),189), (3*2**6,192),
    (F(1,3)**3/(1-F(1,3)),F(1,18)),
    (2*1+1,3), (2*3+1,7),
    (3**4,81), (math.comb(5,2),10),
    (math.factorial(4)//(math.factorial(2)**2),6),
    (math.sqrt(100-36),8), (math.hypot(6,8),10),
    ((1+2j)*(3-1j),5+5j), ((2j)**2,-4), ((-2j)**2,-4),
    (4**2,16), (8**2,64), (sum(range(1,5)),10),
])
def test_hand_arithmetic(actual, expected):
    assert actual == expected


@pytest.mark.parametrize("r", [F(-1,2), F(0), F(1,3), F(1,2), F(2), F(1)])
def test_geometric_formula_with_exceptional_ratio(r):
    for n in range(9):
        direct = sum((r**k for k in range(n)), F(0))
        formula = F(n) if r == 1 else (1-r**n)/(1-r)
        assert direct == formula


def test_exact_tail_and_dtype_saturation_are_distinct():
    rows = math1.geometric_rows()
    by_n = {row["terms"]: row for row in rows}
    for row in rows:
        n = row["terms"]
        assert F(row["exact_tail"]) == F(2)**(1-n) > 0
        assert F(row["exact_sum"]) + F(row["exact_tail"]) == 2
    assert by_n[24]["float32_gap"] == 2**-23
    assert by_n[25]["float32_gap"] == 0
    assert by_n[53]["float64_gap"] == 2**-52
    assert by_n[54]["float64_gap"] == 0
    saved = (ROOT / "runs/math/math1/experiment.txt").read_text()
    assert math1.experiment(save=False) == saved
    assert saved.strip() in TEXT


@pytest.mark.parametrize("counts", [[0], [-1], [1.5]])
def test_experiment_rejects_invalid_term_counts(counts):
    with pytest.raises(ValueError):
        math1.geometric_rows(counts)


def test_algebraic_and_geometric_controls():
    # Fixed deterministic grid: illustration of proved identities, not proof.
    x = np.arange(-8, 9, dtype=np.float64) / 2
    np.testing.assert_array_equal((2*x-3)*(x+4), 2*x*x+5*x-12)
    np.testing.assert_array_equal((x-2)**2+(x-6)**2, 2*(x-4)**2+8)
    np.testing.assert_array_equal(np.sqrt(x*x), np.abs(x))
    for angle in [0, np.pi/6, np.pi/2, -np.pi, 0.123]:
        c, s = np.cos(angle), np.sin(angle)
        u, v = 3*c-4*s, 3*s+4*c
        assert math.isclose(u*u+v*v, 25, rel_tol=0, abs_tol=1e-12)
        assert abs((3+4j)*np.exp(1j*angle) - (u+1j*v)) < 1e-12


def test_softmax_shift_and_log_loss_controls():
    z = np.array([0., np.log(2)])
    def softmax(scores):
        w = np.exp(scores-scores.max())
        return w/w.sum()
    np.testing.assert_allclose(softmax(z), [1/3,2/3], rtol=0, atol=1e-15)
    np.testing.assert_allclose(softmax(z+1000), softmax(z), rtol=0, atol=2e-14)
    p = np.array([0.5,0.25])
    assert -np.log2(p).sum() == -np.log2(p.prod()) == 3
    assert math.isclose(-np.log(p).sum(), 3*np.log(2), abs_tol=1e-15)
    assert F(1, 2)**2 < F(1, 2)  # counterexample, not a universal assertion


def test_recurrence_and_schedule_boundaries():
    x = F(0)
    for t in range(10):
        assert x == 4*(1-F(1,2)**t)
        x = x/2+2
    # At warmup, both branches match; before/after, the intended branch wins.
    width, warmup = 4, 4
    rate = lambda s: width**-0.5 * min(s**-0.5, s*warmup**-1.5)
    assert rate(1) == F(1,16)
    assert rate(4) == F(1,4)
    assert rate(16) == F(1,8)


def test_equation_practice_is_hidden_and_reproduced():
    section = TEXT.split('### 7. Variables, expressions and equations', 1)[1].split('<a id="inequalities">', 1)[0]
    taught, practice = section.split('**Exercises.**', 1)
    prompts, solutions = practice.split('<details><summary>Solutions</summary>', 1)
    for problem in [r"x=-3", r"4x+7=43", r"x^2=-4x", r"5(x-1)=2x+14", r"(t-2)x+4=10"]:
        assert problem in prompts
        assert problem not in taught
    # These new transfer answers must first occur in the collapsed solutions.
    for answer in ["19/3", "80/3", "6/(t-2)"]:
        assert answer not in taught + prompts
        assert answer in solutions
    code = solutions.split("```python\n", 1)[1].split("\n```", 1)[0]
    expected = solutions.split("```text\n", 1)[1].split("```", 1)[0]
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        exec(compile(code, "textbook:equation-practice", "exec"), {})
    assert captured.getvalue() == expected
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        math1.item_equation_practice()
    assert captured.getvalue() == expected
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--item", "equation-practice"],
                            capture_output=True, text=True, check=True)
    assert result.stdout == expected and result.stderr == ""


@pytest.mark.parametrize("actual, expected", [
    (2*(-3)**2-3*(-3)+1, 28), (F(43-7,4),9), (4*9+7,43),
    ((-4)**2,-4*(-4)), (F(14+5,5-2), F(19,3)),
    (5*(F(19,3)-1),F(80,3)), (2*F(19,3)+14,F(80,3)),
    (F(6,5-2),2), (F(6,6-2),F(3,2)),
])
def test_equation_transfer_exact_arithmetic(actual, expected):
    assert actual == expected
