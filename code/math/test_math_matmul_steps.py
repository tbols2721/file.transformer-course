"""Tests for Math 2A (lists to matrix multiplication) and its script matmul_steps.py.

What these tests establish:
* every Python block in the lesson is byte-identical to the script's snippet, runs in a fresh
  process, and prints exactly the output pasted under it (and saved under runs/);
* the hand-traced tables in the lesson agree with independent computations;
* the plain-Python helpers agree with NumPy (and PyTorch for the linear layer) on many inputs,
  count m*n*p multiplications, and refuse bad shapes with readable errors;
* the lesson keeps its seven-part structure in every numbered section;
* importing the module prints nothing and writes nothing.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/matmul_steps.py"
BOOK = ROOT / "tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md"
EVIDENCE = ROOT / "runs/math_matmul_20261208"
spec = importlib.util.spec_from_file_location("matmul_steps", SCRIPT)
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
TEXT = BOOK.read_text(encoding="utf-8")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.M | re.S)
FENCES = [(m.group(1), m.group(2), m.start()) for m in FENCE.finditer(TEXT)]
ENV = {**os.environ, "OMP_NUM_THREADS": "4"}


def cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=300)


def units_in_lesson() -> dict[str, tuple[str, str]]:
    """Map unit name -> (python block before its run command, text block after it)."""
    found: dict[str, tuple[str, str]] = {}
    for idx, (lang, body, start) in enumerate(FENCES):
        m = re.fullmatch(r"OMP_NUM_THREADS=4 \.venv/bin/python code/math/matmul_steps\.py --unit ([\w-]+)\n", body)
        if lang != "bash" or not m:
            continue
        name = m.group(1)
        assert name not in found, f"unit {name} is run twice in the lesson"
        prev_end = FENCES[idx - 1][2] + len(FENCES[idx - 1][1]) if idx else 0
        assert "**[run here]**" in TEXT[prev_end:start], f"{name}: missing [run here] label"
        code = next(b for lg, b, _ in reversed(FENCES[:idx]) if lg == "python")
        lang_after, out, _ = FENCES[idx + 1]
        assert lang_after == "text", f"{name}: no pasted output after the command"
        found[name] = (code.rstrip("\n"), out)
    return found


UNITS = units_in_lesson()
EVIDENCE_OUT = json.loads((EVIDENCE / "examples.json").read_text())


def test_every_unit_appears_once_in_lesson_order():
    assert list(UNITS) == list(ms.EXAMPLES)
    python_blocks = [b.rstrip("\n") for lg, b, _ in FENCES if lg == "python"]
    # Every Python block in the lesson is one of the verified snippets: none is left untested.
    assert python_blocks == list(ms.EXAMPLES.values())


@pytest.mark.parametrize("name", list(ms.EXAMPLES))
def test_lesson_block_runs_as_written_and_matches_pasted_output(name):
    code, pasted = UNITS[name]
    assert code == ms.EXAMPLES[name]
    # Run the block copied from the lesson, not the script's copy, in a fresh process.
    run = subprocess.run([sys.executable, "-u", "-c", code], cwd=ROOT, env=ENV, timeout=300,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert (run.returncode != 0) == (name in ms.TRACEBACK_UNITS)
    assert run.stdout == pasted
    via_cli = cli("--unit", name)
    assert via_cli.returncode == 0 and via_cli.stderr == "" and via_cli.stdout == pasted
    assert EVIDENCE_OUT[name] == pasted
    assert not any(line != line.rstrip() for line in pasted.splitlines()), "trailing whitespace"


def _block_after(command: str) -> str:
    for idx, (lang, body, _) in enumerate(FENCES):
        if lang == "bash" and body.strip() == command:
            return FENCES[idx + 1][1]
    raise AssertionError(f"command not found in lesson: {command}")


def test_list_and_experiment_transcripts_match_cli_and_evidence():
    base = "OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py"
    assert _block_after(base + " --list") == cli("--list").stdout == "\n".join(ms.EXAMPLES) + "\n"
    exp = cli("--experiment").stdout
    assert _block_after(base + " --experiment") == exp == (EVIDENCE / "experiment.txt").read_text()
    one = cli("--experiment", "--shape", "3", "5", "2").stdout
    assert _block_after(base + " --experiment --shape 3 5 2") == one
    assert one == (EVIDENCE / "experiment_shape_3_5_2.txt").read_text()


def test_experiment_counts_are_mnp_and_chain_costs_24_versus_36():
    rows = [l.split() for l in ms.experiment().splitlines()[1:-1]]
    assert len(rows) == len(ms.DEFAULT_SHAPES)
    for (m, n, p), row in zip(ms.DEFAULT_SHAPES, rows):
        counted, predicted, same = int(row[-3]), int(row[-2]), row[-1]
        assert counted == predicted == m * n * p and same == "True"
    assert ms.experiment().splitlines()[-1].endswith("(AB)C counted 24, A(BC) counted 36, same result True")
    # Independent arithmetic for the chain: (2x3)(3x2) then (2x2)(2x3); versus (3x2)(2x3) then (2x3)(3x3).
    assert 2 * 3 * 2 + 2 * 2 * 3 == 24 and 3 * 2 * 3 + 2 * 3 * 3 == 36
    bad = cli("--experiment", "--shape", "0", "2", "2")
    assert bad.returncode != 0 and "positive" in bad.stderr


# ---------------------------------------------------------------- hand traces in the lesson


def section(anchor: str) -> str:
    start = TEXT.index(f'<a id="{anchor}"></a>')
    end = TEXT.find("<a id=", start + 10)
    return TEXT[start:end]


def bold_numbers(table_text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\*\*(-?\d+(?:\.\d+)?)\*\*", table_text)]


def test_hand_traced_tables_agree_with_independent_computation():
    A = [[1, 2, 0], [0, 1, -1]]
    B = [[1, 0], [0, 1], [2, 3]]
    matmul_table = section("matmul").split("**By hand.**")[1].split("**In Python.**")[0]
    assert bold_numbers(matmul_table) == np.array(A).dot(np.array(B)).ravel().tolist() == [1, 2, -2, -2]
    matvec_table = section("matvec").split("**By hand.**")[1].split("**In Python.**")[0]
    assert bold_numbers(matvec_table) == (np.array([[1, 2, 0], [-1, 0, 3]]) @ np.array([2, -1, 4])).tolist()
    Q = np.array([[1, 0], [0, 1], [1, 1]])
    K = np.array([[1, 0], [1, 1], [-1, 2]])
    att_table = section("attention").split("**By hand.**")[1].split("Read it aloud")[0]
    assert bold_numbers(att_table) == (Q @ K.T).ravel().tolist()
    lin_table = section("linear").split("**By hand.**")[1].split("**In Python.**")[0]
    W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])
    assert bold_numbers(lin_table) == (W @ np.array([2.0, 1.0, 3.0]) + np.array([0.5, -1.0])).tolist()
    dot_table = section("dot").split("**By hand.**")[1].split("**In Python.**")[0]
    assert "14 + 18 = 32" in dot_table and ms.dot([1, 2, 3], [4, 5, 6]) == 32
    meaning = section("dot-meaning")
    for b, value in (((4, 2), 10), ((-1, 2), 0), ((-2, -1), -5), ((3, -1), 5)):
        assert ms.dot((2, 1), b) == value and f"| {value} |" in meaning
    # Same-direction and opposite values equal plus/minus the product of lengths (Cauchy-Schwarz equality).
    assert math.isclose(ms.dot((2, 1), (4, 2)), ms.norm((2, 1)) * ms.norm((4, 2)))
    assert math.isclose(ms.dot((2, 1), (-2, -1)), -ms.norm((2, 1)) ** 2)


def test_worked_solutions_numbers():
    assert ms.dot([2, -1, 3], [4, 5, -2]) == -3
    assert ms.norm([1, 2, 2]) == 3 and ms.norm([2, 4, 4]) == 6
    assert math.isclose(ms.cosine_similarity([1, 1], [1, 0]), 1 / math.sqrt(2))
    assert ms.matvec([[2, 0], [1, -1], [0, 3]], [4, 5]) == [8, -1, 15]
    assert ms.matmul([[1, 2], [3, 4]], [[5, 0], [6, 1]]) == [[17, 2], [39, 4]]
    assert ms.matmul([[1, 0, 2], [-1, 3, 1]], [[3, 1], [2, 1], [1, 0]])[1][0] == 4
    assert ms.transpose([[1, -1], [0, 2], [5, 7]]) == [[1, 0, 5], [-1, 2, 7]]
    assert (np.array([[1, 0], [0, 2]]) * np.array([[3, 4], [5, 6]])).tolist() == [[3, 0], [0, 12]]
    assert ms.matmul([[1, 0], [0, 2]], [[3, 4], [5, 6]]) == [[3, 4], [10, 12]]
    assert ms.matmul([[2, 0], [0, 3]], [[5, 0], [0, 7]]) == ms.matmul([[5, 0], [0, 7]], [[2, 0], [0, 3]])
    assert 10 * 20 * 30 == 6000 and 32 * 768 * 3072 == 75_497_472
    S = np.array([[1, 0], [0, 1], [1, 1]]) @ np.array([[1, 0], [1, 1], [-1, 2], [2, 0]]).T
    assert S.shape == (3, 4) and S[:, 3].tolist() == [2, 0, 2]
    assert ms.matmul_shape((4, 1), (1, 4)) == (4, 4) and ms.matmul_shape((1, 4), (4, 1)) == (1, 1)
    with pytest.raises(ValueError):
        ms.matmul_shape((3, 5), (3, 5))


# ---------------------------------------------------------------- helpers versus NumPy / torch


@pytest.mark.parametrize("seed", range(6))
def test_helpers_match_numpy_on_random_integer_inputs(seed):
    rng = np.random.default_rng(seed)
    m, n, p = (int(x) for x in rng.integers(1, 6, size=3))
    A = rng.integers(-5, 6, size=(m, n))
    B = rng.integers(-5, 6, size=(n, p))
    x = rng.integers(-5, 6, size=n)
    y = rng.integers(-5, 6, size=n)
    C, count = ms.matmul_counting(A.tolist(), B.tolist())
    assert C == (A @ B).tolist() and count == m * n * p
    assert ms.matvec(A.tolist(), x.tolist()) == (A @ x).tolist()
    assert ms.dot(x.tolist(), y.tolist()) == int(x @ y) == int(np.dot(x, y))
    assert ms.vector_add(x.tolist(), y.tolist()) == (x + y).tolist()
    assert ms.vector_scale(3, x.tolist()) == (3 * x).tolist()
    assert ms.transpose(A.tolist()) == A.T.tolist()
    assert ms.transpose(ms.transpose(A.tolist())) == A.tolist()
    assert ms.matmul(ms.identity(m), A.tolist()) == A.tolist() == ms.matmul(A.tolist(), ms.identity(n))
    assert ms.add_bias_rows(A.tolist(), x.tolist()) == (A + x).tolist()
    # (AB)^T = B^T A^T
    assert ms.transpose(C) == ms.matmul(ms.transpose(B.tolist()), ms.transpose(A.tolist()))
    if np.any(x) and np.any(y):
        assert math.isclose(ms.cosine_similarity(x, y),
                            float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), abs_tol=1e-12)
        assert math.isclose(ms.norm(x), float(np.linalg.norm(x)))


def test_ab_differs_from_ba_and_star_is_elementwise():
    A, B = [[1, 2], [3, 4]], [[0, 1], [1, 0]]
    assert ms.matmul(A, B) == [[2, 1], [4, 3]] and ms.matmul(B, A) == [[3, 4], [1, 2]]
    assert (np.array(A) * np.array(B)).tolist() == [[0, 2], [3, 0]] != ms.matmul(A, B)


def test_torch_linear_with_set_weights_equals_hand_and_batch():
    torch = pytest.importorskip("torch")
    W = [[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]]
    b = [0.5, -1.0]
    X = [[2.0, 1.0, 3.0], [1.0, 0.0, 0.0], [0.0, 2.0, -2.0], [1.0, 1.0, 1.0]]
    layer = torch.nn.Linear(3, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(W))
        layer.bias.copy_(torch.tensor(b))
    hand = [ms.vector_add(ms.matvec(W, row), b) for row in X]
    assert hand == layer(torch.tensor(X)).tolist() == [[6.5, -0.5], [1.0, 0.0], [-5.5, 0.0], [2.0, -0.5]]
    assert ms.add_bias_rows(ms.matmul(X, ms.transpose(W)), b) == hand


# ---------------------------------------------------------------- edge cases: clear refusals


def test_bad_shapes_raise_readable_errors():
    with pytest.raises(ValueError, match="length mismatch: 3 entries versus 2"):
        ms.dot([1, -2, 2], [10, 20])
    with pytest.raises(ValueError, match="length mismatch"):
        ms.vector_add([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="row 1 has length 2, but row 0 has length 3"):
        ms.shape_of([[1, 2, 3], [4, 5]])
    with pytest.raises(ValueError, match="at least one row"):
        ms.shape_of([])
    with pytest.raises(ValueError, match="A has 3 columns but x has 2 entries"):
        ms.matvec([[1, 2, 0], [-1, 0, 3]], [2, -1])
    with pytest.raises(ValueError, match=r"inner sizes differ: \(2, 3\) @ \(2, 3\) needs 3 == 2"):
        ms.matmul([[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="zero vector"):
        ms.cosine_similarity([0, 0], [1, 2])
    with pytest.raises(ValueError, match="length mismatch"):
        ms.add_bias_rows([[1, 2, 3]], [1, 2])
    assert ms.shape_of([[1], [2], [3]]) == (3, 1) and ms.shape_of([[]]) == (1, 0)
    # zip silently truncates; the helpers do not.
    assert [a + b for a, b in zip([1, -2, 2], [10, 20])] == [11, 18]


# ---------------------------------------------------------------- structure, figures, side effects


def test_each_numbered_section_has_all_seven_parts():
    sections = re.split(r"^## 2A\.\d+ ", TEXT, flags=re.M)[1:]
    assert len(sections) == 22
    labels = ["In plain words.", "Say it aloud.", "How to think.", "By hand.", "In Python.",
              "Common mistake.", "Check yourself."]
    for number, body in enumerate(sections, 1):
        body = re.split(r"^## ", body, flags=re.M)[0]
        assert "> **Mental model:**" in body, number
        positions = []
        for label in labels:
            # 2A.13 shows the failing code before stating the rule, so its In Python comes first.
            assert f"**{label}**" in body, (number, label)
            assert body.split(f"**{label}**", 1)[1].split("\n**", 1)[0].strip(), (number, label)
            positions.append(body.index(f"**{label}**"))
        if number != 13:
            assert positions == sorted(positions), number
        assert "<details><summary>Worked solution" in body, number


def test_researcher_blocks_and_links():
    assert re.search(r"^## 🔬 Do", TEXT, re.M) and re.search(r"^## 📓 Act", TEXT, re.M)
    assert "work/day0/math_foundations_2a_lists_to_matrix_multiplication/" in TEXT
    for anchor in ["vectors", "arithmetic", "dot", "norms", "matrices", "matvec", "matmul",
                   "transpose", "identity", "batches", "contractions", "do"]:
        assert f"00_math_foundations_2_linear_algebra.md#{anchor}" in TEXT
        assert f'<a id="{anchor}"></a>' in (ROOT / "tutorial/00_math_foundations_2_linear_algebra.md").read_text()
    for target in re.findall(r"\]\((figures/[^)]+)\)", TEXT):
        assert (ROOT / "tutorial" / target).is_file()
    for word in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert word not in TEXT.lower()


def test_figures_are_written_only_where_asked(tmp_path):
    paths = ms.make_figures(tmp_path)
    assert sorted(p.name for p in paths) == ["math2a_dot_directions.png", "math2a_matmul_entry.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and p.stat().st_size < 200_000


def test_import_has_no_side_effects(tmp_path):
    code = ("import importlib.util as u; s=u.spec_from_file_location('m', %r); "
            "m=u.module_from_spec(s); s.loader.exec_module(m)" % str(SCRIPT))
    run = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=ENV,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stdout == "" and run.stderr == ""
    assert list(tmp_path.iterdir()) == []
