"""Tests for code/math/primes.py and the Math 1B prime-numbers lesson.

Three kinds of check:
1. The functions are correct: implementations are cross-checked against each other,
   against math.gcd / math.lcm, against known prime counts, and on edge cases.
2. The lesson stays in step with the code: every `primes.py` command quoted in the
   lesson prints exactly the pasted transcript, and every Python block in the lesson
   runs as written, in a fresh interpreter, and prints exactly its pasted output.
3. The lesson keeps its teaching contract: seven parts per section, Do and Act blocks,
   working anchors, a full thread-audit score, and an import with no side effects.
"""
from __future__ import annotations

import importlib.util
import contextlib
import io
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/primes.py"
LESSON = ROOT / "tutorial/00_math_foundations_1b_prime_numbers.md"
TEXT = LESSON.read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("primes_lesson_module", SCRIPT)
primes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(primes)

FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```\n", re.M | re.S)
FENCES = list(FENCE.finditer(TEXT))


def _paired_blocks(language: str):
    """(code, pasted output, label text) for each `language` fence followed by a text fence.

    The label text is the prose between this fence and its output (Python blocks put
    their label there) plus the prose just before this fence (command blocks do).
    """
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
CLI_BLOCKS = [(code.strip(), out, between) for code, out, between in _paired_blocks("bash")
              if "code/math/primes.py" in code]
ENV = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")

KNOWN_PRIMES_BELOW_100 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                          53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


# ============================================================ 1. correctness
def test_three_primality_tests_agree_with_each_other_and_the_sieve():
    sieved = set(primes.sieve(3000))
    for n in range(0, 3001):
        expected = n in sieved
        assert primes.is_prime_naive(n) is expected, n
        assert primes.is_prime_sqrt(n) is expected, n
        assert primes.is_prime(n) is expected, n


def test_sieve_matches_known_list_and_counted_sieve():
    assert primes.sieve(100) == KNOWN_PRIMES_BELOW_100
    for limit in [0, 1, 2, 3, 4, 29, 30, 31, 97, 1000, 4096]:
        counted, _ = primes.sieve_counted(limit)
        assert counted == primes.sieve(limit), limit


@pytest.mark.parametrize(("x", "count"), [(10, 4), (100, 25), (1000, 168), (10000, 1229),
                                          (100000, 9592), (1000000, 78498)])
def test_known_prime_counts(x, count):
    assert primes.prime_count(x) == count


def test_prime_count_ten_million_matches_lesson_table():
    assert primes.prime_count(10 ** 7) == 664579


def test_division_counts_follow_the_lesson_rules():
    # naive: a prime n costs n - 2; sqrt: isqrt(n) - 1; odd: 1 + number of odd d in 3..isqrt(n)
    for n in [97, 101, 7919, 1000003]:
        root = math.isqrt(n)
        assert primes.trial_division(n, "naive") == (True, n - 2, None)
        assert primes.trial_division(n, "sqrt") == (True, root - 1, None)
        assert primes.trial_division(n, "odd") == (True, 1 + len(range(3, root + 1, 2)), None)
    assert primes.trial_division(91, "odd") == (False, 4, 7)
    assert primes.trial_division(1000001, "naive") == (False, 100, 101)
    assert primes.trial_division(2, "odd") == (True, 0, None)
    assert primes.trial_division(1, "naive") == (False, 0, None)


def test_float_bound_failures_are_real():
    n = 67108865 ** 2 - 1
    assert primes.float_root_bound(n) == math.isqrt(n) + 1
    p = 9007199254740997
    assert primes.float_root_bound(p * p) == p - 1 == math.isqrt(p * p) - 1
    assert primes.float_root_bound(10 ** 16 - 1) == 10 ** 8 and math.isqrt(10 ** 16 - 1) == 10 ** 8 - 1


def test_p_above_two_to_the_53_is_prime():
    # The lesson relies on this; trial division takes about a second on the laptop.
    result = primes.trial_division(9007199254740997, "odd")
    assert result.prime and result.divisions == 47453133


def test_factorization_round_trips_and_factors_are_prime():
    for n in range(1, 20001):
        factors = primes.prime_factors(n)
        assert math.prod(factors) == n
        assert factors == sorted(factors)
        assert all(primes.is_prime(p) for p in factors)
        assert primes.from_factorization(primes.factorization(n)) == n
    assert primes.prime_factors(1) == []
    assert primes.factorization(360) == {2: 3, 3: 2, 5: 1}
    assert primes.format_factorization(360) == "2^3 * 3^2 * 5"
    assert primes.prime_factors(30031) == [59, 509]
    assert primes.prime_factors(2 ** 31 - 1) == [2 ** 31 - 1]


def test_gcd_lcm_against_math_and_each_other():
    for a in range(0, 150):
        for b in range(0, 150):
            assert primes.gcd(a, b) == math.gcd(a, b)
            assert primes.lcm(a, b) == math.lcm(a, b)
            if a and b:
                assert primes.gcd_from_factorizations(a, b) == math.gcd(a, b)
                assert primes.lcm_from_factorizations(a, b) == math.lcm(a, b)
                assert primes.gcd(a, b) * primes.lcm(a, b) == a * b
    big_a = 314159265358979323846264338327
    big_b = 271828182845904523536028747135
    assert primes.gcd(big_a, big_b) == math.gcd(big_a, big_b) == 1
    assert len(primes.gcd_steps(big_a, big_b)) == 56
    assert primes.gcd_steps(1071, 462) == [(1071, 462, 2, 147), (462, 147, 3, 21), (147, 21, 7, 0)]


def test_divides_and_divisors():
    assert primes.divides(3, 12) and not primes.divides(5, 12)
    assert primes.divides(7, 0) and primes.divides(0, 0) and not primes.divides(0, 5)
    assert primes.divides(-3, 12)
    assert primes.divisors(36) == [1, 2, 3, 4, 6, 9, 12, 18, 36]
    assert primes.divisors(1) == [1]
    for n in range(1, 400):
        assert (len(primes.divisors(n)) == 2) is primes.is_prime(n)


def test_euclid_numbers_and_modular_helpers():
    rows = primes.euclid_numbers(7)
    assert [r[1] for r in rows] == [3, 7, 31, 211, 2311, 30031, 510511]
    assert rows[5][2] == [59, 509] and rows[6][2] == [19, 97, 277]
    for listed, number, factors in rows:
        assert all(number % p == 1 for p in listed)
        assert not set(factors) & set(listed)
    assert primes.congruent(14, 2, 12) and primes.congruent(-3, 2, 5) and not primes.congruent(10, 3, 4)
    table5 = primes.mod_table(5, "mul")
    assert all(1 in table5[a] for a in range(1, 5))
    table6 = primes.mod_table(6, "mul")
    assert [a for a in range(1, 6) if 1 not in table6[a]] == [2, 3, 4]


@pytest.mark.parametrize("func", ["is_prime_naive", "is_prime_sqrt", "is_prime", "sieve",
                                  "prime_count", "divisors", "prime_factors", "factorization"])
def test_negative_inputs_rejected_with_clear_errors(func):
    with pytest.raises(ValueError, match=rf"{func}: .* must be >= \d+, got -7"):
        getattr(primes, func)(-7)


@pytest.mark.parametrize("bad", [3.0, True, "7", None])
def test_non_integers_rejected(bad):
    with pytest.raises(TypeError, match="must be an int"):
        primes.is_prime(bad)


def test_edge_cases_zero_one_two():
    assert [primes.is_prime(n) for n in (0, 1, 2)] == [False, False, True]
    assert [primes.is_prime_naive(n) for n in (0, 1, 2)] == [False, False, True]
    assert primes.sieve(0) == primes.sieve(1) == [] and primes.sieve(2) == [2]
    with pytest.raises(ValueError, match="prime_factors: n must be >= 1, got 0"):
        primes.prime_factors(0)
    with pytest.raises(ValueError, match="gcd: a must be >= 0, got -4"):
        primes.gcd(-4, 6)
    with pytest.raises(ValueError, match="method must be one of"):
        primes.trial_division(7, "fast")
    assert primes.gcd(0, 0) == 0 and primes.lcm(0, 5) == 0


# ============================================================ 2. lesson in step with code
def test_lesson_has_the_expected_blocks():
    assert len(PYTHON_BLOCKS) == 38
    assert len(CLI_BLOCKS) == 19
    # Every Python fence in the lesson is followed by a labelled output.
    python_fences = [f for f in FENCES if f.group(1) == "python"]
    assert len(python_fences) == len(PYTHON_BLOCKS)
    # Every pasted output carries the [run here] label (after Python code, before a command).
    for _, _, label_text in PYTHON_BLOCKS + CLI_BLOCKS:
        assert "**[run here]**" in label_text


@pytest.mark.parametrize("index", range(38))
def test_every_python_block_runs_as_written(index):
    code, pasted, between = PYTHON_BLOCKS[index]
    assert "[run here]" in between
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert proc.stdout == pasted


@pytest.mark.parametrize("index", range(19))
def test_every_quoted_cli_transcript_matches(index):
    command, pasted, _ = CLI_BLOCKS[index]
    words = shlex.split(command)
    assert words[:3] == ["OMP_NUM_THREADS=4", ".venv/bin/python", "code/math/primes.py"]
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), *words[3:]], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == pasted


@pytest.mark.parametrize("limit", [0, 1, 2, 25, 97, 1000])
def test_taught_sieve_handles_the_final_drill_limits(limit):
    source = next(code for code, _, _ in PYTHON_BLOCKS if "sieved = []" in code)
    source = source.replace("limit = 30", f"limit = {limit}").replace(
        "limit = 1000", f"limit = {limit}")
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source, namespace)
    expected = primes.sieve(limit)
    assert namespace["primes"] == namespace["sieved"] == namespace["checked"] == expected


def test_taught_factor_check_detects_float_division_mutation():
    source = next(code for code, _, _ in PYTHON_BLOCKS
                  if "def prime_factors(n):" in code and "failures = 0" in code)
    results = []
    for candidate in (source, source.replace("n = n // d", "n = n / d")):
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(candidate, namespace)
        results.append(namespace["failures"])
    assert results[0] == 0
    assert results[1] > 0, "The taught checker must reject factors silently converted to floats"


def test_do_block_command_is_the_one_read_in_p10():
    do = TEXT.split("## 🔬 Do:", 1)[1].split("\n## ", 1)[0]
    command = re.search(r"```bash\n(.*?)\n```", do, re.S).group(1)
    assert command == "OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py experiment"
    assert any(code == command for code, _, _ in CLI_BLOCKS)


def test_prose_numbers_match_the_experiment_output():
    out = subprocess.run([sys.executable, "-B", str(SCRIPT), "experiment"], cwd=ROOT, env=ENV,
                         capture_output=True, text=True, check=True).stdout
    for token in ["4.8", "14.8", "49.1", "1.28", "1.58", "1.78"]:
        assert token in out and token in TEXT


def test_cli_rejects_bad_input_cleanly():
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "factor", "0"], cwd=ROOT, env=ENV,
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "n must be >= 1, got 0" in proc.stderr


# ============================================================ 3. teaching contract
SECTIONS = re.split(r"^## P\.(\d+) ", TEXT, flags=re.M)
SECTION_BODIES = {int(SECTIONS[i]): SECTIONS[i + 1].split("\n## ", 1)[0] for i in range(1, len(SECTIONS), 2)}
LABELS = ["**Prerequisites.**", "**In plain words.**", "> **Mental model:**", "**Say it aloud.**",
          "**How to think.**", "**Worked by hand.**", "**Python, line by line.**",
          "**Common mistake", "### ✅ Check yourself", "<details><summary>Worked solution</summary>"]


def test_sections_are_numbered_and_each_has_all_seven_parts():
    assert sorted(SECTION_BODIES) == list(range(1, 24))
    for number, body in SECTION_BODIES.items():
        for label in LABELS:
            assert label in body, (number, label)
        assert "**[run here]**" in body, number
        # The parts appear in teaching order.
        positions = [body.index(label) for label in LABELS[1:2] + LABELS[3:9]]
        assert positions == sorted(positions), number


def test_reading_route_and_anchors_resolve():
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', TEXT))
    for target in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert target in anchors, target
    route = TEXT.split("## Reading route", 1)[1].split("\n## ", 1)[0]
    assert len(re.findall(r"^- \[P\.\d+ ", route, re.M)) == 23


def test_local_links_exist():
    body = FENCE.sub("", TEXT)
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", body):
        if "://" in target:
            continue
        assert (LESSON.parent / target).exists(), target


def test_header_and_required_topics():
    head = TEXT.split("\n\n", 1)[0]
    assert head.startswith("# Math Foundations 1B: Prime numbers")
    for label in ["> **Level:**", "> **Goal:**", "> **Code:**", "> **Time:**"]:
        assert label in TEXT[:3000]
    for phrase in ["30031", "59 × 509", "math.isqrt", "int(n ** 0.5)", "divmod", "Euclid's lemma",
                   "Fundamental Theorem of Arithmetic", "Prime Number Theorem", "a ≡ b", "toy",
                   "`is`", "off-by-one", "2⁵³", "Hilbert", "(my estimate)", "[from docs]"]:
        assert phrase in TEXT or phrase.replace("a ≡ b", "a \\equiv b") in TEXT, phrase


def test_no_stale_wording():
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job",
                   "when available"]:
        assert phrase not in lowered, phrase


def test_thread_audit_scores_full_marks():
    audit_spec = importlib.util.spec_from_file_location("thread_audit_for_primes",
                                                        ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(audit_spec)
    audit_spec.loader.exec_module(audit)
    result = audit.score_file(LESSON)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_lesson_reader_gate_uses_the_do_prediction_and_runs_only_primes_commands():
    reader_spec = importlib.util.spec_from_file_location("lesson_reader_for_primes",
                                                         ROOT / "code/research/lesson.py")
    reader = importlib.util.module_from_spec(reader_spec)
    reader_spec.loader.exec_module(reader)
    sections = reader.split_sections(TEXT)
    index, prompt = reader.prediction_prompt(sections)
    assert "🔬" in sections[index].title and prompt.startswith("Prediction:")
    blocks = list(reader.run_blocks(TEXT))
    assert all("code/math/primes.py" in b.command for b in blocks)
    assert reader.lesson_id(LESSON) == "day0/math_foundations_1b_prime_numbers"
    for block in blocks:
        if block.expected:
            words = shlex.split(block.command)
            actual = subprocess.run([sys.executable, "-B", str(SCRIPT), *words[3:]], cwd=ROOT,
                                    env=ENV, capture_output=True, text=True, check=True).stdout
            comparison = reader.numeric_diff(block.expected, actual)
            assert "different" not in comparison


def test_import_has_no_side_effects(tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    code = ("import importlib.util, sys;"
            f"spec = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r});"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
            "print(m.is_prime(97))")
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=ENV,
                          capture_output=True, text=True, check=True)
    assert proc.stdout == "True\n" and proc.stderr == ""
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    source = SCRIPT.read_text()
    for forbidden in ["open(", "write_text", "write_bytes", "mkdir", "random"]:
        assert forbidden not in source.split('if __name__ == "__main__":')[0].replace(
            "uses no randomness", ""), forbidden
