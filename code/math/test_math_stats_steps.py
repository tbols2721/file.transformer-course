"""Tests for Math 4B (tutorial/00_math_foundations_4b_statistics_for_experiments.md).

Three kinds of check:
1. The lesson's Python blocks and pasted outputs stay in step with stats_steps.py
   (snippet text, a fresh-process run, the CLI and the saved evidence all agree).
2. Every quoted number is recomputed a second way: typed functions, exact
   fractions, the statistics module, numpy or scipy, never by parsing the lesson.
3. Edge cases raise clear errors, and the lesson keeps its unit contract.
"""
from __future__ import annotations

import ast
from fractions import Fraction as F
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/stats_steps.py"
BOOK = ROOT / "tutorial/00_math_foundations_4b_statistics_for_experiments.md"
EVIDENCE = ROOT / "runs/math_stats_20261208"
TEXT = BOOK.read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("stats_steps", SCRIPT)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

EXPECTED_ROUTE = [
    "measurement", "mean", "deviation", "variance", "n-minus-1", "standard-error",
    "interval", "coverage", "proportion", "wilson", "bootstrap-hand", "bootstrap",
    "paired", "sign-test", "mcnemar", "p-meaning", "family", "holm", "effect-size",
    "power", "sentence",
]
CODE = dict(re.findall(r"Unit `([^`]+)`:\n\n```python\n(.*?)\n```", TEXT, re.S))
OUTPUT = dict(re.findall(
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python -B code/math/stats_steps\.py --unit ([a-z0-9-]+)\n```"
    r"\n\n```text\n(.*?)```", TEXT, re.S))
SECTIONS = re.split(r"^## 4B\.\d+ ", TEXT, flags=re.M)[1:]
A = [132, 133, 115, 152, 144, 93, 149, 111]
B = [140, 137, 132, 155, 147, 129, 156, 127]
HAND = [70, 74, 68, 77, 71]

scipy_stats = pytest.importorskip("scipy.stats")


def lesson_reader():
    path = ROOT / "code/research/lesson.py"
    spec_r = importlib.util.spec_from_file_location("stats_lesson_reader", path)
    reader = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(reader)
    return reader


def quoted(*fragments: str) -> None:
    """Every fragment must appear in the lesson text (keeps prose numbers honest)."""
    for fragment in fragments:
        assert fragment in TEXT, fragment


# ---------------------------------------------------------------------------
# 1. Transcripts in step with the CLI
# ---------------------------------------------------------------------------

def test_route_order_matches_script_and_lesson():
    assert ss.UNITS == EXPECTED_ROUTE
    assert list(CODE) == EXPECTED_ROUTE
    assert len(SECTIONS) == len(EXPECTED_ROUTE)
    route = re.findall(r"^- \[4B\.(\d+) [^\]]+\]\(#u-([a-z0-9-]+)\)$", TEXT, re.M)
    assert [int(n) for n, _ in route] == list(range(1, len(EXPECTED_ROUTE) + 1))
    assert [name for _, name in route] == EXPECTED_ROUTE
    for name in EXPECTED_ROUTE:
        assert f'<a id="u-{name}"></a>' in TEXT


@pytest.mark.parametrize("name", EXPECTED_ROUTE)
def test_snippet_text_fresh_process_cli_and_evidence_agree(name):
    code = CODE[name]
    assert code == ss.EXAMPLES[name]
    fresh = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                           text=True, check=True, timeout=120, cwd=ROOT)
    assert fresh.stderr == ""
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", name],
                         capture_output=True, text=True, check=True, timeout=120, cwd=ROOT)
    assert fresh.stdout == cli.stdout == OUTPUT[name] == ss.run_unit(name)
    saved = json.loads((EVIDENCE / "examples.json").read_text())
    assert saved[name] == OUTPUT[name]


def test_every_python_fence_in_the_lesson_is_a_registered_snippet():
    fences = re.findall(r"```python\n(.*?)\n```", TEXT, re.S)
    assert fences == [ss.EXAMPLES[name] for name in EXPECTED_ROUTE]


def test_terminal_reader_sees_one_run_block_per_unit():
    reader = lesson_reader()
    assert reader.lesson_id(BOOK) == "day0/math_foundations_4b_statistics_for_experiments"
    for name, section in zip(EXPECTED_ROUTE, SECTIONS):
        blocks = [b for b in reader.run_blocks(section) if "--unit" in b.command]
        assert len(blocks) == 1
        assert blocks[0].command.strip().endswith("--unit " + name)
        assert blocks[0].expected == ss.run_unit(name)


def test_all_units_evidence_file_matches_cli():
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "all"],
                         capture_output=True, text=True, check=True, timeout=180, cwd=ROOT)
    assert cli.stdout == (EVIDENCE / "all_units.txt").read_text()
    assert cli.stdout.count("[") >= len(EXPECTED_ROUTE)


def test_unit_contract_has_all_seven_parts():
    labels = ["Plain words.", "Say it aloud.", "How to think.", "Worked by hand.",
              "Python, line by line.", "Common mistake.", "Check yourself."]
    for name, section in zip(EXPECTED_ROUTE, SECTIONS):
        section = section.split("## 📓")[0]
        positions = []
        for label in labels:
            marker = f"**{label}**"
            assert marker in section, (name, label)
            body = section.split(marker, 1)[1].split("\n**", 1)[0].strip()
            assert body, (name, label)
            positions.append(section.index(marker))
        assert positions == sorted(positions), name
        assert "> **Mental model:**" in section.split("**Plain words.**")[0]
        assert "**Predict first.**" in section
        assert "**[run here]**" in section
        assert "<details><summary>Worked solution: open after your attempt</summary>" in section


def test_header_and_forbidden_wording():
    head = TEXT[:2500]
    for field in ["**Level:**", "**Goal:**", "**Code:**", "**Time:**"]:
        assert field in head
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator",
                   "another job", "when available"]:
        assert phrase not in lowered
    assert "## ✅ Check yourself" in TEXT
    assert "## Sources" in TEXT and "**Primary sources**" in TEXT
    assert "**Secondary sources to expand with**" in TEXT and "**Unverified claims**" in TEXT


def test_relative_links_resolve():
    targets = re.findall(r"\]\(([^)\s#]+)(#[^)]*)?\)", TEXT)
    for target, anchor in targets:
        if target.startswith("http"):
            continue
        path = (BOOK.parent / target).resolve()
        assert path.exists(), target
        if anchor and path.suffix == ".md":
            assert f'id="{anchor[1:]}"' in path.read_text(encoding="utf-8"), (target, anchor)
    for anchor in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert f'id="{anchor}"' in TEXT, anchor


def test_every_cited_url_is_in_the_checked_sources_file():
    checked = (EVIDENCE / "sources_checked.md").read_text(encoding="utf-8")
    urls = set(re.findall(r"\]\((https?://[^)\s]+)\)", TEXT)) | set(re.findall(r"<(https?://[^>\s]+)>", TEXT))
    assert len(urls) > 50
    for url in urls:
        assert url in checked, url


def test_thread_audit_scores_lesson_100():
    spec_t = importlib.util.spec_from_file_location("thread_audit_4b", ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(audit)
    result = audit.score_file(BOOK)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_figures_exist_and_are_small():
    for name in ["math4b_seeds.png", "math4b_coverage.png"]:
        path = ROOT / "tutorial/figures" / name
        assert path.exists() and 1_000 < path.stat().st_size < 300_000
        assert f"](figures/{name})" in TEXT
    # the caption's miss count is recomputed from the same stream the figure uses
    rng = random.Random(0)
    misses = 0
    for _ in range(100):
        low, high = ss.mean_interval([rng.gauss(70.0, 5.0) for _ in range(8)], 1.96)
        misses += not (low <= 70.0 <= high)
    assert misses == 6
    quoted("Six bars, drawn in red", "Six of the hundred miss the line")


# ---------------------------------------------------------------------------
# 2. Every quoted number, a second way
# ---------------------------------------------------------------------------

def test_training_runs_reproduce_the_hardcoded_scores():
    a, b = ss.lesson_scores()
    assert a == A and b == B
    assert ss.lesson_scores([0]) == ([132], [140])           # same seed, same score
    assert max(A) - min(A) == 59 and (max(A) - min(A)) / 2 == 29.5
    assert ss.agreement_table(0) == (124, 8, 16, 52)
    quoted("from 93 to 152 of 200", "range of 59 questions, or 29.5 accuracy points",
           "both_right, only_a, only_b, both_wrong = 124, 8, 16, 52")
    # the snippet's functions and the module's functions are the same computation
    namespace: dict = {}
    exec(ss._TRAIN, namespace)
    train, test = namespace["make_points"](200, 2026), namespace["make_points"](200, 1208)
    assert train == ss.make_points(200, 2026)
    assert [namespace["train_and_test"](s, 20, train, test) for s in range(8)] == B
    labels_right = sum(1 for x, y, label in test if label == (1 if x + y > 0 else -1))
    assert 150 <= labels_right <= 185                          # roughly 15% flipped labels


def test_mean_deviation_variance_by_hand_and_against_libraries():
    assert sum(HAND) == 360 and ss.mean(HAND) == 72
    assert ss.deviations(HAND) == [-2, 2, -4, 5, -1] and sum(ss.deviations(HAND)) == 0
    assert ss.variance(HAND, 0) == 10 and ss.variance(HAND, 1) == 12.5
    assert round(ss.std(HAND, 0), 3) == 3.162 and round(ss.std(HAND, 1), 3) == 3.536
    assert sum(A) == 1029 and ss.mean(A) == 128.625 == statistics.fmean(A) == float(np.mean(A))
    assert sum(ss.deviations(A)) == 0
    assert sum(d * d for d in ss.deviations(A)) == 2993.875
    assert ss.variance(A, 0) == statistics.pvariance(A) == float(np.var(A)) == 374.234375
    assert ss.variance(A, 1) == pytest.approx(statistics.variance(A)) == pytest.approx(float(np.var(A, ddof=1)))
    assert round(ss.std(A), 3) == 20.681 and round(ss.std(A, 0), 3) == 19.345
    assert round(ss.std(A) / 2, 1) == 10.3
    # check-yourself lists
    c = [64, 70, 61, 69]
    assert ss.mean(c) == 66 and ss.deviations(c) == [-2, 4, -5, 3]
    assert ss.variance(c, 0) == 13.5 and ss.variance(c, 1) == 18 and round(ss.std(c), 3) == 4.243
    assert ss.std([0, 2], 0) == 1.0 and round(ss.std([0, 2]), 3) == 1.414
    e = [80, 86, 83]
    assert ss.mean(e) == 83 and ss.variance(e) == 9 and round(ss.standard_error(e), 3) == 1.732
    quoted("128.625", "20.681", "sum of squared deviations: 2993.875")


def test_n_minus_1_by_complete_enumeration_and_simulation():
    population = [0, 2]
    assert statistics.pvariance(population) == 1
    samples = list(itertools.product(population, repeat=2))
    by_n = [F(statistics.pvariance(s)) for s in samples]
    by_n1 = [F(statistics.variance(s)) for s in samples]
    assert by_n == [0, 1, 1, 0] and by_n1 == [0, 2, 2, 0]
    assert sum(by_n) / 4 == F(1, 2) and sum(by_n1) / 4 == 1
    means = [F(sum(s), 2) for s in samples]
    assert means == [0, 1, 1, 2] and statistics.pvariance(means) == F(1, 2)
    sums = [sum(s) for s in samples]
    assert statistics.pvariance(sums) == 2
    out = ss.run_unit("n-minus-1")
    assert "'divide by n':     19.9\n" in out and "'divide by n - 1': 24.88\n" in out
    # a different seed tells the same story
    rng = random.Random(123)
    tot0 = tot1 = 0.0
    for _ in range(20000):
        sample = [rng.gauss(70, 5) for _ in range(5)]
        tot0 += ss.variance(sample, 0)
        tot1 += ss.variance(sample, 1)
    assert tot0 / 20000 == pytest.approx(20, abs=0.5) and tot1 / 20000 == pytest.approx(25, abs=0.6)


def test_standard_error_and_intervals():
    assert round(ss.standard_error(HAND), 3) == 1.581
    low, high = ss.mean_interval(HAND, 1.96)
    assert (round(low, 2), round(high, 2)) == (68.90, 75.10)
    t4 = scipy_stats.t.ppf(0.975, 4)
    low, high = ss.mean_interval(HAND, round(t4, 3))
    assert (round(low, 2), round(high, 2)) == (67.61, 76.39)
    assert round(ss.standard_error(A), 3) == 7.312
    assert round(ss.Z95, 4) == 1.96
    low, high = ss.mean_interval(A)
    assert (round(low, 2), round(high, 2)) == (114.29, 142.96)
    assert sum(1 for x in A if not low <= x <= high) == 5
    low_t, high_t = ss.mean_interval(A, 2.365)
    assert (round(low_t, 1), round(high_t, 1)) == (111.3, 145.9)
    assert (round(low_t / 2, 1), round(high_t / 2, 1)) == (55.7, 73.0)
    assert round(high - low, 1) == 28.7 and round(high_t - low_t, 1) == 34.6
    for df, shown in [(2, 4.303), (3, 3.182), (4, 2.776), (7, 2.365), (29, 2.045)]:
        assert round(scipy_stats.t.ppf(0.975, df), 3) == shown
        if df != 3:
            assert f"| {shown} |" in TEXT
    c = [64, 70, 61, 69]
    assert round(ss.standard_error(c), 3) == 2.121
    low, high = ss.mean_interval(c, 1.96)
    assert (round(low, 2), round(high, 2)) == (61.84, 70.16)
    low, high = ss.mean_interval(c, 3.182)
    assert (round(low, 2), round(high, 2)) == (59.25, 72.75)
    low, high = ss.mean_interval([80, 86, 83], 4.303)
    assert (round(low, 2), round(high, 2)) == (75.55, 90.45)
    # SE rule measured with another seed
    rng = random.Random(7)
    means = [ss.mean([rng.gauss(70, 5) for _ in range(16)]) for _ in range(4000)]
    assert statistics.pstdev(means) == pytest.approx(5 / 4, rel=0.05)


def test_coverage_function_and_unit_numbers():
    out = ss.run_unit("coverage")
    assert "9090 of 10000" in out and "9523 of 10000" in out and "9474 of 10000" in out
    z8 = ss.coverage(8, 1.96, 4000, 11)
    t8 = ss.coverage(8, scipy_stats.t.ppf(0.975, 7), 4000, 11)
    assert 0.89 < z8 < 0.93 and 0.94 < t8 < 0.965 and z8 < t8
    quoted("9 090 of 10 000 experiments: 90.9%", "95.2%", "94.7%")


def test_proportion_and_wilson():
    assert ss.proportion_se(50, 100) == pytest.approx(0.05)
    assert ss.normal_proportion_interval(50, 100) == pytest.approx((0.402, 0.598))
    assert round(ss.proportion_se(132, 200), 4) == 0.0335
    assert statistics.pvariance([1] * 132 + [0] * 68) == pytest.approx(0.66 * 0.34)
    assert ss.proportion_se(90, 100) == pytest.approx(0.03)
    assert ss.normal_proportion_interval(90, 100) == pytest.approx((0.8412, 0.9588))
    # Wilson by hand, Chapter 42's implementation, and scipy
    low, high = ss.wilson_interval(50, 100)
    assert (round(low, 4), round(high, 4)) == (0.4038, 0.5962)
    assert round(1.96 ** 2, 4) == 3.8416 and round(math.sqrt(0.00259604), 6) == 0.050951
    spec42 = importlib.util.spec_from_file_location("bootstrap_ci_42", ROOT / "code/eval/bootstrap_ci.py")
    ch42 = importlib.util.module_from_spec(spec42)
    spec42.loader.exec_module(ch42)
    for k, n in [(50, 100), (132, 200), (19, 20), (20, 20), (0, 20), (9, 10), (1, 1)]:
        assert ss.wilson_interval(k, n) == pytest.approx(ch42.wilson_ci(k, n, z=1.96), abs=1e-12)
        ci = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert ss.wilson_interval(k, n, ss.Z95) == pytest.approx((ci.low, ci.high), abs=1e-9)
        low, high = ss.wilson_interval(k, n)
        assert 0 <= low <= k / n <= high <= 1
    assert ch42.wilson_ci(50, 100) == pytest.approx((0.4038315303659956, 0.5961684696340044))
    assert ss.normal_proportion_interval(19, 20)[1] > 1
    assert ss.normal_proportion_interval(20, 20) == (1.0, 1.0)
    assert [round(v, 3) for v in ss.wilson_interval(20, 20)] == [0.839, 1.0]
    assert [round(v, 3) for v in ss.wilson_interval(9, 10)] == [0.596, 0.982]
    assert [round(v, 3) for v in ss.normal_proportion_interval(9, 10)] == [0.714, 1.086]
    assert [round(v, 3) for v in ss.wilson_interval(132, 200)] == [0.592, 0.722]
    assert round(ss.exact_coverage(20, 0.95, "normal"), 4) == 0.6389
    assert round(ss.exact_coverage(20, 0.95, "wilson"), 4) == 0.9245
    assert sum(ss.binomial_probability(k, 20, 0.95) for k in range(21)) == pytest.approx(1)


def test_bootstrap():
    rng = random.Random(0)
    drawn = [[rng.randrange(5) for _ in range(5)] for _ in range(3)]
    assert drawn == [[3, 3, 0, 2, 4], [3, 3, 2, 3, 2], [4, 1, 4, 1, 2]]
    assert [sum(HAND[i] for i in row) for row in drawn] == [363, 367, 358]
    assert 5 ** 5 == 3125 and math.factorial(5) == 120 and round(120 / 3125, 3) == 0.038
    assert sum(HAND[i] for i in [1, 1, 1, 0, 4]) / 5 == 72.6
    means = ss.bootstrap_means(A, 10000, 0)
    assert ss.percentile_interval(means) == (114.875, 141.25) == (means[250], means[9749])
    assert round(statistics.pstdev(means), 2) == 6.79
    assert round(ss.std(A, 0) / math.sqrt(8), 2) == 6.84
    assert round(141.25 - 114.875, 1) == 26.4
    assert ss.percentile_interval(list(range(40))) == (1, 38)
    assert ss.percentile_interval(list(range(2000))) == (50, 1949)
    npmeans = np.random.default_rng(0).choice(A, size=(10000, 8)).mean(axis=1)
    assert list(np.percentile(npmeans, [2.5, 97.5])) == [114.875, 141.375]


def test_paired_and_unpaired():
    gap = ss.mean(B) - ss.mean(A)
    assert gap == 11.75
    se_u = ss.unpaired_se(A, B)
    assert round(se_u, 2) == 8.33 and round(gap / se_u, 2) == 1.41
    assert gap - 1.96 * se_u < 0 < gap + 1.96 * se_u
    d = ss.paired_differences(A, B)
    assert d == [8, 4, 17, 3, 3, 36, 7, 16] and all(x > 0 for x in d)
    assert round(ss.std(d), 2) == 11.23 and round(ss.standard_error(d), 3) == 3.972
    low, high = ss.mean_interval(d, scipy_stats.t.ppf(0.975, 7))
    assert (round(low, 1), round(high, 1)) == (2.4, 21.1)
    assert scipy_stats.ttest_rel(B, A).pvalue < 0.05 < scipy_stats.ttest_ind(B, A, equal_var=False).pvalue
    assert scipy_stats.ttest_rel(B, A).statistic == pytest.approx(gap / ss.standard_error(d))
    # hand examples
    a3, b3 = [60, 70, 80], [62, 73, 81]
    assert ss.variance(a3) == 100 and ss.variance(b3) == 91
    assert round(ss.unpaired_se(a3, b3), 2) == 7.98
    d3 = ss.paired_differences(a3, b3)
    assert d3 == [2, 3, 1] and ss.variance(d3) == 1 and round(ss.standard_error(d3), 3) == 0.577
    d4 = ss.paired_differences([50, 60, 70, 80], [53, 62, 74, 83])
    assert d4 == [3, 2, 4, 3] and round(ss.std(d4), 3) == 0.816 and round(ss.standard_error(d4), 3) == 0.408


def test_sign_test_and_mcnemar():
    assert [math.comb(8, k) for k in range(9)] == [1, 8, 28, 56, 70, 56, 28, 8, 1]
    assert ss.sign_test_p(8, 0) == 2 / 256 == 0.0078125
    assert ss.sign_test_p(6, 2) == 74 / 256 == 0.2890625          # Chapter 63's interaction
    assert ss.sign_test_p(5, 0) == 0.0625 and ss.sign_test_p(6, 0) == 0.03125
    assert ss.sign_test_p(7, 1) == 18 / 256 and ss.sign_test_p(9, 1) == 22 / 1024
    assert ss.sign_test_p(5, 1) == 0.21875 and ss.sign_test_p(4, 4) == 1.0 and ss.sign_test_p(0, 0) == 1.0
    for plus, minus in [(8, 0), (6, 2), (9, 1), (3, 12), (16, 8), (5, 5)]:
        n = plus + minus
        assert ss.sign_test_p(plus, minus) == pytest.approx(scipy_stats.binomtest(plus, n, 0.5).pvalue)
        assert ss.sign_test_p(plus, minus) == ss.sign_test_p(minus, plus)
    # brute force over all sign patterns
    patterns = list(itertools.product([0, 1], repeat=8))
    extreme = sum(1 for p in patterns if sum(p) <= 2 or sum(p) >= 6)
    assert extreme / len(patterns) == ss.sign_test_p(6, 2)
    assert ss.mcnemar_exact_p(2, 8) == 112 / 1024 == 0.109375     # Chapter 63's fixture
    assert round(ss.mcnemar_exact_p(8, 16), 4) == 0.1516
    assert ss.mcnemar_exact_p(3, 12) == 1152 / 32768
    assert sum(math.comb(15, k) for k in range(4)) == 576


def test_p_meaning_family_and_holm():
    ways = sum(math.comb(20, k) for k in range(6))
    assert ways == 21700 and round(2 * ways / 2 ** 20, 4) == 0.0414
    assert ss.sign_test_p(15, 5) < 0.05 < ss.sign_test_p(14, 6)
    power = sum(ss.binomial_probability(k, 20, 0.75) for k in range(21) if ss.sign_test_p(k, 20 - k) < 0.05)
    assert round(power, 2) == 0.62
    assert round(900 * 0.0414) == 37 and 37 + 62 == 99
    assert round(900 * 0.0414 / (900 * 0.0414 + 62), 2) == 0.38
    assert round(21 / 331, 2) == 0.06
    out = ss.run_unit("p-meaning")
    assert "385 gave p < 0.05 = 0.0428" in out and "610 gave" in out and "0.387" in out
    assert round(ss.family_false_alarm(0.05, 3), 6) == 0.142625
    assert [round(ss.family_false_alarm(0.05, m), 4) for m in [1, 5, 10, 20, 100]] == \
        [0.05, 0.2262, 0.4013, 0.6415, 0.9941]
    assert round(ss.family_false_alarm(0.05, 42), 2) == 0.88
    fixture = [0.01, 0.04, 0.03]                                   # Chapter 63's fixture
    assert ss.bonferroni(fixture) == pytest.approx([0.03, 0.12, 0.09])
    assert ss.holm(fixture) == pytest.approx([0.03, 0.06, 0.06])
    assert ss.bonferroni([0.004, 0.03, 0.02]) == pytest.approx([0.012, 0.09, 0.06])
    assert ss.holm([0.004, 0.03, 0.02]) == pytest.approx([0.012, 0.04, 0.04])
    assert ss.holm([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert ss.bonferroni([0.008, 0.02, 0.04, 0.3, 0.6]) == pytest.approx([0.04, 0.1, 0.2, 1.0, 1.0])
    rng = random.Random(5)
    for _ in range(200):
        ps = [rng.random() for _ in range(rng.randint(1, 6))]
        h, b = ss.holm(ps), ss.bonferroni(ps)
        assert all(p <= x <= y + 1e-12 for p, x, y in zip(ps, h, b))
        order = sorted(range(len(ps)), key=lambda i: ps[i])
        assert [h[i] for i in order] == sorted(h[i] for i in order)


def test_effect_size_power_and_sentence():
    d = ss.paired_differences(A, B)
    assert round(ss.cohens_dz(d), 2) == 1.05 and round(100 * ss.mean(d) / 200, 2) == 5.88
    z, p = ss.two_proportion_z(0.700, 0.705, 100000)
    assert round(z, 2) == 2.45 and round(p, 4) == 0.0145
    z, p = ss.two_proportion_z(0.700, 0.705, 1000)
    assert round(z, 2) == 0.24 and round(p, 2) == 0.81
    assert 0.7 * 0.3 + 0.705 * 0.295 == pytest.approx(0.417975)
    # power: the unit's numbers, recomputed with the module's functions
    train, test = ss.make_points(200, ss.TRAIN_SEED), ss.make_points(200, ss.TEST_SEED)
    diffs = [ss.train_and_test(s, 20, train, test) - ss.train_and_test(s, 10, train, test)
             for s in range(1000, 4200)]
    wins, ties, losses = (sum(x > 0 for x in diffs), sum(x == 0 for x in diffs), sum(x < 0 for x in diffs))
    assert (wins, ties, losses) == (1925, 204, 1071)
    assert round(ss.mean(diffs), 2) == 3.25 and round(wins / (wins + losses), 2) == 0.64
    assert round(11.75 / ss.mean(diffs), 1) == 3.6
    found = {}
    for n in [8, 16, 32, 64]:
        groups = [diffs[i * n:(i + 1) * n] for i in range(len(diffs) // n)]
        found[n] = sum(1 for g in groups
                       if ss.sign_test_p(sum(x > 0 for x in g), sum(x < 0 for x in g)) < 0.05)
    assert found == {8: 16, 16: 26, 32: 28, 64: 27}
    assert round(math.sqrt(0.54 * 0.46 / 50), 2) == 0.07
    assert round(0.75 ** 8, 3) == 0.100 and F(3, 4) ** 8 == F(6561, 65536)
    assert round(0.75 ** 6 + 0.25 ** 6, 3) == 0.178
    out = ss.run_unit("sentence")
    assert "5.9 accuracy points" in out and "1.2 to 10.6" in out and "p = 0.0078" in out
    quoted("1 925, tied in 204 and lower in 1 071", "3.6 times too large", "power 0.04")


@pytest.mark.parametrize("difference", [-1, 0, 1])
def test_two_sided_power_counts_both_directions_in_script_and_notebook(monkeypatch, capsys, difference):
    # The recorded seeds contain no significant negative groups. Force that case,
    # plus its positive mirror and all ties, so a directional filter cannot hide.
    monkeypatch.setattr(ss, "make_points", lambda count, seed: [])
    monkeypatch.setattr(ss, "train_and_test",
                        lambda seed, tail, train, test: difference if tail == 20 else 0)
    monkeypatch.setitem(sys.modules, "stats_steps", ss)
    exec(ss.EXAMPLES["power"], {})
    output = capsys.readouterr().out
    rows = [line.split() for line in output.splitlines()[3:]]
    for size, studies, significant, power in rows:
        assert int(studies) == 3200 // int(size)
        assert int(significant) == (int(studies) if difference else 0)
        assert float(power) == (1.0 if difference else 0.0)

    # Execute just the notebook's counting function, without rerunning its plots.
    notebook = ROOT / "notebooks/nb00m_4b_statistics_for_experiments.py"
    tree = ast.parse(notebook.read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "power_at")
    namespace = {"st": ss, "fresh_differences": [difference] * 64}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook), "exec"), namespace)
    assert namespace["power_at"](8) == (8, 8 if difference else 0)


def test_discrete_error_rate_and_power_are_not_nominal_level_or_monotone():
    def exact_power(n, chance):
        rejected = [k for k in range(n + 1) if ss.sign_test_p(k, n - k) < 0.05]
        assert rejected == [0, n]
        return sum(F(math.comb(n, k)) * chance**k * (1-chance)**(n-k) for k in rejected)

    rate = exact_power(8, F(1, 2))
    assert rate == F(1, 128) < F(1, 20)
    assert ss.family_false_alarm(float(rate), 20) == pytest.approx(float(1-(1-rate)**20))
    assert exact_power(6, F(3, 4)) == F(365, 2048)
    assert exact_power(8, F(3, 4)) == F(3281, 32768) < F(365, 2048)


def test_bootstrap_equal_means_and_percentile_conventions():
    rng = random.Random(247)
    positions = [[rng.randrange(5) for _ in range(5)] for _ in range(3)]
    assert any(len(set(row)) < 5 for row in positions)
    assert [ss.mean([HAND[i] for i in row]) for row in positions] == [72, 72, 72]
    values = list(range(40))
    assert ss.percentile_interval(values) == (1, 38)
    assert np.percentile(values, [2.5, 97.5]) == pytest.approx([0.975, 38.025])


def test_covariance_identity_before_rounding_and_bernoulli_se_conventions():
    a, b = list(map(F, A)), list(map(F, B))
    va, vb = statistics.variance(a), statistics.variance(b)
    cov = sum((x-statistics.mean(a)) * (y-statistics.mean(b)) for x, y in zip(a, b)) / 7
    assert (va, vb, cov) == (F(23951, 56), F(7135, 56), F(12009, 56))
    assert va + vb - 2 * cov == statistics.variance([y-x for x, y in zip(a, b)]) == F(1767, 14)
    assert F('555.1') - 2 * F('214.4') == F('126.3')
    marks = [1] * 132 + [0] * 68
    assert statistics.variance(marks) == pytest.approx(200/199 * 0.66 * 0.34)
    assert ss.standard_error(marks) == pytest.approx(math.sqrt(0.66 * 0.34 / 199))
    assert ss.proportion_se(132, 200) == pytest.approx(math.sqrt(0.66 * 0.34 / 200))


def test_experiment_matches_evidence_and_quoted_summary():
    table = ss.experiment([0, 1, 2, 3, 4])
    assert table == (EVIDENCE / "experiment_seeds0-4.txt").read_text()
    summary = table.split("\n\n")[1]
    assert summary.strip() in TEXT
    rows = {int(line.split()[0]): float(line.split()[1]) for line in summary.strip().splitlines()[1:]}
    assert rows[3] < rows[5] < rows[10] < rows[30] < rows[100] < 0.955
    assert round(rows[3], 2) == 0.81
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--experiment"],
                         capture_output=True, text=True, check=True, timeout=120, cwd=ROOT)
    assert cli.stdout == table


# ---------------------------------------------------------------------------
# 3. Edge cases and hygiene
# ---------------------------------------------------------------------------

def test_clear_errors_on_bad_inputs():
    with pytest.raises(ValueError, match="at least 1"):
        ss.mean([])
    with pytest.raises(ValueError, match="at least 2"):
        ss.variance([5.0])
    with pytest.raises(ValueError, match="ddof"):
        ss.variance([1, 2], 2)
    assert ss.variance([5.0], 0) == 0
    with pytest.raises(ValueError, match="multiplier"):
        ss.mean_interval([1, 2, 3], 0)
    for k, n in [(-1, 10), (11, 10), (0, 0)]:
        with pytest.raises(ValueError, match="0 <= k <= n"):
            ss.wilson_interval(k, n)
        with pytest.raises(ValueError, match="0 <= k <= n"):
            ss.proportion_se(k, n)
    with pytest.raises(ValueError, match="method"):
        ss.exact_coverage(10, 0.5, "magic")
    with pytest.raises(ValueError, match="same length"):
        ss.paired_differences([1, 2], [1])
    with pytest.raises(ValueError, match="negative"):
        ss.sign_test_p(-1, 3)
    with pytest.raises(ValueError, match="between 0 and 1"):
        ss.holm([0.2, 1.2])
    with pytest.raises(ValueError, match="at least 1"):
        ss.bonferroni([])
    with pytest.raises(ValueError, match="alpha"):
        ss.family_false_alarm(0.05, 0)
    with pytest.raises(ValueError, match="undefined"):
        ss.cohens_dz([2, 2, 2])
    with pytest.raises(ValueError, match="confidence"):
        ss.percentile_interval([1, 2, 3], 1.0)
    with pytest.raises(ValueError, match="tail"):
        ss.item_results(0, 0, ss.make_points(5, 1), ss.make_points(5, 2))
    with pytest.raises(ValueError, match="count"):
        ss.make_points(0, 1)
    with pytest.raises(ValueError, match="seed"):
        ss.experiment([])
    with pytest.raises(KeyError, match="unknown unit"):
        ss.run_unit("nope")
    with pytest.raises(ValueError, match="never go under work"):
        ss.make_figures(ROOT / "work" / "should_not_exist")


def test_import_and_unit_runs_write_nothing(tmp_path):
    code = ("import importlib.util, os, sys; "
            f"s = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            f"os.chdir({str(ROOT)!r}); "
            "[m.run_unit(u) for u in m.UNITS]")
    before = {p.name for p in (ROOT / "code/math").iterdir()}
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True,
                   capture_output=True, timeout=180)
    assert list(tmp_path.iterdir()) == []
    assert {p.name for p in (ROOT / "code/math").iterdir()} == before


def test_cli_requires_a_choice():
    run = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "choose --unit" in run.stderr
