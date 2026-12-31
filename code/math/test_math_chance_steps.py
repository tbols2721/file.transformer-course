"""Tests for Math 4A (tutorial/00_math_foundations_4a_chance_to_cross_entropy.md).

Three kinds of check:
1. The lesson's Python blocks and pasted outputs stay in step with chance_steps.py
   (snippet text, a fresh-process run, the CLI and the saved evidence all agree).
2. Every quoted number is recomputed a second way: typed functions, exact
   fractions, numpy or torch, never by parsing the lesson.
3. Edge cases raise clear errors, and the lesson keeps its unit contract.
"""
from __future__ import annotations

from fractions import Fraction as F
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/math/chance_steps.py"
BOOK = ROOT / "tutorial/00_math_foundations_4a_chance_to_cross_entropy.md"
EVIDENCE = ROOT / "runs/math_chance_20261208"
TEXT = BOOK.read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("chance_steps", SCRIPT)
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

EXPECTED_ROUTE = [
    "outcomes", "two-dice", "events", "probability", "rules", "not-or-and",
    "simulation", "seed", "conditional", "independence", "bayes", "distribution",
    "weighted", "expected-value", "variance", "exp", "softmax", "temperature",
    "next-token", "log2", "ln", "surprise", "entropy", "cross-entropy",
    "torch-check", "training-loss", "perplexity", "check-total", "log-zero",
    "float-sums",
]
CODE = dict(re.findall(r"Unit `([^`]+)`:\n\n```python\n(.*?)\n```", TEXT, re.S))
OUTPUT = dict(re.findall(
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python -B code/math/chance_steps\.py --unit ([a-z0-9-]+)\n```"
    r"\n\n```text\n(.*?)```", TEXT, re.S))
SECTIONS = re.split(r"^## 4A\.\d+ ", TEXT, flags=re.M)[1:]


def lesson_reader():
    path = ROOT / "code/research/lesson.py"
    spec_r = importlib.util.spec_from_file_location("chance_lesson_reader", path)
    reader = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(reader)
    return reader


# ---------------------------------------------------------------------------
# 1. Transcripts in step with the CLI
# ---------------------------------------------------------------------------

def test_route_order_matches_script_and_lesson():
    assert cs.UNITS == EXPECTED_ROUTE
    assert list(CODE) == EXPECTED_ROUTE
    assert len(SECTIONS) == len(EXPECTED_ROUTE)
    route = re.findall(r"^- \[4A\.(\d+) [^\]]+\]\(#u-([a-z0-9-]+)\)$", TEXT, re.M)
    assert [int(n) for n, _ in route] == list(range(1, 31))
    assert [name for _, name in route] == EXPECTED_ROUTE
    for name in EXPECTED_ROUTE:
        assert f'<a id="u-{name}"></a>' in TEXT


@pytest.mark.parametrize("name", EXPECTED_ROUTE)
def test_snippet_text_fresh_process_cli_and_evidence_agree(name):
    code = CODE[name]
    assert code == cs.EXAMPLES[name]
    fresh = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                           text=True, check=True, timeout=60)
    assert fresh.stderr == ""
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", name],
                         capture_output=True, text=True, check=True, timeout=60)
    assert fresh.stdout == cli.stdout == OUTPUT[name] == cs.run_unit(name)
    saved = json.loads((EVIDENCE / "outside_review_examples_20261208.json").read_text())
    assert saved[name] == OUTPUT[name]


def test_terminal_reader_sees_one_run_block_per_unit():
    reader = lesson_reader()
    assert reader.lesson_id(BOOK) == "day0/math_foundations_4a_chance_to_cross_entropy"
    for name, section in zip(EXPECTED_ROUTE, SECTIONS):
        blocks = [b for b in reader.run_blocks(section) if "--unit" in b.command]
        assert len(blocks) == 1
        assert blocks[0].command.strip().endswith("--unit " + name)
        assert blocks[0].expected == cs.run_unit(name)
    # Python fences are never treated as runnable shell blocks.
    for snippet in cs.EXAMPLES.values():
        assert not list(reader.run_blocks("**[run here]**\n\n```python\n" + snippet + "\n```"))


def test_all_units_evidence_file_matches_cli():
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "all"],
                         capture_output=True, text=True, check=True, timeout=120)
    assert cli.stdout == (EVIDENCE / "outside_review_all_units_20261208.txt").read_text()
    assert cli.stdout.count("[") >= len(EXPECTED_ROUTE)


def test_log_of_zero_traceback_block():
    block = re.search(r'```bash\nOMP_NUM_THREADS=4 \.venv/bin/python -c "import math; print\(math\.log\(0\)\)"\n```'
                      r"\n\n```text\n(.*?)```", TEXT, re.S)
    assert block
    run = subprocess.run([sys.executable, "-c", "import math; print(math.log(0))"],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert run.stderr.strip().splitlines()[-1] == "ValueError: math domain error"
    assert block[1].strip().splitlines()[-1] == "ValueError: math domain error"
    assert (EVIDENCE / "log_zero_traceback.txt").read_text() == block[1]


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
    head = TEXT.split("---")[0] if "---" in TEXT[:2000] else TEXT[:2000]
    for field in ["**Level:**", "**Goal:**", "**Code:**", "**Time:**"]:
        assert field in head
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator",
                   "another job", "when available"]:
        assert phrase not in lowered
    assert "## ✅ Check yourself" in TEXT


def test_relative_links_resolve():
    targets = re.findall(r"\]\(([^)\s#]+)(#[^)]*)?\)", TEXT)
    parallel = {"00_math_foundations_1d_exponents_and_logarithms.md"}  # written in parallel
    for target, anchor in targets:
        if target.startswith("http"):
            continue
        path = (BOOK.parent / target).resolve()
        if target in parallel and not path.exists():
            continue
        assert path.exists(), target
        if anchor and path.suffix == ".md":
            assert f'id="{anchor[1:]}"' in path.read_text(encoding="utf-8"), (target, anchor)
    for anchor in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert f'id="{anchor}"' in TEXT, anchor


def test_thread_audit_scores_lesson_100():
    spec_t = importlib.util.spec_from_file_location("thread_audit_4a", ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(audit)
    result = audit.score_file(BOOK)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_figures_exist_and_are_small():
    for name in ["math4a_frequency.png", "math4a_temperature.png"]:
        path = ROOT / "tutorial/figures" / name
        assert path.exists() and 1_000 < path.stat().st_size < 300_000
        assert f"](figures/{name})" in TEXT


# ---------------------------------------------------------------------------
# 2. Every quoted number, a second way
# ---------------------------------------------------------------------------

def test_counting_events_and_probability():
    outcomes = cs.two_dice_outcomes()
    assert len(outcomes) == 36 and outcomes[:6] == [(1, b) for b in range(1, 7)] and outcomes[-1] == (6, 6)
    seven = cs.event(outcomes, lambda o: sum(o) == 7)
    assert seven == [(1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)]
    assert cs.probability(seven, outcomes) == F(1, 6)
    assert float(F(1, 6)) == 0.16666666666666666
    doubles = cs.event(outcomes, lambda o: o[0] == o[1])
    assert len(doubles) == 6
    assert cs.probability(cs.event(outcomes, lambda o: sum(o) == 10), outcomes) == F(1, 12)
    assert F(1, 11) != F(1, 6)  # the "sums as equally likely" mistake gives a different answer
    assert len({tuple(sorted(o)) for o in outcomes}) == 21
    assert len([(a, b, c) for a in "HT" for b in "HT" for c in "HT"]) == 8
    spinner = ["red", "green", "blue", "yellow"]
    assert len(spinner) == 4


def test_rules_not_and_or():
    outcomes = cs.two_dice_outcomes()
    pa = cs.probability(cs.event(outcomes, lambda o: o[0] == 6), outcomes)
    pb = cs.probability(cs.event(outcomes, lambda o: o[1] == 6), outcomes)
    pab = cs.probability(cs.event(outcomes, lambda o: o == (6, 6)), outcomes)
    por = cs.probability(cs.event(outcomes, lambda o: 6 in o), outcomes)
    assert (pa, pb, 1 - pa, pab, por) == (F(1, 6), F(1, 6), F(5, 6), F(1, 36), F(11, 36))
    assert pa + pb == F(1, 3) != por == pa + pb - pab
    c_or_d = cs.event(outcomes, lambda o: sum(o) == 7 or o[0] == 1)
    assert cs.probability(c_or_d, outcomes) == F(11, 36)
    assert sum([F(1, 6)] * 6) == 1
    loaded = [F(1, 6)] * 5 + [F(1, 3)]
    assert sum(loaded) == F(7, 6)
    with pytest.raises(ValueError):
        cs.check_distribution(loaded)
    assert sum([F(2, 15)] * 5 + [F(1, 3)]) == 1


def test_simulation_function_reproduces_snippet_stream():
    rows = cs.frequency_table(0, [10, 100, 1000, 10000, 100000])
    assert [h for _, h, _ in rows] == [4, 19, 163, 1725, 17031]
    assert round(abs(0.163 - 1 / 6), 4) == 0.0037
    assert round(abs(0.1725 - 1 / 6), 4) == 0.0058
    assert round(abs(0.17031 - 1 / 6), 4) == 0.0036


def test_seed_reproducibility():
    import random
    def rolls(seed):
        rng = random.Random(seed)
        return [rng.randint(1, 6) for _ in range(8)]
    assert rolls(42) == rolls(42) == [6, 1, 1, 6, 3, 2, 2, 2]
    assert rolls(7) == [3, 2, 4, 6, 1, 1, 5, 1] != rolls(42)


def test_conditional_and_independence():
    table = np.array([[40, 10], [20, 30]])  # rows studied/skipped, columns passed/failed
    assert F(int(table[:, 0].sum()), int(table.sum())) == F(3, 5)
    assert F(int(table[0, 0]), int(table[0].sum())) == F(4, 5)
    assert F(int(table[1, 0]), int(table[1].sum())) == F(2, 5)
    assert F(int(table[0, 0]), int(table[:, 0].sum())) == F(2, 3)
    assert F(30, 50) == F(3, 5) and F(30, 40) == F(3, 4)
    outcomes = cs.two_dice_outcomes()
    first6 = cs.event(outcomes, lambda o: o[0] == 6)
    assert cs.probability(cs.event(first6, lambda o: o[1] == 6), first6) == F(1, 6)
    even = cs.event(outcomes, lambda o: o[0] % 2 == 0)
    assert len(even) == 18
    assert cs.probability(cs.event(even, lambda o: sum(o) == 7), even) == F(1, 6)


def test_bayes_counts_and_formula():
    r = cs.bayes_by_counting(10000, F(1, 100), F(90, 100), F(5, 100))
    assert (r["have"], r["healthy"], r["true_positive"], r["false_positive"], r["positive"]) == (100, 9900, 90, 495, 585)
    assert r["p_condition_given_positive"] == F(2, 13) == F(90, 585)
    assert round(float(F(2, 13)), 4) == 0.1538
    assert r["p_positive_given_condition"] == F(9, 10)
    # Math 4 item 4's crowd of 2 000 gives the same posterior.
    assert cs.bayes_by_counting(2000, F(1, 100), F(9, 10), F(1, 20))["p_condition_given_positive"] == F(2, 13)
    common = cs.bayes_by_counting(10000, F(1, 10), F(90, 100), F(5, 100))
    assert (common["true_positive"], common["false_positive"]) == (900, 450)
    assert common["p_condition_given_positive"] == F(2, 3)
    assert F(95, 95 + 45) == F(19, 28) and round(19 / 28, 2) == 0.68


def test_distribution_against_numpy_convolution():
    dist = cs.sum_distribution()
    assert list(dist) == list(range(2, 13))
    assert [d * 36 for d in dist.values()] == [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]
    assert sum(dist.values()) == 1
    conv = np.convolve(np.full(6, 1 / 6), np.full(6, 1 / 6))
    assert np.allclose(conv, [float(v) for v in dist.values()])
    assert dist[10] + dist[11] + dist[12] == F(1, 6)
    assert (dist[3], dist[4], dist[5]) == (F(1, 18), F(1, 12), F(1, 9))


def test_weighted_and_next_token_frequencies_close_to_weights():
    import random
    rng = random.Random(0)
    weather, weights = ["sunny", "cloudy", "rain"], [0.6, 0.3, 0.1]
    rng.choices(weather, weights=weights, k=10)
    days = rng.choices(weather, weights=weights, k=100000)
    for name, w in zip(weather, weights):
        assert abs(days.count(name) / len(days) - w) < 0.001
    vocab = ["the", "cat", "sat", "on", "mat"]
    probs = [0.40, 0.25, 0.15, 0.12, 0.08]
    cs.check_distribution(probs)
    rng = random.Random(0)
    assert rng.choices(vocab, weights=probs, k=5) == ["on", "sat", "cat", "the", "cat"]
    draws = rng.choices(vocab, weights=probs, k=10000)
    for word, p in zip(vocab, probs):
        assert abs(draws.count(word) / 10000 - p) < 0.01
    assert vocab[int(np.argmax(probs))] == "the"
    assert [round(p * 10000) for p in probs] == [4000, 2500, 1500, 1200, 800]
    # random.choices normalises weights: [6, 3, 1] and [0.6, 0.3, 0.1] give the same draws.
    assert random.Random(3).choices(weather, weights=[6, 3, 1], k=50) == \
        random.Random(3).choices(weather, weights=weights, k=50)


def test_expected_value_and_variance():
    faces = list(range(1, 7))
    sixth = [F(1, 6)] * 6
    assert cs.expected_value(faces, sixth) == F(7, 2)
    assert cs.variance(faces, sixth) == F(35, 12) == F(int(np.var(faces) * 12), 12)
    assert math.isclose(math.sqrt(F(35, 12)), np.std(faces))
    assert math.sqrt(F(35, 12)) == 1.707825127659933
    assert sum(abs(x - F(7, 2)) for x in faces) / 6 == F(3, 2)
    assert sum((x - F(7, 2)) * F(1, 6) for x in faces) == 0
    assert cs.expected_value([3, 3, 3, 4, 4, 4], sixth) == F(7, 2)
    assert cs.variance([3, 3, 3, 4, 4, 4], sixth) < cs.variance(faces, sixth)
    assert cs.expected_value([6, 0], [F(1, 6), F(5, 6)]) == 1
    assert cs.expected_value([1, 0], [F(1, 2), F(1, 2)]) == F(1, 2)
    assert cs.variance([1, 0], [F(1, 2), F(1, 2)]) == F(1, 4)
    assert cs.expected_value([0, 0, 10], [0.6, 0.3, 0.1]) == pytest.approx(1.0)
    assert F(0 + 0 + 10, 3) == F(10, 3)
    import random
    rng = random.Random(0)
    averages = []
    for n in [10, 1000, 100000]:
        averages.append(sum(rng.randint(1, 6) for _ in range(n)) / n)
    assert [round(a, 4) for a in averages] == [3.5, 3.445, 3.4894]


def test_exp_facts():
    assert math.exp(0) == 1 and math.exp(1) == math.e
    assert math.isclose(math.exp(2), math.e * math.e) and math.exp(2) != math.e * math.e
    assert math.exp(-1) == 1 / math.e
    assert 1 < math.exp(0.1) < math.e
    assert 0 < math.exp(-30) < 1e-13
    assert round(2 * math.e, 3) == 5.437
    assert math.exp(-2) < math.exp(0) < math.exp(0.5) < math.exp(1)
    assert round(math.exp(-2), 3) == 0.135 and round(math.exp(0.5), 2) == 1.65


def test_softmax_against_torch_and_shift_invariance():
    import torch
    scores = [2.0, 1.0, 0.1]
    probs = cs.softmax(scores)
    ref = torch.softmax(torch.tensor(scores, dtype=torch.float64), dim=0).tolist()
    assert np.allclose(probs, ref, atol=1e-12)
    assert [round(p, 4) for p in probs] == [0.659, 0.2424, 0.0986]
    assert round(sum(math.exp(s) for s in scores), 4) == 11.2125
    assert round(sum(round(math.exp(s), 4) for s in scores), 4) == 11.2126
    assert np.allclose(cs.softmax([3.0, 2.0, 1.1]), probs, atol=1e-12)
    assert math.isclose(probs[0] / probs[1], math.e)
    assert cs.softmax([1.0, 1.0, 1.0]) == pytest.approx([1 / 3] * 3)
    assert all(p > 0 for p in cs.softmax([1.0, -1.0]))
    assert cs.softmax([1000.0, 0.0])[0] == pytest.approx(1.0)  # stable for large scores


def test_temperature_rows_against_torch():
    import torch
    rows = {0.25: [0.9815, 0.0180, 0.0005], 0.5: [0.8638, 0.1169, 0.0193], 1.0: [0.6590, 0.2424, 0.0986],
            2.0: [0.5017, 0.3043, 0.1940], 10.0: [0.3661, 0.3312, 0.3027]}
    scores = torch.tensor([2.0, 1.0, 0.1], dtype=torch.float64)
    previous_top = 1.0
    for t, expected in rows.items():
        mine = cs.softmax([2.0, 1.0, 0.1], t)
        theirs = torch.softmax(scores / t, dim=0).tolist()
        assert np.allclose(mine, theirs, atol=1e-12)
        assert [round(p, 4) for p in mine] == expected
        assert mine[0] < previous_top
        previous_top = mine[0]
    assert cs.softmax([2.0, 1.0, 0.1], 1e6) == pytest.approx([1 / 3] * 3, abs=1e-5)
    two = lambda t: (lambda p: p[0] / p[1])(cs.softmax([1.0, 0.0], t))
    assert math.isclose(two(0.5), math.exp(2)) and math.isclose(two(2.0), math.exp(0.5))


def test_logarithms():
    assert math.log2(8) == 3 and math.log2(1) == 0 and math.log2(1 / 8) == -3
    assert -2 < math.log2(0.3) < -1
    assert math.isclose(2 ** math.log2(0.3), 0.3)
    assert math.log2(32) == 5 and math.log2(1 / 4) == -2 and math.log2(32 / 4) == 3
    for x in [0.3, 2.0, 8.0, 1e-5]:
        assert math.isclose(math.log(x), math.log2(x) * math.log(2))
        assert math.isclose(math.log2(1 / x), -math.log2(x))
    assert round(math.log(8), 4) == 2.0794
    assert round(1.3863 / math.log(2), 3) == 2.0
    assert round(math.log(4), 4) == 1.3863


def test_surprise_entropy_cross_entropy():
    assert [cs.surprise_bits(p) for p in [1, 0.5, 0.25, 0.125]] == [0, 1, 2, 3]
    assert round(cs.surprise_bits(0.01), 4) == 6.6439
    assert cs.surprise_bits(0.25) == cs.surprise_bits(0.5) + cs.surprise_bits(0.5)
    assert cs.surprise_bits(1 / 64) == cs.surprise_bits(1 / 32) + cs.surprise_bits(1 / 2) == 6
    p, q = [0.5, 0.25, 0.25], [0.25, 0.25, 0.5]
    assert cs.entropy_bits(p) == 1.5
    assert math.isclose(cs.entropy_bits([1 / 3] * 3), math.log2(3))
    assert cs.entropy_bits([0.5, 0.5]) == 1 and cs.entropy_bits([0.25] * 4) == 2
    assert cs.cross_entropy_bits(p, q) == 1.75
    assert cs.cross_entropy_bits(p, q) - cs.entropy_bits(p) == 0.25
    assert cs.cross_entropy_bits(q, p) == 1.75  # the lesson notes this example is symmetric
    assert round(cs.cross_entropy_bits([0.5, 0.5], [0.9, 0.1]), 3) == 1.737
    assert cs.cross_entropy_bits([0.9, 0.1], [0.5, 0.5]) == 1
    assert cs.cross_entropy_bits([1, 0, 0], [0.5, 0.25, 0.25]) == 1
    assert cs.cross_entropy_bits([0.5, 0.5, 0], [0.5, 0.25, 0.25]) == 1.5
    assert cs.cross_entropy_bits([0.75, 0.25], [0.5, 0.5]) == 1
    assert cs.cross_entropy_bits([0.5, 0.5], [1, 0]) == math.inf
    for belief in ([0.4, 0.3, 0.3], [0.6, 0.2, 0.2], [0.1, 0.1, 0.8]):
        assert cs.cross_entropy_bits(p, belief) >= cs.entropy_bits(p)


def test_cross_entropy_matches_torch_with_soft_targets():
    import torch
    import torch.nn.functional as tF
    p = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64)
    q = torch.tensor([[0.25, 0.25, 0.5]], dtype=torch.float64)
    nats = tF.cross_entropy(torch.log(q), p).item()
    assert math.isclose(cs.nats_to_bits(nats), 1.75)


def test_torch_check_and_training_losses():
    import torch
    import torch.nn.functional as tF
    scores = [2.0, 1.0, 0.1]
    loss = -math.log(cs.softmax(scores)[0])
    torch_loss = tF.cross_entropy(torch.tensor([scores]), torch.tensor([0])).item()
    assert round(loss, 6) == round(torch_loss, 6) == 0.41703
    assert round(cs.nats_to_bits(loss), 6) == 0.601647
    assert round(cs.softmax(scores)[0], 6) == 0.659001
    loss2 = -math.log(cs.softmax(scores)[2])
    assert round(loss2, 2) == 2.32 and round(cs.nats_to_bits(loss2), 2) == 3.34
    expected = {0.9: (0.1054, 0.1520), 0.5: (0.6931, 1.0), 0.1: (2.3026, 3.3219), 0.01: (4.6052, 6.6439)}
    for p, (nats, bits) in expected.items():
        assert round(-math.log(p), 4) == nats and round(cs.nats_to_bits(-math.log(p)), 4) == bits
    assert math.isclose(-math.log(0.01) - -math.log(0.1), math.log(10))
    assert round(-math.log(0.4), 2) == 0.92


def test_rounded_hand_calculations_use_the_displayed_inputs():
    from decimal import Decimal as D
    assert D('2.718') ** 2 == D('7.387524')
    assert (D('2.718') ** 2).quantize(D('.001')) == D('7.388')
    assert (D('2.32') / D('.6931')).quantize(D('.01')) == D('3.35')
    assert 3 * D('.6931') == D('2.0793')
    assert 3 * D('.69314718') == D('2.07944154')
    assert (D('.6590') / D('.2424')).quantize(D('.001')) == D('2.719')
    assert F(1, 6) - F(163, 1000) == F(11, 3000)


def test_counting_requires_uniform_mass_and_independent_dice():
    assert F(1, 2) / (F(1, 2) + F(1, 10)) == F(5, 6) != F(1, 2)
    pairs = [(face, face) for face in range(1, 7)]
    assert all(sum(a == face for a, b in pairs) == sum(b == face for a, b in pairs) == 1
               for face in range(1, 7))  # both marginal distributions are fair
    assert not any(a + b == 7 for a, b in pairs)
    import random
    rng = random.Random(1)
    hits = sum(rng.randint(1, 6) + rng.randint(1, 6) == 7 for _ in range(6))
    assert F(hits, 6) == F(1, 6)  # finite frequency can equal the exact probability
    accepted = [6 * (a - 1) + b - 1 for a, b in cs.two_dice_outcomes()
                if 6 * (a - 1) + b - 1 < 30]
    assert [F(sum(lo <= r < hi for r in accepted), len(accepted))
            for lo, hi in [(0, 18), (18, 27), (27, 30)]] == [F(3, 5), F(3, 10), F(1, 10)]


def test_temperature_limits_depend_on_gaps_and_ties():
    assert cs.softmax([0.001, 0], 0.5)[0] < 0.501
    for t in [0.01, 0.5, 10]:
        assert cs.softmax([1, 1], t) == [0.5, 0.5]
    assert cs.softmax([2, 2, 0], 0.01) == pytest.approx([0.5, 0.5, 0])
    assert cs.softmax([1000, 0], 10)[1] < 1e-40
    assert [F(s, -3) for s in [-1, -2]] == [F(1, 3), F(2, 3)]
    assert [F(s, -2) for s in [-1, -1]] == [F(1, 2), F(1, 2)]


def test_clamping_loses_gradients_and_normalization():
    import torch
    import torch.nn.functional as tF
    clamped_scores = torch.tensor([[0., -1000.]], requires_grad=True)
    clamped_loss = -torch.softmax(clamped_scores, dim=1)[0, 1].clamp(min=1e-12).log()
    clamped_loss.backward()
    assert torch.isfinite(clamped_loss)
    assert clamped_scores.grad.tolist() == [[0., 0.]]
    direct_scores = torch.tensor([[0., -1000.]], requires_grad=True)
    direct_loss = tF.cross_entropy(direct_scores, torch.tensor([1]))
    direct_loss.backward()
    assert direct_loss.item() == 1000.
    assert direct_scores.grad.tolist() == [[1., -1.]]
    assert math.exp(-1000) == 0.0
    assert sum([F(7, 10), F(3, 10), F(1, 10**12)]) > 1


def test_perplexity_measures_observed_loss_not_own_uncertainty():
    q = [0.01, 0.99]
    assert cs.entropy_bits(q) < 0.1
    assert cs.perplexity(-math.log(q[0])) == pytest.approx(100)
    assert cs.perplexity(-math.log(q[0])) > len(q)


def test_perplexity_values_and_uniform_check():
    for p, ppl in [(0.9, 1.1111), (0.5, 2.0), (0.1, 10.0), (0.01, 100.0)]:
        assert round(cs.perplexity(-math.log(p)), 4) == ppl
    average = (math.log(2) + math.log(4) + math.log(8)) / 3
    assert math.isclose(average, math.log(4)) and math.isclose(cs.perplexity(average), 4)
    assert round((2 + 4 + 8) / 3, 2) == 4.67
    for V in [2, 3, 5, 37000, 50000]:
        uniform_loss = -math.log(1 / V)
        assert math.isclose(uniform_loss, math.log(V))
        assert math.isclose(cs.perplexity(uniform_loss), V)
    assert round(math.log(50000), 2) == 10.82 and round(math.log(20), 2) == 3.0
    assert round(math.log(3), 4) == 1.0986
    assert 2 ** 2 == 4 and round(2 * math.log(2), 3) == 1.386
    with pytest.raises(ValueError):
        cs.perplexity(-0.1)


def test_pitfall_numbers():
    assert math.isclose(sum([0.5, 0.3, 0.3]), 1.1)
    assert not math.isclose(sum([0.5, 0.3, 0.3]), 1.0)
    assert round(0.5 / 1.1, 3) == 0.455
    assert math.isclose(sum([0.40, 0.25, 0.15, 0.12, 0.10]), 1.02)
    assert round(-math.log(1e-12), 2) == 27.63 and math.isclose(-math.log(1e-12), 12 * math.log(10))
    assert 0.1 + 0.2 != 0.3 and math.isclose(0.1 + 0.2, 0.3) and 0.1 * 3 == 0.1 + 0.2
    total = 0.0
    for _ in range(10):
        total += 0.1
    assert total == 0.9999999999999999
    if sys.version_info >= (3, 12):
        assert sum([0.1] * 10) == 1.0  # compensated float summation since Python 3.12
    assert F(7, 8) == 1 - F(1, 8)


def test_experiment_matches_evidence_and_quoted_summary():
    out = cs.experiment([0, 1, 2, 3, 4])
    assert out == (EVIDENCE / "experiment_seeds0-4.txt").read_text()
    assert cs.experiment([5, 6, 7, 8, 9]) == (EVIDENCE / "experiment_seeds5-9.txt").read_text()
    def summary(text):
        rows = {}
        for line in text.split("\n\n")[1].splitlines()[1:]:
            n, mean, lo, hi, _ = line.split()
            rows[int(n)] = (float(mean), float(lo), float(hi))
        return rows
    a, b = summary(out), summary(cs.experiment([5, 6, 7, 8, 9]))
    assert a[1000][0] == 0.00893 and a[100000][0] == 0.00165
    assert round(a[1000][0] / a[100000][0], 1) == 5.4
    assert (a[100000][1], a[100000][2]) == (0.00046, 0.00369)
    assert b[1000][0] == 0.0108 and b[100000][0] == 0.00092
    assert round(b[1000][0] / b[100000][0], 1) == 11.7
    assert 5 <= a[1000][0] / a[100000][0] <= 20 and 5 <= b[1000][0] / b[100000][0] <= 20
    for size, (mean, _, _) in a.items():
        assert f"{mean:.5f}" in TEXT


# ---------------------------------------------------------------------------
# 3. Edge cases and safety
# ---------------------------------------------------------------------------

def test_clear_errors_on_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        cs.probability([], [])
    with pytest.raises(ValueError):
        cs.probability([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="sum to 1"):
        cs.check_distribution([0.5, 0.3, 0.3])
    with pytest.raises(ValueError, match="between 0 and 1"):
        cs.check_distribution([1.5, -0.5])
    with pytest.raises(ValueError):
        cs.check_distribution([])
    with pytest.raises(ValueError, match="0 < p"):
        cs.surprise_bits(0)
    with pytest.raises(ValueError, match="temperature"):
        cs.softmax([1.0, 2.0], 0)
    with pytest.raises(ValueError, match="temperature"):
        cs.softmax([1.0, 2.0], -1)
    with pytest.raises(ValueError):
        cs.softmax([])
    with pytest.raises(ValueError, match="whole"):
        cs.bayes_by_counting(1000, F(1, 3), F(1, 2), F(1, 2))
    with pytest.raises(ValueError):
        cs.bayes_by_counting(100, F(3, 2), F(1, 2), F(1, 2))
    with pytest.raises(ValueError):
        cs.experiment([])
    with pytest.raises(ValueError):
        cs.frequency_table(0, [0])
    with pytest.raises(KeyError):
        cs.run_unit("no-such-unit")
    with pytest.raises(ValueError):
        cs.cross_entropy_bits([1.0], [0.5, 0.5])
    with pytest.raises(ValueError, match="work"):
        cs.make_figures(tmp_path / "work" / "should_not_exist")


def test_import_and_unit_runs_write_nothing(tmp_path):
    code = ("import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "[m.run_unit(u) for u in m.UNITS]")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True,
                   capture_output=True, timeout=120)
    assert list(tmp_path.iterdir()) == []


def test_cli_requires_a_choice():
    run = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "choose --unit" in run.stderr
