"""Tests for NN 4B: post-training and RLHF, one idea at a time.

Three groups:
1. the lesson's printed snippets, transcripts and structure stay in step with
   code/nn/posttrain_steps.py and the saved evidence;
2. every quoted quantity is recomputed a second way (typed functions, torch,
   and the functions of Chapter 24 and Chapter 43);
3. edge cases raise clear errors, and nothing writes to disk.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/nn/posttrain_steps.py"
BOOK = ROOT / "tutorial/00_nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time.md"
EVIDENCE = ROOT / "runs/nn_posttrain_steps_20261208"

spec = importlib.util.spec_from_file_location("posttrain_steps", SCRIPT)
ps = importlib.util.module_from_spec(spec)
sys.modules["posttrain_steps"] = ps
spec.loader.exec_module(ps)

TEXT = BOOK.read_text(encoding="utf-8")
EXPECTED_ROUTE = ["continuation", "chat-template", "loss-mask", "masked-loss", "bradley-terry", "reward-pair",
                  "reward-model", "bandit", "policy-gradient", "baseline", "kl", "kl-optimum", "ppo-clip",
                  "rlhf-loop", "dpo", "dpo-optimum", "lazy-rater", "reward-hacking", "evaluate"]


def _sections() -> dict[str, str]:
    parts = re.split(r'<a id="u-([a-z0-9-]+)"></a>\n', TEXT)
    out = {}
    for name, body in zip(parts[1::2], parts[2::2]):
        out[name] = body.split('<a id="two-minutes"></a>')[0]
    return out


SECTIONS = _sections()
CODE = {n: re.search(r"```python\n(.*?)\n```", s, re.S).group(1) for n, s in SECTIONS.items()}
OUTPUT = {n: re.search(r"--unit " + re.escape(n) + r"\n```\n\n```text\n(.*?)```", s, re.S).group(1)
          for n, s in SECTIONS.items()}
P = [0.5, 0.3, 0.2]
R = [2.0, 0.0, -1.0]
Z = [math.log(5), math.log(3), math.log(2)]


# ---------------------------------------------------------------------------
# 1. The lesson, the script and the evidence agree
# ---------------------------------------------------------------------------

def test_route_order_matches_script_and_lesson():
    assert ps.UNITS == EXPECTED_ROUTE == list(SECTIONS)
    route = re.findall(r"^- \[4B\.(\d+) [^\]]+\]\(#u-([a-z0-9-]+)\)$", TEXT, re.M)
    assert [int(n) for n, _ in route] == list(range(1, 20))
    assert [name for _, name in route] == EXPECTED_ROUTE
    headings = re.findall(r'<a id="u-([a-z0-9-]+)"></a>\n## 4B\.(\d+) ', TEXT)
    assert [(n, int(k)) for n, k in headings] == list(zip(EXPECTED_ROUTE, range(1, 20)))


def test_every_python_block_in_the_lesson_is_a_unit_snippet():
    blocks = re.findall(r"```python\n(.*?)\n```", TEXT, re.S)
    assert blocks == [ps.EXAMPLES[n] for n in EXPECTED_ROUTE]


@pytest.mark.parametrize("name", EXPECTED_ROUTE)
def test_snippet_text_fresh_process_cli_and_evidence_agree(name):
    code = CODE[name]
    assert code == ps.EXAMPLES[name]
    fresh = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert fresh.stderr == ""
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", name],
                         capture_output=True, text=True, check=True, timeout=120)
    assert fresh.stdout == cli.stdout == OUTPUT[name] == ps.run_unit(name)
    evidence = "examples_outside_review.json" if name in {"chat-template", "evaluate"} else "examples.json"
    assert json.loads((EVIDENCE / evidence).read_text())[name] == OUTPUT[name]


def test_all_units_evidence_file_matches_cli():
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "all"],
                         capture_output=True, text=True, check=True, timeout=120)
    assert cli.stdout == (EVIDENCE / "all_units_outside_review.txt").read_text()
    assert cli.stdout.count("=== ") == len(EXPECTED_ROUTE)


def test_unit_contract_has_all_seven_parts():
    labels = ["Plain words.", "Say it aloud.", "How to think", "Worked by hand.",
              "Python, line by line.", "Common mistake.", "Check yourself."]
    for name, section in SECTIONS.items():
        positions = []
        for label in labels:
            marker = f"**{label}"
            assert marker in section, (name, label)
            positions.append(section.index(marker))
        assert positions == sorted(positions), name
        assert "> **Mental model:**" in section.split("**Plain words.**")[0], name
        assert "**Predict first.**" in section, name
        assert "**[run here]**" in section, name
        assert "<details><summary>Worked solution: open after your attempt</summary>" in section, name


def test_header_sources_and_forbidden_wording():
    head = TEXT[:3000]
    for field in ["**Level:**", "**Goal:**", "**Code:**", "**Time:**"]:
        assert field in head
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job", "when available",
                   "powerful", "elegant", "it's worth noting"]:
        assert phrase not in lowered, phrase
    for heading in ["## 🔬 Do:", "## 📓 Act:", "## ✅ Check yourself", "## Sources", "**Primary sources**",
                    "**Secondary sources to expand with**", "**Unverified claims**",
                    "## How to explain RLHF in two minutes"]:
        assert heading in TEXT, heading
    for arxiv in ["1706.03741", "1909.08593", "2009.01325", "2203.02155", "1707.06347", "2305.18290"]:
        assert f"https://arxiv.org/abs/{arxiv}" in TEXT
    checked = ((EVIDENCE / "sources_checked.md").read_text()
               + (EVIDENCE / "outside_review_sources.md").read_text())
    for url in set(re.findall(r"https?://[^\s)>\]]+", TEXT)):
        assert url.rstrip(".,") .split("#")[0] in checked, url


def test_relative_links_and_anchors_resolve():
    for target, anchor in re.findall(r"\]\(([^)\s#]+)(#[^)]*)?\)", TEXT):
        if target.startswith("http"):
            continue
        path = (BOOK.parent / target).resolve()
        assert path.exists(), target
    for anchor in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert f'id="{anchor}"' in TEXT, anchor


def test_thread_audit_scores_lesson_100():
    spec_t = importlib.util.spec_from_file_location("thread_audit_nn4b", ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(audit)
    result = audit.score_file(BOOK)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_figures_exist_and_are_small():
    for name in ["nn4b_pipeline.png", "nn4b_clip.png", "nn4b_overopt.png"]:
        path = ROOT / "tutorial/figures" / name
        assert path.exists() and 1_000 < path.stat().st_size < 300_000
        assert f"](figures/{name})" in TEXT


def test_experiment_matches_evidence_and_lesson():
    for seeds, name in (([0, 1, 2, 3, 4], "experiment_seeds0-4.txt"), ([5, 6, 7, 8, 9], "experiment_seeds5-9.txt")):
        assert ps.experiment(seeds) + "\n" == (EVIDENCE / name).read_text()
    first = (EVIDENCE / "experiment_seeds0-4.txt").read_text()
    assert first in TEXT
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--experiment", "--seeds", "0", "1", "2", "3", "4"],
                         capture_output=True, text=True, check=True, timeout=120)
    assert cli.stdout == first
    # The sentences of the reference-results paragraph, recomputed.
    scores = ps.hack_scores()
    runs = [ps.rlhf_trajectory(ps.HACK_REFERENCE, scores, 2.0, ps.EXPERIMENT_UPDATES, 8, 0.02, s) for s in range(5)]
    at = {u: [run[c][0] for run in runs] for c, u in enumerate(ps.EXPERIMENT_UPDATES)}
    for updates, mean, low, high in [(100, 0.5930, 0.5825, 0.6022), (500, 0.4808, 0.4113, 0.5175),
                                     (1000, 0.0641, 0.0624, 0.0657)]:
        assert round(sum(at[updates]) / 5, 4) == mean
        assert (round(min(at[updates]), 4), round(max(at[updates]), 4)) == (low, high)
    assert round(sum(at[300]) / 5, 4) == 0.5852
    for run in runs:  # H2 in every seed: above the start, later below it
        truths = [p[0] for p in run]
        assert max(truths[:4]) > 0.5 and min(truths[4:]) < 0.5
    rm = [round(sum(ps.expected_reward(run[c], scores) for run in runs) / 5, 2) for c in (0, 1, 2, 3, 5)]
    assert rm == [4.30, 4.94, 5.22, 6.97, 16.66]
    second = [ps.rlhf_trajectory(ps.HACK_REFERENCE, scores, 2.0, ps.EXPERIMENT_UPDATES, 8, 0.02, s)
              for s in range(5, 10)]
    means = [round(sum(run[c][0] for run in second) / 5, 4) for c in (1, 2, 3, 5)]
    assert means == [0.5936, 0.5781, 0.3803, 0.0624]
    assert (round(min(run[3][0] for run in second), 4), round(max(run[3][0] for run in second), 4)) == (0.1547, 0.5578)
    for quoted in ["0.5930", "0.5825 to 0.6022", "0.4113 to 0.5175", "0.1547 to 0.5578"]:
        assert quoted in TEXT


def test_bridge_transcript_matches_lesson_and_evidence():
    out = ps.bridge() + "\n"
    assert out == (EVIDENCE / "bridge.txt").read_text()
    assert out in TEXT


def test_two_minute_script_structure_and_numbers():
    script = TEXT.split("> **Claim.**")[1].split("Then draw the pipeline figure")[0]
    for part in ["Stage one, supervised fine-tuning.", "Stage two, the reward model.",
                 "Stage three, policy optimisation.", "Why the KL term.", "Evidence.", "Caveat."]:
        assert f"**{part}**" in script
    for quoted in ["4.3 to 18.2", "0.53", "0.0001", "62.5%"]:
        assert quoted in script


# ---------------------------------------------------------------------------
# 2. Every quoted number, a second way
# ---------------------------------------------------------------------------

def test_continuation_by_function_and_by_hand_trace():
    corpus = "sort 4 1 3 gives 1 3 4 . numbers 4 1 3 ascending 1 3 4 . sort 4 1 3 gives 1 3 4 ."
    counts = ps.trigram_counts(corpus)
    assert counts[("4", "1", "3")] == {"gives": 2, "ascending": 1}
    assert counts[("3", "4", ".")] == {"numbers": 1, "sort": 1}
    assert " ".join(ps.continue_text(corpus, "sort 4 1 3", 12)) == "gives 1 3 4 . numbers 4 1 3 gives 1 3"
    assert ps.continue_text(corpus, "numbers 4 1 3", 4) == ["gives", "1", "3", "4"]
    assert "continuation: gives 1 3 4 . numbers 4 1 3 gives 1 3" in OUTPUT["continuation"]


def test_chat_template_and_mask_match_chapter_24():
    tokens = ps.chat_tokens("sort 5 7 9 0", "0 5 7 9")
    assert len(tokens) == 22 and len("sort 5 7 9 0") == 12 and len("0 5 7 9") == 7
    assert len("".join(tokens)) == 47
    assert str(tokens) in OUTPUT["chat-template"]
    mask = ps.loss_mask(tokens)
    assert mask == [0] * 14 + [1] * 8
    assert len(ps.chat_tokens("sort 2 1")) == 10
    # Chapter 24 prints the same tokens and mask in its section 24.3.
    ch24 = (ROOT / "tutorial/24_post_training.md").read_text()
    assert f"tokens : {tokens}" in ch24 and f"mask   : {mask}" in ch24 and "8 of 22 tokens carry loss" in ch24
    post = ps.chapter24()
    tok = post.ChatTokenizer(sorted(set("sort 0123456789")))
    ids = tok.encode_chat("sort 5 7 9 0", "0 5 7 9")
    assert [tok.decode([i]) for i in ids] == tokens
    assert len(tok.encode_chat("sort 2 1")) == 10
    words = ["<|user|>", "2", "1", "<|assistant|>", "1", "2", "<|end|>"]
    assert ps.loss_mask(words) == [0, 0, 0, 0, 1, 1, 1]


def test_masked_loss_by_hand_torch_and_chapter_24():
    p = [0.10, 0.25, 0.50, 0.50, 0.25, 0.80]
    target_mask = [0, 0, 0, 1, 1, 1]
    losses = [-math.log(v) for v in p]
    assert [round(v, 4) for v in losses] == [2.3026, 1.3863, 0.6931, 0.6931, 1.3863, 0.2231]
    assert round(sum(losses) / 6, 4) == 1.1141
    assert round(ps.masked_mean_loss(p, target_mask), 4) == 0.7675
    assert round(sum(l * m for l, m in zip(losses, target_mask)) / 6, 4) == 0.3838   # the common mistake
    assert round(ps.masked_mean_loss([0.1, 0.25, 0.5, 0.8, 0.5, 0.9], target_mask), 4) == 0.3406
    # torch with reduction="none" and an explicit mask
    vocab = ["<|user|>", "<|assistant|>", "<|end|>", "1", "2"]
    tokens = ["<|user|>", "2", "1", "<|assistant|>", "1", "2", "<|end|>"]
    rows, ids = [], [vocab.index(t) for t in tokens]
    for pos in range(6):
        row = [(1 - p[pos]) / 4] * 5
        row[ids[pos + 1]] = p[pos]
        rows.append([math.log(x) for x in row])
    logits = torch.tensor(rows, dtype=torch.float64)
    nll = torch.nn.functional.cross_entropy(logits, torch.tensor(ids[1:]), reduction="none")
    m = torch.tensor(target_mask, dtype=torch.float64)
    assert float((nll * m).sum() / m.sum()) == pytest.approx(ps.masked_mean_loss(p, target_mask), abs=1e-12)

    # Chapter 24's own masked_lm_loss on a stub model that returns these logits
    class Stub(torch.nn.Module):
        def forward(self, x):
            return logits.unsqueeze(0)

    post = ps.chapter24()
    full_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.float64)
    got = post.masked_lm_loss(Stub(), torch.tensor([ids]), full_mask)
    assert float(got) == pytest.approx(ps.masked_mean_loss(p, target_mask), abs=1e-12)


def test_bradley_terry_numbers_and_chapter_24():
    assert round(math.exp(1.3), 4) == 3.6693 and round(math.exp(-0.4), 4) == 0.6703
    assert round(math.exp(-1.7), 4) == 0.1827
    share = math.exp(1.3) / (math.exp(1.3) + math.exp(-0.4))
    assert share == pytest.approx(ps.bt_probability(1.3, -0.4), abs=1e-15)
    assert round(share, 4) == 0.8455
    assert ps.bt_probability(11.3, 9.6) == pytest.approx(share, abs=1e-12)
    assert ps.sigmoid(-2) + ps.sigmoid(2) == pytest.approx(1.0)
    assert [round(ps.sigmoid(d), 4) for d in (-4, -2, 0, 2, 4)] == [0.0180, 0.1192, 0.5, 0.8808, 0.9820]
    assert round(ps.bt_loss(1.3, -0.4), 4) == 0.1678
    gw, gl = ps.bt_gradients(1.3, -0.4)
    assert (round(gw, 4), round(gl, 4)) == (-0.1545, 0.1545)
    assert round(ps.bt_loss(1.3 - gw, -0.4 - gl), 4) == 0.1259 and round(ps.bt_probability(1.4545, -0.5545), 4) == 0.8817
    assert round(ps.bt_loss(0.0, 1.7), 4) == 1.8678
    assert ps.bt_loss(0, 0) == pytest.approx(math.log(2)) and ps.bt_gradients(3.0, 3.0) == (-0.5, 0.5)
    # autograd and Chapter 24's function
    post = ps.chapter24()
    rw = torch.tensor([1.3], dtype=torch.float64, requires_grad=True)
    rl = torch.tensor([-0.4], dtype=torch.float64, requires_grad=True)
    loss = post.bradley_terry_loss(rw, rl)
    loss.backward()
    assert float(loss) == pytest.approx(ps.bt_loss(1.3, -0.4), abs=1e-12)
    assert float(rw.grad) == pytest.approx(gw, abs=1e-12) and float(rl.grad) == pytest.approx(gl, abs=1e-12)
    assert "P(w > l) = sigma(delta) = 0.8455; loss = -log sigma = 0.1678" in (ROOT / "tutorial/24_post_training.md").read_text()


def test_reward_model_training_against_torch_and_quoted_numbers():
    pairs = ps.lazy_rater_pairs(0, 200)
    train, held = pairs[:150], pairs[150:]
    assert train[0] == ("4 8 9", "2 4 1")
    assert ps.features("4 8 9") == [2, 0] and ps.features("2 4 1") == [1, 1] and ps.features("2 1 3 4") == [2, 1]
    assert all(ps.features(c)[1] < ps.features(r)[1] for c, r in pairs)
    weights, losses = ps.train_reward_model(train, steps=201)
    assert [round(losses[s], 4) for s in (0, 1, 10, 100, 200)] == [0.6931, 0.4434, 0.0934, 0.0100, 0.0050]
    assert [round(w, 4) for w in weights] == [2.6042, -2.6042]
    assert sum(ps.reward_score(weights, c) > ps.reward_score(weights, r) for c, r in held) == 50
    probes = {"1 2 3": 5.2084, "1 1 1": 5.2084, "3 1 2": 0.0, "3 2 1": -5.2084, "1 1 1 1 1 1 1 1": 18.2294}
    for answer, value in probes.items():
        assert ps.reward_score(weights, answer) == pytest.approx(value, abs=5e-5)
    assert round(2.6042 * 2 - 2.6042, 4) == 2.6042
    # The same training with torch autograd and Chapter 24's loss.
    post = ps.chapter24()
    xc = torch.tensor([ps.features(c) for c, _ in train], dtype=torch.float64)
    xr = torch.tensor([ps.features(r) for _, r in train], dtype=torch.float64)
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    for _ in range(201):
        loss = post.bradley_terry_loss(xc @ w, xr @ w)
        grad, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= 0.5 * grad
    assert w.tolist() == pytest.approx(weights, abs=1e-9)
    # One pair by hand: the first update from zero weights.
    one, _ = ps.train_reward_model([("4 8 9", "2 4 1")], steps=1)
    assert one == pytest.approx([0.25, -0.25])


def test_bandit_expected_reward_and_sampling():
    assert ps.expected_reward(P, R) == pytest.approx(0.8)
    assert ps.expected_reward([0.6, 0.3, 0.1], R) == pytest.approx(1.1)
    rng = random.Random(0)
    got = []
    for n in (10, 1000, 100000):
        got.append(round(sum(R[rng.choices([0, 1, 2], weights=P)[0]] for _ in range(n)) / n, 4))
    assert got == [0.9, 0.822, 0.8]
    assert "J=0.800000" in (ROOT / "tutorial/43_rl_for_post_training.md").read_text()


def test_policy_gradient_four_ways():
    exact = ps.policy_gradient_exact(P, R)
    assert exact == pytest.approx([0.6, -0.24, -0.36], abs=1e-12) and sum(exact) == pytest.approx(0.0, abs=1e-12)
    assert ps.softmax(Z) == pytest.approx(P, abs=1e-12)
    assert ps.finite_difference_gradient(Z, R) == pytest.approx(exact, abs=1e-8)
    z = torch.tensor(Z, dtype=torch.float64, requires_grad=True)
    (z.softmax(-1) * torch.tensor(R, dtype=torch.float64)).sum().backward()
    assert z.grad.tolist() == pytest.approx(exact, abs=1e-12)
    sampled = ps.sampled_policy_gradient(P, R, 100000, 0)
    assert [round(v, 4) for v in sampled] == [0.6009, -0.24, -0.3609]
    assert sampled == pytest.approx(exact, abs=0.01)
    assert ps.policy_gradient_exact([0.25, 0.25, 0.5], [4, 0, 0]) == pytest.approx([0.75, -0.25, -0.5])
    assert ps.policy_gradient_exact([0.5, 0.5], [1, 0]) == pytest.approx([0.25, -0.25])
    # Chapter 43's reinforce_loss, averaged exactly over the three answers.
    pg, _, _ = ps.chapter43()
    z2 = torch.tensor(Z, dtype=torch.float64, requires_grad=True)
    logp = z2.log_softmax(-1)
    total = torch.zeros(3, dtype=torch.float64)
    for i in range(3):
        g, = torch.autograd.grad(-pg.reinforce_loss(logp[i].view(1, 1), torch.tensor([R[i]], dtype=torch.float64)),
                                 z2, retain_graph=True)
        total += P[i] * g
    assert total.tolist() == pytest.approx(exact, abs=1e-12)
    assert "exact_autograd_gradient= [0.6, -0.24000000000000005, -0.36000000000000015]" in \
        (ROOT / "tutorial/43_rl_for_post_training.md").read_text()


def test_baseline_unbiased_and_measured_spread():
    best = ps.best_constant_baseline(P, R)
    assert round(best, 6) == 0.296774
    quoted = {0.0: 0.4088, 0.8: 0.5112, best: 0.3542}
    for b, spread in quoted.items():
        mean, got = ps.gradient_moments(P, R, b)
        assert mean == pytest.approx([0.6, -0.24, -0.36], abs=1e-12)
        assert round(got, 4) == spread
    for b in [x / 20 for x in range(-40, 41)]:            # no constant beats the best one
        assert ps.gradient_moments(P, R, b)[1] >= ps.gradient_moments(P, R, best)[1] - 1e-12
    shifted = [12.0, 10.0, 9.0]
    assert round(ps.gradient_moments(P, shifted, 0.0)[1], 4) == 66.0888
    assert round(ps.gradient_moments(P, shifted, 10.8)[1], 4) == 0.5112
    assert round(66.0888 / 0.5112) == 129
    assert ps.gradient_moments(P, [102.0, 100.0, 99.0], 100.8)[0] == pytest.approx([0.6, -0.24, -0.36], abs=1e-9)
    assert ps.gradient_moments([0.5, 0.5], [1, 0], 0.5)[1] == pytest.approx(0.0)
    # The hand table: the three one-sample pushes for b = 0 and b = 0.8.
    push = lambda i, b: [(R[i] - b) * ((1.0 if i == j else 0.0) - P[j]) for j in range(3)]
    assert push(0, 0) == pytest.approx([1.0, -0.6, -0.4]) and push(2, 0) == pytest.approx([0.5, 0.3, -0.8])
    assert push(0, 0.8) == pytest.approx([0.6, -0.36, -0.24]) and push(1, 0.8) == pytest.approx([0.4, -0.56, 0.16])
    assert push(2, 0.8) == pytest.approx([0.9, 0.54, -1.44])
    ch43 = (ROOT / "tutorial/43_rl_for_post_training.md").read_text()
    for value in ["variance_trace=0.408800", "variance_trace=0.511200", "baseline=0.296774", "variance_trace=0.354194"]:
        assert value in ch43
    # Sampling check: with a baseline the sampled mean is still the gradient.
    assert ps.sampled_policy_gradient(P, R, 50000, 1, baseline=0.8) == pytest.approx([0.6, -0.24, -0.36], abs=0.02)


def test_kl_values_and_properties():
    assert round(ps.kl_divergence([0.8, 0.1, 0.1], P), 4) == 0.1968
    assert round(ps.kl_divergence(P, [0.8, 0.1, 0.1]), 4) == 0.2332
    assert ps.kl_divergence(P, P) == 0.0
    assert ps.kl_divergence([1, 0, 0], P) == pytest.approx(math.log(2))
    assert ps.kl_divergence([0, 0, 1], P) == pytest.approx(math.log(5))
    terms = [0.8 * math.log(1.6), 0.1 * math.log(1 / 3), 0.1 * math.log(0.5)]
    assert [round(t, 4) for t in terms] == [0.3760, -0.1099, -0.0693]
    p = torch.tensor([0.8, 0.1, 0.1], dtype=torch.float64)
    q = torch.tensor(P, dtype=torch.float64)
    assert float(torch.nn.functional.kl_div(q.log(), p, reduction="sum")) == pytest.approx(
        ps.kl_divergence([0.8, 0.1, 0.1], P), abs=1e-12)
    rng = random.Random(3)
    for _ in range(200):                                    # Gibbs' inequality on random pairs
        a = ps.softmax([rng.uniform(-3, 3) for _ in range(4)])
        b = ps.softmax([rng.uniform(-3, 3) for _ in range(4)])
        assert ps.kl_divergence(a, b) >= 0


def test_closed_form_optimum_is_the_maximum():
    best, z = ps.kl_optimum(P, R, 1.0)
    assert [round(v, 4) for v in best] == [0.9082, 0.0737, 0.0181] and round(z, 4) == 4.0681
    assert [round(v, 4) for v in (0.5 * math.e ** 2, 0.2 / math.e)] == [3.6945, 0.0736]
    assert ps.regularized_objective(best, P, R, 1.0) == pytest.approx(math.log(z), abs=1e-12)
    assert round(math.log(z), 4) == 1.4032
    quoted = {10.0: ([0.5594, 0.2748, 0.1658], 0.9531, 0.0076, 0.8771), 1.0: ([0.9082, 0.0737, 0.0181], 1.7983, 0.3951, 1.4032),
              0.5: ([0.9882, 0.0109, 0.001], 1.9753, 0.6319, 1.6594), 0.1: ([1.0, 0.0, 0.0], 2.0, 0.6931, 1.9307)}
    for beta, (policy, er, kl, obj) in quoted.items():
        b, zz = ps.kl_optimum(P, R, beta)
        assert [round(v, 4) for v in b] == policy
        assert round(ps.expected_reward(b, R), 4) == er and round(ps.kl_divergence(b, P), 4) == kl
        assert round(beta * math.log(zz), 4) == obj
        rng = random.Random(int(beta * 10))
        for _ in range(2000):                               # no random policy beats it; identity J = b ln Z - b KL
            other = ps.softmax([rng.uniform(-4, 4) for _ in range(3)])
            j = ps.regularized_objective(other, P, R, beta)
            assert j <= beta * math.log(zz) + 1e-12
            assert j == pytest.approx(beta * math.log(zz) - beta * ps.kl_divergence(other, b), abs=1e-9)
    assert ps.regularized_objective(P, P, R, 1.0) == pytest.approx(0.8)
    assert round(ps.regularized_objective([1, 0, 0], P, R, 1.0), 4) == 1.3069
    two, _ = ps.kl_optimum([0.5, 0.5], [1, 0], 1.0)
    assert [round(v, 4) for v in two] == [0.7311, 0.2689] and two[0] == pytest.approx(ps.sigmoid(1.0))
    # Chapter 24's worked example of the same formula.
    b24, z24 = ps.kl_optimum([0.4, 0.3, 0.2, 0.1], [1.0, 0.0, 2.0, -1.0], 0.5)
    assert [round(v, 4) for v in b24] == [0.2083, 0.0211, 0.7696, 0.001] and round(z24, 4) == 14.1888


def test_ppo_clip_table_and_chapter_43():
    table = {(1.0, 1.0): 1.0, (1.1, 1.0): 1.1, (1.3, 1.0): 1.2, (0.5, 1.0): 0.5,
             (1.0, -1.0): -1.0, (0.9, -1.0): -0.9, (0.5, -1.0): -0.8, (1.3, -1.0): -1.3}
    _, ppo, _ = ps.chapter43()
    for (ratio, adv), value in table.items():
        assert ps.ppo_clip_objective(ratio, adv) == pytest.approx(value)
        got = ppo.clipped_surrogate(torch.tensor(math.log(ratio), dtype=torch.float64),
                                    torch.tensor(0.0, dtype=torch.float64), torch.tensor(adv, dtype=torch.float64))
        assert float(got) == pytest.approx(value)
        assert f"{ratio:5.2f}  {adv:+9.1f}" in OUTPUT["ppo-clip"]
    assert 0.65 / 0.5 == pytest.approx(1.3)
    assert ps.ppo_clip_objective(1.5, 2.0) == pytest.approx(2.4)
    assert ps.ppo_clip_objective(0.6, -2.0) == pytest.approx(-1.6)
    # flat on the helpful side, sloped on the harmful side
    assert ps.ppo_clip_objective(1.4, 1.0) == ps.ppo_clip_objective(1.9, 1.0)
    assert ps.ppo_clip_objective(0.4, 1.0) < ps.ppo_clip_objective(0.6, 1.0)
    assert ps.ppo_clip_objective(1.9, -1.0) < ps.ppo_clip_objective(1.4, -1.0)


def test_regularized_gradient_formula_and_loop_fixed_point():
    beta = 1.0
    for policy in ([0.7, 0.2, 0.1], P, [0.2, 0.3, 0.5]):
        z = [math.log(v) for v in policy]
        kl = ps.kl_divergence(policy, P)
        j = ps.expected_reward(policy, R)
        formula = [policy[i] * ((R[i] - beta * math.log(policy[i] / P[i])) - (j - beta * kl)) for i in range(3)]
        h, numeric = 1e-6, []
        for i in range(3):
            up, down = list(z), list(z)
            up[i] += h
            down[i] -= h
            numeric.append((ps.regularized_objective(ps.softmax(up), P, R, beta)
                            - ps.regularized_objective(ps.softmax(down), P, R, beta)) / (2 * h))
        assert formula == pytest.approx(numeric, abs=1e-8)
    assert round(2 - math.log(0.7 / 0.5), 4) == 1.6635
    best, zz = ps.kl_optimum(P, R, beta)
    signals = [R[i] - beta * math.log(best[i] / P[i]) for i in range(3)]
    assert signals == pytest.approx([math.log(zz)] * 3, abs=1e-12)
    rounded = [0.9082, 0.0737, 0.0181]
    assert [round(R[i] - math.log(rounded[i] / P[i]), 4) for i in range(3)] == [1.4031, 1.4038, 1.4024]
    final = ps.rlhf_loop(P, R, beta, 2000, 32, 0.1, 0)
    assert [round(v, 3) for v in final] == [0.908, 0.074, 0.018]
    for seed in (1, 2):
        assert ps.rlhf_loop(P, R, beta, 3000, 32, 0.1, seed) == pytest.approx(best, abs=5e-3)


def test_dpo_pair_and_population_optimum():
    assert ps.dpo_margin(-2.0, -5.0, -2.5, -4.0, 0.1) == pytest.approx(0.15)
    assert round(ps.sigmoid(0.15), 4) == 0.5374 and round(math.exp(-0.15), 4) == 0.8607
    assert round(ps.dpo_pair_loss(-2.0, -5.0, -2.5, -4.0, 0.1), 4) == 0.6210
    assert round(1 - ps.sigmoid(0.15), 4) == 0.4626
    assert ps.dpo_pair_loss(-1.0, -7.0, -1.0, -7.0, 0.3) == pytest.approx(math.log(2))
    assert ps.dpo_margin(-3.0, -3.0, -4.0, -2.0, 0.5) == pytest.approx(1.0)
    assert round(ps.dpo_pair_loss(-3.0, -3.0, -4.0, -2.0, 0.5), 4) == 0.3133
    assert 0.1 * (-2.0 + 5.0) == pytest.approx(0.30)
    post = ps.chapter24()
    t = [torch.tensor([v], dtype=torch.float64) for v in (-2.0, -5.0, -2.5, -4.0)]
    loss, margin = post.dpo_loss(t[0], t[1], t[2], t[3], 0.1)
    assert float(loss) == pytest.approx(ps.dpo_pair_loss(-2.0, -5.0, -2.5, -4.0, 0.1), abs=1e-12)
    assert "margin = beta [(-2.0 - -2.5) - (-5.0 - -4.0)] = 0.15; loss = -log sigma(0.15) = 0.6210" in \
        (ROOT / "tutorial/24_post_training.md").read_text()
    # Population DPO: gradient formula against finite differences, and the optimum.
    z = [0.3, -0.2, 0.1]
    p = ps.softmax(z)
    implicit = [math.log(a / b) for a, b in zip(p, P)]
    formula = [-sum(ps.sigmoid(R[i] - R[j]) - ps.sigmoid(implicit[i] - implicit[j]) for j in range(3) if j != i) / 3
               for i in range(3)]
    h = 1e-6
    for i in range(3):
        up, down = list(z), list(z)
        up[i] += h
        down[i] -= h
        numeric = (ps.dpo_population_loss(up, P, R, 1.0) - ps.dpo_population_loss(down, P, R, 1.0)) / (2 * h)
        assert formula[i] == pytest.approx(numeric, abs=1e-7)
    start = [math.log(v) for v in P]
    assert round(ps.dpo_population_loss(start, P, R, 1.0), 4) == 0.6931
    hand_a = -((ps.sigmoid(2) - 0.5) + (ps.sigmoid(3) - 0.5))
    hand_c = -((ps.sigmoid(-3) - 0.5) + (ps.sigmoid(-1) - 0.5))
    assert (round(hand_a, 4), round(hand_c, 4)) == (-0.8334, 0.6836)
    assert round(-((0.0474 - 0.5) + (0.2689 - 0.5)), 4) == 0.6837 and round(-((0.8808 - 0.5) + (0.9526 - 0.5)), 4) == -0.8334
    assert [round(ps.sigmoid(v), 4) for v in (2, 3, 1)] == [0.8808, 0.9526, 0.7311]
    fitted = ps.dpo_population_fit(P, R, 1.0)
    best = ps.kl_optimum(P, R, 1.0)[0]
    assert fitted == pytest.approx(best, abs=1e-9)
    assert round(ps.dpo_population_loss([math.log(v) for v in fitted], P, R, 1.0), 4) == 0.3795
    assert math.log(fitted[0] / 0.5) - math.log(fitted[2] / 0.2) == pytest.approx(3.0, abs=1e-8)
    assert round(math.log(0.9082 / 0.5) - math.log(0.0181 / 0.2), 4) == 2.9993
    assert round(math.log(0.9082 / 0.5), 4) == 0.5969 and round(math.log(0.0181 / 0.2), 4) == -2.4024
    for beta in (0.5, 2.0):                                  # the same holds for other betas
        assert ps.dpo_population_fit(P, R, beta, steps=20000, learning_rate=1.5 / beta ** 2) == \
            pytest.approx(ps.kl_optimum(P, R, beta)[0], abs=1e-6)


def test_lazy_rater_ceiling():
    rater, truth = [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]
    quoted = {1.0: (0.9158, 0.5724), 0.5: (0.9673, 0.6045), 0.1: (1.0, 0.625), 0.01: (1.0, 0.625)}
    for beta, (passes, correct) in quoted.items():
        policy = ps.kl_optimum(P, rater, beta)[0]
        assert round(ps.expected_reward(policy, rater), 4) == passes
        assert round(ps.expected_reward(policy, truth), 4) == correct
        assert policy[0] <= 0.625 + 1e-12
    half = ps.kl_optimum(P, rater, 0.5)[0]
    assert [round(v, 4) for v in half] == [0.6045, 0.3627, 0.0327]
    assert round(0.5 * math.e ** 2 + 0.3 * math.e ** 2 + 0.2, 4) == 6.1112
    assert ps.kl_optimum(P, rater, 0.01)[0][1] == pytest.approx(0.375)
    assert ps.kl_optimum([0.2, 0.6, 0.2], rater, 0.01)[0][0] == pytest.approx(0.25)


def test_reward_hacking_table_and_hand_example():
    scores = ps.hack_scores()
    assert scores == pytest.approx([5.2084, 5.2084, 0.0, 18.2294], abs=1e-9)
    assert [ps.features(a) for a in ps.HACK_ANSWERS] == [[2, 0], [2, 0], [1, 1], [7, 0]]
    quoted = {1000.0: (4.3032, 0.0, 0.5005), 20.0: (4.6342, 0.0087, 0.5190), 10.0: (5.0603, 0.0412, 0.5288),
              5.0: (6.6072, 0.2840, 0.5021), 2.0: (16.8268, 3.7908, 0.0664), 1.0: (18.2271, 4.6027, 0.0001)}
    truths = []
    for beta, (rm, kl, correct) in quoted.items():
        policy = ps.kl_optimum(ps.HACK_REFERENCE, scores, beta)[0]
        assert round(ps.expected_reward(policy, scores), 4) == rm
        assert round(ps.kl_divergence(policy, ps.HACK_REFERENCE), 4) == kl
        assert round(policy[0], 4) == correct
        truths.append(policy[0])
    assert truths[2] == max(truths) and truths[-1] < 0.001      # rises, then collapses
    five = ps.kl_optimum(ps.HACK_REFERENCE, scores, 5.0)[0]
    assert [round(v, 4) for v in five] == [0.5021, 0.2912, 0.0709, 0.1358]
    assert round(math.exp(5.2084 / 5), 4) == 2.8340 and round(math.exp(18.2294 / 5), 3) == 38.316
    assert round(ps.kl_optimum(ps.HACK_REFERENCE, scores, 1.0)[0][3], 4) == 0.9998
    two = ps.kl_optimum(ps.HACK_REFERENCE, scores, 2.0)[0]
    assert [round(v, 4) for v in two] == [0.0664, 0.0385, 0.002, 0.8931]
    assert round(ps.expected_reward(two, ps.HACK_PROXY), 4) == 0.9980
    assert round(ps.expected_reward(ps.HACK_REFERENCE, scores), 4) == 4.2969


def test_evaluation_numbers():
    assert round(math.sqrt(0.25 / 200), 4) == 0.0354 and math.sqrt(0.25 / 2500) == pytest.approx(0.01)
    ten = [0.5288, 0.3067, 0.1256, 0.0389]
    assert round(math.sqrt(ten[0] * (1 - ten[0]) / 200), 4) == 0.0353
    assert round(sum(a * b for a, b in zip(ten, ps.HACK_PROXY)), 4) == 0.8744
    measured = {}
    for name, policy in (("ref", ps.HACK_REFERENCE), ("ten", ten)):
        measured[name] = [sum(ps.HACK_TRUTH[i] for i in random.Random(seed).choices(range(4), weights=policy, k=200)) / 200
                          for seed in range(5)]
    assert measured["ref"] == [0.465, 0.505, 0.49, 0.48, 0.51] and measured["ten"] == [0.49, 0.56, 0.56, 0.515, 0.53]
    assert max(measured["ref"]) > min(measured["ten"])           # the ranges overlap
    differences = [a - b for a, b in zip(measured["ten"], measured["ref"])]
    assert differences == pytest.approx([0.025, 0.055, 0.070, 0.035, 0.020])
    # Shared draws couple successes: ref correctness implies beta-10 correctness.
    for seed in range(5):
        ref_draws = random.Random(seed).choices(range(4), weights=ps.HACK_REFERENCE, k=200)
        ten_draws = random.Random(seed).choices(range(4), weights=ten, k=200)
        assert all((a != 0 or b == 0) for a, b in zip(ref_draws, ten_draws))
    d = ten[0] - ps.HACK_REFERENCE[0]
    assert round(math.sqrt(d * (1 - d) / 200), 6) == 0.011826
    independent_var = (0.25 + ten[0] * (1 - ten[0])) / 200
    covariance = (0.5 - 0.5 * ten[0]) / 200
    assert independent_var - 2 * covariance == pytest.approx(d * (1 - d) / 200)
    assert (0.5 - 0.0664) / 0.0354 > 10 and (0.5288 - 0.5) / 0.0354 < 1


def test_above_average_logit_can_rise_while_probability_falls():
    p, reward = [0.8, 0.1, 0.1], [2, 1.9, 0]
    gradient = ps.policy_gradient_exact(p, reward)
    updated = ps.softmax([math.log(v) + 0.1 * g for v, g in zip(p, gradient)])
    assert reward[1] > ps.expected_reward(p, reward) and gradient[1] > 0
    assert updated[1] < p[1]
    assert ps.expected_reward(updated, reward) > ps.expected_reward(p, reward)


def test_preference_offset_is_invariant_but_scale_and_large_loss_are_valid():
    assert ps.bt_probability(1, 0) == ps.bt_probability(11, 10)
    assert ps.bt_probability(10, 0) > ps.bt_probability(1, 0)
    assert ps.dpo_pair_loss(-11, -1, -1, -1, 1) == pytest.approx(math.log1p(math.exp(10)))
    assert ps.dpo_pair_loss(-11, -1, -1, -1, 1) > math.log(2)


# ---------------------------------------------------------------------------
# 3. Edge cases and hygiene
# ---------------------------------------------------------------------------

def test_clear_errors_on_bad_inputs():
    with pytest.raises(ValueError, match="sums to"):
        ps.expected_reward([0.5, 0.6], [1, 0])
    with pytest.raises(ValueError, match="negative"):
        ps.check_distribution([1.2, -0.2])
    with pytest.raises(ValueError, match="empty"):
        ps.check_distribution([])
    with pytest.raises(ValueError, match="infinite"):
        ps.kl_divergence([0.5, 0.5], [1.0, 0.0])
    with pytest.raises(ValueError, match="same outcomes"):
        ps.kl_divergence([0.5, 0.5], [0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="beta must be positive"):
        ps.kl_optimum(P, R, 0.0)
    with pytest.raises(ValueError, match="beta must be positive"):
        ps.rlhf_loop(P, R, -1.0, 10, 8, 0.1, 0)
    with pytest.raises(ValueError, match="ascending"):
        ps.rlhf_trajectory(P, R, 1.0, [10, 5], 8, 0.1, 0)
    with pytest.raises(ValueError, match="divide by zero"):
        ps.masked_mean_loss([0.5, 0.5], [0, 0])
    with pytest.raises(ValueError, match="one probability"):
        ps.masked_mean_loss([0.5], [1, 1])
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        ps.masked_mean_loss([0.0, 0.5], [1, 1])
    with pytest.raises(ValueError, match="no <\\|assistant\\|> marker"):
        ps.loss_mask(["<|user|>", "a"])
    with pytest.raises(ValueError, match="cannot be negative"):
        ps.ppo_clip_objective(-0.1, 1.0)
    with pytest.raises(ValueError, match="epsilon"):
        ps.ppo_clip_objective(1.0, 1.0, epsilon=1.5)
    with pytest.raises(ValueError, match="no preference pairs"):
        ps.train_reward_model([])
    with pytest.raises(ValueError, match="at least one seed"):
        ps.experiment([])
    with pytest.raises(ValueError, match="at least three words"):
        ps.continue_text("a b c d", "a b", 1)
    with pytest.raises(KeyError, match="never saw"):
        ps.continue_text("a b c d", "x y z", 1)
    with pytest.raises(KeyError, match="unknown unit"):
        ps.run_unit("nope")
    assert ps.sigmoid(-800) == 0.0 and ps.sigmoid(800) == 1.0     # no overflow
    assert ps.softmax([1000.0, 1000.0]) == [0.5, 0.5]
    assert ps.kl_optimum(P, R, 1e-3)[0][0] == pytest.approx(1.0)  # tiny beta does not overflow


def test_seed_reproducibility():
    assert ps.rlhf_loop(P, R, 1.0, 200, 8, 0.1, 7) == ps.rlhf_loop(P, R, 1.0, 200, 8, 0.1, 7)
    assert ps.rlhf_loop(P, R, 1.0, 200, 8, 0.1, 7) != ps.rlhf_loop(P, R, 1.0, 200, 8, 0.1, 8)
    assert ps.lazy_rater_pairs(0, 20) == ps.lazy_rater_pairs(0, 20) != ps.lazy_rater_pairs(1, 20)


def test_import_and_unit_runs_write_nothing(tmp_path):
    code = ("import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert 'torch' not in sys.modules; "
            "[m.run_unit(u) for u in m.UNITS]; m.experiment([0]); m.bridge()")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True, capture_output=True, timeout=180)
    assert list(tmp_path.iterdir()) == []


def test_cli_requires_a_choice_and_refuses_figures_under_runs():
    run = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "required" in run.stderr
    bad = subprocess.run([sys.executable, "-B", str(SCRIPT), "--figures", str(ROOT / "runs" / "nope")],
                         capture_output=True, text=True, timeout=30)
    assert bad.returncode != 0 and "tutorial/figures" in bad.stderr
    assert not (ROOT / "runs" / "nope").exists()
