"""Tests for NN 4A (tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md).

Three kinds of check:
1. The lesson's Python blocks and pasted outputs stay in step with pretrain_steps.py
   (snippet text, a fresh-process run, the CLI and the saved evidence all agree).
2. Every quoted number is recomputed a second way: typed functions, plain
   arithmetic, collections, numpy or torch, never by parsing the lesson.
3. Edge cases raise clear errors, and the lesson keeps its unit contract.
"""
from __future__ import annotations

from collections import Counter
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/nn/pretrain_steps.py"
BOOK = ROOT / "tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md"
EVIDENCE = ROOT / "runs/nn_pretrain_steps_20261208"
REVIEW_EVIDENCE = EVIDENCE / "outside_review_20261208"
TEXT = BOOK.read_text(encoding="utf-8")
ENV = {**os.environ, "OMP_NUM_THREADS": "4"}

spec = importlib.util.spec_from_file_location("pretrain_steps_under_test", SCRIPT)
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

# ---------------------------------------------------------------------------
# The machine rule (one place for this file; the comparison itself is code/transformer_lbl/common.py,
# loaded by path under another module name, and tested in code/transformer_lbl/test_common.py).
#
# The lesson's outputs and the files in runs/nn_pretrain_steps_20261208 were printed on the x86_64
# laptop with torch 2.15.0. There every comparison below is byte for byte. On another machine:
#   - a unit that trains nothing, or trains for a few updates, is compared with the same text
#     exact and the numbers within the stated tolerance (a MachineTolerance warning says so);
#   - a unit in TRAINED_UNITS prints the result of hundreds of training updates. Each update feeds
#     the rounding difference of the last one back in, so the runs drift apart: the aarch64 DGX
#     Spark agrees to three decimals up to update 50, prints 2.117 for 2.118 at update 100 and
#     2.847 for 2.960 at update 1000, and then samples different text. That comparison is skipped
#     there with a reason. What does not depend on the machine is still checked.
# ---------------------------------------------------------------------------
_rule = importlib.util.spec_from_file_location("machine_rule", ROOT / "code/transformer_lbl/common.py")
machine = importlib.util.module_from_spec(_rule)
_rule.loader.exec_module(machine)
RECORDED_ON = {"machine": "x86_64", "torch": ("2.15.0",)}
RECORDED_HERE = machine.on_recorded_machine(RECORDED_ON)
TRAINED = "hundreds of training updates amplify rounding differences"
TRAINED_UNITS = {
    "splits": "the loss table follows one training run to update 1000; " + TRAINED,
    "sampling": "the samples come from checkpoints up to update 400 of that run; " + TRAINED,
    "limits": "the replies come from the update-100 and update-400 checkpoints of that run; " + TRAINED,
}


def same_as_recorded(recorded: str, printed: str, what: str) -> None:
    machine.assert_transcript(recorded, printed, what, recorded_on=RECORDED_ON)


EXPECTED_ROUTE = [
    "next-token", "vocabulary", "pairs", "batch", "bigram", "step-zero", "cross-entropy",
    "training-loop", "splits", "perplexity", "sampling", "scale", "limits",
]
CODE = dict(re.findall(r"Unit `([^`]+)`:\n\n```python\n(.*?)\n```", TEXT, re.S))
OUTPUT = dict(re.findall(
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python -B code/nn/pretrain_steps\.py --unit ([a-z0-9-]+)\n```"
    r"\n\n```text\n(.*?)```", TEXT.split("## Reading route")[1], re.S))
SECTIONS = [part.split("\n## How to say")[0]
            for part in re.split(r"^## 4A\.\d+ ", TEXT, flags=re.M)[1:]]
HELLO = "hello hell"


def torch_and_lab():
    lab = ps._lab()
    return lab.torch, lab.F, lab.my_gpt, lab.train_gpt


@pytest.fixture(scope="module")
def curves_seed0():
    return ps.loss_curves(0)


# ---------------------------------------------------------------------------
# 1. Transcripts in step with the CLI
# ---------------------------------------------------------------------------

def test_route_order_matches_script_and_lesson():
    assert ps.UNITS == EXPECTED_ROUTE
    assert list(CODE) == EXPECTED_ROUTE
    assert list(OUTPUT) == EXPECTED_ROUTE
    assert len(SECTIONS) == len(EXPECTED_ROUTE)
    route = re.findall(r"^- \[4A\.(\d+) [^\]]+\]\(#u-([a-z0-9-]+)\)$", TEXT, re.M)
    assert [int(n) for n, _ in route] == list(range(1, 14))
    assert [name for _, name in route] == EXPECTED_ROUTE
    for name in EXPECTED_ROUTE:
        assert f'<a id="u-{name}"></a>' in TEXT


@pytest.mark.parametrize("name", EXPECTED_ROUTE)
def test_snippet_text_fresh_process_cli_and_evidence_agree(name):
    code = CODE[name]
    assert code == ps.EXAMPLES[name]
    # The reader types the snippet into a file and runs it from the repository root.
    fresh = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                           check=True, timeout=120, cwd=ROOT, env=ENV)
    assert fresh.stderr == ""
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", name], capture_output=True,
                         text=True, check=True, timeout=120, cwd=ROOT, env=ENV)
    assert fresh.stdout == cli.stdout                                   # snippet and CLI: equal on every machine
    evidence = REVIEW_EVIDENCE if name == "scale" else EVIDENCE
    assert (evidence / f"unit_{name}.txt").read_text() == OUTPUT[name]
    if name in TRAINED_UNITS:
        machine.skip_off_recorded_machine(f"the lesson's output of unit {name} (snippet and CLI agree with "
                                          "each other, the evidence file with the lesson)", TRAINED_UNITS[name], RECORDED_ON)
    same_as_recorded(OUTPUT[name], cli.stdout, f"the lesson's output of unit {name}")


def test_output_does_not_depend_on_the_thread_variable_or_directory(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    run = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "splits"], capture_output=True,
                         text=True, check=True, timeout=120, cwd=tmp_path, env=env)
    assert list(tmp_path.iterdir()) == []
    if RECORDED_HERE:
        assert run.stdout == OUTPUT["splits"]
    else:
        # `splits` is a TRAINED_UNITS item: its numbers are this machine's own. The claim under test
        # is the same on every machine: four threads from the repository root print the same bytes.
        usual = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "splits"], capture_output=True,
                               text=True, check=True, timeout=120, cwd=ROOT, env=ENV)
        assert run.stdout == usual.stdout
        assert run.stdout.splitlines()[:-7] == OUTPUT["splits"].splitlines()[:-7]   # everything above the loss table


def test_intro_example_block_is_the_first_unit():
    intro = TEXT.split("## Reading route")[0]
    block = re.search(r"--unit next-token\n```\n\n```text\n(.*?)```", intro, re.S)
    assert block and block[1] == OUTPUT["next-token"]


def test_terminal_reader_sees_one_run_block_per_unit():
    path = ROOT / "code/research/lesson.py"
    spec_r = importlib.util.spec_from_file_location("pretrain_lesson_reader", path)
    reader = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(reader)
    assert reader.lesson_id(BOOK) == "day0/nn_foundations_4a_pretraining_one_idea_at_a_time"
    for name, section in zip(EXPECTED_ROUTE, SECTIONS):
        blocks = [b for b in reader.run_blocks(section) if "--unit" in b.command]
        assert len(blocks) == 1
        assert blocks[0].command.strip().endswith("--unit " + name)
        assert blocks[0].expected == OUTPUT[name]
    for snippet in ps.EXAMPLES.values():
        assert not list(reader.run_blocks("**[run here]**\n\n```python\n" + snippet + "\n```"))


def test_all_units_evidence_file_matches_cli():
    cli = subprocess.run([sys.executable, "-B", str(SCRIPT), "--unit", "all"], capture_output=True,
                         text=True, check=True, timeout=180, cwd=ROOT, env=ENV)
    assert (REVIEW_EVIDENCE / "all_units.txt").read_text() == "".join(f"[{name}]\n{OUTPUT[name]}" for name in EXPECTED_ROUTE)
    if RECORDED_HERE:
        assert cli.stdout == (REVIEW_EVIDENCE / "all_units.txt").read_text()
        return
    # Another machine: cut the output at the [unit] headers and compare unit by unit.
    printed = re.split(r"^\[([a-z0-9-]+)\]\n", cli.stdout, flags=re.M)
    assert printed[0] == "" and printed[1::2] == EXPECTED_ROUTE
    for name, text in zip(printed[1::2], printed[2::2]):
        if name not in TRAINED_UNITS:
            same_as_recorded(OUTPUT[name], text, f"unit {name} in --unit all")
    machine.skip_off_recorded_machine(
        f"{len(EXPECTED_ROUTE) - len(TRAINED_UNITS)} of {len(EXPECTED_ROUTE)} units of `--unit all` agreed; "
        f"the units {', '.join(TRAINED_UNITS)}", TRAINED, RECORDED_ON)


def test_unit_contract_has_all_seven_parts():
    labels = ["Plain words.", "Say it aloud.", "How to think.", "Worked by hand.",
              "Python, line by line.", "Common mistake.", "Check yourself."]
    for name, section in zip(EXPECTED_ROUTE, SECTIONS):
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


def test_header_forbidden_wording_and_sources_section():
    head = TEXT[:3000]
    for field in ["**Level:**", "**Goal:**", "**Code:**", "**Time:**"]:
        assert field in head
    lowered = TEXT.lower()
    for phrase in ["the owner", "this assignment", "executor", "the integrator", "another job",
                   "when available", "powerful", "elegant", "it's worth noting"]:
        assert phrase not in lowered
    assert "## ✅ Check yourself" in TEXT
    sources = TEXT.split("\n## Sources\n")[1]
    for part in ["### Primary sources", "### Secondary sources to expand with", "### Unverified claims"]:
        assert part in sources
    numbered = [int(n) for n in re.findall(r"^(\d+)\. ", sources, re.M)]
    assert numbered == list(range(1, 14))
    for n in sorted({int(n) for n in re.findall(r"\(source (\d+)", TEXT)}):
        assert n in numbered
    assert "## How to say what pre-training is" in TEXT


def test_every_cited_url_is_recorded_as_checked():
    checked = (EVIDENCE / "sources_checked.md").read_text()
    urls = set(re.findall(r"\]\((https?://[^)\s]+)\)", TEXT)) | set(re.findall(r"<(https?://[^>\s]+)>", TEXT))
    assert len(urls) >= 30
    for url in urls:
        assert url.split("#")[0] in checked, url
    assert TEXT.count("[from docs]") >= 30


def test_relative_links_resolve():
    for target, anchor in re.findall(r"\]\(([^)\s#]+)(#[^)]*)?\)", TEXT):
        if target.startswith("http"):
            continue
        path = (BOOK.parent / target).resolve()
        assert path.exists(), target
        if anchor and path.suffix == ".md":
            assert f'id="{anchor[1:]}"' in path.read_text(encoding="utf-8"), (target, anchor)
    for anchor in re.findall(r"\]\(#([^)]+)\)", TEXT):
        assert f'id="{anchor}"' in TEXT, anchor


def test_thread_audit_scores_lesson_100():
    spec_t = importlib.util.spec_from_file_location("thread_audit_nn4a", ROOT / "code/research/thread_audit.py")
    audit = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(audit)
    result = audit.score_file(BOOK)
    assert result["status"] == "two-block"
    assert result["score"] == 100, result["missing"]


def test_figures_exist_and_are_small():
    for name in ["nn4a_bigram_table.png", "nn4a_curves.png"]:
        path = ROOT / "tutorial/figures" / name
        assert path.exists() and 1_000 < path.stat().st_size < 300_000
        assert f"](figures/{name})" in TEXT


# ---------------------------------------------------------------------------
# 2. Every quoted number, a second way
# ---------------------------------------------------------------------------

def test_next_token_counts():
    pairs = list(zip(HELLO, HELLO[1:]))
    assert len(HELLO) == 10 and len(pairs) == 9
    assert [b for a, b in pairs if a == "l"] == ["l", "o", "l"]
    assert [i for i, ch in enumerate(HELLO) if ch == "l"] == [2, 3, 8, 9]
    # Check yourself: banana.
    assert [b for a, b in zip("banana", "anana") if a == "a"] == ["n", "n"]


def test_vocabulary_round_trip_and_chapter19_tokenizer():
    _, _, _, train_gpt = torch_and_lab()
    chars = ps.char_vocab(HELLO)
    assert chars == [" ", "e", "h", "l", "o"] and ord(" ") == 32
    ids = ps.encode(HELLO, chars)
    assert ids == [2, 1, 3, 3, 4, 0, 2, 1, 3, 3]
    assert ps.decode(ids, chars) == HELLO
    tok = train_gpt.CharTokenizer(chars)
    assert tok.encode(HELLO) == ids and tok.decode(ids) == HELLO and tok.vocab_size == 5
    # Check yourself: abba cab.
    other = ps.char_vocab("abba cab")
    assert other == [" ", "a", "b", "c"]
    assert ps.encode("abba cab", other) == [1, 2, 2, 1, 0, 3, 1, 2]
    assert ps.decode([3, 1, 2], other) == "cab"
    # Final check: go go go.
    go = ps.char_vocab("go go go")
    assert go == [" ", "g", "o"] and ps.encode("go go go", go) == [1, 2, 0, 1, 2, 0, 1, 2]
    assert ps.window(ps.encode("go go go", go), 2, 3) == ([0, 1, 2], [1, 2, 0])
    assert list(ps.legal_starts(8, 3)) == [0, 1, 2, 3, 4]


def test_pairs_and_shift():
    data = ps.encode(HELLO, ps.char_vocab(HELLO))
    x, y = ps.window(data, 0, 4)
    assert (x, y) == ([2, 1, 3, 3], [1, 3, 3, 4])
    assert x[1:] == y[:-1]
    assert ps.context_target_pairs(x, y) == [([2], 1), ([2, 1], 3), ([2, 1, 3], 3), ([2, 1, 3, 3], 4)]
    assert ps.window(data, 5, 3) == ([0, 2, 1], [2, 1, 3])


def test_legal_starts_against_brute_force_and_get_batch():
    torch, _, _, train_gpt = torch_and_lab()
    data = ps.encode(HELLO, ps.char_vocab(HELLO))
    for block in range(1, 10):
        brute = [s for s in range(len(data))
                 if len(data[s:s + block]) == block and len(data[s + 1:s + block + 1]) == block]
        assert list(ps.legal_starts(len(data), block)) == brute
    assert list(ps.legal_starts(10, 4)) == [0, 1, 2, 3, 4, 5]
    assert list(ps.legal_starts(5, 4)) == [0]                      # exactly one legal window
    assert len(ps.legal_starts(1000, 64)) == 936 and ps.legal_starts(1000, 64)[-1] == 935
    tensor = torch.tensor(data)
    g = torch.Generator().manual_seed(0)
    assert torch.randint(6, (2,), generator=g).tolist() == [2, 3]
    g = torch.Generator().manual_seed(123)
    seen = set()
    for _ in range(200):
        xb, yb = train_gpt.get_batch(tensor, 4, 2, generator=g)
        assert xb.shape == yb.shape == (2, 4)
        assert torch.equal(xb[:, 1:], yb[:, :-1])
        for row in xb.tolist():
            starts = [s for s in range(6) if data[s:s + 4] == row]
            assert starts
            seen.update(starts)
    assert seen == set(range(6))                                    # every legal start is reachable
    with pytest.raises(RuntimeError, match="equal size"):
        torch.stack([tensor[6:10], tensor[7:11]])


def test_bigram_table_loss_and_sampling_rules():
    counts = ps.bigram_counts(HELLO)
    reference = Counter(zip(HELLO, HELLO[1:]))
    for a in counts:
        for b in counts[a]:
            assert counts[a][b] == reference[(a, b)]
    assert sum(sum(row.values()) for row in counts.values()) == 9
    probs = ps.bigram_probs(HELLO)
    grid = np.array([[probs[a][b] for b in probs] for a in probs])
    assert np.allclose(grid.sum(axis=1), 1.0)
    assert probs["l"]["l"] == pytest.approx(2 / 3) and probs["l"]["o"] == pytest.approx(1 / 3)
    loss = ps.bigram_loss(HELLO)
    assert loss == pytest.approx((2 * math.log(1.5) + math.log(3)) / 9)
    assert f"{loss:.4f}" == "0.2122" and f"{math.log(1.5):.4f}" == "0.4055" and f"{math.log(3):.4f}" == "1.0986"
    sample = re.search(r"sample: '([^']+)'", OUTPUT["bigram"])[1]
    assert len(sample) == 15 and all(probs[a][b] > 0 for a, b in zip(sample, sample[1:]))
    assert ps.bigram_loss("abab") == 0.0
    with pytest.raises(ValueError, match="never followed"):
        ps.bigram_probs("ab")


def test_ln_v_and_untrained_models():
    torch, F, my_gpt, _ = torch_and_lab()
    for size, quoted in [(5, "1.6094"), (27, "3.2958"), (104, "4.6444"), (50257, "10.8249"), (65, "4.174")]:
        assert f"{math.log(size):.{len(quoted.split('.')[1])}f}" == quoted and quoted in TEXT
    x, y = torch.tensor([[2, 1, 3, 3]]), torch.tensor([[1, 3, 3, 4]])
    assert F.cross_entropy(torch.zeros(4, 5), y.view(-1)).item() == pytest.approx(math.log(5), abs=1e-6)
    for seed, quoted in [(0, 1.6576), (1, 1.7851), (2, 1.5922)]:
        torch.manual_seed(seed)
        model = ps.new_tiny_gpt(5)
        loss = F.cross_entropy(model(x).view(-1, 5), y.view(-1)).item()
        assert loss == pytest.approx(quoted, abs=5e-5)
        assert abs(loss - math.log(5)) < 0.18


def test_cross_entropy_by_hand_against_torch():
    torch, F, _, _ = torch_and_lab()
    table = ps.rule_table(HELLO)
    assert table[3] == [0.0, 0.0, 0.0, 2.0, 2.0] and table[2] == [0.0, 2.0, 0.0, 0.0, 0.0]
    p_l = ps.softmax(table[3])
    assert f"{math.exp(2):.4f}" == "7.3891" and f"{3 + 2 * math.exp(2):.4f}" == "17.7781"
    assert f"{p_l[4]:.4f}" == "0.4156" and f"{-math.log(p_l[4]):.4f}" == "0.8780"
    p_h = ps.softmax(table[2])
    assert f"{p_h[1]:.4f}" == "0.6488" and f"{-math.log(p_h[1]):.4f}" == "0.4327"
    chars = ps.char_vocab(HELLO)
    xs = ps.encode("hell hel", chars)
    ys = ps.encode("ellohell", chars)
    mean = ps.mean_cross_entropy([table[i] for i in xs], ys)
    assert f"{mean * 8:.4f}" == "4.7972" and f"{mean:.4f}" == "0.5996"
    logits = torch.tensor(table)[torch.tensor(xs)]
    assert F.cross_entropy(logits, torch.tensor(ys)).item() == pytest.approx(mean, abs=1e-6)
    assert torch.softmax(torch.tensor(table[3]), dim=0).tolist() == pytest.approx(p_l, abs=1e-6)
    # Check yourself: input 'o', target 'h'.
    p_o = ps.softmax(table[4])
    assert f"{p_o[2]:.4f}" == "0.0878" and f"{-math.log(p_o[2]):.4f}" == "2.4327"
    # Softmax twice pulls the loss toward ln V, as the common-mistake paragraph says.
    twice = ps.mean_cross_entropy([ps.softmax(table[i]) for i in xs], ys)
    assert abs(twice - math.log(5)) < abs(mean - math.log(5))


def test_training_step_by_hand_plain_python_and_torch_agree():
    torch, F, _, _ = torch_and_lab()
    ids = ps.encode(HELLO, ps.char_vocab(HELLO))
    h, e, l, o = 2, 1, 3, 4
    grad = ps.table_gradient([[0.0] * 5 for _ in range(5)], ids)
    assert grad[h][e] == pytest.approx(2 * (0.2 - 1) / 9) and f"{grad[h][e]:.4f}" == "-0.1778"
    assert grad[l][o] == pytest.approx(-0.4 / 9) and f"{grad[l][o]:.4f}" == "-0.0444"
    assert grad[l][l] == pytest.approx(-1.4 / 9) and f"{-grad[l][l]:.4f}" == "0.1556"
    weights, losses = ps.table_training(HELLO, steps=2000)
    assert losses[0] == pytest.approx(math.log(5))
    assert [f"{losses[i]:.4f}" for i in (1, 9, 99, 1999)] == ["1.4746", "0.8150", "0.2641", "0.2144"]
    assert losses == sorted(losses, reverse=True)                   # the loss falls at every step
    assert losses[-1] > ps.bigram_loss(HELLO)                       # and stays above the count table
    # The same loop with autograd and torch.optim.SGD.
    data = torch.tensor(ids)
    x, y = data[:-1], data[1:]
    W = torch.zeros(5, 5, requires_grad=True)
    optimizer = torch.optim.SGD([W], lr=1.0)
    for step in range(1, 2000):
        loss = F.cross_entropy(W[x], y)
        optimizer.zero_grad()
        loss.backward()
        if step == 1:
            assert np.allclose(W.grad.numpy(), np.array(grad), atol=1e-6)
        optimizer.step()
        if step == 1:
            assert W[h, e].item() == pytest.approx(0.1778, abs=5e-5)
    assert np.allclose(W.detach().numpy(), np.array(weights), atol=2e-3)
    assert W[h, e].item() == pytest.approx(6.1555, abs=5e-3)        # the value the lesson prints at step 2000
    W2 = torch.zeros(5, 5, requires_grad=True)
    for _ in range(2):
        F.cross_entropy(W2[x], y).backward()
    assert W2.grad[h, e].item() == pytest.approx(2 * grad[h][e], abs=1e-6)


def test_split_sizes_and_loss_curves(curves_seed0):
    tok, train, val = ps.corpus_data()
    assert len(ps.CORPUS) == 987 and tok.vocab_size == 27 and ps.CORPUS.count(".") == 16
    assert len([c for c in tok.chars if c.isalpha()]) == 24
    assert (len(train), len(val)) == (789, 198) == (int(0.8 * 987), 987 - int(0.8 * 987))
    assert len(ps.legal_starts(789, 16)) == 773 and len(ps.legal_starts(198, 16)) == 182
    assert ps.new_tiny_gpt(27).num_params() == 75_776 and round(75_776 / 789) == 96
    rows = [line.split() for line in OUTPUT["splits"].splitlines()[-7:]]
    assert [int(r[0]) for r in rows] == list(ps.EVAL_STEPS)
    notes = []
    for (step, train_loss, val_loss), row in zip(curves_seed0, rows):
        assert step == int(row[0])
        machine.check_recorded(notes, f"losses at update {step}", [f"{train_loss:.3f}", f"{val_loss:.3f}", f"{val_loss - train_loss:+.3f}"],
                               row[1:4], TRAINED, RECORDED_ON)
    by_step = {s: (t, v) for s, t, v in curves_seed0}
    assert abs(by_step[0][1] - math.log(27)) < 0.1
    assert min(by_step, key=lambda s: by_step[s][1]) == 100         # lowest validation loss
    assert by_step[400][1] > by_step[25][1]                         # worse than at step 25
    trains = [by_step[s][0] for s in ps.EVAL_STEPS]
    assert trains == sorted(trains, reverse=True)                   # train loss falls throughout
    for quoted in ["3.376", "2.118", "0.537", "2.960", "0.403", "2.423", "0.030", "0.068"]:
        assert quoted in OUTPUT["splits"] and quoted in TEXT.split("## 4A.9")[1]
    machine.skip_if_notes(notes, RECORDED_ON)


def test_perplexity_values():
    assert ps.perplexity(math.log(5)) == pytest.approx(5.0)
    assert f"{ps.perplexity(0.2122):.3f}" == "1.236" and f"{ps.perplexity(2.118):.1f}" == "8.3"
    given = [0.5, 0.25, 0.125, 0.125]
    losses = [-math.log(p) for p in given]
    assert f"{sum(losses):.4f}" == "6.2383" and f"{np.mean(losses):.4f}" == "1.5596"
    ppl = ps.perplexity(float(np.mean(losses)))
    assert ppl == pytest.approx(512 ** 0.25) and f"{ppl:.3f}" == "4.757"
    assert 1 / float(np.prod(given)) ** 0.25 == pytest.approx(ppl)
    assert np.mean([math.exp(v) for v in losses]) == pytest.approx(5.5)
    assert f"{math.exp(2.277):.2f}" == "9.75"                        # Chapter 19 prints this as 9.7
    assert f"{math.exp(1.386):.1f}" == "4.0" and f"{math.log(1000):.3f}" == "6.908"
    assert f"{math.exp(0.4):.2f}" == "1.49" and f"{math.exp(3.1):.1f}" == "22.2"


def test_temperature_hand_examples_against_torch():
    torch, _, _, _ = torch_and_lab()
    for logits, temperature, quoted in [((2, 0), 1, "0.881"), ((2, 0), 0.5, "0.982"), ((2, 0), 2, "0.731"),
                                        ((3, 1), 1, "0.881"), ((3, 1), 2, "0.731")]:
        mine = ps.softmax([v / temperature for v in logits])[0]
        theirs = torch.softmax(torch.tensor(logits, dtype=torch.float64) / temperature, dim=0)[0].item()
        assert mine == pytest.approx(theirs) and f"{mine:.3f}" == quoted


def test_sampling_and_limits_use_the_checkpoints_the_lesson_names(curves_seed0):
    torch, F, my_gpt, train_gpt = torch_and_lab()
    model, tok = ps.train_tiny_gpt(seed=0, steps=100)
    _, train, val = ps.corpus_data()
    import contextlib
    val_loss = train_gpt.estimate_loss(model, val, 16, 32, 8, contextlib.nullcontext())
    assert val_loss == pytest.approx(dict((s, v) for s, _, v in curves_seed0)[100], abs=1e-6)
    prompt = torch.tensor([tok.encode("the ")])
    torch.manual_seed(7)
    text = tok.decode(my_gpt.generate(model, prompt, max_new_tokens=50, temperature=1.0)[0].tolist())
    lines = OUTPUT["sampling"].splitlines()
    assert lines[2] == f"step 100: {text!r}" and lines[6] == f"temperature 1.0: {text!r}"
    assert len(text) == 54
    assert lines[4].startswith("temperature 0.0: 'the the the the")
    assert [line.count(" ") for line in (lines[0][10:], lines[1][10:])] == [3 + 1, 7 + 1]  # +1: the prompt's space
    assert "?" not in tok.stoi
    for reply in re.findall(r"new characters: (\d+)", OUTPUT["limits"]):
        assert reply == "45"
    assert len("tell me the rules of grammar. ") == 30


def test_scale_arithmetic():
    assert 400 * 16 * 16 == 102_400 and f"{102_400 / 789:.1f}" == "129.8"
    assert f"{102_400 / 75_776:.2f}" == "1.35" and f"{300 / 175:.2f}" == "1.71"
    assert 1.4e12 / 70e9 == pytest.approx(20) and 175 / 70 == 2.5 and f"{1.4e12 / 300e9:.2f}" == "4.67"
    assert f"{175e9 / 75_776:.3g}" == "2.31e+06" and f"{300e9 / 102_400:.3g}" == "2.93e+06"
    assert f"{1542e6 / 75_776:.3g}" == "2.03e+04"
    assert f"{6 * 175e9 * 300e9:.3g}" == "3.15e+23" and f"{6 * 70e9 * 1.4e12:.3g}" == "5.88e+23"
    assert f"{6 * 75_776 * 102_400:.3g}" == "4.66e+10"
    assert 6e12 < (6 * 175e9 * 300e9) / (6 * 75_776 * 102_400) < 7e12
    assert 10_000 * 32 * 128 == 40_960_000 and f"{6 * 1e7 * 40_960_000:.3g}" == "2.46e+15"


def test_experiment_matches_evidence_and_quoted_summary():
    # The recorded table: the evidence file, quoted by the lesson. The numbers the prose uses are read
    # from it, so these checks are the same on every machine. Last comes the fresh run: five training
    # runs of 400 updates, equal to the record on the recorded machine, skipped with a reason elsewhere.
    table = (EVIDENCE / "experiment_seeds0-4.txt").read_text()
    assert table in TEXT
    rows = {int(line.split()[0]): [float(v) for v in line.split()[1:]] for line in table.splitlines()[2:9]}
    assert rows[100][1] == min(r[1] for r in rows.values()) == 2.193
    assert rows[400][1] == 2.958 and round(rows[400][1] - rows[100][1], 3) == 0.765
    assert round(rows[400][3] - rows[400][2], 3) == 0.116 and 0.765 / 0.116 > 6
    assert (rows[0][0], rows[400][0]) == (3.353, 0.510)
    per_seed = [line.split() for line in table.splitlines()[10:]]
    assert {int(r[2]) for r in per_seed} <= {50, 100}
    assert min(float(r[4]) for r in per_seed) == 0.696
    second = (EVIDENCE / "experiment_seeds5-9.txt").read_text().splitlines()
    assert second[5].split()[2] == "2.155" and second[8].split()[2] == "2.944"
    assert {int(line.split()[2]) for line in second[10:]} <= {50, 100}
    fresh = ps.experiment([0, 1, 2, 3, 4])
    recorded = (REVIEW_EVIDENCE / "experiment_seeds0-4.txt").read_text()
    assert recorded.startswith(table) and recorded in TEXT
    paired = fresh.split("paired change: val(400) - val(100)\n")[1].splitlines()
    assert len(paired) == 6
    assert all(float(row.split()[-1]) > 0 for row in paired[:-1])
    assert [line.split()[0] for line in fresh.splitlines()] == [line.split()[0] for line in recorded.splitlines()]
    machine.skip_off_recorded_machine("the seeds 0-4 table of a fresh run (same rows and layout as the record)",
                                      "five training runs; " + TRAINED, RECORDED_ON)
    assert fresh == recorded


@pytest.mark.parametrize("unit", ["splits", "sampling"])
def test_printed_training_loops_stop_at_the_budget(unit, monkeypatch):
    torch, _, _, _ = torch_and_lab()
    original = torch.optim.AdamW.step
    calls = []
    def counted(optimizer, *args, **kwargs):
        calls.append(1)
        return original(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", counted)
    ps.run_unit(unit)
    assert len(calls) == 400


@pytest.mark.parametrize("steps", [0, 2])
def test_loss_curves_stop_at_the_budget(steps, monkeypatch):
    torch, _, _, _ = torch_and_lab()
    original = torch.optim.AdamW.step
    calls = []
    def counted(optimizer, *args, **kwargs):
        calls.append(1)
        return original(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", counted)
    rows = ps.loss_curves(0, steps=steps, eval_steps=range(steps + 1))
    assert len(calls) == steps
    assert [step for step, _, _ in rows] == list(range(steps + 1))


def test_experiment_uses_paired_changes_not_selected_minima(monkeypatch):
    def curves(seed):
        # Seed offsets must cancel; the selected minimum is after step 100.
        values = [3.3, 2.8, 2.5, 2.2, 2.0, 2.05, 2.1]
        return [(step, 0.0, value + seed) for step, value in zip(ps.EVAL_STEPS, values)]
    monkeypatch.setattr(ps, "loss_curves", curves)
    output = ps.experiment([0, 1])
    assert "seed 0: -0.100\nseed 1: -0.100\nmean -0.100  min -0.100  max -0.100\n" in output


# ---------------------------------------------------------------------------
# 3. Edge cases and side effects
# ---------------------------------------------------------------------------

def test_clear_errors_on_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        ps.char_vocab("")
    with pytest.raises(KeyError, match="not in the vocabulary"):
        ps.encode("hez", ps.char_vocab(HELLO))
    with pytest.raises(IndexError, match="outside"):
        ps.decode([5], ps.char_vocab(HELLO))
    with pytest.raises(ValueError, match="cannot hold"):
        ps.legal_starts(4, 4)
    with pytest.raises(ValueError, match="at least 1"):
        ps.legal_starts(10, 0)
    with pytest.raises(IndexError, match="not legal"):
        ps.window(list(range(10)), 6, 4)
    with pytest.raises(ValueError, match="same length"):
        ps.context_target_pairs([1, 2], [1])
    with pytest.raises(ValueError, match="two characters"):
        ps.bigram_loss("a")
    with pytest.raises(ValueError):
        ps.softmax([])
    with pytest.raises(ValueError, match="one target per row"):
        ps.mean_cross_entropy([[0.0, 0.0]], [0, 1])
    with pytest.raises(ValueError, match="negative"):
        ps.perplexity(-0.1)
    with pytest.raises(ValueError, match="steps"):
        ps.train_tiny_gpt(steps=-1)
    with pytest.raises(ValueError, match="at least one seed"):
        ps.experiment([])
    with pytest.raises(KeyError, match="unknown unit"):
        ps.run_unit("nope")
    with pytest.raises(ValueError, match="work/"):
        ps.make_figures(ROOT / "work" / "should_not_exist")
    assert not (ROOT / "work" / "should_not_exist").exists()


def test_import_is_light_and_writes_nothing(tmp_path):
    code = ("import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('m', {str(SCRIPT)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert 'torch' not in sys.modules; "
            "[m.run_unit(u) for u in ('next-token', 'pairs', 'perplexity', 'scale', 'batch')]")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True, capture_output=True,
                   timeout=120, env=ENV)
    assert list(tmp_path.iterdir()) == []


def test_cli_requires_a_choice():
    run = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert run.returncode != 0 and "choose --unit" in run.stderr
