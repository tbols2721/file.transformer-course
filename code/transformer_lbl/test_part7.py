"""Tests for "The Transformer, line by line", part 7 (greedy decoding and beam search).

They can fail. They check that the lesson's listings are exact copies of the source, that
every owned line (code/transformer.py 352-411) is quoted, that every transcript and every
Python block output in the lesson is what the code prints today, that each hand computation
equals the model's tensors, and that each ablation has the effect the lesson states.
"""
from __future__ import annotations

import math
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import part7 as P  # noqa: E402

LESSON = common.ROOT / "tutorial" / "00_transformer_line_by_line_7_greedy_and_beam_decoding.md"
OWNED = set(range(352, 412))
TRANSCRIPT = re.compile(r"<!-- p7:(\w+) -->\n```text\n(.*?)\n```", re.S)


# ----------------------------------------------------------------------------- machine dependence
# `P.toy()` trains a small model for P.TOY_STEPS updates. Each update feeds the rounding difference
# of the last one back in, so on another CPU architecture or torch version the trained weights
# differ: the x86_64 laptop ends at training loss 0.855, the aarch64 DGX Spark at 0.831. Every
# decoded sequence and log-probability taken from that model then differs too. That is not
# rounding noise, so those results are compared on the recorded machine only (common.RECORDED_ON);
# on another machine each such check is skipped with a reason. Items that use the seeded,
# untrained tiny model are compared everywhere.
TRAINED = "it reads a model trained here for %d updates, and training amplifies rounding differences" % P.TOY_STEPS


def uses_trained_model(function, _seen=None) -> bool:
    """Does `function` reach `P.toy` (directly or through other part7 functions)?"""
    seen = set() if _seen is None else _seen
    function = getattr(function, "__wrapped__", function)            # look through functools.lru_cache
    if function in seen or not hasattr(function, "__code__"):
        return False
    seen.add(function)
    for name in function.__code__.co_names:
        if name == "toy":
            return True
        other = getattr(P, name, None)
        if callable(other) and getattr(other, "__module__", None) == P.__name__ and uses_trained_model(other, seen):
            return True
    return False


def test_trained_model_items_are_found_from_the_code():
    trained = {item for item, function in P.ITEMS.items() if uses_trained_model(function)}
    assert {"setup", "greedy_trace", "greedy_wrong", "beam_trace", "experiment", "no_eval", "ablations"} <= trained
    # The hand-traced items use the untrained tiny model: they must stay in the comparison.
    assert {"g_setup", "g_step1", "g_hand", "g_rest", "exhaustive", "b_setup", "b_step1", "b_step2",
            "b_hand", "b_rest", "mechanics_greedy", "mechanics_beam"}.isdisjoint(trained)
    assert uses_trained_model(P._wrong_search) and uses_trained_model(P.run_experiment)
    assert not uses_trained_model(P._exhaustive) and not uses_trained_model(P.lp)


@pytest.fixture(scope="module")
def lesson() -> str:
    return LESSON.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- listings
def test_listings_are_exact_copies():
    assert common.verify_listings(LESSON) == []


def test_every_owned_line_is_quoted():
    covered = common.covered_lines([LESSON], "code/transformer.py")
    assert sorted(OWNED - covered) == []


def test_line_explanations_cover_source_independently_of_recaps(lesson):
    """Whole-function recaps must not hide an omitted line explanation."""
    recaps = {(355, 373), (376, 409)}
    blocks = common.parse_listings(lesson)
    assert {(a, b) for _, a, b, _ in blocks if (a, b) in recaps} == recaps
    explained = [n for _, a, b, _ in blocks if (a, b) not in recaps for n in range(a, b + 1)]
    assert sorted(explained) == sorted(OWNED)


def test_owned_range_is_the_two_functions():
    src = common.read_lines("code/transformer.py")
    assert src[351].startswith("# ----") and "def greedy_decode" in src[355]
    assert "def beam_search" in src[376] and src[408].strip().startswith("return max(finished")
    assert src[409] == "" and src[410] == "" and src[411].startswith("def count_parameters")


# ----------------------------------------------------------------------------- transcripts
def test_every_transcript_matches_the_cli(lesson):
    quoted = [(m[1], m[2]) for m in TRANSCRIPT.finditer(lesson) if m[1] != "pyout"]
    assert len(quoted) >= 30
    here = common.on_recorded_machine()
    left_out, failures = [], []
    for item, block in quoted:
        assert item in P.ITEMS, item
        if not here and uses_trained_model(P.ITEMS[item]):
            left_out.append(item)
            continue
        # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
        try:
            common.assert_transcript(block, P.run_item(item), f"transcript {item!r} against part7.py")
        except AssertionError as error:            # keep going: report every transcript that is out of step
            failures.append(str(error))
    assert not failures, "\n\n".join(failures)
    if left_out:
        assert len(left_out) < len(quoted)
        common.skip_off_recorded_machine(
            f"{len(quoted) - len(left_out)} of {len(quoted)} transcripts agreed; the other {len(left_out)} "
            f"({', '.join(sorted(set(left_out)))})", "each prints numbers from `toy()`: " + TRAINED)


def test_every_item_is_quoted(lesson):
    quoted = {m[1] for m in TRANSCRIPT.finditer(lesson)}
    assert set(P.ITEMS) <= quoted


def test_python_blocks_run_and_print_what_the_lesson_shows(lesson):
    pairs = re.findall(r"```python\n((?:(?!```).)*?)\n```\n\n<!-- p7:pyout -->\n```text\n(.*?)\n```", lesson, re.S)
    assert len(pairs) == 5
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for code, shown in pairs:
        run = subprocess.run([sys.executable, "-c", code], cwd=common.ROOT, capture_output=True, text=True, env=env)
        assert run.returncode == 0, run.stderr
        assert run.stdout.rstrip() == shown


def test_cli_prints_an_item():
    run = subprocess.run([sys.executable, str(HERE / "part7.py"), "mechanics_beam"], capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert run.returncode == 0 and run.stdout.rstrip() == P.run_item("mechanics_beam")


# ----------------------------------------------------------------------------- hand computations
def test_record_changes_nothing_and_sees_the_function():
    model, src = P._tiny_setup()
    plain = P.greedy_decode(model, src, 5, 1, 2)
    watched, events = P.record(P.greedy_decode, model, src, 5, 1, 2)
    assert torch.equal(plain, watched)
    assert plain.tolist() == [[1, 7, 7, 6, 6]]
    ys_after = [s["ys"].tolist() for s in P.after(events, P.line_of("ys = torch.cat", 356, 372))]
    assert ys_after == [[[1, 7]], [[1, 7, 7]], [[1, 7, 7, 6]], [[1, 7, 7, 6, 6]]]


def test_logit_by_hand_equals_generator():
    model, src, ys, events, c = P._tiny_greedy()
    out = P.after(events, P.line_of("out = model.decode", 356, 372))[0]["out"]
    h, W = out[0, -1], model.generator.weight
    by_hand = sum(h[d].item() * W[7, d].item() for d in range(4))
    logits = model.generator(out[:, -1])[0]
    assert abs(by_hand - logits[7].item()) < 1e-6
    assert round(by_hand, 4) == 1.2039 and int(logits.argmax()) == 7
    assert int(logits.softmax(-1).argmax()) == int(logits.argmax())      # softmax keeps the order


def test_log_softmax_and_total_by_hand():
    s = P._beam_iter(1)
    model, src, best, events, c = P._tiny_beam()
    x = c.gen_out[1][0].tolist()
    by_hand = x[7] - math.log(sum(math.exp(v) for v in x))
    assert abs(by_hand - s["logp"]["logp"][0, 7].item()) < 1e-6
    parent = s["start"]["beams"][0][1]
    assert abs(parent + by_hand - s["total"]["total"][0, 7].item()) < 1e-6
    assert round(s["total"]["total"][0, 7].item(), 4) == -3.1903


def test_running_sum_equals_one_teacher_forced_call():
    model, _ = P.toy()
    src = P.digits_to_src([3, 1, 4, 1, 5], 10)
    with P.Counter(model) as c:
        ys = P.greedy_decode(model, src, 12, 1, 2)
    assert P.names(ys[0]) == "<bos> 5 1 4 1 3 <eos>"
    step = [g[0].log_softmax(-1)[int(ys[0, i + 1])].item() for i, g in enumerate(c.gen_out)]
    forced = P.step_logps(model, src, ys[0].tolist())
    assert max(abs(a - b) for a, b in zip(step, forced)) < 1e-5
    assert abs(math.exp(sum(forced)) - math.prod(math.exp(v) for v in forced)) < 1e-12
    assert c.enc_calls == 1 and c.dec_calls == 6


def test_length_penalty_is_gnmts_formula_and_softens_but_keeps_the_bias():
    for n in range(1, 60):
        for alpha in (0.0, 0.2, 0.6, 1.0):
            assert abs(P.lp(n, alpha) - (5 + n) ** alpha / (5 + 1) ** alpha) < 1e-12
    assert P.lp(1, 0.6) == 1.0 and round(P.lp(7, 0.6), 4) == 1.5157
    g = [n / P.lp(n, 0.6) for n in range(1, 200)]
    assert all(b > a for a, b in zip(g, g[1:]))                        # g'(n) > 0: longer still scores worse
    assert g[19] / g[0] < 20                                           # but less than in proportion
    # the lesson's check-yourself: the penalty reverses A (4 tokens, -2.0) and B (9 tokens, -2.6)
    assert -2.0 > -2.6 and -2.6 / P.lp(9, 0.6) > -2.0 / P.lp(4, 0.6)


def test_exhaustive_search_on_the_tiny_model():
    model, src, complete = P._exhaustive()
    assert len(complete) == 1 + 7 + 49 + 7 ** 3 * 8 == 2801
    assert abs(sum(math.exp(s) for _, s in complete) - 1.0) < 1e-5
    g = P.greedy_decode(model, src, 5, 1, 2)[0].tolist()
    lg = P.seq_logp(model, src, g)
    best_same_len = max(s for q, s in complete if len(q) == 4)
    assert best_same_len > lg + 0.05                                    # greedy is not optimal at its own length
    assert max(complete, key=lambda x: x[1])[0] == (2,)                 # the most probable output is empty
    best = [max(s for q, s in complete if len(q) == n) for n in (1, 2, 3, 4)]
    assert best == sorted(best, reverse=True)                           # shorter is more probable
    norm = [b / P.lp(n, 0.6) for n, b in zip((1, 2, 3, 4), best)]
    assert norm[3] > norm[2] and best[3] < best[2]                      # the penalty swaps lengths 3 and 4
    b2 = P.beam_search(model, src, 5, 1, 2, beam_size=2).tolist()
    assert P.seq_logp(model, src, b2) > lg                              # beam 2 beats greedy here


def test_greedy_can_lose_to_a_sequence_of_the_same_length():
    model, _ = P.toy()
    n, better, found, src_all, tgt_all = P._wrong_search()
    if not found:   # which inputs greedy gets wrong depends on the trained weights
        common.skip_off_recorded_machine("the lesson's example of greedy losing to a sequence of the same length",
                                         "this machine's trained model has no such example among the 300 inputs; " + TRAINED)
    assert found
    i, g, b, lg, lb = found[0]
    assert len(g) == len(b) and g[-1] == b[-1] == 2 and lb > lg + 1.0
    k = next(j for j in range(1, len(g)) if g[j] != b[j])
    pg = P.step_logps(model, src_all[i:i + 1], g)[k - 1]
    pb = P.step_logps(model, src_all[i:i + 1], b)[k - 1]
    assert pg > pb                                                      # greedy took the locally better token


def test_beam_size_one_is_greedy():
    model, _ = P.toy()
    src_all, _ = P.eval_batch(40, 11)
    for i in range(40):
        src = src_all[i:i + 1]
        assert P.greedy_decode(model, src, 12, 1, 2)[0].tolist() == P.beam_search(model, src, 12, 1, 2, beam_size=1).tolist()


def test_beam_trace_numbers():
    model, _ = P.toy()
    src = P.digits_to_src([9, 0, 4], 10)
    with P.Counter(model) as c:
        best = P.beam_search(model, src, 12, 1, 2, beam_size=2)
    assert P.names(best) == "<bos> 4 0 9 <eos>"
    assert c.dec_shapes == [(1, 1), (2, 2), (2, 3), (2, 4), (1, 5)]
    raw = P.seq_logp(model, src, best.tolist())
    assert raw < 0 and P.lp(4, 0.6) == pytest.approx(((5 + 4) / 6) ** 0.6)
    notes = []
    common.check_recorded(notes, "length-normalised score of the best hypothesis", round(raw / P.lp(4, 0.6), 4), -0.3599, TRAINED)
    common.skip_if_notes(notes)


# ----------------------------------------------------------------------------- ablations and costs
def test_eval_and_no_grad_are_independent_switches():
    model, _ = P.toy()
    src, tgt = P.digits_to_src([3, 1, 4]), torch.tensor([[1]])
    with torch.no_grad():
        model.train()
        torch.manual_seed(0)
        assert (model(src, tgt) - model(src, tgt)).abs().max() > 0.1     # no_grad does not stop dropout
        model.eval()
        assert (model(src, tgt) - model(src, tgt)).abs().max() == 0
    assert model(src, tgt).requires_grad                                 # eval does not stop gradients
    for decode, expected in ((P.greedy_decode, False), (inspect.unwrap(P.greedy_decode), True)):
        flags = []
        hook = model.generator.register_forward_hook(
            lambda module, inputs, output: flags.append(output.requires_grad))
        try:
            with torch.enable_grad():
                ids = decode(model, src, 12, 1, 2)
                assert torch.is_grad_enabled()
        finally:
            hook.remove()
        assert flags and all(flag == expected for flag in flags)
        assert not ids.requires_grad and ids.grad_fn is None  # ids alone do not prove no_grad
    with torch.no_grad():
        P.greedy_decode(model, src, 12, 1, 2)
        assert not torch.is_grad_enabled()                   # restores an already-disabled caller
    model.train()
    P.greedy_decode(model, src, 12, 1, 2)
    assert model.training is False                                       # the side effect the lesson names
    model.eval()


def test_ablation_transcripts_state_the_effects():
    no_eval = P.run_item("no_eval")
    with_eval = int(re.search(r"with model.eval\(\)\s*: (\d+)/256", no_eval)[1])
    without = [int(v) for v in re.search(r"without model.eval\(\): (\d+)/256, (\d+)/256, (\d+)/256", no_eval).groups()]
    notes = []
    common.check_recorded(notes, "exact matches with model.eval()", with_eval, 224, TRAINED)
    assert max(without) < with_eval - 50 and len(set(without)) > 1      # the effect, on every machine
    abl = P.run_item("ablations")
    assert f"{with_eval}/256 exact" in abl
    nomask = int(re.search(r"no causal mask\):\s+(\d+)/256", abl)[1])
    assert nomask < with_eval - 50
    assert "changes the memory by 0.0e+00" in abl
    common.skip_if_notes(notes)


def test_cost_and_redundant_work():
    model, _ = P.toy()
    src = P.digits_to_src([1, 2, 3, 4, 5, 6], 10)
    with P.Counter(model) as c:
        P.greedy_decode(model, src, 12, 1, 2)
    n = c.dec_calls
    assert n == 7 and c.enc_calls == 1 and c.positions == n * (n + 1) // 2 == 28
    worst = max((a - b[:, :a.size(1)]).abs().max().item() for a, b in zip(c.dec_out, c.dec_out[1:]))
    assert worst < 1e-4                           # repeated uncached positions; no cached logits measured
    with P.Counter(model) as c4:
        P.beam_search(model, src, 12, 1, 2, beam_size=4)
    assert c4.enc_calls == 1 and max(r for r, _ in c4.dec_shapes) == 4
    notes = []   # how many hypotheses are still open at each step depends on the trained weights
    common.check_recorded(notes, "decoder positions computed by beam search with beam size 4", c4.positions, 133, TRAINED)
    common.skip_if_notes(notes)


def test_batch_rows_are_padded_after_eos():
    model, _ = P.toy()
    src = torch.cat([P.digits_to_src([7, 2], 5), P.digits_to_src([1, 2, 3, 4, 5], 5)])
    ys = P.greedy_decode(model, src, 12, 1, 2)
    assert ys.tolist() == [[1, 5, 10, 2, 0, 0, 0], [1, 8, 7, 6, 5, 4, 2]]


def test_mistakes_are_real():
    with pytest.raises(RuntimeError, match="same number of dimensions"):
        torch.cat([torch.tensor([[1], [1]]), torch.tensor([7, 4])], dim=1)
    model, _ = P.toy()
    src = P.digits_to_src([3, 1, 4])
    with pytest.raises(RuntimeError, match="expanded size"):
        P.beam_search(model, torch.cat([src, src]), 12, 1, 2, beam_size=2)
    with pytest.raises(RuntimeError, match="out of range"):
        P.beam_search(model, src, 12, 1, 2, beam_size=14)
    assert P.greedy_decode(model, src, 3, 1, 2).shape == (1, 3)


def test_experiment_control_and_stop_rule(lesson):
    rows = P.run_experiment()
    assert all(r["beam1_exact"] == r["greedy_exact"] for r in rows)       # the control
    diffs = [r["beam4_exact"] - r["greedy_exact"] for r in rows]
    assert "+3, +5 and −3" in lesson or "$+3$, $+5$ and $-3$" in lesson
    notes = []   # three models trained here: the counts are training results
    common.check_recorded(notes, "beam 4 minus greedy exact matches, seeds 0-2", diffs, [3, 5, -3], TRAINED)
    common.check_recorded(notes, "inputs where beam 4 has the lower log-probability", [r["beam4_lower_logp"] for r in rows], [6, 2, 5], TRAINED)
    common.check_recorded(notes, "the lesson's 'range includes zero'", min(diffs) < 0 < max(diffs), True, TRAINED)
    stop = "stopped after step 7: len(finished) = 5 >= beam_size = 4, with 1 hypothesis still open"
    common.check_recorded(notes, "the early-stop line", stop in P.run_item("early_stop"), True, TRAINED)
    common.skip_if_notes(notes)


# ----------------------------------------------------------------------------- hygiene
def test_import_writes_nothing(tmp_path):
    before = {p: p.stat().st_mtime_ns for p in HERE.glob("*") if p.is_file()}
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import part7; print(len(part7.ITEMS))"
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert run.returncode == 0, run.stderr
    assert list(tmp_path.iterdir()) == []
    assert {p: p.stat().st_mtime_ns for p in HERE.glob("*") if p.is_file()} == before


def test_experiment_refuses_to_write_under_runs():
    with pytest.raises(SystemExit, match="refusing"):
        P._refuse_runs(common.ROOT / "runs" / "transformer_lbl_20261208" / "part7" / "x")
    P._refuse_runs(common.ROOT / "work" / "transformer_lbl" / "part7" / "mine")


def test_lesson_states_the_sources_and_the_five_blocks(lesson):
    for needle in ("1706.03762", "1609.08144", "## Sources", "**Primary sources**", "**Secondary sources to expand with**",
                   "### 🧠 Think", "### 🔬 Do", "### 🛠 Build", "### 🗣 Speak", "### 📓 Act",
                   "beam size of 4 and length penalty α = 0.6"):
        assert needle in lesson, needle
    for banned in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert banned not in lesson, banned
