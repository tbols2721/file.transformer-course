"""Checks for Part 10 of "The Transformer, line by line" (the whole model by hand).

Run:
    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_part10.py -q -p no:cacheprovider
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import part10  # noqa: E402

ROOT = common.ROOT
LESSON = part10.LESSON
NUMPY_FILE = "code/09_transformer_numpy_backprop.py"
OWNED = set(range(615, 884))
SLOW_OR_LOOSE = {"np-torch"}          # float64 last digits; compared by structure below
# Off the recorded machine (common.RECORDED_ON) three transcripts name the entry with the largest
# rounding residue. Which entry that is, is itself decided by rounding (x86_64: 7.2e-07 at
# enc.sub2.res; aarch64: 8.1e-07 at dec.self.scores), so the NAME is left out of the comparison there
# and reported; the residue, the losses and the verdict on the same line are compared as usual.
WHY = "which entry has the largest rounding residue is decided by rounding"
WORST = ((r"^\d+ entries compared; worst \S+ at ([\w.]+);", WHY),)
SPLIT = "whether a gradient that is rounding noise comes out as exactly 0 is decided by rounding"
OFF_MACHINE = {"check": {"masked": WORST}, "check-summary": {"masked": WORST},
               "seeds": {"masked": ((r"^ +\d+ +\d\.\de-\d\d +([\w.]+) +\d", WHY),)},
               # the central difference's error (1.4e-11 here) is at the rounding floor of float64
               "fd-errors": {"masked": ((r"^central .* error (\S+)$", "an error at the rounding floor of float64"),)},
               # 36 and 12 on x86_64, 37 and 11 on aarch64: a key-bias gradient is rounding noise, and whether it
               # comes out as exactly 0 is decided by rounding. The sum is checked on every machine, see
               # test_adam_all_split_adds_up_on_every_machine.
               "adam-all": {"masked": ((r"moved exactly 0: (\d+);", SPLIT), (r"less than 1e-6 x lr: (\d+);", SPLIT))}}


def lesson_text():
    return LESSON.read_text(encoding="utf-8")


def marked_blocks(kind):
    """[(argument, block text)] for `<!-- kind:part10 argument -->` followed by a fence."""
    text = lesson_text()
    pat = re.compile(r"<!-- " + kind + r":part10 ([\w-]+) -->\n```[a-z]*\n(.*?)\n```", re.S)
    return pat.findall(text)


@pytest.fixture(scope="module")
def case():
    model, src, tgt_in, tgt_out = part10.default_case()
    led = part10.by_hand_forward(model, src, tgt_in, tgt_out)
    real = part10.capture_real(model, src, tgt_in, tgt_out)
    return model, src, tgt_in, tgt_out, led, real


# ------------------------------------------------------------------ the lesson's listings
def test_lesson_exists_and_listings_verify():
    assert LESSON.exists()
    assert common.verify_listings(LESSON) == []


def test_owned_numpy_lines_all_covered():
    covered = common.covered_lines([LESSON], NUMPY_FILE)
    assert OWNED - covered == set(), sorted(OWNED - covered)


def test_listings_are_small_pieces():
    sizes = [b - a + 1 for path, a, b, _ in common.parse_listings(lesson_text())]
    assert sizes and max(sizes) <= 24


def test_lesson_does_not_quote_transformer_py():
    assert all(path != "code/transformer.py" for path, *_ in common.parse_listings(lesson_text()))


def test_every_transcript_is_in_step_with_the_cli():
    blocks = marked_blocks("cli")
    assert len(blocks) >= 40
    notes, failures = [], []
    for item, block in blocks:
        assert item in part10.ITEMS, item
        if item in SLOW_OR_LOOSE:
            continue
        now = part10.ITEMS[item]()
        # Byte for byte on the recorded machine; text exact and numbers within tolerance elsewhere (common.py).
        try:
            notes += [f"{item}: {note}" for note in common.assert_transcript(
                block, now, f"transcript {item} against the CLI", **OFF_MACHINE.get(item, {}))]
        except AssertionError as error:            # keep going: report every transcript that is out of step
            failures.append(str(error))
    assert not failures, "\n\n".join(failures)
    common.skip_if_notes(notes)


def test_adam_all_split_adds_up_on_every_machine():
    """48 weights have a gradient of 0 in exact arithmetic: 36 feed-forward weights behind a ReLU that is
    zero at every position, and the 12 key-bias entries. The 36 are 0 in floating point too. A key-bias
    gradient is rounding noise, so how many of the 12 come out as exactly 0 depends on the processor
    (none on x86_64, one on aarch64). What every machine must print: the two counts add up to 48, at
    least 36 weights do not move at all, and the other 416 move by almost exactly the learning rate."""
    text = part10.ITEMS["adam-all"]()
    total = int(re.search(r"^all (\d+) weights:", text, re.M).group(1))
    zero = int(re.search(r"moved exactly 0: (\d+);", text).group(1))
    tiny = int(re.search(r"less than 1e-6 x lr: (\d+);", text).group(1))
    rest = int(re.search(r"the other (\d+):", text).group(1))
    assert (total, zero + tiny, rest) == (464, 48, 416)
    assert zero >= 36 and tiny <= 12


def test_adam_all_split_is_left_out_only_off_the_recorded_machine():
    recorded = "all 464 weights: moved exactly 0: 36; moved more than 0 and less than 1e-6 x lr: 12;"
    other = "all 464 weights: moved exactly 0: 37; moved more than 0 and less than 1e-6 x lr: 11;"
    problems, notes = common.transcript_mismatches(recorded, other, **OFF_MACHINE["adam-all"])
    assert problems == [] and len(notes) == 2 and all(SPLIT in note for note in notes)
    wrong_total = other.replace("464", "465")           # the rest of the line is still compared
    assert common.transcript_mismatches(recorded, wrong_total, **OFF_MACHINE["adam-all"])[0]
    assert common.transcript_mismatches(recorded, other)[0]          # without the option it is a difference


def test_numpy_torch_transcript_shape_and_size():
    block = dict(marked_blocks("cli"))["np-torch"]
    now = part10.ITEMS["np-torch"]()
    strip = lambda t: re.sub(r"\d\.\de-\d\d", "X", t)       # noqa: E731
    names = lambda t: [ln.split()[0] for ln in t.split("\n")[2:-1]]   # noqa: E731
    assert names(block) == names(now)
    worst = float(re.search(r"all parameters: (\S+)", now).group(1))
    assert worst < 1e-12
    assert strip(block).split("\n")[0][:30] == strip(now).split("\n")[0][:30]


def test_own_code_quotes_are_in_step():
    blocks = marked_blocks("own")
    assert len(blocks) >= 20
    quoted = set()
    for name, block in blocks:
        assert block == inspect.getsource(getattr(part10, name)).rstrip("\n"), name
        quoted.add(name)
    must = {"by_hand_forward", "multi_head_attention", "embed_and_position", "residual_and_norm",
            "feed_forward", "encoder_layer", "decoder_layer", "smoothed_loss", "dot", "linear",
            "softmax", "log_softmax", "layer_norm", "split_heads", "merge_heads",
            "positional_encoding", "finite_difference", "adam_first_step"}
    assert must <= quoted


def test_python_blocks_in_the_lesson_run_and_print_what_is_pasted():
    text = lesson_text()
    pat = re.compile(r"(?:<!-- setup:part10 -->\n|(?<!-->\n))```python\n(.*?)```\n\n<!-- pyout -->\n```\n(.*?)\n```", re.S)
    found = pat.findall(text)
    assert len(found) == 6  # five demonstrations plus the runnable listing setup
    # every python fence is either a marked quote or one of these executed blocks
    all_py = len(re.findall(r"^```python$", text, re.M))
    marked = len(marked_blocks("own")) + len(common.parse_listings(text))
    assert all_py == marked + len(found)
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        for code, want in found:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<lesson>", "exec"), {"__name__": "__lesson__"})
            assert buf.getvalue().rstrip() == want
    finally:
        os.chdir(old)
        sys.settrace(None)


def test_lesson_has_required_parts():
    text = lesson_text()
    for emoji in "🧠🔬🛠🗣📓":
        assert f"### {emoji}" in text
    assert "## Sources" in text and "**Primary sources**" in text and "**Unverified claims**" in text
    assert len(re.findall(r"^\d+\. \*.+\?\* \*", text, re.M)) >= 15       # senior questions with answers
    assert text.count("> **Minute ") == 10
    for stale in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert stale not in text


# ------------------------------------------------------------------ the pure-Python forward
def test_forward_computation_uses_no_torch_or_numpy():
    """The by-hand functions may call only builtins, math and each other."""
    names = ["dot", "linear", "add_rows", "softmax", "log_softmax", "layer_norm", "split_heads",
             "merge_heads", "positional_encoding", "embed_and_position", "multi_head_attention",
             "residual_and_norm", "feed_forward", "encoder_layer", "decoder_layer", "smoothed_loss"]
    for name in names:
        tree = ast.parse(inspect.getsource(getattr(part10, name)))
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not used & {"torch", "np", "numpy", "F", "nn"}, name
    led = part10.default_ledger()
    def leaves(v):
        return [x for u in v for x in leaves(u)] if isinstance(v, list) else [v]
    for e in led.entries:
        assert all(type(x) in (float, bool) for x in leaves(e["values"])), e["name"]


def test_every_ledger_entry_equals_the_real_model(case):
    *_, led, real = case
    rows = part10.compare(led, real)
    assert len(rows) == len(led.entries) == 67
    for name, diff in rows:
        assert diff < 1e-6, (name, diff)
    assert set(led.names()) <= set(real)


def test_ledger_names_lines_and_shapes(case):
    *_, led, real = case
    n_lines = len(common.read_lines("code/transformer.py"))
    for e in led.entries:
        a, b = e["lines"]
        assert 1 <= a <= b <= n_lines
        assert tuple(e["shape"]) == tuple(real[e["name"]].shape)
    assert led.index["enc.self.scores"]["shape"] == (2, 4, 4)
    assert led.index["dec.cross.scores"]["shape"] == (3, 4)[:0] + (2, 3, 4)
    assert led.index["logits"]["shape"] == (3, 8)


def test_ledger_follows_the_models_order(case):
    *_, led, _ = case
    names = led.names()
    order = ["src_mask", "tgt_mask", "src.x0", "enc.self.q_proj", "enc.self.scores", "enc.self.attn",
             "enc.self.out", "enc.sub1.norm", "enc.ffn.out", "enc.sub2.norm", "tgt.x0",
             "dec.self.out", "dec.sub1.norm", "dec.cross.out", "dec.sub2.norm", "dec.ffn.out",
             "dec.sub3.norm", "logits", "loss.logp", "loss"]
    idx = [names.index(n) for n in order]
    assert idx == sorted(idx)


def test_loss_equals_label_smoothed_loss(case):
    import torch
    from transformer import label_smoothed_loss
    model, src, tgt_in, tgt_out, led, _ = case
    with torch.no_grad():
        want = float(label_smoothed_loss(model(src, tgt_in), tgt_out, eps=0.1, pad_idx=0))
    assert abs(led["loss"] - want) < 1e-6
    assert f"{led['loss']:.6f}" == "2.160649"
    assert "2.160649" in lesson_text()


def test_other_seeds_and_a_padded_target_also_match():
    import torch
    for seed in (1, 2, 3):
        model = common.tiny_model(seed)
        src, tgt_in, tgt_out = torch.tensor([[4, 7, 0, 0]]), torch.tensor([[1, 3, 5, 0]]), torch.tensor([[3, 5, 2, 0]])
        led = part10.by_hand_forward(model, src, tgt_in, tgt_out)
        real = part10.capture_real(model, src, tgt_in, tgt_out)
        assert max(d for _, d in part10.compare(led, real)) < 2e-6


def test_worked_examples_assert_against_the_ledger():
    for name, fn in part10.ITEMS.items():
        if name.startswith("worked-"):
            assert fn()            # each worked_* function asserts its result internally


def test_hand_numbers_quoted_in_prose(case):
    *_, led, _ = case
    assert f"{led['enc.self.scores'][0][0][0]:.6f}" == "0.376128"
    assert f"{led['enc.self.attn'][0][0][0]:.6f}" == "0.504022"
    assert f"{led['src.x0'][1][0]:.6f}" == "0.808019"
    assert f"{led['src.x0'][3][0]:.6f}" == "1.193170"
    assert abs(math.log(8) - 2.079442) < 1e-6
    assert led["dec.self.attn"][0][0] == [1.0, 0.0, 0.0]
    assert all(row[3] == 0.0 for head in led["dec.cross.attn"] for row in head)


# ------------------------------------------------------------------ ablations and mistakes
def test_ablation_scale_changes_the_loss():
    out = part10.ITEMS["ablate-scale"]()
    a, b = re.findall(r"loss (\d\.\d+)", out)
    assert a == "2.160649" and a != b


def test_padding_row_is_nonzero_but_inert_as_input(case):
    model = case[0]
    row0 = part10.read_weights(model)["src_embed.lut.weight"][0]
    assert any(v != 0.0 for v in row0)
    assert part10.ITEMS["pad-row"]().endswith("loss changed by 0.0e+00")


def test_variance_mistake_is_wrong_by_what_the_lesson_says():
    out = part10.ITEMS["mistake-variance"]()
    assert "wrong by 0.125488" in out and "0.125" in lesson_text()


def test_masked_softmax_uniform_not_nan():
    assert part10.softmax([part10.F32_MIN] * 3) == [1 / 3] * 3
    assert all(math.isnan(v) for v in part10.softmax([-math.inf] * 3))


# ------------------------------------------------------------------ backwards for one weight
def test_nudge_changes_only_later_entries(case):
    model, *_ , led, _ = case
    up = part10.loss_with_nudge(model, 1e-3)
    first = next(i for i, (a, b) in enumerate(zip(led.entries, up.entries)) if a["values"] != b["values"])
    assert led.entries[first]["name"] == "dec.cross.out" and first == 54
    assert up["loss.true_dist"] == led["loss.true_dist"]
    for t in range(3):
        seen = up["dec.cross.out"][t][0] - led["dec.cross.out"][t][0]
        assert abs(seen - 1e-3 * led["dec.cross.merged"][t][1]) < 1e-12


def test_finite_difference_equals_autograd(case):
    model = case[0]
    _, _, fd = part10.finite_difference(model, 1e-5)
    g64, _ = part10.autograd_gradient(model, double=True)
    g32, _ = part10.autograd_gradient(model, double=False)
    assert abs(fd - g64) < 1e-7
    assert abs(fd - g32) < 1e-5
    assert f"{g64:+.6f}" == "+0.079260" and "+0.079260" in lesson_text()
    assert part10.CHOSEN[0] == "decoder.layers.0.cross_attn.w_o.weight"


def test_adam_step_by_hand_equals_torch(case):
    from transformer import noam_lr
    model = case[0]
    name, r, c = part10.CHOSEN
    w = part10.read_weights(model)[name][r][c]
    g, _ = part10.autograd_gradient(model, double=True)
    lr = noam_lr(1, d_model=4, warmup=4000)
    mine = part10.adam_first_step(w, g, lr)
    ref = part10.torch_adam_step(model)
    assert ref["lr"] == lr and ref["before"] == w
    assert abs(mine["w_new"] - ref["after"]) < 1e-15
    assert abs(mine["step"] - lr) < 1e-12          # first step is lr * sign(g)


# ------------------------------------------------------------------ counting
def test_parameter_formula_matches_both_models():
    from transformer import Transformer, TransformerConfig, count_parameters
    tiny = common.tiny_config()
    assert part10.parameter_formula(8, 4, 8, 1)[0] == count_parameters(Transformer(tiny)) == 464
    assert part10.parameter_formula(37000, 512, 2048, 6)[0] == 63_082_496
    assert count_parameters(Transformer(TransformerConfig())) == 63_082_496


def test_multiply_formula_equals_the_count():
    assert part10.multiply_formula(8, 4, 8, 1, 4, 3)[0] == part10.counted_multiplies() == 1512
    assert part10.multiply_formula(37000, 512, 2048, 6, 4, 3)[0] == 211_200_000


# ------------------------------------------------------------------ the NumPy demonstrations
def test_numpy_demonstrations_say_what_the_lesson_says():
    m = part10.numpy_module()
    inp, tgt = m.make_example([3, 9, 4])
    assert inp.tolist() == [3, 9, 4, 10, 4, 9, 3, 11, 11, 11]
    assert tgt.tolist() == [11, 11, 11, 4, 9, 3, 11, 11, 11, 11]
    out = m.worked_example(causal=True, verbose=False)
    assert out["A"][0].tolist() == [1.0, 0.0, 0.0] and not out["dQ"][0].any()
    errs = m.bug_gallery(verbose=False)
    assert errs["correct dK"] < 1e-6
    assert all(0.26 < e <= 1.0 + 1e-9 for k, e in errs.items() if k != "correct dK")
    train = part10.ITEMS["np-train"]()
    assert "final held-out exact match: 1.000" in train and "params=69312" in train


# ------------------------------------------------------------------ the reader's artefact
def test_save_and_check_ledger(tmp_path, monkeypatch):
    # Exercise the real output guard in a simulated repository. This also lets
    # pytest's temporary directory live under an author job's runs/ scratch.
    monkeypatch.setattr(part10, "ROOT", tmp_path / "project")
    p = tmp_path / "my_ledger.json"
    part10.save_ledger(p, 7, [3, 4, 6, 5], [1, 5, 3], [5, 3, 2])
    ok, msg = part10.check_ledger(p)
    assert ok, msg
    doc = json.loads(p.read_text())
    doc["entries"][20]["values"][0][0] += 0.01                  # a wrong number must fail
    p.write_text(json.dumps(doc))
    assert not part10.check_ledger(p)[0]
    q = tmp_path / "copy.json"
    part10.save_ledger(q, 0, [3, 5, 4, 0], [1, 6, 7], [6, 7, 2])   # the lesson's own case is refused
    assert not part10.check_ledger(q)[0]
    with pytest.raises(SystemExit):
        part10.save_ledger(part10.ROOT / "runs" / "x" / "ledger.json", 7, [3], [1], [2])


def ledger_document(seed=7, src=None, tgt_in=None, tgt_out=None):
    model, s, t, o = part10.default_case(seed)
    src = s[0].tolist() if src is None else src
    tgt_in = t[0].tolist() if tgt_in is None else tgt_in
    tgt_out = o[0].tolist() if tgt_out is None else tgt_out
    led = part10.by_hand_forward(model, src, tgt_in, tgt_out)
    return json.loads(json.dumps(dict(seed=seed, src=src, tgt_in=tgt_in, tgt_out=tgt_out, entries=led.entries)))


@pytest.mark.parametrize("seed", [1, 6, 7, 19])
@pytest.mark.parametrize("tokens", [None, ([3], [1], [2]),
                                     ([3, 4] * 8, [1, 5] * 8, [5, 2] * 7 + [2, 0]),
                                     ([0, 0], [0, 1], [2, 0])])
def test_ledger_gate_accepts_valid_cases_at_matched_precision(tmp_path, seed, tokens):
    doc = ledger_document(seed, *(tokens or (None, None, None)))
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps(doc))
    ok, msg = part10.check_ledger(p)
    assert ok, msg


@pytest.mark.parametrize("fault", ["duplicates", "missing", "unknown", "broadcast", "ragged",
                                   "shape", "lines", "nan", "inf", "text", "mask", "sentinel",
                                   "numeric", "null_entries", "bad_target"])
def test_ledger_gate_rejects_incomplete_or_corrupt_records(tmp_path, fault):
    doc = ledger_document()
    e = next(e for e in doc["entries"] if e["name"] == "src.emb_rows")
    if fault == "duplicates":
        doc["entries"] = [doc["entries"][0]] * len(doc["entries"])
    elif fault == "missing":
        doc["entries"].pop()
    elif fault == "unknown":
        e["name"] = "unknown"
    elif fault == "broadcast":
        e["values"] = e["values"][0]
    elif fault == "ragged":
        e["values"][1].pop()
    elif fault in ("shape", "lines"):
        e[fault] = [1]
    elif fault in ("nan", "inf", "text"):
        e["values"][0][0] = "0" if fault == "text" else float(fault)
    elif fault == "mask":
        doc["entries"][0]["values"][0] = False
    elif fault == "sentinel":
        e = next(e for e in doc["entries"] if e["name"] == "enc.self.scores_masked")
        e["values"][0][0][-1] *= 1 + 1e-10  # must fail despite relative tolerance
    elif fault == "numeric":
        e["values"][0][0] += 1e-5
    elif fault == "null_entries":
        doc["entries"] = None
    elif fault == "bad_target":
        doc["tgt_out"] = [0, 0, 0]
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps(doc))
    assert not part10.check_ledger(p)[0], fault


def test_ledger_gate_missing_and_invalid_json_fail_cleanly(tmp_path):
    p = tmp_path / "missing.json"
    assert not part10.check_ledger(p)[0]
    p.write_text("{")
    assert not part10.check_ledger(p)[0]


@pytest.mark.parametrize("which,ids", [(0, [[3], [4]]), (1, [[1], [2]]), (2, [[2], [3]]),
                                      (0, []), (1, []), (2, []), (0, [3] * 17),
                                      (1, [1] * 17), (2, [2, 3]), (2, [0]),
                                      (0, [-1]), (1, [8]), (2, [8]), (0, [1.0]), (0, [True])])
def test_by_hand_rejects_invalid_inputs(which, ids):
    model = common.tiny_model()
    args = [[3], [1], [2]]
    args[which] = ids
    with pytest.raises(ValueError):
        part10.by_hand_forward(model, *args)


def test_typed_listings_run_with_the_documented_setup(case):
    text = lesson_text()
    setup = re.search(r"<!-- setup:part10 -->\n```python\n(.*?)\n```", text, re.S).group(1)
    namespace = {}
    exec(setup, namespace)
    for _, source in marked_blocks("own"):
        exec(source, namespace)
    model, src, ti, to, expected, _ = case
    typed = namespace["by_hand_forward"](model, src, ti, to)
    assert typed.entries == expected.entries
    assert namespace["DOT_MULS"] > 0
    assert namespace["finite_difference"](model) == part10.finite_difference(model)


def test_import_and_cli_write_nothing():
    code = ("import sys; sys.path.insert(0, 'code/transformer_lbl'); import part10; "
            "part10.main(['ledger']); part10.main(['counts'])")
    before = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr
    after = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    mine = lambda t: [ln for ln in t.split("\n") if "part10" in ln or "10_whole_model" in ln]   # noqa: E731
    assert mine(before) == mine(after)
    assert not (ROOT / "tutorial" / "figures" / "tlbl10_any.png").exists()
