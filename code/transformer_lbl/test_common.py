"""Tests for the machine rule in common.py: where transcripts are compared byte for byte, and what
the tolerant comparison used on every other machine accepts and refuses.

They can fail, and they run the same way on every machine: each test names its own "recorded
machine" (this one, or one that does not exist) instead of relying on where it runs.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

M = common.this_machine()
HERE = {"machine": M["machine"], "torch": (M["torch"],)}              # "the transcripts were recorded on this machine"
ELSEWHERE = {"machine": "not-" + M["machine"], "torch": (M["torch"],)}  # "... on another architecture"
OTHER_TORCH = {"machine": M["machine"], "torch": ("0.0.1",)}            # "... with another torch version"

RECORDED = "\n".join([
    "x (after sub1)   shape (1, 3, 4) = (B, T, D)",
    "  [+0.3186 -1.6951 +0.4909 +0.8855]",
    "mean of each row: [+0.0000 -0.0000 +0.0000]",
    "loss = 2.160648915251   grad = 0.004314352035",
    "largest difference: 6.0e-08   vs autograd 0.0e+00",
    "lr 5.00e-04 at step 50",
])
# What the aarch64 DGX Spark printed for lines like these (2026-12-08): last digits only.
NOISE = "\n".join([
    "x (after sub1)   shape (1, 3, 4) = (B, T, D)",
    "  [+0.3187 -1.6951 +0.4909 +0.8855]",
    "mean of each row: [-0.0000 -0.0000 +0.0000]",
    "loss = 2.160648898106   grad = 0.004314354373",
    "largest difference: 2.4e-07   vs autograd 9.0e-17",
    "lr 5.00e-04 at step 50",
])


def test_the_recorded_machine_is_an_architecture_and_a_torch_version():
    assert common.RECORDED_ON == {"machine": "x86_64", "torch": ("2.15.0",)}
    assert common.on_recorded_machine(HERE)
    assert not common.on_recorded_machine(ELSEWHERE) and not common.on_recorded_machine(OTHER_TORCH)
    assert common.on_recorded_machine() == (M == {"machine": "x86_64", "torch": "2.15.0"})
    note = common.machine_note(ELSEWHERE)
    assert ELSEWHERE["machine"] in note and M["machine"] in note and M["torch"] in note


def test_number_pattern_takes_decimals_and_exponents_and_leaves_the_rest_as_text():
    found = common.NUMBER.findall("s[0][0] = -0.8091*-0.7039 (torch 2.15.0) eps 1e-09 lr 5.00e-04 x = 0.5. "
                                  "3x4 (1, 2) v1.2 12.5% +0.0000 token 7 d_k = 2")
    assert found == ["-0.8091", "-0.7039", "1e-09", "5.00e-04", "0.5", "12.5", "+0.0000"]
    # NumPy prints a float zero as "0." or "-0."; no other bare-point number counts (that would let "step 7." drift).
    assert common.NUMBER.findall("b = [-0.  0. -0.  0.] in step 7. Then 1. and 10. follow") == ["-0.", "0.", "-0.", "0."]
    assert common.line_mismatch("wk.b = [-0.  0. -0.  0.]", "wk.b = [ 0. -0. -0.  0.]") is None
    assert common.line_mismatch("wk.b = [-0.  0. -0.  0.]", "wk.b = [ 0. -1. -0.  0.]") == "the text differs"


@pytest.mark.parametrize("recorded,got", [
    ("0.3186", "0.3187"), ("1.2170", "1.2169"), ("2.118", "2.117"), ("+0.0000", "-0.0000"),
    ("2.160648915251", "2.160648898106"),      # float32 loss printed with 12 decimals: 8e-9 relative
    ("0.004314352035", "0.004314354373"),      # float32 gradient printed with 12 decimals: 5.4e-7 relative
    ("0.001281580", "0.001281583"),            # 2.3e-6 relative, the largest float32 noise seen
    ("1.43e-09", "9.97e-09"),                  # the largest growth of a residue seen: 7 times
    ("6.0e-08", "2.4e-07"), ("1.19e-07", "1.79e-07"), ("4.7109e-17", "8.4026e-18"), ("0.0e+00", "9.0e-17"),
    ("7.1e-15", "1.4e-14"), ("3.78e-13", "1.22e-13"),
])
def test_rounding_noise_seen_between_two_machines_is_accepted(recorded, got):
    assert common.numbers_agree(recorded, got)


@pytest.mark.parametrize("recorded,got", [
    ("0.3186", "0.3196"),            # third decimal
    ("2.118", "2.108"), ("2.118", "2.121"),
    ("0.855", "0.831"),              # a training loss that diverged
    ("+0.3186", "-0.3186"),          # a sign
    ("2.160648915251", "2.160748915251"),   # 4.6e-5 relative: more than float32 noise
    ("0.80", "0.82"), ("1.7181", "1.7183"),  # two units of the last digit
    ("6.0e-08", "1.0e-03"),          # a "difference" that is an error, not a residue
    ("0.0e+00", "1.0e-06"),
    ("7.1e-15", "1.0e-09"),
    ("5.00e-04", "5.10e-04"),        # a learning rate is not a residue
    ("1.24e-07", "1.24e-03"),
    ("1e-6", "1e-5"), ("1e-09", "1e-08"),   # a stated constant is not a residue
    ("1356.568", "1356.511"),        # 4.2e-5 relative: accepted only where a test asks for it by name
])
def test_a_number_that_is_really_wrong_is_refused(recorded, got):
    assert not common.numbers_agree(recorded, got)
    assert common.line_mismatch(f"value {recorded} here", f"value {got} here").startswith("number outside tolerance")


def test_a_wider_tolerance_must_be_asked_for_by_name():
    assert common.numbers_agree("1356.568", "1356.511", rtol=2e-4)
    assert not common.numbers_agree("1356.568", "1346.511", rtol=2e-4)
    assert not common.numbers_agree("3.340684", "3.340665")              # 1.9e-5 apart after 60 training updates
    assert common.numbers_agree("3.340684", "3.340665", atol=1e-4)
    assert not common.numbers_agree("3.340684", "3.340884", atol=1e-4)
    assert common.line_mismatch("event=1 probability=0.80", "event=1 probability=0.85", atol=1e-4)


def test_tolerant_comparison_accepts_noise_and_refuses_every_other_change():
    assert common.transcript_mismatches(RECORDED, NOISE) == ([], [])
    assert common.transcript_mismatches(RECORDED, RECORDED) == ([], [])
    lines = NOISE.split("\n")

    def changed(index, old, new):
        assert old in lines[index]
        return "\n".join(lines[:index] + [lines[index].replace(old, new)] + lines[index + 1:])

    for wrong in (changed(1, "+0.3187", "+0.3287"),               # a wrong number
                  changed(0, "(1, 3, 4)", "(1, 3, 5)"),            # an integer: text, compared exactly
                  changed(0, "shape", "shapes"),                   # a word
                  changed(3, "loss", "cost"),
                  changed(4, "2.4e-07", "2.4e-02"),                # a residue that became an error
                  changed(5, "step 50", "step 51"),
                  changed(5, "5.00e-04", "6.00e-04"),
                  "\n".join(lines[:-1]),                           # a missing line
                  NOISE + "\nextra line",
                  changed(2, "+0.0000]", "+0.0000 +0.0000]")):     # one number more
        problems, notes = common.transcript_mismatches(RECORDED, wrong)
        assert problems and not notes, wrong


def test_column_padding_follows_the_number_but_words_do_not_move():
    assert common.line_mismatch("  of dS = [ 0.000000 -0.000000 -0.000000]", "  of dS = [0.000000 0.000000 0.000000]") is None
    assert common.line_mismatch("a b 0.5", "ab 0.5") == "the text differs"


def test_on_the_recorded_machine_one_digit_fails():
    assert common.assert_transcript(RECORDED, RECORDED, recorded_on=HERE) == []
    with pytest.raises(AssertionError, match="out of step, first difference at line 2"):
        common.assert_transcript(RECORDED, NOISE, "block", recorded_on=HERE)
    with pytest.raises(AssertionError):
        common.assert_transcript(RECORDED, RECORDED.replace("0.8855", "0.8856"), recorded_on=HERE)
    with pytest.raises(AssertionError):
        common.assert_transcript(RECORDED, RECORDED.replace("9.0e-17", "0.0e+00").replace("6.0e-08", "6.1e-08"), recorded_on=HERE)


@pytest.mark.parametrize("recorded_on", [ELSEWHERE, OTHER_TORCH])
def test_on_another_machine_noise_passes_with_a_warning_and_a_wrong_number_fails(recorded_on):
    with pytest.warns(common.MachineTolerance, match="compared with a tolerance, not byte for byte"):
        assert common.assert_transcript(RECORDED, NOISE, recorded_on=recorded_on) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # identical text: nothing was tolerated, no warning
        common.assert_transcript(RECORDED, RECORDED, recorded_on=recorded_on)
    with pytest.raises(AssertionError, match=r"beyond the machine tolerance .*\n.*line 2: number outside tolerance"):
        common.assert_transcript(RECORDED, NOISE.replace("+0.3187", "+0.3287"), recorded_on=recorded_on)
    with pytest.raises(AssertionError, match="the text differs"):
        common.assert_transcript(RECORDED, NOISE.replace("largest", "smallest"), recorded_on=recorded_on)


def test_a_block_inside_a_longer_output():
    full = "header\n" + NOISE + "\nfooter 1.0"
    exact = "header\n" + RECORDED + "\nfooter 1.0"
    assert common.assert_transcript_within(RECORDED, exact, recorded_on=HERE) == []
    with pytest.raises(AssertionError):
        common.assert_transcript_within(RECORDED, full, recorded_on=HERE)
    with pytest.warns(common.MachineTolerance):
        assert common.assert_transcript_within(RECORDED, full, recorded_on=ELSEWHERE) == []
    with pytest.raises(AssertionError, match="no run of 6 lines"):
        common.assert_transcript_within(RECORDED, full.replace("+0.3187", "+0.3287"), recorded_on=ELSEWHERE)
    with pytest.raises(AssertionError):
        common.assert_transcript_within(RECORDED, "header\nfooter", recorded_on=ELSEWHERE)


def test_a_line_left_out_is_reported_and_only_that_line_is_left_out():
    recorded = "1. mistake\n   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x8 and 4x4)\n   value 0.5000"
    here = "1. mistake\n   RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x8 and 4x4)\n   value 0.5000"
    rule = ((r"RuntimeError: .*mat1 and mat2", "a torch error message"),)
    problems, notes = common.transcript_mismatches(recorded, here, not_compared=rule)
    assert problems == [] and len(notes) == 1 and "line 2 not compared (a torch error message)" in notes[0]
    assert common.transcript_mismatches(recorded, recorded, not_compared=rule) == ([], [])     # equal: nothing to report
    assert common.transcript_mismatches(recorded, here)[0]                                     # without the rule it fails
    assert common.transcript_mismatches(recorded, here.replace("0.5000", "0.6000"), not_compared=rule)[0]
    assert common.transcript_mismatches(recorded, here.replace("1. mistake", "2. mistake"), not_compared=rule)[0]
    # On the recorded machine the rule does nothing: the line is compared like every other.
    with pytest.raises(AssertionError):
        common.assert_transcript(recorded, here, recorded_on=HERE, not_compared=rule)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # the only difference is the line left out: reported by the note, not a warning
        assert common.assert_transcript(recorded, here, recorded_on=ELSEWHERE, not_compared=rule) == notes
    with pytest.raises(pytest.skip.Exception, match="line 2 not compared .* run this test on not-"):
        common.skip_if_notes(notes, ELSEWHERE)
    common.skip_if_notes([], ELSEWHERE)                                                        # no notes: no skip


def test_a_masked_name_is_reported_and_the_rest_of_its_line_is_still_compared():
    recorded = "67 entries compared; worst 7.2e-07 at enc.sub2.res; tolerance 1e-6: PASS"
    here = "67 entries compared; worst 8.1e-07 at dec.self.scores; tolerance 1e-6: PASS"
    rule = ((r"worst \S+ at ([\w.]+);", "which entry is worst is decided by rounding"),)
    assert common.transcript_mismatches(recorded, here)[0]                                     # without the rule it fails
    problems, notes = common.transcript_mismatches(recorded, here, masked=rule)
    assert problems == [] and notes == ["line 1: 'enc.sub2.res' recorded, 'dec.self.scores' here, not compared "
                                        "(which entry is worst is decided by rounding)"]
    assert common.transcript_mismatches(recorded, recorded, masked=rule) == ([], [])
    for wrong in (here.replace("PASS", "FAIL"), here.replace("67", "66"), here.replace("8.1e-07", "8.1e-03"),
                  here.replace("1e-6", "1e-5")):
        assert common.transcript_mismatches(recorded, wrong, masked=rule)[0], wrong
    with pytest.raises(AssertionError):                                                        # exact on the recorded machine
        common.assert_transcript(recorded, here, recorded_on=HERE, masked=rule)


def test_skip_names_both_machines_and_never_happens_on_the_recorded_one():
    common.skip_off_recorded_machine("the loss table", "300 training updates", HERE)
    with pytest.raises(pytest.skip.Exception) as info:
        common.skip_off_recorded_machine("the loss table", "300 training updates", ELSEWHERE)
    reason = str(info.value)
    assert "the loss table not compared: 300 training updates" in reason
    assert f"recorded on {ELSEWHERE['machine']} with torch {M['torch']}" in reason
    assert f"this machine is {M['machine']} with torch {M['torch']}" in reason and "run this test on" in reason


def test_a_training_result_is_exact_on_the_recorded_machine_and_reported_elsewhere():
    notes: list[str] = []
    common.check_recorded(notes, "exact matches", 224, 224, "training", HERE)
    with pytest.raises(AssertionError, match="exact matches: 212 here, 224 recorded"):
        common.check_recorded(notes, "exact matches", 212, 224, "training", HERE)
    common.check_recorded(notes, "exact matches", 224, 224, "training", ELSEWHERE)
    assert notes == []
    common.check_recorded(notes, "exact matches", 212, 224, "training", ELSEWHERE)
    assert notes == ["exact matches not compared (training): recorded 224, here 212"]


def test_version_line_and_prose_lookup():
    line = "nn.MultiheadAttention (torch 2.15.0)"
    assert common.for_this_torch(line) == f"nn.MultiheadAttention (torch {M['torch']})"
    assert common.for_this_torch("torch 2.15.0 without brackets") == "torch 2.15.0 without brackets"
    assert common.transcript_for_prose("recorded 2.4e-07", lambda: "fresh 6.0e-08", HERE) == "fresh 6.0e-08"
    with pytest.warns(common.MachineTolerance, match="prose number looked up in the lesson's transcript"):
        assert common.transcript_for_prose("recorded 2.4e-07", lambda: "fresh 6.0e-08", ELSEWHERE) == "recorded 2.4e-07"


def test_the_evidence_log_lists_each_pair_that_differed(tmp_path, monkeypatch):
    log = tmp_path / "pairs.tsv"
    monkeypatch.setenv("TRANSCRIPT_TOLERANCE_LOG", str(log))
    assert common.numbers_agree("0.3186", "0.3187") and common.numbers_agree("6.0e-08", "2.4e-07")
    assert not common.numbers_agree("0.855", "0.831") and common.numbers_agree("1.0", "1.0")
    rows = [line.split("\t") for line in log.read_text().splitlines()]
    assert [row[:3] for row in rows] == [["last digits", "0.3186", "0.3187"], ["residue", "6.0e-08", "2.4e-07"],
                                         ["REFUSED", "0.855", "0.831"]]
    assert rows[0][3] == "1" and rows[2][3] == "24"
    assert common.ULPS == 1 and common.RTOL == 5e-6 and common.RESIDUAL_FACTOR == 100
