"""test_prereq_steps.py -- every prereq/ lesson that carries the step-by-step layer is checked here.

Run for one lesson:   pytest code/prereq_steps/test_prereq_steps.py -q -k 039
                      (the ids are file stems: -k 10_regularization for a neural network chapter,
                       -k ml02 for a machine learning lesson, -k DOC03 for a paper tutorial,
                       -k 003_commands for a harness lesson)
Run for all:          pytest code/prereq_steps/test_prereq_steps.py -q

The first four tests run once per marked lesson. The rest test the checker itself on small made-up
lessons, so the checker is known to fail when it should even while no lesson is marked.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pq_checks as common  # noqa: E402  (not `import common`: code/transformer_lbl owns that name)
import machine_dependent  # noqa: E402  (the snippets known to print another line on another processor)

# The rule for a machine other than the one the outputs were recorded on lives in one file for the
# whole repository, code/transformer_lbl/common.py (section "recorded machine"). It is loaded by path.
_rule = importlib.util.spec_from_file_location("machine_rule_for_prereq",
                                               Path(__file__).resolve().parents[1] / "transformer_lbl" / "common.py")
machine_rule = importlib.util.module_from_spec(_rule)
_rule.loader.exec_module(machine_rule)

LESSONS = common.enhanced_lessons()


def lesson_id(path: Path) -> str:
    """The file stem, except for the paper tutorials, which are all called TUTORIAL.md: DOC03_transformer."""
    if path.name == "TUTORIAL.md":
        return f"{common.lesson_number(path)}_{path.parent.name.split('_', 1)[-1]}"
    return path.stem


IDS = [lesson_id(p) for p in LESSONS]
DIFFERS = " differs: lesson shows "      # the one kind of problem that can be a matter of rounding


def within_tolerance(shown: str, printed: str) -> bool:
    return machine_rule.line_mismatch(shown, printed) is None


def snippet_of(problem: str) -> str:
    return problem.split(":", 1)[0]


def problems_on_another_machine(lesson: Path, exact_problems: list[str], machine: str | None = None) -> list[str]:
    """What is left of `exact_problems` on a machine other than the recorded one.

    The outputs in the lessons were recorded on x86_64. Another processor adds the same floating-point
    numbers in another order, so residues such as `8.88e-16` and last digits come out differently.

    * A crash, a time-out, a malformed block, a missing line or an extra line is a failure on every
      machine: the problems are returned as they are.
    * Lines that agree within the stated tolerance pass, with a warning.
    * A line that is still different is a failure, unless its snippet is listed for this machine's
      processor in machine_dependent.py. A listed snippet is not compared here: the test ends as a
      skip that quotes each such line, both versions, with the reason from the list.

    So a wrong output cannot pass quietly on another machine: it fails until someone has looked at
    it and put the snippet on the list. `machine` is the processor name; the default is this one.
    """
    if not all(DIFFERS in problem for problem in exact_problems):
        return exact_problems
    left = common.check_blocks(lesson, same=within_tolerance)
    machine = machine or machine_rule.this_machine()["machine"]
    known = machine_dependent.KNOWN.get(machine, {})
    failures = []
    for problem in left:
        if DIFFERS not in problem:
            failures.append(problem)
        elif snippet_of(problem) not in known:
            failures.append(f"{problem} [more than the stated tolerance, and {snippet_of(problem)} is not listed for "
                            f"{machine} in code/prereq_steps/machine_dependent.py]")
    if failures:
        return failures
    note = machine_rule.machine_note()
    if left:
        quoted = " | ".join(f"{problem} (listed: {known[snippet_of(problem)]})" for problem in left)
        pytest.skip(f"{len(left)} snippet(s) of {lesson.name} print a line that differs here by more than the "
                    f"stated tolerance ({note}); every other snippet agreed. Not compared: {quoted}")
    warnings.warn(machine_rule.MachineTolerance(
        f"{lesson.name}: {len(exact_problems)} snippet(s) compared with the stated tolerance ({note})"))
    return []


@pytest.mark.parametrize("lesson", LESSONS, ids=IDS)
def test_snippets_reproduce(lesson):
    problems = common.check_blocks(lesson)
    if problems and not machine_rule.on_recorded_machine():
        problems = problems_on_another_machine(lesson, problems)
    assert problems == []


@pytest.mark.parametrize("lesson", LESSONS, ids=IDS)
def test_depth_audit(lesson):
    assert common.audit(lesson) == []


@pytest.mark.parametrize("lesson", LESSONS, ids=IDS)
def test_figures(lesson):
    assert common.check_figures(lesson) == []


@pytest.mark.parametrize("lesson", LESSONS, ids=IDS)
def test_notebook(lesson):
    assert common.check_notebook(lesson) == []


@pytest.mark.parametrize("lesson", LESSONS, ids=IDS)
def test_original_text_is_kept(lesson):
    """Every line the lesson had before the layer is still there, in order (skipped where git cannot say)."""
    if common.original_text(lesson) is None:
        pytest.skip("no earlier version of this file is known to git here")
    assert common.check_original_kept(lesson) == []


def test_marked_lessons_have_unique_numbers():
    numbers = [(p.parent, common.lesson_number(p)) for p in LESSONS]
    assert len(set(numbers)) == len(numbers)


# ----------------------------------------------------------------------------- the checker itself
GOOD = """# 900 A made-up lesson

<!-- steps-layer: 2026-12-08 -->

## One idea

Text.

### Step by step: one idea

<!-- run:900-01 -->
```python
print(2 + 3)
```
<!-- out:900-01 -->
```text
5
```

<!-- run:900-02 -->
```python
import os
print(sorted(os.listdir(".")))
```
<!-- out:900-02 -->
```text
['snippet.py']
```
"""


def _write(tmp_path, text, name="900_made_up.md"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_checker_accepts_matching_snippets_and_runs_them_in_an_empty_folder(tmp_path):
    assert common.check_blocks(_write(tmp_path, GOOD)) == []


def test_checker_reports_a_wrong_output(tmp_path):
    problems = common.check_blocks(_write(tmp_path, GOOD.replace("\n5\n", "\n6\n")))
    assert len(problems) == 1 and "900-01" in problems[0] and "'6'" in problems[0] and "'5'" in problems[0]


def test_checker_reports_a_missing_or_extra_output_line(tmp_path):
    missing = common.check_blocks(_write(tmp_path, GOOD.replace("\n5\n", "\n5\n7\n")))
    assert len(missing) == 1 and "900-01: output line 2 is missing: lesson shows '7'" in missing[0]
    extra = common.check_blocks(_write(tmp_path, GOOD.replace("print(2 + 3)", "print(5)\nprint(7)")))
    assert len(extra) == 1 and "900-01: output line 2 is extra: the run printed '7'" in extra[0]
    silent = common.check_blocks(_write(tmp_path, GOOD.replace("print(2 + 3)", "pass")))
    assert len(silent) == 1 and "900-01: output line 1 is missing" in silent[0]         # no output at all
    assert not any(DIFFERS in problem for problem in missing + extra + silent)          # never a matter of rounding


def test_checker_reports_a_snippet_that_raises(tmp_path):
    problems = common.check_blocks(_write(tmp_path, GOOD.replace("print(2 + 3)", "print(5)\n1 / 0")))
    assert any("exit code 1" in p and "ZeroDivisionError" in p for p in problems)


def test_checker_reports_malformed_duplicate_and_misnumbered_blocks(tmp_path):
    broken = GOOD.replace("<!-- out:900-01 -->", "<!-- out:900-1 -->")
    assert any("malformed" in p for p in common.check_blocks(_write(tmp_path, broken)))
    twice = GOOD.replace("900-02", "900-01")
    assert any("duplicate" in p for p in common.check_blocks(_write(tmp_path, twice)))
    other = GOOD.replace("900-02", "901-02")
    assert any("must start with the lesson number" in p for p in common.check_blocks(_write(tmp_path, other)))


def test_snippets_do_not_share_state(tmp_path):
    text = GOOD.replace("print(2 + 3)", "x = 5\nprint(x)").replace(
        "import os\nprint(sorted(os.listdir(\".\")))", "print('x' in dir())").replace("['snippet.py']", "False")
    assert common.check_blocks(_write(tmp_path, text)) == []


def test_audit_lists_what_a_thin_lesson_lacks(tmp_path):
    problems = common.audit(_write(tmp_path, GOOD))
    joined = "\n".join(problems)
    for needle in (common.SAY, common.THINK, common.HAND, common.PYTHON, common.MISTAKE, common.RESEARCH,
                   common.PICTURE, "runnable snippets", "## Thinking like a researcher", "## Sources",
                   "no picture", "no link to a notebook"):
        assert needle in joined, needle
    assert "section 'One idea'" not in joined          # it has its Step by step subsection


def test_audit_requires_a_step_by_step_subsection_per_content_section(tmp_path):
    text = GOOD.replace("### Step by step: one idea\n", "")
    assert any("section 'One idea' has no" in p for p in common.audit(_write(tmp_path, text)))
    opted_out = text.replace("Text.", "Text.\n\n" + common.NO_STEPS + " (a list of names only)")
    assert not any("section 'One idea' has no" in p for p in common.audit(_write(tmp_path, opted_out)))


def test_audit_ignores_headings_inside_code_fences(tmp_path):
    text = GOOD + "\n```text\n## not a heading\n```\n"
    assert [h for h, _ in common.sections(text)] == ["One idea"]


def test_marker_must_be_near_the_top(tmp_path):
    text = GOOD.replace(common.MARKER + "\n", "") + "\n" * 20 + common.MARKER + "\n"
    assert any("marker line" in p for p in common.audit(_write(tmp_path, text)))


def test_enhanced_lessons_finds_only_marked_files(tmp_path):
    marked = _write(tmp_path, GOOD)
    _write(tmp_path, GOOD.replace(common.MARKER, ""), name="901_plain.md")
    assert common.enhanced_lessons(tmp_path) == [marked]


def test_checker_module_has_its_own_name():
    """Two helper modules called `common` in one test run shadow each other; this one must not be one."""
    assert Path(common.__file__).name == "pq_checks.py"
    assert "common" not in sys.modules or Path(sys.modules["common"].__file__).parent != Path(__file__).parent


def test_lesson_number():
    number = common.lesson_number
    assert number(Path("prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md")) == "039"
    assert number(Path("prereq/research/neural_networks/04_gradient_audits_and_numerical_failures.md")) == "NN04"
    assert number(Path("prereq/research/machine_learning/lessons/ml02_linear_regression_with_qr.md")) == "ML02"
    assert number(Path("prereq/documents/02_adam/TUTORIAL.md")) == "DOC02"
    assert number(Path("prereq/harness/lessons/001_state_machines_tools_and_evidence.md")) == "H001"
    assert number(Path("900_made_up.md")) == "900"


def test_lesson_numbers_are_unique_across_the_whole_course():
    """Small numbers repeat between parts of the course; the identifiers must not."""
    files = [p for p in common.PREREQ.rglob("*.md")
             if (p.parent.parent.name == "lessons" and p.parent.parent.parent == common.PREREQ)
             or p.parent.name == "neural_networks" and p.name[:2].isdigit()
             or p.parent.name == "lessons" and p.parent.parent.name in ("machine_learning", "harness")
             or p.name == "TUTORIAL.md" and p.parent.parent.name == "documents"]
    assert len(files) >= 100
    numbers = [number for number in map(common.lesson_number, files)]
    assert len(set(numbers)) == len(numbers), sorted(n for n in set(numbers) if numbers.count(n) > 1)


def test_notebook_index_is_current_and_its_links_resolve():
    """notebooks/prereq_steps/README.md is generated; a lesson that lands without it is caught here."""
    import re

    import make_index

    assert make_index.INDEX.read_text(encoding="utf-8") == make_index.render(), \
        "run .venv/bin/python code/prereq_steps/make_index.py"
    text = make_index.INDEX.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#\s]+)\)", text)
    assert targets
    missing = [target for target in targets if not (make_index.INDEX.parent / target).exists()]
    assert missing == []


def test_notebook_index_strips_a_repeated_lesson_number_from_the_title():
    import make_index

    assert make_index.title_of("# 017 Trigonometry and radians\n") == "Trigonometry and radians"
    assert make_index.title_of("# Fractions and rational numbers\n") == "Fractions and rational numbers"
    assert make_index.title_of("no heading here\n") == "(no title)"


def test_lines_not_kept_finds_a_changed_a_dropped_and_a_reordered_line():
    original = "a\nb\nc\nd"
    assert common.lines_not_kept(original, "x\na\ny\nb\nc\nz\nd") == []          # only additions
    assert common.lines_not_kept(original, "a\nB\nc\nd") == ["b"]                    # one line reworded
    assert common.lines_not_kept(original, "a\nc\nd") == ["b"]                        # one line dropped
    assert common.lines_not_kept(original, "a\nc\nb\nd") == ["c"]                    # two lines swapped
    assert common.lines_not_kept("a\na\nb", "a\nb") == ["a"]                         # a repeated line counts twice


def test_original_text_of_a_file_git_does_not_know_is_none(tmp_path):
    lesson = _write(tmp_path, GOOD)
    assert common.original_text(lesson) is None
    assert common.check_original_kept(lesson) == []


# ---------------------------------------------------------------- another machine
SMALL = """# A made-up lesson

<!-- steps-layer: 2026-12-08 -->

<!-- run:999-01 -->
```python
print("residue 8.88e-16")
print("value 0.3186")
```
<!-- out:999-01 -->
```text
RECORDED
```
"""


def _small_lesson(tmp_path, recorded: str) -> Path:
    path = tmp_path / "999_made_up.md"
    path.write_text(SMALL.replace("RECORDED", recorded), encoding="utf-8")
    return path


def test_the_tolerant_comparison_accepts_rounding_and_refuses_a_wrong_number(tmp_path):
    """What `same=` changes in check_blocks, on any machine."""
    noise = _small_lesson(tmp_path, "residue 4.44e-15\nvalue 0.3187")        # what another processor might print
    exact = common.check_blocks(noise)
    assert len(exact) == 1 and "999-01: output line 1 differs" in exact[0]   # identical lines only, by default
    assert common.check_blocks(noise, same=within_tolerance) == []
    wrong = _small_lesson(tmp_path, "residue 8.88e-16\nvalue 0.3286")        # a different number, not rounding
    assert "output line 2 differs" in common.check_blocks(wrong, same=within_tolerance)[0]
    words = _small_lesson(tmp_path, "remainder 8.88e-16\nvalue 0.3186")      # a different word
    assert "output line 1 differs" in common.check_blocks(words, same=within_tolerance)[0]
    short = _small_lesson(tmp_path, "residue 8.88e-16")                       # an extra line is never tolerated
    assert "output line 2 is extra" in common.check_blocks(short, same=within_tolerance)[0]
    long = _small_lesson(tmp_path, "residue 4.44e-15\nvalue 0.3187\nmore")   # nor a missing one, after noise
    assert "output line 3 is missing" in common.check_blocks(long, same=within_tolerance)[0]


def test_on_another_machine_noise_passes_with_a_warning(tmp_path):
    noise = _small_lesson(tmp_path, "residue 4.44e-15\nvalue 0.3187")
    with pytest.warns(machine_rule.MachineTolerance):
        assert problems_on_another_machine(noise, common.check_blocks(noise), machine="made-up-cpu") == []


def test_on_another_machine_a_real_difference_fails_unless_the_snippet_is_listed_for_that_processor(tmp_path, monkeypatch):
    wrong = _small_lesson(tmp_path, "residue 8.88e-16\nvalue 0.3286")        # a different number, not rounding
    exact = common.check_blocks(wrong)
    # not listed anywhere: a failure that says where the list is
    left = problems_on_another_machine(wrong, exact, machine="made-up-cpu")
    assert len(left) == 1 and "0.3286" in left[0] and "is not listed for made-up-cpu" in left[0]
    assert "machine_dependent.py" in left[0]
    # listed for this processor: not compared, and the skip names the line and the reason
    monkeypatch.setitem(machine_dependent.KNOWN, "made-up-cpu", {"999-01": "a made-up reason"})
    with pytest.raises(pytest.skip.Exception) as skipped:
        problems_on_another_machine(wrong, exact, machine="made-up-cpu")
    assert "0.3286" in str(skipped.value) and "Not compared" in str(skipped.value)
    assert "a made-up reason" in str(skipped.value)
    # listed for one processor is not listed for another
    assert len(problems_on_another_machine(wrong, exact, machine="another-cpu")) == 1


def test_on_another_machine_a_crash_and_a_missing_or_extra_line_fail_even_for_a_listed_snippet(tmp_path, monkeypatch):
    monkeypatch.setitem(machine_dependent.KNOWN, "made-up-cpu", {"999-01": "a made-up reason"})
    noise = _small_lesson(tmp_path, "residue 4.44e-15\nvalue 0.3187")
    crash = ["999-01: exit code 1: ZeroDivisionError: division by zero"]
    assert problems_on_another_machine(noise, crash, machine="made-up-cpu") == crash
    extra = _small_lesson(tmp_path, "residue 8.88e-16")                        # the run prints one line more
    problems = common.check_blocks(extra)
    assert problems_on_another_machine(extra, problems, machine="made-up-cpu") == problems
    # noise first, then a missing line: the first exact problem is a line difference, the tolerant pass finds the rest
    long = _small_lesson(tmp_path, "residue 4.44e-15\nvalue 0.3187\nmore")
    exact = common.check_blocks(long)
    assert DIFFERS in exact[0]
    left = problems_on_another_machine(long, exact, machine="made-up-cpu")
    assert len(left) == 1 and "output line 3 is missing" in left[0]


def test_the_recorded_machine_has_no_list_and_every_listed_snippet_exists():
    """On the recording processor nothing may be left out, also after a library is upgraded there.
    A listed id that no lesson has (a renumbered snippet) would be a hole nobody sees."""
    assert machine_rule.RECORDED_ON["machine"] not in machine_dependent.KNOWN
    ids = {block.ident for lesson in LESSONS for block in common.blocks(lesson.read_text(encoding="utf-8"))}
    for machine, listed in machine_dependent.KNOWN.items():
        assert set(listed) <= ids, f"listed for {machine}, in no lesson: {sorted(set(listed) - ids)}"
        assert all(reason.strip() for reason in listed.values())


def test_paper_tutorials_have_ids_of_their_own():
    assert len(set(IDS)) == len(IDS)
    assert not any(ident.startswith("TUTORIAL") for ident in IDS)
