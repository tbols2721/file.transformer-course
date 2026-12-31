"""CPU tests for Chapter 54's templates and tools.

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_research_54.py -q
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


render_template = _load("render_template")
claim_tools = _load("claim_tools")
ch54_numbers = _load("ch54_numbers")

TEMPLATES = ["critique_prompt.md", "rubric.md", "rubrics.md", "review_response_template.md",
             "talk_outline_template.md", "communication_plan.md"]


@pytest.mark.parametrize("name", TEMPLATES)
def test_template_exists_and_is_nonempty(name):
    text = (HERE / name).read_text(encoding="utf-8")
    assert text.startswith("# ")
    assert text.split("\n", 1)[1].strip()


@pytest.mark.parametrize("name", ["critique_prompt.md", "review_response_template.md", "talk_outline_template.md"])
def test_templates_render_with_no_slots_left(name):
    text = (HERE / name).read_text(encoding="utf-8")
    slots = render_template.slots(text)
    assert slots, "a fill-in template must have {{SLOTS}}"
    out = render_template.render(text, {s: f"<{s.lower()}>" for s in slots})
    assert "{{" not in out and "}}" not in out


def test_render_cli_reads_files_and_reports_missing(tmp_path):
    log = tmp_path / "log.md"
    log.write_text("2026-10-06 | question: does DDP scale? | prediction: 0.8", encoding="utf-8")
    r = subprocess.run([sys.executable, str(HERE / "render_template.py"), str(HERE / "critique_prompt.md"),
                        f"LOG_ENTRY={log}", "ABSTRACT=We measured 0.33."],
                       capture_output=True, text=True, check=True)
    assert "does DDP scale?" in r.stdout and "We measured 0.33." in r.stdout
    assert "RESULTS" in r.stderr and "RAW" in r.stderr


def test_critique_prompt_names_all_five_rubric_dimensions():
    text = (HERE / "critique_prompt.md").read_text(encoding="utf-8").lower()
    for dim in ["claim precision", "design validity", "evidence", "communication", "next step"]:
        assert dim in text
    assert "rubric.md" in text


def test_rubric_is_5_by_5():
    text = (HERE / "rubric.md").read_text(encoding="utf-8")
    sections = re.split(r"^## \d\. ", text, flags=re.M)[1:]
    assert len(sections) == 5
    for sec in sections:
        rows = re.findall(r"^\| ([1-5]) \|", sec, flags=re.M)
        assert rows == ["1", "2", "3", "4", "5"]


def test_rubrics_has_five_communication_rubrics_with_five_criteria():
    text = (HERE / "rubrics.md").read_text(encoding="utf-8")
    blocks = re.split(r"^## [A-E]\. ", text, flags=re.M)[1:]
    assert len(blocks) == 5
    for b in blocks:
        b = b.split("\n---")[0]          # the score log after the last rubric is not a rubric
        table = [l for l in b.splitlines() if l.startswith("| ") and not l.startswith("| Criterion")]
        assert len(table) == 5


def test_lint_flags_intensifiers_and_counts_numbers():
    bad = claim_tools.lint("DDP clearly scales significantly better on GPUs.")
    assert set(bad.forbidden) == {"clearly", "significantly"}
    good = claim_tools.lint("On 4×L40S we observe 0.33 weak-scaling efficiency at 4 GPUs (8×128 tokens per GPU).")
    assert good.forbidden == [] and good.numbers >= 3 and "we observe" in good.hedges
    tested = claim_tools.lint("The gap is significant (bootstrap 95% confidence interval excludes 0).")
    assert tested.forbidden == []


def test_sentence_splitter_keeps_abbreviations():
    s = claim_tools.split_sentences("We use e.g. ResNet. It works on seq. length 1K. Done.")
    assert len(s) == 3


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext not installed")
def test_library_abstracts_extract():
    for label, rel, first, last in claim_tools.LIBRARY:
        pdf = ROOT / rel
        if not pdf.exists():
            pytest.skip(f"{rel} missing")
        text = claim_tools.extract_abstract(pdf, first, last)
        assert 80 < len(text.split()) < 300, label


@pytest.mark.skipif(not (ROOT / "runs/multigpu/session.log").exists(), reason="no multigpu log")
def test_ddp_numbers_from_log():
    t = ch54_numbers.ddp_tables(ch54_numbers.parse_ddp((ROOT / "runs/multigpu/session.log").read_text()))
    assert set(t) == {1, 2, 4}
    assert t[1]["cum_tok_s"] == 29913 and t[4]["cum_tok_s"] == 39556
    assert abs(t[2]["cum_efficiency"] - 0.847) < 1e-3 and abs(t[4]["cum_efficiency"] - 0.331) < 1e-3
    assert abs(t[4]["ms_per_step_25_100"] - 96.0) < 0.1


@pytest.mark.skipif(not (ROOT / "runs/h100/session.log").exists(), reason="no h100 log")
def test_h100_numbers_from_log():
    h = ch54_numbers.parse_h100((ROOT / "runs/h100/session.log").read_text())
    assert h["wmt_s_per_step"] == 0.143 and h["bf16_tflops_8192"] == 742.5
    assert h["gpt10m_rows"][-1] == (200, 0.034, 3.853)


def test_render_cli_prints_only_the_pasteable_part(tmp_path):
    r = subprocess.run([sys.executable, str(HERE / "render_template.py"), str(HERE / "critique_prompt.md"),
                        "LOG_ENTRY=l", "ABSTRACT=a", "RESULTS=r", "RAW=w"],
                       capture_output=True, text=True, check=True)
    assert r.stdout.startswith("You are a senior research scientist")
    assert "How to use" not in r.stdout and "=====" not in r.stdout
    assert r.stderr == ""
    whole = subprocess.run([sys.executable, str(HERE / "render_template.py"), "--whole",
                            str(HERE / "critique_prompt.md"), "LOG_ENTRY=l"],
                           capture_output=True, text=True, check=True)
    assert whole.stdout.startswith("# Critique prompt") and whole.stdout.count("=====") >= 2
