"""Tests for PhD research 3: review_form.py, its templates and the chapter's structure.

CPU only, no network, under a second:
  OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd/test_phd_3.py -q -p no:cacheprovider
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("review_form", HERE / "review_form.py")
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)

REF = ROOT / "runs" / "research" / "reference" / "phd" / "part3"
CHAPTER = ROOT / "tutorial" / "00_phd_research_3_phd_research_in_ai.md"
TEMPLATES = HERE / "templates"


def complete_review() -> dict:
    """A minimal review that satisfies every check, written independently of the reference."""
    words = " ".join(["word"] * 70)
    return {
        "paper": {
            "title": "A Test Paper", "authors": "A. Author", "arxiv": "0000.00000",
            "venue_of_record": "Test 2020", "explainer": "paper/explainers/test.md",
            "pdf": "paper/test.pdf", "reviewed_as": "practice", "what_i_read": "all of it",
            "what_i_did_not_check": "the code",
        },
        "summary": words,
        "contribution_type": "General",
        "strengths": [{"point": "clear", "locator": "§1"}, {"point": "broad", "locator": "Table 1"}],
        "weaknesses": [
            {"point": "no baseline", "locator": "§4.2", "severity": "major", "resolvable_by": "add one"},
            {"point": "one seed", "locator": "Figure 3", "severity": "minor", "resolvable_by": "more seeds"},
        ],
        "quality": 3, "clarity": 3, "significance": 2, "originality": 2,
        "questions": [{"question": "which seed?", "would_change_my_score_if": "several seeds agree"}],
        "limitations": {"adequately_addressed": "yes", "comment": "fine"},
        "ethics": {"flag_for_ethics_review": "no", "comment": ""},
        "overall": 4, "confidence": 3,
        "justification": words,
        "claims": [
            {"claim": "x beats y", "locator": "Table 2", "evidence": "one row", "verdict": "partly supported"},
            {"claim": "z is fast", "locator": "Figure 1", "evidence": "timings", "verdict": "supported"},
        ],
        "checklist": {k: {"answer": "yes", "locator_or_reason": "§2"} for k in rf.CHECKLIST_ITEMS},
        "rubric": {d: {"score": 3, "quote": "we observe a small gain here"} for d in rf.RUBRIC_DIMS},
        "conduct": {"conflict_of_interest": "none", "llm_use": "none", "confidentiality": "public paper"},
    }


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_skeleton_fails_check_and_names_fields(tmp_path):
    p = tmp_path / "r.yaml"
    assert rf.main(["init", str(p)]) == 0
    problems = rf.check(rf.load(p))
    assert any(s.startswith("summary") for s in problems)
    assert any("overall" in s for s in problems)
    assert any("rubric.claim_precision.quote" in s for s in problems)
    assert rf.main([str(p), "--check", "--out", str(tmp_path / "r.md")]) == 1


def test_missing_review_fails_cleanly(tmp_path, capsys):
    assert rf.main([str(tmp_path / "nope.yaml"), "--check"]) == 1
    assert "does not exist" in capsys.readouterr().out


def test_init_refuses_overwrite(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("x: 1\n")
    assert rf.main(["init", str(p)]) == 2
    assert p.read_text() == "x: 1\n"


def test_complete_review_passes_and_render_is_tracked(tmp_path, capsys):
    p = write_yaml(tmp_path / "r.yaml", complete_review())
    out = tmp_path / "r.md"
    assert rf.check(rf.load(p)) == []
    assert rf.main([str(p), "--check", "--out", str(out)]) == 1  # not rendered yet
    assert rf.main([str(p), "--out", str(out)]) == 0
    text = out.read_text()
    for heading in ("## Summary", "## Strengths and weaknesses", "## Ratings", "## Questions for the authors",
                    "## Limitations", "## Ethics", "## Justification of the overall score",
                    "## Claims and evidence", "## Paper-checklist items", "## The paper scored against the critique rubric"):
        assert heading in text
    assert "Borderline accept" in text and "INCOMPLETE" not in text
    assert rf.main([str(p), "--check", "--out", str(out)]) == 0
    # editing the input makes the render stale
    data = complete_review()
    data["overall"] = 5
    write_yaml(p, data)
    assert rf.main([str(p), "--check", "--out", str(out)]) == 1
    assert "rendered from a different version" in capsys.readouterr().out


def test_json_input_is_accepted(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(complete_review()))
    assert rf.check(rf.load(p)) == []


@pytest.mark.parametrize("mutate, expected", [
    (lambda d: d.__setitem__("overall", 7), "overall: 7 is not one of"),
    (lambda d: d.__setitem__("contribution_type", "Survey"), "contribution_type: 'Survey'"),
    (lambda d: d.__setitem__("quality", "good"), "quality: 'good' is not one of"),
    (lambda d: d["rubric"]["evidence"].__setitem__("quote", ""), "rubric.evidence.quote"),
    (lambda d: d["weaknesses"][0].__setitem__("locator", "somewhere"), "weaknesses[1].locator"),
    (lambda d: d["weaknesses"][1].__setitem__("severity", "fatal"), "weaknesses[2].severity"),
    (lambda d: d["questions"][0].__setitem__("would_change_my_score_if", "TODO"), "questions[1].would_change_my_score_if"),
    (lambda d: d.__setitem__("summary", "too short"), "summary: 2 words"),
    (lambda d: d["claims"][0].__setitem__("verdict", "true"), "claims[1].verdict"),
    (lambda d: d["checklist"]["compute_resources"].__setitem__("answer", "maybe"), "checklist.compute_resources.answer"),
    (lambda d: d["limitations"].__setitem__("adequately_addressed", "sort of"), "limitations.adequately_addressed"),
])
def test_each_defect_is_reported(mutate, expected):
    data = complete_review()
    mutate(data)
    problems = rf.check(data)
    assert any(expected in s for s in problems), problems


def test_reject_needs_a_major_weakness():
    data = complete_review()
    data["overall"] = 2
    for w in data["weaknesses"]:
        w["severity"] = "minor"
    assert any("major" in s for s in rf.check(data))


def test_refuses_to_write_under_reference(tmp_path):
    p = write_yaml(tmp_path / "r.yaml", complete_review())
    target = ROOT / "runs" / "research" / "reference" / "phd" / "part3" / "should_not_exist.md"
    with pytest.raises(SystemExit):
        rf.main([str(p), "--out", str(target)])
    assert not target.exists()
    with pytest.raises(SystemExit):
        rf.main(["init", str(ROOT / "runs" / "research" / "reference" / "x.yaml")])


def test_default_paths_are_reader_paths():
    assert rf.DEFAULT_OUT == ROOT / "work" / "phd" / "review.md"
    assert not rf.under_reference(rf.DEFAULT_OUT)
    assert rf.under_reference(REF / "review.md")


def test_copy_detection():
    ref = {"summary": "this is a long reference summary sentence that a reader might be tempted to copy verbatim today"}
    mine = copy.deepcopy(complete_review())
    mine["summary"] = " ".join(ref["summary"].split())
    assert rf.copied_from_reference(mine, ref) == ["summary"]
    assert rf.copied_from_reference(complete_review(), ref) == []


def test_copy_detection_uses_five_word_phrase_overlap():
    ref = rf.load(REF / "review.yaml")
    passage = " ".join(ref["summary"].split())
    words = passage.split()
    assert len(words) >= 40
    # a lightly edited paste (two words swapped, one appended) moved into a different field
    edited = words[:]
    edited[10], edited[25] = "notably", "indeed"
    mine = copy.deepcopy(complete_review())
    mine["justification"] = " ".join(edited + ["overall."])
    assert rf.copied_from_reference(mine, ref) == ["justification"]
    # an independent text sharing only a few phrases with the reference is not flagged
    mine["justification"] = " ".join(words[:6]) + " " + " ".join(f"fresh{i}" for i in range(60))
    assert rf.copied_from_reference(mine, ref) == []
    # quotations from the paper may repeat the reference word for word
    quote = " ".join(words[:20])
    mine = copy.deepcopy(complete_review())
    mine["rubric"]["claim_precision"]["quote"] = quote
    assert rf.copied_from_reference(mine, ref) == []
    # the author's own review, checked against itself, is flagged field by field
    assert "summary" in rf.copied_from_reference(ref, ref)


def test_recall_and_wilson():
    data = {"objections": [
        {"anticipated": {"a": "yes", "b": "yes"}},
        {"anticipated": {"a": "partial", "b": "no"}},
        {"anticipated": {"a": "no", "b": "no"}},
        {"anticipated": {"a": "yes", "b": "yes"}},
    ]}
    r = rf.recall(data)
    assert r["coders"]["a"]["credit"] == 2.5 and r["coders"]["b"]["credit"] == 2.0
    assert r["coder_range"] == (0.5, 0.625)
    lo, hi = rf.wilson(2, 4)
    assert lo == pytest.approx(0.150, abs=1e-3) and hi == pytest.approx(0.850, abs=1e-3)
    with pytest.raises(ValueError):
        rf.recall({"objections": [{"anticipated": {"a": "maybe"}}]})


def test_reference_review_is_complete_and_current():
    review = REF / "review.yaml"
    if not review.exists():
        pytest.skip("author reference not present")
    assert rf.check(rf.load(review)) == []
    assert rf.render_is_current(REF / "review.md", rf.digest(review))
    r = rf.recall(rf.load(REF / "objections.yaml"))
    assert r["n"] == 5 and r["coder_range"] == (0.6, 0.7)


def test_templates_exist_and_carry_their_contracts():
    review = (TEMPLATES / "paper_review.md").read_text()
    for field in ("Summary", "Strengths and weaknesses", "Quality", "Clarity", "Significance", "Originality",
                  "Questions", "Limitations", "Overall", "Confidence", "work/phd/"):
        assert field in review
    rebuttal = (TEMPLATES / "rebuttal.md").read_text()
    assert "work/phd/" in rebuttal and "review_response_template.md" in rebuttal
    cal = (TEMPLATES / "conference_calendar.md").read_text()
    assert re.search(r"verify each year", cal, re.IGNORECASE)
    for venue in ("NeurIPS", "ICML", "ICLR", "ACL", "CVPR", "TMLR"):
        assert venue in cal
    for month in ("January", "February", "March", "April", "May", "June", "July", "August",
                  "September", "October", "November", "December"):
        assert month in cal
    assert len(re.findall(r"https://", cal)) >= 8


def test_chapter_structure():
    if not CHAPTER.exists():
        pytest.skip("chapter not written yet")
    text = CHAPTER.read_text()
    for block in ("### 🧠 Think:", "### 🔬 Do:", "### 🛠 Build:", "### 🗣 Speak:", "### 📓 Act:"):
        assert text.count(block) == 1, block
    order = [text.index(b) for b in ("### 🧠 Think:", "### 🔬 Do:", "### 🛠 Build:", "### 🗣 Speak:",
                                     "### 📓 Act:", "## ✅ Check yourself")]
    assert order == sorted(order)
    for line in ("**Level:**", "**Goal:**", "**Code:**", "**Time:**"):
        assert line in text.split("---")[0]
    # Count the questions in the Check-yourself section only: a later section
    # (## Sources) has its own numbered list.
    check = re.split(r"^## ", text.split("## ✅ Check yourself")[1], flags=re.MULTILINE)[0]
    assert len(re.findall(r"^\d+\. ", check, re.MULTILINE)) == 8
    assert "## Sources" in text and "**Primary sources**" in text.split("## Sources")[1]
    assert text.rstrip().endswith(
        "Next: [PhD research 4: A self-directed PhD →](00_phd_research_4_a_self_directed_phd.md)")
    assert text.count("> **Mental model**") >= 10
    for stale in ("the owner", "the brief", "this assignment", "executor", "workspace"):
        assert stale not in text.lower(), stale
    assert "53_path_to_a_research_lab.md#532" in text
    assert "critique_prompt.md" in text and "rubric.md" in text


def test_recall_refuses_a_byte_copy_of_the_reference_coding(tmp_path, capsys):
    mine = tmp_path / "objections.yaml"
    mine.write_bytes((REF / "objections.yaml").read_bytes())
    assert rf.main(["recall", str(mine)]) == 1
    assert "identical to the author's coding" in capsys.readouterr().out
    assert rf.main(["recall", str(REF / "objections.yaml")]) == 0


def test_wilson_rows_quoted_for_the_practice_gate():
    # the intervals §P3.7 uses to show that one or two papers cannot separate the 0.4 and 0.6 cutoffs
    for (k, n), (lo, hi) in {(2, 5): (0.118, 0.769), (3, 5): (0.231, 0.882), (6, 10): (0.313, 0.832),
                             (15, 25): (0.407, 0.766), (30, 50): (0.462, 0.724)}.items():
        got = rf.wilson(k, n)
        assert got[0] == pytest.approx(lo, abs=5e-4) and got[1] == pytest.approx(hi, abs=5e-4), (k, n)
    for k in range(1, 5):  # every count from one to four of five leaves both cutoffs inside the interval
        lo, hi = rf.wilson(k, 5)
        assert lo <= 0.4 and hi >= 0.6


def test_calibration_width_reference_is_current_and_pasted():
    import subprocess
    import sys
    script = REF / "calibration_width" / "calibration_width.py"
    saved = REF / "calibration_width" / "output.txt"
    if not script.exists():
        pytest.skip("author reference not present")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True).stdout
    assert out == saved.read_text()
    if CHAPTER.exists():
        assert out.strip() in CHAPTER.read_text()


def test_recall_threshold_is_framed_as_a_practice_gate():
    if not CHAPTER.exists():
        pytest.skip("chapter not written yet")
    text = CHAPTER.read_text()
    assert "calibrated enough" not in text
    for phrase in ("exploratory practice threshold", "external criterion", "second coder",
                   "calibration_log.csv", "Practice gate (set before choosing the paper"):
        assert phrase in text, phrase
