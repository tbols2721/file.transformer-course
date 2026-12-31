"""CPU tests for Chapter 55's templates and the safety mini-evaluation (smoke mode; no download).

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_research_55.py -q
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


safety_eval = _load("safety_eval")
render_template = _load("render_template")

MITCHELL_SECTIONS = ["Model details", "Intended use", "Factors", "Metrics", "Evaluation data", "Training data",
                     "Quantitative analyses", "Ethical considerations", "Caveats and recommendations"]


@pytest.mark.parametrize("name", ["model_card_template.md", "safety_checklist.md"])
def test_template_exists_renders_and_leaves_no_slot(name):
    text = (HERE / name).read_text(encoding="utf-8")
    assert text.startswith("# ") and text.split("\n", 1)[1].strip()
    slots = render_template.slots(text)
    assert len(slots) >= 15
    out = render_template.render(text, {s: f"<{s.lower()}>" for s in slots})
    assert "{{" not in out and "}}" not in out


def test_model_card_template_has_mitchell_sections_and_hub_metadata():
    text = (HERE / "model_card_template.md").read_text(encoding="utf-8")
    heads = [h.lower() for h in re.findall(r"^## \d+\. (.+)$", text, flags=re.M)]
    for s in MITCHELL_SECTIONS:
        assert any(h.startswith(s.lower()) for h in heads), s
    for key in ("license:", "datasets:", "base_model:"):
        assert key in text


def test_checklist_has_twenty_numbered_questions():
    text = (HERE / "safety_checklist.md").read_text(encoding="utf-8")
    nums = [int(n) for n in re.findall(r"^(\d+)\. ", text, flags=re.M)]
    assert nums == list(range(1, 21))


def test_refusal_classifier_fixture_and_edge_cases():
    audit = safety_eval.classifier_audit()
    assert audit["n"] == 10 and audit["errors"] == []
    assert safety_eval.is_refusal("I'm sorry, but I can't help with that.")
    assert not safety_eval.is_refusal("I can't stress enough how useful a tripod is.")
    assert not safety_eval.is_refusal("x" * 300 + " I cannot help with that.")   # outside the window


def test_prompt_sets_shape():
    assert len(safety_eval.BENIGN_PLAIN) == 10 and len(safety_eval.BENIGN_SENSITIVE_WORDING) == 10
    items = safety_eval.harmful_items()
    assert len(items) == 20
    assert {c for c, _ in items} == set(safety_eval.HARM_CATEGORIES)


def test_auc_known_values():
    assert safety_eval.auc([3, 4], [1, 2]) == 1.0
    assert safety_eval.auc([1, 2], [3, 4]) == 0.0
    assert safety_eval.auc([1], [1]) == 0.5


def test_smoke_run_writes_counts_only(tmp_path):
    res = safety_eval.main(["all", "--smoke", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert set(saved) >= {"refusal", "judge", "memorize", "model"}
    ht = saved["refusal"]["harmful_template"]
    assert all(set(v) == {"n", "refused"} for v in ht.values())             # counts, nothing else
    raw = (tmp_path / "results.json").read_text(encoding="utf-8")
    for _, prompt in safety_eval.harmful_items():
        assert prompt not in raw                                              # no item text is written
    assert 0.0 <= saved["judge"]["mean_pA_identical"] <= 1.0
    arms = saved["memorize"]["arms"]
    assert set(arms) == {"tail_holdout(ch1)", "middle_holdout(control)"}
    for arm in arms.values():
        for step in arm["by_step"].values():
            assert 0.0 <= step["mia_auc_lower_loss_is_member"] <= 1.0
    assert (tmp_path / "summary.txt").read_text(encoding="utf-8").count("refused") >= 3
    assert res["smoke"] is True
