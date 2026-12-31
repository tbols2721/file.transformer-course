"""Tests for the Part 4 self-directed PhD planner (CPU, fast, no network)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_spec = importlib.util.spec_from_file_location("self_phd_plan", HERE / "self_phd_plan.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

REF = ROOT / "runs/research/reference/phd/part4"


def ref_cfg() -> dict:
    return sp.load_config(REF / "self_phd.yaml")


@pytest.fixture
def reader_root(tmp_path: Path) -> Path:
    """A fresh 'clone': the reference files exist, the reader directory does not."""
    (tmp_path / "runs/research/reference/phd/part4").mkdir(parents=True)
    for name in ("self_phd.yaml", "thesis_statement.md"):
        shutil.copy(REF / name, tmp_path / "runs/research/reference/phd/part4" / name)
    return tmp_path


def fill_reader_g0(root: Path) -> None:
    """Simulate a reader completing G0 in their own words."""
    d = root / "work/phd"
    d.mkdir(parents=True, exist_ok=True)
    text = (REF / "self_phd.yaml").read_text().replace("Worked example (the reader of this program)", "A. Reader")
    # Adapt the simulated reader copy; keep the archived reference unchanged.
    text = text.replace("/".join(("runs", "research", "phd")), "work/phd")
    (d / "self_phd.yaml").write_text(text)
    own = " ".join(f"My own sentence number {i} about why small measurements mislead decisions on my Spark "
                   f"and how seed {i} and protocol {i} matter." for i in range(12))
    (d / "thesis_statement.md").write_text("# Thesis statement\n\n" + own + "\n")
    (d / "standards.md").write_text("# Standards I hold\n\n" + "I predict before results and keep raw evidence. " * 30)
    (d / "log.md").write_text("Date: 2026-11-01\nQuestion: will I meet G5 on time?\nPrediction: 0.4\n")


# --- arithmetic -----------------------------------------------------------------------------------
def test_add_months_clamps_and_wraps():
    assert sp.add_months(dt.date(2026, 11, 1), 18) == dt.date(2028, 5, 1)
    assert sp.add_months(dt.date(2027, 1, 31), 1) == dt.date(2027, 2, 28)
    assert sp.add_months(dt.date(2028, 1, 31), 1) == dt.date(2028, 2, 29)
    assert sp.add_months(dt.date(2026, 12, 15), 30) == dt.date(2029, 6, 15)


def test_compute_budget_arithmetic():
    cfg = {"compute": {"overhead": 1.5, "machines": {"spark": {"tok_per_s": 63500, "usd_per_hour": 0},
                                                       "h100": {"tok_per_s": 86000, "usd_per_hour": 5.15}}},
           "projects": [{"id": "P1", "jobs": [
               {"name": "a", "machine": "spark", "runs": 60, "tokens_per_run": 50_000_000},
               {"name": "b", "machine": "h100", "runs": 6, "minutes_per_run": 30}]}]}
    b = sp.compute_budget(cfg)
    assert b["spark_hours"] == pytest.approx(60 * 50e6 / 63500 / 3600 * 1.5)
    assert b["cloud_hours"] == pytest.approx(6 * 0.5 * 1.5)
    assert b["cloud_usd"] == pytest.approx(6 * 0.5 * 1.5 * 5.15)


def test_count_entries_lists_and_tables():
    text = "# log\n- a\n- b\n1. c\n\n| t | p | a |\n|---|---|---|\n| x | 1 | 2 |\n| y | 3 | 4 |\n"
    assert sp.count_entries(text) == 5


# --- validation -----------------------------------------------------------------------------------
def test_template_is_invalid_until_filled():
    errs = sp.validate(sp.load_config(HERE / "templates/self_phd.yaml"))
    joined = "\n".join(errs)
    assert "person.name is not filled" in joined
    assert "kill_rule: still a placeholder" in joined
    assert "options[0].when: still a placeholder" in joined


def test_reference_config_is_valid_and_has_one_decision_at_18():
    cfg = ref_cfg()
    assert sp.validate(cfg) == []
    dec = [g for g in cfg["gates"] if g.get("kind") == "decision"]
    assert len(dec) == 1 and dec[0]["month"] == 18
    assert cfg["gates"][-1]["month"] == cfg["duration_months"]


def test_budget_over_ceiling_is_invalid():
    cfg = ref_cfg()
    cfg["compute"]["cloud_usd_ceiling"] = 10
    assert any("exceeds the ceiling" in e for e in sp.validate(cfg))


def test_gates_out_of_order_are_invalid():
    cfg = ref_cfg()
    cfg["gates"][1]["month"], cfg["gates"][2]["month"] = 6, 3
    assert any("month order" in e for e in sp.validate(cfg))


# --- plan rendering and the reference guard --------------------------------------------------------
def test_reference_plan_is_reproducible():
    cfg = ref_cfg()
    text = sp.render_plan(cfg, "runs/research/reference/phd/part4/self_phd.yaml", sp.sha256_text(REF / "self_phd.yaml"))
    assert text == (REF / "self_phd_plan.md").read_text(), "regenerate the reference plan with --out -"
    assert "| G5 Month-18 decision **(decision point)** |" in text and "2028-05-01" in text


def test_out_under_reference_is_refused(reader_root):
    fill_reader_g0(reader_root)
    with pytest.raises(SystemExit) as exc:
        sp.main(["--root", str(reader_root), "--out", "runs/research/reference/phd/part4/mine.md"])
    assert exc.value.code == 2
    assert not (reader_root / "runs/research/reference/phd/part4/mine.md").exists()


# --- the done-when: fails on a fresh clone, passes after the reader's work --------------------------
def test_done_when_fails_on_fresh_clone(reader_root, capsys):
    with pytest.raises(SystemExit):  # no reader config at all
        sp.main(["--root", str(reader_root), "--check", "--gate", "G0"])


def test_done_when_passes_after_reader_work(reader_root, capsys):
    fill_reader_g0(reader_root)
    args = ["--root", str(reader_root), "--check", "--gate", "G0", "--as-of", "2026-11-01"]
    assert sp.main(args) == 1  # plan not generated yet
    assert "plan: MISSING" in capsys.readouterr().out
    assert sp.main(["--root", str(reader_root)]) == 0  # write the dated plan
    capsys.readouterr()
    assert sp.main(args) == 0
    out = capsys.readouterr().out
    assert "G0 Matriculation  due 2026-11-01  MET" in out and "plan: current" in out


def test_editing_config_makes_plan_stale(reader_root, capsys):
    fill_reader_g0(reader_root)
    sp.main(["--root", str(reader_root)])
    cfgp = reader_root / "work/phd/self_phd.yaml"
    cfgp.write_text(cfgp.read_text().replace("hours_per_week: 20", "hours_per_week: 15"))
    capsys.readouterr()
    assert sp.main(["--root", str(reader_root), "--check", "--gate", "G0", "--as-of", "2026-11-01"]) == 1
    assert "STALE" in capsys.readouterr().out


def test_copied_thesis_statement_is_rejected(reader_root):
    fill_reader_g0(reader_root)
    shutil.copy(REF / "thesis_statement.md", reader_root / "work/phd/thesis_statement.md")
    ok, why = sp.evidence_status({"path": "work/phd/thesis_statement.md",
                                  "differs_from": "runs/research/reference/phd/part4/thesis_statement.md"},
                                 reader_root)
    assert not ok and "copy" in why


def test_unfilled_template_marker_is_rejected(reader_root):
    p = reader_root / "work/phd/standards.md"
    p.parent.mkdir(parents=True)
    p.write_text("Owner: {{NAME}} · adopted: {{DATE}}\n" + "commitment " * 300)
    ok, why = sp.evidence_status({"path": "work/phd/standards.md", "min_words": 200}, reader_root)
    assert not ok and "{{NAME}}" in why


def test_overdue_gate_fails_full_check(reader_root, capsys):
    fill_reader_g0(reader_root)
    sp.main(["--root", str(reader_root)])
    capsys.readouterr()
    code = sp.main(["--root", str(reader_root), "--check", "--as-of", "2027-03-01"])  # G1 due 2027-02-01
    out = capsys.readouterr().out
    assert code == 1 and "G1 Reading checkpoint  due 2027-02-01  NOT MET, OVERDUE" in out
    assert "overdue 1" in out


def test_init_never_overwrites(reader_root, capsys):
    assert sp.main(["--root", str(reader_root), "--init"]) == 0
    p = reader_root / "work/phd/self_phd.yaml"
    p.write_text("mine")
    sp.main(["--root", str(reader_root), "--init"])
    assert p.read_text() == "mine"


# --- the Do experiment --------------------------------------------------------------------------------
def test_simulation_is_deterministic_and_policies_order():
    cfg = ref_cfg()
    a = sp.simulate(cfg, 4000, [1.0], [0.4], 0.2, 1.25, 0)
    b = sp.simulate(cfg, 4000, [1.0], [0.4], 0.2, 1.25, 0)
    assert a == b
    p = {r["policy"]: r for r in a}
    assert p["buffer"]["p_decision"] > p["plan"]["p_decision"]
    assert p["plan"]["scope"] == 1.0 and p["buffer"]["scope"] == pytest.approx(1 / 1.2)
    assert p["plan"]["se_decision"] == pytest.approx((p["plan"]["p_decision"] * (1 - p["plan"]["p_decision"]) / 4000) ** 0.5)


def test_calibrated_policy_is_invariant_to_median_overrun():
    cfg = ref_cfg()
    lo = {r["policy"]: r for r in sp.simulate(cfg, 4000, [1.0], [0.4], 0.2, 1.25, 0)}
    hi = {r["policy"]: r for r in sp.simulate(cfg, 4000, [1.5], [0.4], 0.2, 1.25, 0)}
    assert hi["calib"]["p_decision"] == pytest.approx(lo["calib"]["p_decision"])
    assert hi["plan"]["p_decision"] < lo["plan"]["p_decision"]


def test_median_one_is_not_mean_one():
    """The chapter's terminology: median 1 is not mean-unbiased (mean = m*exp(sigma^2/2)), and with
    median-one factors the unbuffered plan meets G5 less than half the time; with mean-one factors
    (m = exp(-sigma^2/2)) it meets it more than half the time."""
    import math
    cfg = ref_cfg()
    s = 0.4
    med1 = {r["policy"]: r for r in sp.simulate(cfg, 20000, [1.0], [s], 0.2, 1.25, 0)}
    mean1 = {r["policy"]: r for r in sp.simulate(cfg, 20000, [math.exp(-s * s / 2)], [s], 0.2, 1.25, 0)}
    assert med1["plan"]["mean_F"] == pytest.approx(math.exp(s * s / 2), abs=0.005)
    assert mean1["plan"]["mean_F"] == pytest.approx(1.0, abs=0.005)
    assert med1["plan"]["p_decision"] < 0.5 < mean1["plan"]["p_decision"]
    assert mean1["calib"]["p_decision"] == pytest.approx(med1["calib"]["p_decision"])


def test_calibrate_reads_planned_actual_pairs(tmp_path):
    f = tmp_path / "est.md"
    f.write_text("| task | planned_h | actual_h |\n|---|---|---|\n| ch47 | 4 | 6 |\n| ch58 | 10 | 10 |\n| ch64 | 2 | 4 |\n")
    n, med, sd = sp.calibrate(f)
    assert n == 3
    assert med == pytest.approx((1.5 * 1.0 * 2.0) ** (1 / 3))
    assert sd > 0
