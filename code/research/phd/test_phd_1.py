"""CPU-only, network-free checks for the PhD course primer and Part 1 (milestones.py, templates, chapters)."""
from __future__ import annotations

import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # code/research, for render_template

import milestones as ms  # noqa: E402
from render_template import render, slots  # noqa: E402

ROOT = HERE.parents[2]
SCRIPT = HERE / "milestones.py"
PRIMER = ROOT / "tutorial/00_primer_phd_research.md"
PART1 = ROOT / "tutorial/00_phd_research_1_what_a_phd_is.md"
BLOCKS = ("### 🧠 Think: the question behind this chapter", "### 🔬 Do: an experiment, end to end",
          "### 🛠 Build: the artefact", "### 🗣 Speak: explain it out loud", "### 📓 Act: the researcher's log")


# ---------------------------------------------------------------- dates

@pytest.mark.parametrize("day, months, expected", [
    ("2027-01-31", 1, "2027-02-28"),
    ("2028-01-31", 1, "2028-02-29"),   # leap year
    ("2027-09-01", -9, "2026-12-01"),  # application year runs backwards
    ("2027-09-30", 12, "2028-09-30"),
    ("2027-03-31", -1, "2027-02-28"),
    ("2027-12-15", 1, "2028-01-15"),
])
def test_add_months(day, months, expected):
    assert ms.add_months(dt.date.fromisoformat(day), months).isoformat() == expected


def test_add_months_roundtrip_on_safe_days():
    d = dt.date(2027, 9, 1)
    for k in range(-24, 97):
        assert ms.add_months(ms.add_months(d, k), -k) == d


# ---------------------------------------------------------------- styles and plans

def test_every_style_is_sourced_and_ordered():
    assert {"us-cs", "uk-dphil", "eu-ch"} <= set(ms.STYLES)
    for style in ms.STYLES.values():
        assert style.review_source.startswith("http")
        dues = [m.due for m in style.milestones]
        assert dues == sorted(dues), style.key
        assert any(m.due < 0 for m in style.milestones), "application year present"
        assert max(dues) <= style.normative_months + 1
        for m in style.milestones:
            assert m.source.startswith("http") or m.source == "(my estimate)", (style.key, m.key)
            assert m.start <= m.due and m.produces and m.gate
            assert 0.0 <= m.slip <= 1.0 and m.slip_mean >= 0.0
        assert sum(m.source.startswith("http") for m in style.milestones) >= 3, style.key


@pytest.mark.parametrize("key", sorted(ms.STYLES))
@pytest.mark.parametrize("part_time", [False, True])
def test_plan_is_dated_monotone_and_fingerprinted(key, part_time):
    style = ms.STYLES[key]
    start = dt.date(2027, 9, 1)
    text = ms.render_plan(style, start, part_time)
    head = ms.HEAD.search(text)
    assert head and head.group(2) == key and head.group(4) == str(int(part_time))
    rows = ms.timeline_rows(style, start, part_time)
    dues = [dt.date.fromisoformat(r[3]) for r in rows]
    assert dues == sorted(dues)
    assert dues[0] < start < dues[-1]
    assert ms.fingerprint(ms.timeline_block(style, start, part_time)) == head.group(5)
    assert text.count(ms.BLANK) >= 20


def test_part_time_doubles_post_start_only():
    style = ms.STYLES["uk-dphil"]
    full = ms.timeline_rows(style, dt.date(2027, 10, 1), False)
    part = ms.timeline_rows(style, dt.date(2027, 10, 1), True)
    for f, p in zip(full, part):
        if int(f[4]) <= 0:
            assert f[3] == p[3]
        else:
            assert int(p[4]) == 2 * int(f[4])


def _fill(text: str) -> str:
    """A simulated reader: fill every blank with a plausible, consistent answer."""
    answers = iter([
        "self-directed", "2027-04-01", "an offer of RA funding from a group whose work I already reproduce",
        "Example University CS", "https://example.edu/cs/phd-handbook", "24", "60", "A. Advisor",
        "Example Institute DPhil", "https://example.ac.uk/dphil-regs", "9", "48", "B. Supervisor",
        "fellowship", "a named fellowship https://example.org/fellowship due 2026-10-15",
        "40000", "stipend page", "120000", "BLS median", "6", "simulate p50", "480000", "(120000-40000)*6",
        "no", "yes: why depth helps small models", "partner, savings, a reading group",
        "70 months; yes inside", "email two current students by 2026-11-01",
    ])
    return re.sub(re.escape(ms.BLANK), lambda _: next(answers), text)


def test_check_plan_fails_fresh_and_passes_after_reader(tmp_path):
    out = tmp_path / "plan.md"
    assert ms.check_plan(out)  # missing file
    ms.main(["plan", "--start", "2027-09-01", "--style", "us-cs", "--out", str(out)])
    fresh = ms.check_plan(out)
    assert any("blank" in f for f in fresh)
    out.write_text(_fill(out.read_text()))
    assert ms.check_plan(out) == []


def test_check_plan_catches_hand_edited_dates_and_bad_arithmetic(tmp_path):
    out = tmp_path / "plan.md"
    ms.main(["plan", "--start", "2027-09-01", "--style", "us-cs", "--out", str(out)])
    good = _fill(out.read_text())
    row = next(r for r in ms.timeline_rows(ms.STYLES["us-cs"], dt.date(2027, 9, 1), False) if int(r[4]) > 0)
    out.write_text(good.replace(row[3], "2099-01-01", 1))
    assert any("timeline" in f for f in ms.check_plan(out))
    out.write_text(good.replace("| 480000 |", "| 400000 |"))
    assert any("opportunity cost" in f for f in ms.check_plan(out))
    out.write_text(good.replace("https://example.ac.uk/dphil-regs", "see notes"))
    assert any("URL" in f for f in ms.check_plan(out))


def test_check_plan_rejects_copy_of_reference(tmp_path):
    out = tmp_path / "plan.md"
    ms.main(["plan", "--start", "2027-09-01", "--style", "us-cs", "--out", str(out)])
    out.write_text(_fill(out.read_text()))
    ref = tmp_path / "reference.md"
    ref.write_text(out.read_text())
    assert any("reference" in f for f in ms.check_plan(out, ref))


def test_plan_refuses_reference_dir_and_overwrite(tmp_path):
    with pytest.raises(SystemExit, match="runs/"):
        ms.main(["plan", "--start", "2027-09-01", "--style", "us-cs",
                 "--out", str(ms.REFERENCE_DIR / "phd/part1/x.md")])
    out = tmp_path / "plan.md"
    ms.main(["plan", "--start", "2027-09-01", "--style", "eu-ch", "--out", str(out)])
    with pytest.raises(SystemExit, match="exists"):
        ms.main(["plan", "--start", "2027-09-01", "--style", "eu-ch", "--out", str(out)])


# ---------------------------------------------------------------- simulation

def test_simulate_deterministic_and_bounded():
    style = ms.STYLES["us-cs"]
    a = ms.simulate(style, 500, 0)
    assert a == ms.simulate(style, 500, 0)
    assert a["planned"] == style.normative_months
    assert a["planned"] <= a["p10"] <= a["median"] <= a["p90"]
    assert 0.0 <= a["on_time"] <= 1.0
    pt = ms.simulate(style, 500, 0, part_time=True)
    assert pt["planned"] == 2 * style.normative_months and pt["median"] > a["median"]


def test_simulate_without_slips_is_exactly_planned():
    style = ms.STYLES["eu-ch"]
    still = ms.Style(style.key, style.title, style.normative_months, style.review_every, style.review_source,
                     tuple(ms.Milestone(m.key, m.name, m.start, m.due, m.produces, m.gate, m.source)
                           for m in style.milestones), style.note)
    r = ms.simulate(still, 200, 3)
    assert r["median"] == r["p90"] == r["planned"] and r["on_time"] == 1.0


# ---------------------------------------------------------------- primer reading sheet

def _filled_reading() -> str:
    t = (HERE / "templates/thesis_reading.md").read_text()
    vals = {
        "Prediction (before reading) — number of distinct contributions:": "4",
        "Prediction reasoning in one line:": "abstracts usually list three to five",
        "Thesis URL:": "https://example.edu/thesis.pdf",
        "PDF sha256 (first 16 hex):": "0123456789abcdef",
        "Pages:": "101",
        "Author, institution, year:": "A. Student, Example U, 2013",
        "Minutes spent (abstract / intro / contributions / writing):": "8 / 10 / 12 / 20",
        "Contributions counted:": "3",
        "Abstract-only sentence (one sentence, written before reading further):": "This thesis trains recurrent networks.",
        "Abstract-only coverage (contributions it covers / contributions counted):": "1/3",
        "Could a stranger disagree with the abstract-only sentence (yes/no, and with what):": "no",
        "Could a stranger disagree with the thesis statement (yes/no, and with what):": "yes",
        "Thesis statement (one sentence):": "Careful optimisation makes recurrent networks trainable on long-range tasks.",
        "Coverage score now (contributions my sentence covers / contributions counted):": "2/3",
        "Second rater and their coverage score:": "a peer, 1/3",
        "Rescore after 24 hours without looking at the first score:": "2/3",
        "Which Part of this course answers my biggest open question:": "Part 2",
        "My biggest open question about doctoral research, in one line:": "how a question is chosen",
    }
    for label, v in vals.items():
        t = t.replace(f"{label} ____", f"{label} {v}")
    t = t.replace("1. ____ (ch ____)", "1. A sequence model (ch 3)")
    t = t.replace("2. ____ (ch ____)", "2. An optimiser (ch 4)")
    t = t.replace("3. ____ (ch ____)", "3. An initialisation (ch 7)")
    return t


def test_check_reading_fresh_fails_filled_passes(tmp_path):
    out = tmp_path / "thesis_reading.md"
    assert ms.check_reading(out)
    ms.main(["reading", "--out", str(out)])
    assert any("blank" in f for f in ms.check_reading(out))
    out.write_text(_filled_reading())
    assert ms.check_reading(out) == []


@pytest.mark.parametrize("bad, needle", [
    ("Careful optimisation helps. It also generalises.", "one sentence"),
    (" ".join(["word"] * 50) + ".", "45"),
])
def test_check_reading_enforces_one_short_sentence(tmp_path, bad, needle):
    out = tmp_path / "r.md"
    out.write_text(_filled_reading().replace(
        "Careful optimisation makes recurrent networks trainable on long-range tasks.", bad))
    assert any(needle in f for f in ms.check_reading(out))


def test_check_reading_coverage_consistency(tmp_path):
    out = tmp_path / "r.md"
    out.write_text(_filled_reading().replace(
        "(contributions my sentence covers / contributions counted): 2/3",
        "(contributions my sentence covers / contributions counted): 4/3"))
    assert any("coverage" in f for f in ms.check_reading(out))


def test_reference_artefacts_pass_their_own_checks():
    ref_plan = ms.REFERENCE_DIR / "phd/part1/plan.md"
    ref_read = ms.REFERENCE_DIR / "phd/primer/thesis_reading.md"
    if not ref_plan.is_file():
        pytest.skip("author reference artefacts absent on this machine (runs/ not mirrored)")
    assert ms.check_plan(ref_plan) == []
    assert ms.check_reading(ref_read) == []
    # ...and a byte copy of them is refused as the reader's own work
    assert ms.check_plan(ref_plan, ref_plan)
    assert ms.check_reading(ref_read, ref_read)


# ---------------------------------------------------------------- templates

@pytest.mark.parametrize("name", ["statement_of_purpose.md", "advisor_email.md"])
def test_templates_render_without_missing_slots(name):
    text = (HERE / "templates" / name).read_text()
    names = slots(text)
    assert len(names) >= 5
    filled = render(text, {k: f"filled {k.lower()}" for k in names})
    assert not slots(filled)
    assert slots(render(text, {})) == names


# ---------------------------------------------------------------- CLI

def test_cli_help_and_styles():
    for args in (["--help"], ["styles"], ["simulate", "--style", "us-cs", "--draws", "200", "--seeds", "0", "1"]):
        p = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=True)
        assert p.stdout
    assert "my estimates" in p.stdout and "across seeds" in p.stdout


def test_cli_check_exit_codes(tmp_path):
    missing = subprocess.run([sys.executable, str(SCRIPT), "check", str(tmp_path / "none.md")],
                             capture_output=True, text=True)
    assert missing.returncode == 1 and "FAIL" in missing.stdout


# ---------------------------------------------------------------- chapter contracts

def _slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    return {_slug(m.group(1)) for m in re.finditer(r"^#{1,6}\s+(.*)$", path.read_text(), re.M)}


@pytest.mark.parametrize("path, nxt", [
    (PRIMER, "Next: [PhD research 1: What a PhD is →](00_phd_research_1_what_a_phd_is.md)"),
    (PART1, "Next: [PhD research 2: The craft of doctoral research →]"
                         "(00_phd_research_2_the_craft_of_doctoral_research.md)"),
])
def test_chapter_contract(path, nxt):
    if not path.is_file():
        pytest.skip(f"{path.name} not written yet")
    text = path.read_text()
    for b in BLOCKS:
        assert b in text, b
    assert "## ✅ Check yourself" in text
    # Count the questions in the Check-yourself section only: a later section
    # (## Sources) has its own numbered list.
    check = re.split(r"^## ", text.split("## ✅ Check yourself", 1)[1], flags=re.M)[0]
    assert len(re.findall(r"^\d+\. ", check, re.M)) == 8
    assert "## Sources" in text and "**Primary sources**" in text.split("## Sources", 1)[1]
    assert text.rstrip().endswith(nxt)
    for stale in ("the owner", "the brief", "this assignment", "executor", "workspace"):
        assert stale not in text.lower(), stale
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            assert line.strip().startswith("```"), "fences alone on their line"
    # every major section opens with a mental-model box
    prefix = "0." if path == PRIMER else "P1."
    sections = re.split(rf"^## {re.escape(prefix)}\d+ ", text, flags=re.M)[1:]
    assert sections  # named sections must exist; no numeric heading quota
    for sec in sections:
        assert sec.splitlines()[2] == "> **Mental model**", sec.splitlines()[0]
    # The Speak abstract must contain an argument; its length follows the explanation.
    abstract = next(l[2:] for l in text.splitlines() if l.startswith("> **Abstract.**"))
    assert abstract.replace("**Abstract.**", "").strip()
    # relative links resolve
    for target in re.findall(r"\]\((?!https?://)([^)\s]+)\)", text):
        file, _, anchor = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        assert dest.exists(), target
        if anchor and dest.suffix == ".md":
            assert anchor in _anchors(dest), target
