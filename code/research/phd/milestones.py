"""PhD milestone planner, slip simulator and done-when checkers (PhD course, Part 1).

Turn a start date and a programme style into a dated plan, then fill in the decisions only you can make:

    .venv/bin/python code/research/phd/milestones.py styles
    .venv/bin/python code/research/phd/milestones.py plan --start 2027-09-01 --style us-cs
    .venv/bin/python code/research/phd/milestones.py check work/phd/plan.md
    .venv/bin/python code/research/phd/milestones.py simulate --style us-cs --draws 2000 --seeds 0 1 2 3 4
    .venv/bin/python code/research/phd/milestones.py calibrate --style us-cs --target-months 68.4 --seeds 0 1 2
    .venv/bin/python code/research/phd/milestones.py reading      # primer reading sheet
    .venv/bin/python code/research/phd/milestones.py check-reading work/phd/primer/thesis_reading.md

`plan` writes work/phd/plan.md by default and refuses any --out under
runs/ (author evidence). It also refuses to overwrite a plan
unless --force is given, so your filled decisions are never silently lost.

Every milestone row carries the URL of the handbook its timing came from, or the
label "(my estimate)". The slip model in `simulate` is an assumption, not data:
its job is to be compared with official time-to-degree statistics and to lose.
No network access is used anywhere in this module.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import random
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
READER_DIR = ROOT / "work/phd"
REFERENCE_DIR = ROOT / "runs/research/reference"
TEMPLATES = Path(__file__).resolve().parent / "templates"
BLANK = "____"
VERSION = 1


# ----------------------------------------------------------------------------------------------
# Date arithmetic
# ----------------------------------------------------------------------------------------------

def add_months(day: dt.date, months: int) -> dt.date:
    """Calendar month arithmetic that clamps to the last day of short months.

    add_months(2027-01-31, 1) == 2027-02-28; add_months(2028-01-31, 1) == 2028-02-29.
    Negative offsets go backwards (used for the application year).
    """
    index = day.year * 12 + (day.month - 1) + months
    year, month0 = divmod(index, 12)
    last = calendar.monthrange(year, month0 + 1)[1]
    return dt.date(year, month0 + 1, min(day.day, last))


def months_between(a: dt.date, b: dt.date) -> float:
    """Approximate months from a to b (average Gregorian month length)."""
    return (b - a).days / (365.2425 / 12)


# ----------------------------------------------------------------------------------------------
# Programme styles
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Milestone:
    key: str
    name: str
    start: int      # months after programme start when the work begins (negative = before start)
    due: int        # months after programme start when it must be done
    produces: str   # the artefact you hand over
    gate: str       # the observable pass condition
    source: str     # handbook URL, or "(my estimate)"
    slip: float = 0.0  # probability this milestone slips (simulate only; my estimate)
    slip_mean: float = 0.0  # mean slip in months when it does (simulate only; my estimate)


@dataclass(frozen=True)
class Style:
    key: str
    title: str
    normative_months: int   # what the handbook calls the normal/expected length
    review_every: int       # months between formal progress reviews
    review_source: str
    milestones: tuple[Milestone, ...]
    note: str


STYLES: dict[str, Style] = {}  # filled below


def _register(style: Style) -> None:
    STYLES[style.key] = style


# Sources fetched 2026-10-06. Month offsets are from the programme start date; timings follow the
# cited page, and rows whose *timing* is not stated by any fetched page say "(my estimate)".
STANFORD_BULLETIN = "https://bulletin.stanford.edu/programs/CS-PHD"
STANFORD_MILESTONES = "https://www.cs.stanford.edu/phd-milestones-progress-guidelines"
STANFORD_GAP = "https://gap.stanford.edu/handbooks/gap-handbook/chapter-4/subchapter-6/page-4-6-1"
STANFORD_DEADLINES = "https://www.cs.stanford.edu/admissions-graduate-application-deadlines"
CMU_MLD_HANDBOOK = "https://ml.cmu.edu/current-students/mld-doctoral-student-handbook-f24.pdf"
NSF_GRFP = "https://www.nsf.gov/funding/initiatives/grfp"
BERKELEY_FAQ = "https://eecs.berkeley.edu/academics/graduate/faq-3/"
OX_DPHIL = "https://www.cs.ox.ac.uk/teaching/dphil/"
OX_TRANSFER = "https://www.cs.ox.ac.uk/teaching/dphil/Transfer.html"
OX_CONFIRM = "https://www.cs.ox.ac.uk/teaching/dphil/Confirmation.html"
QAA = "https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf"
EDINBURGH_GUIDANCE = ("https://informatics.ed.ac.uk/study-with-us/our-degrees/postgraduate-research-and-cdts/"
                      "application-guidance-postgraduate-research-1")
UKRI_STUDENTSHIP = ("https://www.ukri.org/what-we-do/developing-people-and-skills/find-studentships-and-doctoral-"
                    "training/get-a-studentship-to-fund-your-doctorate/")
ETH_FIND = "https://ethz.ch/en/doctorate/finding-a-place.html"
ETH_INFK = "https://inf.ethz.ch/doctorate/doctoral-study-program/application-and-admission.html"
ETH_ORDINANCE = "https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.31en.pdf"
ETH_PROVISIONS = "https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.311en.pdf"
EUA_SALZBURG = ("https://eua.eu/downloads/publications/doctoral%20education%20-%20taking%20salzburg%20forward%20"
                "implementation%20and%20new%20challenges.pdf")
EDINBURGH_PT = "https://www.drps.ed.ac.uk/26-27/dpt/prphdsctst1p.htm"
EDINBURGH_FT = "https://www.drps.ed.ac.uk/24-25/dpt/prphdinfmtbf.htm"
EST = "(my estimate)"
M = Milestone

_register(Style(
    key="us-cs",
    title="US computer science PhD (Stanford CS gates, CMU MLD five-year funding)",
    normative_months=60,
    review_every=12,
    review_source=STANFORD_MILESTONES,
    note=("Gates follow the Stanford CS bulletin and milestone guidelines; the 60-month length is CMU MLD's "
          "'by the end of the fifth year' and its five funded years. Stanford says the programme averages "
          "five to six years. US graduates' actual median (2024, CS) is 5.7 years: see Part 1 §P1.7."),
    milestones=(
        M("shortlist", "Read handbooks; shortlist programmes and advisors", -15, -12,
          "a table of programmes, advisors, deadlines", "two handbooks read; five named advisors", EST),
        M("letters", "Ask three letter writers", -13, -11,
          "three confirmed writers with your CV and project list", "three yes answers in writing", STANFORD_DEADLINES),
        M("grfp", "NSF GRFP application (CS deadline 20 Oct in the 2026 cycle)", -13, -11,
          "personal statement + research plan", "submitted; confirmation email", NSF_GRFP),
        M("apply", "Applications submitted (Stanford 8 Dec, MIT 1 Dec, CMU 9 Dec in 2026)", -12, -9,
          "statement of purpose per programme; CV", "every portal shows 'submitted'", STANFORD_DEADLINES),
        M("decide", "Interviews, visit days, decisions; accept an offer", -8, -5,
          "a signed offer with funding terms in writing", "funding for the normative length in writing", BERKELEY_FAQ),
        M("rotations", "Rotations; choose a permanent advisor", 0, 12,
          "one rotation report per quarter", "an advisor agrees in writing", STANFORD_BULLETIN,
          slip=0.10, slip_mean=2.0),
        M("breadth", "Foundation and breadth courses (B+ or better)", 0, 21,
          "transcript", "three breadth requirements done by spring of year 2", STANFORD_BULLETIN,
          slip=0.10, slip_mean=3.0),
        M("candidacy", "Apply for candidacy", 12, 24,
          "candidacy form", "approved by the end of year 2", STANFORD_GAP, slip=0.10, slip_mean=3.0),
        M("quals", "Qualifying exam", 18, 33,
          "exam (two attempts allowed)", "passed by spring quarter of year 3", STANFORD_BULLETIN,
          slip=0.25, slip_mean=4.0),
        M("teaching", "Teaching requirement complete (100% total)", 12, 45,
          "two 50% or four 25% TA appointments", "complete by year 4", STANFORD_BULLETIN,
          slip=0.05, slip_mean=3.0),
        M("committee", "Reading committee formed (advisor + at least two readers)", 33, 45,
          "reading committee form", "no later than one year after quals", STANFORD_BULLETIN,
          slip=0.15, slip_mean=3.0),
        M("proposal", "Thesis proposal", 36, 45,
          "proposal document + talk", "committee approves the plan by spring of year 4", STANFORD_BULLETIN,
          slip=0.35, slip_mean=6.0),
        M("oral", "University oral exam (defense; at least five examiners)", 48, 57,
          "public talk + closed questions", "passed at least a quarter before conferral", STANFORD_BULLETIN,
          slip=0.30, slip_mean=6.0),
        M("dissertation", "Dissertation submitted", 48, 60,
          "the dissertation", "reading committee signs", CMU_MLD_HANDBOOK, slip=0.30, slip_mean=4.0),
    ),
))

_register(Style(
    key="uk-dphil",
    title="UK DPhil/PhD (Oxford Computer Science: 12 terms, transfer and confirmation of status)",
    normative_months=48,
    review_every=12,
    review_source=QAA,
    note=("Gates follow the Oxford Computer Science DPhil pages (3 terms per year, so term 4 starts at month 12 "
          "and term 9 at month 30). The QAA statement describes the viva and the end-of-year-one first review. "
          "UKRI studentships pay a minimum stipend (see §P1.5); confirm the funded period, which is often "
          "shorter than 12 terms."),
    milestones=(
        M("supervisor", "Identify and contact a named supervisor", -14, -10,
          "a short targeted email and a reply", "a supervisor willing to be named", EDINBURGH_GUIDANCE),
        M("apply", "Application and research proposal submitted", -12, -9,
          "research proposal, statement, CV, references", "portal shows 'submitted'", EST),
        M("funding", "Studentship or CDT funding decision", -9, -5,
          "a studentship offer (stipend + fees)", "funding for the whole programme in writing", UKRI_STUDENTSHIP),
        M("prs", "Probationer Research Student: assessed work form", 0, 3,
          "assessed-work form for term 1", "form accepted", OX_DPHIL, slip=0.05, slip_mean=1.0),
        M("transfer", "Transfer of Status application (term 4)", 6, 12,
          "literature review + thesis proposal + three assessed pieces", "application submitted", OX_TRANSFER,
          slip=0.25, slip_mean=3.0),
        M("transfer_viva", "Transfer interview (viva) with two assessors", 12, 14,
          "oral defence of the proposal", "transferred to DPhil status", OX_TRANSFER, slip=0.15, slip_mean=3.0),
        M("confirmation", "Confirmation of Status (by term 9): oral exam with two assessors", 24, 30,
          "thesis outline, plan, draft chapters or papers, timetable", "status confirmed", OX_CONFIRM,
          slip=0.30, slip_mean=4.0),
        M("submit", "Thesis submitted (term 12)", 36, 45,
          "the thesis", "submitted", OX_DPHIL, slip=0.35, slip_mean=5.0),
        M("viva", "Viva voce: closed oral exam, internal + external examiners", 45, 48,
          "oral examination", "pass (UK doctorates are pass/fail), often with corrections", QAA,
          slip=0.20, slip_mean=3.0),
    ),
))

_register(Style(
    key="eu-ch",
    title="European structured doctorate (ETH Zurich ordinance; employed doctoral candidate)",
    normative_months=48,
    review_every=12,
    review_source=ETH_ORDINANCE,
    note=("Gates follow the ETH Zurich Ordinance on the Doctorate (2021): aptitude colloquium within 12 months, "
          "a yearly progress report and status conversation, the doctoral exam within six years at the latest. "
          "The 48-month length is the Salzburg Principles' 'three to four years full-time as a rule'."),
    milestones=(
        M("contact", "Contact the professorship directly (supervisors recruit their own students)", -9, -6,
          "targeted email with evidence", "an interview offer", ETH_FIND),
        M("hire", "Employment contract and provisional admission", -6, -1,
          "signed contract", "provisional admission letter", ETH_INFK),
        M("plan", "Doctoral plan agreed with supervisor", 0, 6,
          "research objectives, teaching duties, other duties", "plan accepted", EST,
          slip=0.10, slip_mean=2.0),
        M("aptitude", "Aptitude colloquium (definitive admission)", 6, 12,
          "talk + discussion of the research plan", "passed within 12 months (one retry within 3)", ETH_ORDINANCE,
          slip=0.10, slip_mean=2.0),
        M("credits", "Doctoral studies credits (at least 12 ECTS, incl. ethics)", 0, 36,
          "course record", "12 ECTS recorded", ETH_PROVISIONS, slip=0.10, slip_mean=3.0),
        M("submit", "Thesis submitted (monograph or cumulative)", 36, 45,
          "the thesis", "supervisor and co-examiner accept it for examination", EST, slip=0.35, slip_mean=6.0),
        M("exam", "Doctoral examination (at least one hour; external co-examiner)", 45, 48,
          "oral examination", "passed; must be within six years of provisional admission", ETH_ORDINANCE,
          slip=0.20, slip_mean=3.0),
    ),
))


# ----------------------------------------------------------------------------------------------
# Plan rendering
# ----------------------------------------------------------------------------------------------

PART_TIME_FACTOR = 2  # Edinburgh: 36 months full-time vs 72 months part-time (EDINBURGH_FT, EDINBURGH_PT); Part 1 §P1.3


def scaled(m: Milestone, part_time: bool) -> tuple[int, int]:
    if not part_time or m.due <= 0:
        return m.start, m.due
    return m.start * PART_TIME_FACTOR, m.due * PART_TIME_FACTOR


def timeline_rows(style: Style, start: dt.date, part_time: bool) -> list[list[str]]:
    rows = []
    for i, m in enumerate(style.milestones, 1):
        s, d = scaled(m, part_time)
        rows.append([str(i), m.name, add_months(start, s).isoformat(), add_months(start, d).isoformat(),
                     f"{d:+d}", m.produces, m.gate, m.source])
    return rows


def review_rows(style: Style, start: dt.date, part_time: bool) -> list[list[str]]:
    total = style.normative_months * (PART_TIME_FACTOR if part_time else 1)
    every = style.review_every * (PART_TIME_FACTOR if part_time else 1)
    return [[str(k), add_months(start, k * every).isoformat()]
            for k in range(1, total // every + 1)]


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows]
    return "\n".join(out)


TIMELINE_HEADER = ["#", "Milestone", "Work starts", "Due", "Month", "You produce", "Gate (observable)", "Source"]


def timeline_block(style: Style, start: dt.date, part_time: bool) -> str:
    return table(TIMELINE_HEADER, timeline_rows(style, start, part_time))


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


DECISIONS = f"""## Your decisions (fill every blank)

Fill this section yourself. `check` fails while any blank (four underscores) remains, while fewer than two
programme or handbook URLs are listed, or while the numbers in the cost table are missing.

### Route
Route I choose now (one of: apply / self-directed / lab / not-now): {BLANK}
Date I will revisit this decision (YYYY-MM-DD): {BLANK}
The one piece of evidence that would change my route: {BLANK}

### Programmes I compared (at least two; paste the handbook or requirements URL you read)
| Programme | Handbook / requirements URL | Quals or transfer by month | Normative length (months) | Potential advisors (names) |
|---|---|---|---|---|
| {BLANK} | {BLANK} | {BLANK} | {BLANK} | {BLANK} |
| {BLANK} | {BLANK} | {BLANK} | {BLANK} | {BLANK} |

### Funding
Funding route (RA / TA / fellowship / studentship / employer / self): {BLANK}
Fellowship or studentship I will apply to, with URL and deadline: {BLANK}

### Cost–benefit in numbers (write the arithmetic; currency of your choice)
| Quantity | Value | Source or reasoning |
|---|---|---|
| Annual stipend or income during the programme | {BLANK} | {BLANK} |
| Annual income I would expect instead | {BLANK} | {BLANK} |
| Years (from the simulate band, not the brochure) | {BLANK} | {BLANK} |
| Opportunity cost = (income instead − stipend) × years | {BLANK} | {BLANK} |

### Who should not do one: my honest answers
Do I need a credential that only a doctorate grants for the work I want? {BLANK}
Can I name a question I would still want to work on after two years of failures? {BLANK}
What support (people, money, health) will carry me through the slow middle years? {BLANK}

### Prediction and next action
My prediction before running `simulate` (median months, and whether the official median falls inside the 10–90% band): {BLANK}
Next concrete action, with a date: {BLANK}
"""


def render_plan(style: Style, start: dt.date, part_time: bool) -> str:
    timeline = timeline_block(style, start, part_time)
    reviews = table(["Review #", "Date"], review_rows(style, start, part_time))
    end = add_months(start, style.normative_months * (PART_TIME_FACTOR if part_time else 1))
    pre = [m for m in style.milestones if m.due <= 0]
    mode = "part-time" if part_time else "full-time"
    head = (f"<!-- milestones.py v{VERSION} style={style.key} start={start.isoformat()} "
            f"part_time={int(part_time)} timeline={fingerprint(timeline)} -->")
    return f"""{head}
# PhD plan: {style.title}, {mode}, starting {start.isoformat()}

Generated by `code/research/phd/milestones.py plan --start {start.isoformat()} --style {style.key}{' --part-time' if part_time else ''}`.
Regenerate rather than editing dates by hand: `check` recomputes the timeline table and fails if it was edited.
Normative length from the handbook: {style.normative_months * (PART_TIME_FACTOR if part_time else 1)} months (to {end.isoformat()}).
{style.note}

## Timeline

Rows with a negative month happen before the programme starts (the application year: {len(pre)} rows).

{timeline}

## Formal progress reviews (every {style.review_every * (PART_TIME_FACTOR if part_time else 1)} months)

Source: {style.review_source}

{reviews}

{DECISIONS}"""


def refuse_reference(out: Path) -> None:
    out = out.resolve()
    if out.is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit("--out must not be under runs/ (author evidence); "
                         "write your own work under work/phd/")


# ----------------------------------------------------------------------------------------------
# Checkers (the done-when tests)
# ----------------------------------------------------------------------------------------------

HEAD = re.compile(r"<!-- milestones.py v(\d+) style=(\S+) start=(\S+) part_time=([01]) timeline=([0-9a-f]{16}) -->")
URL = re.compile(r"https?://[^\s|)>\]]+")
ROUTES = {"apply", "self-directed", "lab", "not-now"}


def _section(text: str, heading: str) -> str:
    """Text from a '### heading' line up to the next heading of level <= 3."""
    m = re.search(rf"^###\s+{re.escape(heading)}.*?$(.*?)(?=^#{{1,3}}\s|\Z)", text, re.M | re.S)
    return m.group(1) if m else ""


def _value(text: str, label: str) -> str:
    m = re.search(rf"^{re.escape(label)}\s*(.*)$", text, re.M)
    return m.group(1).strip() if m else ""


def _table_rows(section: str) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        if line.startswith("|") and not re.match(r"^\|\s*-", line) and not re.match(r"^\|-", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # drop header


def _number(cell: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", cell)
    return float(m.group(0).replace(",", "")) if m else None


def check_plan(path: Path, reference: Path | None = None) -> list[str]:
    """Return a list of failures; empty means the done-when passes."""
    if not path.is_file():
        return [f"{path}: not found. Generate it with `milestones.py plan --start YYYY-MM-DD --style STYLE`."]
    text = path.read_text(encoding="utf-8")
    failures = []
    head = HEAD.search(text)
    if not head:
        return [f"{path}: missing the milestones.py header line; regenerate the plan instead of typing it."]
    _, style_key, start_s, part_s, fp = head.groups()
    if style_key not in STYLES:
        return [f"unknown style {style_key!r} in header"]
    style = STYLES[style_key]
    start = dt.date.fromisoformat(start_s)
    expected = timeline_block(style, start, part_s == "1")
    if fingerprint(expected) != fp or expected not in text:
        failures.append("timeline table differs from what the header's style/start produce: regenerate, do not hand-edit dates")
    blanks = text.count(BLANK)
    if blanks:
        failures.append(f"{blanks} blank(s) {BLANK} remain in your decisions")
    route = _value(_section(text, "Route"), "Route I choose now (one of: apply / self-directed / lab / not-now):").lower()
    if route not in ROUTES:
        failures.append(f"route {route!r} is not one of {sorted(ROUTES)}")
    revisit = _value(_section(text, "Route"), "Date I will revisit this decision (YYYY-MM-DD):")
    try:
        dt.date.fromisoformat(revisit)
    except ValueError:
        failures.append(f"revisit date {revisit!r} is not YYYY-MM-DD")
    programmes = _table_rows(_section(text, "Programmes I compared"))
    urls = {u for row in programmes for u in URL.findall(" ".join(row))}
    if len(urls) < 2:
        failures.append(f"programmes table lists {len(urls)} distinct URL(s); need at least two handbooks you read")
    cost = _table_rows(_section(text, "Cost–benefit in numbers"))
    values = [_number(row[1]) if len(row) > 1 else None for row in cost]
    if len(values) < 4 or any(v is None for v in values[:4]):
        failures.append("cost table needs a number in every Value cell")
    else:
        stipend, instead, years, cost_value = values[:4]
        implied = (instead - stipend) * years
        if abs(implied - cost_value) > max(1.0, 0.02 * abs(implied)):
            failures.append(f"opportunity cost {cost_value:g} does not equal (income instead − stipend) × years = {implied:g}")
    if reference is not None and reference.is_file() and \
            hashlib.sha256(reference.read_bytes()).digest() == hashlib.sha256(text.encode()).digest():
        failures.append("this is byte-identical to the author's reference plan; make your own decisions")
    return failures


READING_FIELDS = (
    "Thesis URL:",
    "PDF sha256 (first 16 hex):",
    "Pages:",
    "Prediction (before reading) — number of distinct contributions:",
    "Minutes spent (abstract / intro / contributions / writing):",
    "Abstract-only sentence (one sentence, written before reading further):",
    "Abstract-only coverage (contributions it covers / contributions counted):",
    "Thesis statement (one sentence):",
    "Contributions counted:",
    "Coverage score now (contributions my sentence covers / contributions counted):",
    "Second rater and their coverage score:",
    "Which Part of this course answers my biggest open question:",
)


def check_reading(path: Path, reference: Path | None = None) -> list[str]:
    if not path.is_file():
        return [f"{path}: not found. Create it with `milestones.py reading`."]
    text = path.read_text(encoding="utf-8")
    failures = []
    if BLANK in text:
        failures.append(f"{text.count(BLANK)} blank(s) {BLANK} remain")
    values = {}
    for label in READING_FIELDS:
        value = _value(text, label)
        values[label] = value
        if not value:
            failures.append(f"missing field: {label}")
    if values["Thesis URL:"] and not URL.match(values["Thesis URL:"]):
        failures.append("Thesis URL must start with http:// or https://")
    if values["PDF sha256 (first 16 hex):"] and not re.fullmatch(r"[0-9a-f]{16}", values["PDF sha256 (first 16 hex):"]):
        failures.append("PDF sha256 must be the first 16 lowercase hex characters printed by sha256sum")
    for name, label in (("thesis statement", "Thesis statement (one sentence):"),
                        ("abstract-only sentence", "Abstract-only sentence (one sentence, written before reading further):")):
        sentence = values[label]
        if not sentence:
            continue
        words = len(sentence.split())
        ends = len(re.findall(r"[.!?](?:\s|$)", sentence))
        if words > 45:
            failures.append(f"{name} has {words} words; the limit is 45")
        if ends != 1 or not sentence.rstrip().endswith((".", "!", "?")):
            failures.append(f"{name} must be exactly one sentence ending in a full stop")
    counted = _number(values["Contributions counted:"] or "")
    for name, label in (("coverage score", "Coverage score now (contributions my sentence covers / contributions counted):"),
                        ("abstract-only coverage", "Abstract-only coverage (contributions it covers / contributions counted):")):
        cov = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", values[label] or "")
        if not cov:
            failures.append(f"{name} must look like k/n")
        elif counted is None or int(cov.group(2)) != int(counted) or int(cov.group(1)) > int(cov.group(2)):
            failures.append(f"{name}: denominator must equal 'Contributions counted' and k must be <= n")
    contributions = re.findall(r"^\s*\d+\.\s+\S.*\(ch(?:apter)?\.?\s*\d+", text, re.M | re.I)
    if counted is not None and len(contributions) < int(counted):
        failures.append(f"list each counted contribution as '1. ... (ch N)'; found {len(contributions)}, counted {int(counted)}")
    if reference is not None and reference.is_file() and reference.read_text(encoding="utf-8") == text:
        failures.append("this is identical to the author's reference sheet; do the reading yourself")
    return failures


# ----------------------------------------------------------------------------------------------
# Slip simulation (the Part 1 experiment)
# ----------------------------------------------------------------------------------------------

def simulate(style: Style, draws: int, seed: int, part_time: bool = False,
             slip_scale: float = 1.0) -> dict[str, float]:
    """Monte Carlo of degree length when milestones slip and slips accumulate.

    Each post-start milestone slips with probability `slip`; a slip lasts an exponential
    number of months with mean `slip_mean`. Slips are sequential (a late qualifying exam
    delays everything after it). Completion = normative length + total slip.
    These probabilities and means are my estimates (see Part 1 §P1.7 for when they were set).
    `slip_scale` multiplies every slip mean, so `calibrate` can ask how much slip an official
    median time-to-degree implies.
    """
    rng = random.Random(seed)
    factor = PART_TIME_FACTOR if part_time else 1
    base = style.normative_months * factor
    totals = []
    for _ in range(draws):
        delay = 0.0
        for m in style.milestones:
            if m.due > 0 and rng.random() < m.slip:
                delay += rng.expovariate(1.0 / (m.slip_mean * factor * slip_scale))
        totals.append(base + delay)
    totals.sort()
    q = statistics.quantiles(totals, n=10)
    return {"planned": float(base), "median": statistics.median(totals), "p10": q[0], "p90": q[-1],
            "on_time": sum(t <= base + 1e-9 for t in totals) / draws}


def calibrate(style: Style, target_months: float, draws: int, seed: int, part_time: bool = False,
              lo: float = 0.01, hi: float = 50.0, steps: int = 40) -> float:
    """Bisect the slip_scale whose simulated median equals target_months (same seed each step)."""
    def median(scale: float) -> float:
        return simulate(style, draws, seed, part_time, scale)["median"]
    if median(lo) >= target_months:
        return lo
    if median(hi) <= target_months:
        return hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        if median(mid) < target_months:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------

def cmd_styles(_: argparse.Namespace) -> int:
    for s in STYLES.values():
        print(f"{s.key:13s} {s.title} — normative {s.normative_months} months, {len(s.milestones)} milestones")
        for src in sorted({m.source for m in s.milestones} | {s.review_source}):
            print(f"{'':13s}   source: {src}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    out = Path(a.out)
    refuse_reference(out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; your filled decisions would be lost. Use --force to overwrite.")
    text = render_plan(STYLES[a.style], dt.date.fromisoformat(a.start), a.part_time)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {_show(out)} "
          f"({text.count(BLANK)} blanks to fill)")
    return 0


def _show(path: str | Path) -> str:
    """A path relative to the repository root when it lies inside it (shorter, machine-independent)."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(path)


def _report(failures: list[str], what: str) -> int:
    if failures:
        print(f"FAIL ({len(failures)}): {what}")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"PASS: {what}")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    ref = REFERENCE_DIR / "phd/part1/plan.md"
    return _report([f.replace(str(Path(a.path)), _show(a.path)) for f in check_plan(Path(a.path), ref)], _show(a.path))


def cmd_reading(a: argparse.Namespace) -> int:
    out = Path(a.out)
    refuse_reference(out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; use --force to overwrite.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text((TEMPLATES / "thesis_reading.md").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {_show(out)}")
    return 0


def cmd_check_reading(a: argparse.Namespace) -> int:
    ref = REFERENCE_DIR / "phd/primer/thesis_reading.md"
    return _report([f.replace(str(Path(a.path)), _show(a.path)) for f in check_reading(Path(a.path), ref)], _show(a.path))


def cmd_simulate(a: argparse.Namespace) -> int:
    style = STYLES[a.style]
    mode = "part-time" if a.part_time else "full-time"
    print(f"style={style.key} ({mode}) draws={a.draws} slip_scale={a.slip_scale:g}  "
          f"[slip probabilities and means: my estimates]")
    print("seed  planned  median    p10    p90  on_time")
    rows = []
    for seed in a.seeds:
        r = simulate(style, a.draws, seed, a.part_time, a.slip_scale)
        rows.append(r)
        print(f"{seed:>4}  {r['planned']:7.1f}  {r['median']:6.1f}  {r['p10']:5.1f}  {r['p90']:5.1f}  {r['on_time']:7.3f}")
    meds = [r["median"] for r in rows]
    if len(meds) > 1:
        print(f"across seeds: median of medians {statistics.median(meds):.1f} months, "
              f"spread {max(meds) - min(meds):.2f} months (Monte Carlo error, not real-world uncertainty)")
    return 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    style = STYLES[a.style]
    print(f"style={style.key} target median={a.target_months:g} months draws={a.draws}")
    print("seed  slip_scale  median    p10    p90  on_time")
    scales = []
    for seed in a.seeds:
        k = calibrate(style, a.target_months, a.draws, seed, a.part_time)
        r = simulate(style, a.draws, seed, a.part_time, k)
        scales.append(k)
        print(f"{seed:>4}  {k:10.3f}  {r['median']:6.1f}  {r['p10']:5.1f}  {r['p90']:5.1f}  {r['on_time']:7.3f}")
    if len(scales) > 1:
        print(f"implied slip_scale across seeds: {min(scales):.3f}–{max(scales):.3f} "
              f"(1.0 = the slip estimates written in milestones.py)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("styles", help="list programme styles and their sources").set_defaults(fn=cmd_styles)
    q = sub.add_parser("plan", help="write a dated plan")
    q.add_argument("--start", required=True, help="programme start date, YYYY-MM-DD")
    q.add_argument("--style", required=True, choices=sorted(STYLES))
    q.add_argument("--part-time", action="store_true", help="double post-start durations (see Part 1 §P1.3)")
    q.add_argument("--out", default=str(READER_DIR / "plan.md"))
    q.add_argument("--force", action="store_true")
    q.set_defaults(fn=cmd_plan)
    c = sub.add_parser("check", help="done-when check for your plan")
    c.add_argument("path", nargs="?", default=str(READER_DIR / "plan.md"))
    c.set_defaults(fn=cmd_check)
    s = sub.add_parser("simulate", help="Monte Carlo of degree length under milestone slips")
    s.add_argument("--style", required=True, choices=sorted(STYLES))
    s.add_argument("--draws", type=int, default=2000)
    s.add_argument("--seeds", type=int, nargs="+", default=[0])
    s.add_argument("--part-time", action="store_true")
    s.add_argument("--slip-scale", type=float, default=1.0, help="multiply every slip mean (default 1.0)")
    s.set_defaults(fn=cmd_simulate)
    b = sub.add_parser("calibrate", help="find the slip scale whose median matches an official median")
    b.add_argument("--style", required=True, choices=sorted(STYLES))
    b.add_argument("--target-months", type=float, required=True)
    b.add_argument("--draws", type=int, default=2000)
    b.add_argument("--seeds", type=int, nargs="+", default=[0])
    b.add_argument("--part-time", action="store_true")
    b.set_defaults(fn=cmd_calibrate)
    r = sub.add_parser("reading", help="write the primer's blank thesis-reading sheet")
    r.add_argument("--out", default=str(READER_DIR / "primer/thesis_reading.md"))
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=cmd_reading)
    k = sub.add_parser("check-reading", help="done-when check for the primer's reading sheet")
    k.add_argument("path", nargs="?", default=str(READER_DIR / "primer/thesis_reading.md"))
    k.set_defaults(fn=cmd_check_reading)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
