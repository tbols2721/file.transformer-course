"""Render a structured NeurIPS-style paper review from a YAML/JSON file you fill in.

PhD research 3 (tutorial/00_phd_research_3_phd_research_in_ai.md, section P3.7).

    # 1. write a blank review skeleton (refuses to overwrite)
    .venv/bin/python code/research/phd/review_form.py init work/phd/review.yaml
    # 2. fill it in, then ask what is still missing (writes nothing; exit 1 while anything is missing)
    .venv/bin/python code/research/phd/review_form.py work/phd/review.yaml --check
    # 3. render the Markdown review (default: work/phd/review.md)
    .venv/bin/python code/research/phd/review_form.py work/phd/review.yaml
    # 4. the P3.7 experiment: how many of a published critique's objections did your review anticipate?
    .venv/bin/python code/research/phd/review_form.py recall work/phd/objections.yaml

The form mirrors the fields of the NeurIPS 2026 review form (summary, contribution type,
strengths and weaknesses, quality/clarity/significance/originality on 1-4, questions,
limitations, overall 1-6, confidence 1-5, ethics; see the chapter for the fetched source), plus three blocks
this tutorial adds: the paper's claims with locators and verdicts, the NeurIPS paper-checklist
items a reviewer verifies, and a score of the paper against the critique rubric
(code/research/rubric.md) with a quoted sentence per dimension.

`--check` also verifies that the rendered review exists and was rendered from the current
input (the render embeds a SHA-256 of the input), and that no long text field (12+ words) copies
the author's reference review under runs/phd/part3/: a field fails when more than
half of its five-word phrases also occur in the reference (the same phrase-overlap test as
self_phd_plan.py), so light edits to a pasted passage do not pass.
Writing anything under runs/ is refused: that directory holds author evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_DIR = ROOT / "runs" / "research" / "reference"
REFERENCE_REVIEW = REFERENCE_DIR / "phd" / "part3" / "review.yaml"
REFERENCE_OBJECTIONS = REFERENCE_DIR / "phd" / "part3" / "objections.yaml"
DEFAULT_YAML = ROOT / "work" / "phd" / "review.yaml"
DEFAULT_OUT = ROOT / "work" / "phd" / "review.md"

# Score scales and labels follow the NeurIPS 2026 Main Track Handbook review form (fetched 2026-10-06;
# https://neurips.cc/Conferences/2026/MainTrackHandbook). 2025 used the same scales.
SCALE_4 = {4: "excellent", 3: "good", 2: "fair", 1: "poor"}
OVERALL = {
    6: "Strong Accept",
    5: "Accept",
    4: "Borderline accept",
    3: "Borderline reject",
    2: "Reject",
    1: "Strong Reject",
}
CONFIDENCE = {
    5: "You are absolutely certain about your assessment. You are very familiar with the related work and checked the math/other details carefully.",
    4: "You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.",
    3: "You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.",
    2: "You are willing to defend your assessment, but it is quite likely that you did not understand the central parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.",
    1: "Your assessment is an educated guess. The submission is not in your area or the submission was difficult to understand. Math/other details were not carefully checked.",
}
CONTRIBUTION_TYPES = ("General", "Theory", "Use-Inspired", "Concept & Feasibility", "Negative Results")
SUB_SCORES = ("quality", "clarity", "significance", "originality")
VERDICTS = ("supported", "partly supported", "unsupported", "not testable as stated")
CHECKLIST_ITEMS = (
    "claims",
    "limitations",
    "theory_assumptions_and_proofs",
    "experimental_result_reproducibility",
    "open_access_to_data_and_code",
    "experimental_setting_details",
    "statistical_significance",
    "compute_resources",
)
CHECKLIST_ANSWERS = ("yes", "no", "partly", "n/a")
RUBRIC_DIMS = ("claim_precision", "design_validity", "evidence", "communication", "next_step")
SEVERITIES = ("major", "minor")
MIN_WORDS = {"summary": 60, "justification": 60}
LOCATOR = re.compile(
    r"(§\s*\d|\bsec(?:tion)?\.?\s*\d|\btable\s*\d|\bfig(?:ure)?\.?\s*\d|\beq(?:uation)?\.?\s*\(?\d|"
    r"\balgorithm\s*\d|\bappendix\b|\bapp\.\s*[A-Z]|\bp\.\s*\d|\bline\s*\d|\babstract\b|\bfootnote\s*\d)",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(r"(\bTODO\b|___|\{\{|<fill|\bTBD\b)", re.IGNORECASE)


def skeleton() -> dict:
    """A blank review: every field present, every value empty or a visible placeholder."""
    return {
        "paper": {
            "title": "",
            "authors": "",
            "arxiv": "",
            "venue_of_record": "",
            "explainer": "paper/explainers/<file>.md",
            "pdf": "paper/<dir>/<file>.pdf",
            "reviewed_as": "practice review in the NeurIPS 2026 main-track form",
            "what_i_read": "",
            "what_i_did_not_check": "",
        },
        "summary": "",
        "contribution_type": "",
        "strengths": [{"point": "", "locator": ""}],
        "weaknesses": [{"point": "", "locator": "", "severity": "major", "resolvable_by": ""}],
        "quality": None,
        "clarity": None,
        "significance": None,
        "originality": None,
        "questions": [{"question": "", "would_change_my_score_if": ""}],
        "limitations": {"adequately_addressed": "", "comment": ""},
        "ethics": {"flag_for_ethics_review": "no", "comment": ""},
        "overall": None,
        "confidence": None,
        "justification": "",
        "claims": [{"claim": "", "locator": "", "evidence": "", "verdict": ""}],
        "checklist": {item: {"answer": "", "locator_or_reason": ""} for item in CHECKLIST_ITEMS},
        "rubric": {dim: {"score": None, "quote": ""} for dim in RUBRIC_DIMS},
        "conduct": {
            "conflict_of_interest": "",
            "llm_use": "",
            "confidentiality": "",
        },
    }


def load(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or bool(PLACEHOLDER.search(value)) or "<file>" in value
    return False


def _words(value) -> int:
    return len(str(value or "").split())


def _score(problems: list[str], name: str, value, allowed) -> None:
    if value is None or value == "":
        problems.append(f"{name}: missing (one of {sorted(allowed)})")
    elif not isinstance(value, int) or isinstance(value, bool) or value not in allowed:
        problems.append(f"{name}: {value!r} is not one of {sorted(allowed)}")


def check(data: dict) -> list[str]:
    """Return a list of human-readable problems; empty means the review is complete."""
    problems: list[str] = []
    paper = data.get("paper") or {}
    for key in ("title", "authors", "arxiv", "venue_of_record", "explainer", "pdf",
                "reviewed_as", "what_i_read", "what_i_did_not_check"):
        if _blank(paper.get(key)):
            problems.append(f"paper.{key}: missing")
    for key, minimum in MIN_WORDS.items():
        if _blank(data.get(key)):
            problems.append(f"{key}: missing")
        elif _words(data.get(key)) < minimum:
            problems.append(f"{key}: {_words(data.get(key))} words; write at least {minimum}")

    if data.get("contribution_type") not in CONTRIBUTION_TYPES:
        problems.append(f"contribution_type: {data.get('contribution_type')!r} is not one of {list(CONTRIBUTION_TYPES)}")
    strengths = data.get("strengths") or []
    weaknesses = data.get("weaknesses") or []
    if len([s for s in strengths if not _blank((s or {}).get("point"))]) < 2:
        problems.append("strengths: give at least 2, each with a locator")
    if len([w for w in weaknesses if not _blank((w or {}).get("point"))]) < 2:
        problems.append("weaknesses: give at least 2, each with a locator")
    for kind, items in (("strengths", strengths), ("weaknesses", weaknesses)):
        for i, item in enumerate(items, 1):
            item = item or {}
            if _blank(item.get("point")):
                problems.append(f"{kind}[{i}].point: missing")
            if not LOCATOR.search(str(item.get("locator") or "")):
                problems.append(f"{kind}[{i}].locator: needs a section/table/figure/equation locator (e.g. '§4.1, Table 2')")
    for i, w in enumerate(weaknesses, 1):
        w = w or {}
        if w.get("severity") not in SEVERITIES:
            problems.append(f"weaknesses[{i}].severity: {w.get('severity')!r} is not one of {list(SEVERITIES)}")
        if _blank(w.get("resolvable_by")):
            problems.append(f"weaknesses[{i}].resolvable_by: say what evidence or edit would resolve it")
    if not any((w or {}).get("severity") == "major" for w in weaknesses) and (data.get("overall") or 6) <= 3:
        problems.append("weaknesses: a reject-side score needs at least one weakness marked major")

    for name in SUB_SCORES:
        _score(problems, name, data.get(name), SCALE_4)
    _score(problems, "overall", data.get("overall"), OVERALL)
    _score(problems, "confidence", data.get("confidence"), CONFIDENCE)

    questions = [q for q in (data.get("questions") or []) if not _blank((q or {}).get("question"))]
    if not questions:
        problems.append("questions: ask at least 1")
    for i, q in enumerate(data.get("questions") or [], 1):
        q = q or {}
        if _blank(q.get("question")):
            problems.append(f"questions[{i}].question: missing")
        if _blank(q.get("would_change_my_score_if")):
            problems.append(f"questions[{i}].would_change_my_score_if: say which answer would move your score")

    lim = data.get("limitations") or {}
    if str(lim.get("adequately_addressed", "")).lower() not in ("yes", "no"):
        problems.append("limitations.adequately_addressed: answer yes or no")
    if _blank(lim.get("comment")):
        problems.append("limitations.comment: missing")
    eth = data.get("ethics") or {}
    if str(eth.get("flag_for_ethics_review", "")).lower() not in ("yes", "no"):
        problems.append("ethics.flag_for_ethics_review: answer yes or no")
    if str(eth.get("flag_for_ethics_review", "")).lower() == "yes" and _blank(eth.get("comment")):
        problems.append("ethics.comment: a flag needs a reason")

    claims = data.get("claims") or []
    if len([c for c in claims if not _blank((c or {}).get("claim"))]) < 2:
        problems.append("claims: list at least 2 of the paper's claims")
    for i, c in enumerate(claims, 1):
        c = c or {}
        for key in ("claim", "evidence"):
            if _blank(c.get(key)):
                problems.append(f"claims[{i}].{key}: missing")
        if not LOCATOR.search(str(c.get("locator") or "")):
            problems.append(f"claims[{i}].locator: needs a locator")
        if c.get("verdict") not in VERDICTS:
            problems.append(f"claims[{i}].verdict: {c.get('verdict')!r} is not one of {list(VERDICTS)}")

    checklist = data.get("checklist") or {}
    for item in CHECKLIST_ITEMS:
        entry = checklist.get(item) or {}
        if str(entry.get("answer", "")).lower() not in CHECKLIST_ANSWERS:
            problems.append(f"checklist.{item}.answer: one of {list(CHECKLIST_ANSWERS)}")
        if _blank(entry.get("locator_or_reason")):
            problems.append(f"checklist.{item}.locator_or_reason: missing")

    rubric = data.get("rubric") or {}
    for dim in RUBRIC_DIMS:
        entry = rubric.get(dim) or {}
        _score(problems, f"rubric.{dim}.score", entry.get("score"), {1, 2, 3, 4, 5})
        if _blank(entry.get("quote")) or _words(entry.get("quote")) < 4:
            problems.append(f"rubric.{dim}.quote: quote the paper's sentence or number that justifies the level (no quote, no score)")

    conduct = data.get("conduct") or {}
    for key in ("conflict_of_interest", "llm_use", "confidentiality"):
        if _blank(conduct.get(key)):
            problems.append(f"conduct.{key}: missing")
    return problems


def _text_fields(data, prefix=""):
    """Yield (path, text) for every string leaf."""
    if isinstance(data, dict):
        for k, v in data.items():
            yield from _text_fields(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            yield from _text_fields(v, f"{prefix}[{i}]")
    elif isinstance(data, str):
        yield prefix, data


# Leaf fields that legitimately repeat the paper (or the reference) word for word: quotations
# from the paper under review and its bibliographic identity.
QUOTED_FIELDS = {"quote", "title", "authors", "arxiv", "venue_of_record", "explainer", "pdf"}


def _shingles(text: str, k: int = 5) -> set:
    """Set of k-word phrases (lower-cased alphanumeric words), as in self_phd_plan.py."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {tuple(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}


def copied_from_reference(data: dict, reference: dict, threshold: float = 0.5) -> list[str]:
    """Long text fields (>= 12 words) whose five-word phrases mostly occur in the reference review.

    A field is flagged when more than `threshold` of its five-word phrases appear anywhere in the
    reference's text fields, so a pasted passage is caught even after light edits or when it is
    moved to a different field. Quotations and bibliographic fields (QUOTED_FIELDS) are skipped.
    """
    ref_phrases: set = set()
    for _, t in _text_fields(reference):
        ref_phrases |= _shingles(t)
    hits = []
    for path, text in _text_fields(data):
        leaf = re.sub(r"\[\d+\]$", "", path).rsplit(".", 1)[-1]
        if leaf in QUOTED_FIELDS or _words(text) < 12:
            continue
        mine = _shingles(text)
        if mine and len(mine & ref_phrases) / len(mine) > threshold:
            hits.append(path)
    return hits


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lines(text: str) -> str:
    return " ".join(str(text or "").split())


def render(data: dict, source_sha: str, problems: list[str]) -> str:
    p = data.get("paper") or {}
    out: list[str] = []
    out.append(f"# Review: {p.get('title', '')}")
    out.append("")
    out.append(f"- **Authors:** {p.get('authors', '')} · **arXiv:** {p.get('arxiv', '')} · **Venue of record:** {p.get('venue_of_record', '')}")
    out.append(f"- **Reviewed as:** {p.get('reviewed_as', '')}")
    out.append(f"- **Local copies:** `{p.get('pdf', '')}`, `{p.get('explainer', '')}`")
    out.append(f"- **What I read:** {_lines(p.get('what_i_read'))}")
    out.append(f"- **What I did not check:** {_lines(p.get('what_i_did_not_check'))}")
    out.append("")
    if problems:
        out.append(f"> **INCOMPLETE DRAFT:** {len(problems)} field(s) missing or invalid; run `review_form.py <file> --check`.")
        out.append("")
    out.append("## Summary")
    out.append("")
    out.append(_lines(data.get("summary")))
    out.append("")
    out.append(f"**Contribution type (as declared, read with its criteria):** {data.get('contribution_type', '')}")
    out.append("")
    out.append("## Strengths and weaknesses")
    out.append("")
    out.append("**Strengths**")
    out.append("")
    for i, s in enumerate(data.get("strengths") or [], 1):
        s = s or {}
        out.append(f"S{i}. {_lines(s.get('point'))} *({_lines(s.get('locator'))})*")
    out.append("")
    out.append("**Weaknesses**")
    out.append("")
    for i, w in enumerate(data.get("weaknesses") or [], 1):
        w = w or {}
        out.append(f"W{i} [{w.get('severity', '')}]. {_lines(w.get('point'))} *({_lines(w.get('locator'))})* "
                   f"**Would be resolved by:** {_lines(w.get('resolvable_by'))}")
    out.append("")
    out.append("## Ratings")
    out.append("")
    out.append("| Field | Score | Label |")
    out.append("|---|---:|---|")
    for name in SUB_SCORES:
        v = data.get(name)
        out.append(f"| {name.capitalize()} | {v if v is not None else '—'} | {SCALE_4.get(v, '—')} |")
    v = data.get("overall")
    out.append(f"| Overall | {v if v is not None else '—'} | {OVERALL.get(v, '—')} |")
    v = data.get("confidence")
    out.append(f"| Confidence | {v if v is not None else '—'} | {CONFIDENCE.get(v, '—')} |")
    out.append("")
    out.append("## Questions for the authors")
    out.append("")
    for i, q in enumerate(data.get("questions") or [], 1):
        q = q or {}
        out.append(f"Q{i}. {_lines(q.get('question'))} **My score would change if:** {_lines(q.get('would_change_my_score_if'))}")
    out.append("")
    lim = data.get("limitations") or {}
    out.append("## Limitations")
    out.append("")
    out.append(f"Adequately addressed: **{lim.get('adequately_addressed', '')}**. {_lines(lim.get('comment'))}")
    out.append("")
    eth = data.get("ethics") or {}
    out.append("## Ethics")
    out.append("")
    out.append(f"Flag for ethics review: **{eth.get('flag_for_ethics_review', '')}**. {_lines(eth.get('comment'))}")
    out.append("")
    out.append("## Justification of the overall score")
    out.append("")
    out.append(_lines(data.get("justification")))
    out.append("")
    out.append("## Claims and evidence (reviewer's working table)")
    out.append("")
    out.append("| # | Claim | Locator | Evidence | Verdict |")
    out.append("|---|---|---|---|---|")
    for i, c in enumerate(data.get("claims") or [], 1):
        c = c or {}
        out.append(f"| C{i} | {_lines(c.get('claim'))} | {_lines(c.get('locator'))} | {_lines(c.get('evidence'))} | {c.get('verdict', '')} |")
    out.append("")
    out.append("## Paper-checklist items verified by the reviewer")
    out.append("")
    out.append("| Item | Answer | Locator or reason |")
    out.append("|---|---|---|")
    for item in CHECKLIST_ITEMS:
        e = (data.get("checklist") or {}).get(item) or {}
        out.append(f"| {item.replace('_', ' ')} | {e.get('answer', '')} | {_lines(e.get('locator_or_reason'))} |")
    out.append("")
    out.append("## The paper scored against the critique rubric (`code/research/rubric.md`)")
    out.append("")
    out.append("| Dimension | Level (1–5) | Quoted evidence |")
    out.append("|---|---:|---|")
    for dim in RUBRIC_DIMS:
        e = (data.get("rubric") or {}).get(dim) or {}
        out.append(f"| {dim.replace('_', ' ')} | {e.get('score', '—')} | “{_lines(e.get('quote'))}” |")
    out.append("")
    c = data.get("conduct") or {}
    out.append("## Reviewer conduct")
    out.append("")
    out.append(f"- Conflict of interest: {_lines(c.get('conflict_of_interest'))}")
    out.append(f"- LLM use: {_lines(c.get('llm_use'))}")
    out.append(f"- Confidentiality: {_lines(c.get('confidentiality'))}")
    out.append("")
    out.append(f"<!-- review_form.py source_sha256={source_sha} -->")
    return "\n".join(out) + "\n"


def under_reference(path: Path) -> bool:
    try:
        path.resolve().relative_to((ROOT / "runs").resolve())
        return True
    except ValueError:
        return False


def render_is_current(rendered: Path, source_sha: str) -> bool:
    return rendered.exists() and f"source_sha256={source_sha}" in rendered.read_text(encoding="utf-8")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


SCORE_OF = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def recall(data: dict) -> dict:
    """Objection recall for each coder: full credit for yes, half for partial."""
    objections = data.get("objections") or []
    if not objections:
        raise ValueError("objections: list the published critique's objections")
    coders = sorted({k for o in objections for k in (o.get("anticipated") or {})})
    if not coders:
        raise ValueError("objections[*].anticipated: code each objection as yes/partial/no for at least one coder")
    result = {"n": len(objections), "coders": {}}
    for coder in coders:
        marks = []
        for i, o in enumerate(objections, 1):
            mark = str((o.get("anticipated") or {}).get(coder, "")).lower()
            if mark not in SCORE_OF:
                raise ValueError(f"objections[{i}].anticipated.{coder}: {mark!r} is not yes/partial/no")
            marks.append(SCORE_OF[mark])
        credit = sum(marks)
        strict = sum(1 for m in marks if m == 1.0)
        lo, hi = wilson(strict, len(marks))
        result["coders"][coder] = {"credit": credit, "recall": credit / len(marks),
                                   "strict_yes": strict, "wilson95_strict": (lo, hi)}
    recalls = [c["recall"] for c in result["coders"].values()]
    result["coder_range"] = (min(recalls), max(recalls))
    return result


def write_guarded(path: Path, text: str) -> None:
    if under_reference(path):
        raise SystemExit(f"refusing to write under runs/: "
                         "that directory holds the author's reference evidence; write to work/phd/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main_init(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="review_form.py init", description="write a blank review skeleton")
    ap.add_argument("path", nargs="?", type=Path, default=DEFAULT_YAML)
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    a = ap.parse_args(argv)
    if a.path.exists() and not a.force:
        print(f"{a.path} exists; refusing to overwrite (use --force)", file=sys.stderr)
        return 2
    if a.path.suffix.lower() == ".json":
        text = json.dumps(skeleton(), indent=2) + "\n"
    else:
        text = ("# Fill every field. Run review_form.py <this file> --check until it prints 'complete'.\n"
                "# Scales: quality/clarity/significance/originality 1-4; overall 1-6; confidence 1-5; rubric 1-5.\n"
                + yaml.safe_dump(skeleton(), sort_keys=False, allow_unicode=True))
    write_guarded(a.path, text)
    print(f"wrote {a.path}")
    return 0


def main_recall(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="review_form.py recall",
                                 description="objection recall of a review against a published critique")
    ap.add_argument("path", type=Path)
    a = ap.parse_args(argv)
    if (REFERENCE_OBJECTIONS.exists() and a.path.resolve() != REFERENCE_OBJECTIONS.resolve()
            and a.path.exists() and a.path.read_bytes().strip() == REFERENCE_OBJECTIONS.read_bytes().strip()):
        print(f"INCOMPLETE: {a.path} is identical to the author's coding "
              f"({REFERENCE_OBJECTIONS.relative_to(ROOT)}); code your own critique's objections")
        return 1
    r = recall(load(a.path))
    print(f"objections in the published critique: {r['n']}")
    for coder, c in r["coders"].items():
        lo, hi = c["wilson95_strict"]
        print(f"coder={coder:<10} credit={c['credit']:.1f}/{r['n']} recall={c['recall']:.3f} "
              f"strict_yes={c['strict_yes']}/{r['n']} wilson95(strict)=[{lo:.3f}, {hi:.3f}]")
    lo, hi = r["coder_range"]
    print(f"between-coder range of recall: {lo:.3f}–{hi:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "init":
        return main_init(argv[1:])
    if argv and argv[0] == "recall":
        return main_recall(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("review", type=Path, help="your filled review (.yaml/.yml/.json)")
    ap.add_argument("--check", action="store_true",
                    help="report missing fields, a stale render and copied text; write nothing")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="rendered Markdown path (default work/phd/review.md); '-' prints to stdout")
    a = ap.parse_args(argv)
    if not a.review.exists():
        print(f"INCOMPLETE: {a.review} does not exist; start with: review_form.py init {a.review}")
        return 1
    data = load(a.review)
    problems = check(data)
    sha = digest(a.review)
    if a.check:
        if a.out != "-" and not render_is_current(Path(a.out), sha):
            problems.append(f"render: {a.out} is missing or was rendered from a different version of "
                            f"{a.review.name}; run review_form.py {a.review} --out {a.out}")
        if REFERENCE_REVIEW.exists() and a.review.resolve() != REFERENCE_REVIEW.resolve():
            for path in copied_from_reference(data, load(REFERENCE_REVIEW)):
                problems.append(f"{path}: more than half of its 5-word phrases copy the reference review; "
                                "write your own words")
        if problems:
            print(f"INCOMPLETE: {len(problems)} problem(s) in {a.review}")
            for p in problems:
                print(f"  - {p}")
            return 1
        print(f"complete: {a.review} passes every check (render current: {a.out})")
        return 0
    text = render(data, sha, problems)
    if a.out == "-":
        sys.stdout.write(text)
    else:
        write_guarded(Path(a.out), text)
        print(f"wrote {a.out} ({len(text.split())} words){'; INCOMPLETE, see --check' if problems else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
