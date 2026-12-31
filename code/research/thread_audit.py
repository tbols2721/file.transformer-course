#!/usr/bin/env python3
"""thread_audit.py -- score the researcher thread (🧠 🔬 🛠 🗣 📓) in every lesson.

The five blocks are specified in AUTHORING.md ("The researcher thread"). This
script checks, mechanically, whether each block does what the spec asks, so
that a human (or an agent) can go straight to the weak lessons:

  🧠 Think  - a research question, who asked it, and a blank "Prediction: ____"
              the reader fills in BEFORE the chapter shows the answer.
  🔬 Do     - hypothesis/prediction, a command the reader runs, a named metric,
              an error bar / variance source (seeds, interval, SD, range), and a
              falsifier ("what would change your mind"); output under
              work/.
  🛠 Build  - an artefact under work/ with a "done when" that is a
              runnable check (test -f / grep / python ... --check / pytest).
  🗣 Speak  - a 2-minute explanation, a whiteboard task, a 150-word abstract,
              and the senior-researcher follow-up question.
  📓 Act    - the log template, scoring the prediction, open questions, and the
              "Submit for critique" step (critique_prompt.md / rubric.md).

Usage:
    python code/research/thread_audit.py                 # table for all lessons
    python code/research/thread_audit.py --min 70        # only files scoring < 70
    python code/research/thread_audit.py --json out.json # machine-readable
    python code/research/thread_audit.py tutorial/19_*.md --verbose

Textbook courses (math/nn/cs/ml foundations) and Day 0 primers carry 🔬 + 📓
only (AUTHORING); they are scored on those two blocks. Files with no blocks at
all (hub, study guide, diagnostic, cheat sheet, 28c) are listed as "n/a".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = ROOT / "tutorial"

BLOCKS = {
    "think": "🧠",
    "do": "🔬",
    "build": "🛠",
    "speak": "🗣",
    "act": "📓",
}
HEADING_RE = re.compile(r"^#{2,4}\s*(🧠|🔬|🛠|🗣|📓)", re.M)

# Files that by convention carry only Do + Act.
TWO_BLOCK_PREFIXES = (
    "00_math_foundations_", "00_nn_foundations_", "00_cs_foundations_",
    "00_classical_ml_", "00_primer_", "00_bash_fluency", "00_linux_mastery",
    "00_tokenizer_build_", "00_writing_", "00_speech_to_text", "00_outside_courses", "00_git_and_github_",
)
# Files that carry no thread by design.
NO_THREAD = {
    "00_START_HERE.md", "38_study_guide.md", "00_diagnostic.md", "00b_diagnostic.md", "00_cheat_sheet.md",
    "28c_spark_command_patterns.md",
}

# ---- per-block checks: (label, regex, weight) ---------------------------------
CHECKS = {
    "think": [
        ("question stated", r"\?(\s|$)", 1),
        ("who asked / why (paper link)", r"explainers/|\(19\d\d|\(20\d\d|et al\.", 1),
        ("blank prediction line", r"Prediction:\s*_{2,}|Prediction:\s*\[\s*\]|Prediction:\s*<|write it in your log|before (continuing|reading|running)", 2),
    ],
    "do": [
        ("hypothesis / prediction", r"[Hh]ypothes|[Pp]redict", 1),
        ("command the reader runs", r"```(bash|sh|shell)[\s\S]*?(python|pytest|\.py|\.sh|make )[\s\S]*?```|`[^`]*\.venv/bin/python[^`]*`", 2),
        ("named metric", r"[Mm]etric|[Mm]easure|accuracy|loss|tok/s|seconds|perplexity|BLEU|latency|throughput|error rate|score", 1),
        ("error bar / variance source", r"error bar|standard deviation|\bSD\b|interval|\bCI\b|seeds?\b|variance|range (across|over)|±|bootstrap|spread", 2),
        ("falsifier (what would change your mind)", r"change (your|my|the reader'?s) mind|falsif|refut|would (count|be) (as )?(evidence )?against|disconfirm|if .{0,80}(then|,) (the|my|your) (claim|hypothesis|model) (is|was) wrong|wrong if", 2),
        ("output under work", r"work/", 1),
    ],
    "build": [
        ("artefact under work", r"work/", 1),
        ("done-when stated", r"[Dd]one when|done-when|Done:|DONE", 1),
        ("runnable check", r"test -[fsd]|grep -|--check|pytest|python[^\n]*check|wc -w|ls work|&& echo", 2),
        ("does not point reader at author evidence to copy", r"reference/|compare with|do not copy|your own", 1),
    ],
    "speak": [
        ("2-minute explanation", r"2-minute|two-minute|2 minute|two minute|120 seconds", 1),
        ("claim → why → evidence → caveat skeleton", r"[Cc]laim|[Ee]vidence|[Cc]aveat", 1),
        ("whiteboard task", r"[Ww]hiteboard|from memory|derive|draw", 1),
        ("150-word abstract", r"150", 1),
        ("senior-researcher follow-up question", r"senior|follow-up question|the question (a|an) (reviewer|researcher) (will|would) ask|push-?back|what (would|will) (a|the) (senior|reviewer|expert)", 2),
    ],
    "act": [
        ("log template fields", r"[Dd]ate|[Qq]uestion|[Pp]rediction|[Rr]esult|[Ss]urprise|[Nn]ext", 1),
        ("score the prediction", r"[Ss]cor(e|ing) (the|your) prediction|Prediction score|hit|near|miss", 1),
        ("open questions linked", r"[Oo]pen question|explainers/|Chapter \d", 1),
        ("submit for critique (critique_prompt / rubric)", r"critique_prompt|rubric\.md|[Ss]ubmit for critique|critique", 2),
        ("log under work", r"work/", 1),
    ],
}


def split_blocks(text: str) -> dict[str, str]:
    """Return {block_key: block_text} for each emoji heading found."""
    positions = [(m.start(), m.group(1)) for m in HEADING_RE.finditer(text)]
    out: dict[str, str] = {}
    # a block runs until the next heading of level <= its own, or the next emoji heading
    for i, (pos, emoji) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        # stop at the next "## " heading if it comes earlier (end of chapter section)
        m = re.search(r"^## (?!.*(🧠|🔬|🛠|🗣|📓))", text[pos + 1:end], re.M)
        if m:
            end = pos + 1 + m.start()
        key = {v: k for k, v in BLOCKS.items()}[emoji]
        out.setdefault(key, "")
        out[key] += text[pos:end]
    return out


def prediction_spoiled(text: str, think_block: str) -> bool:
    """Heuristic: the 🧠 block asks for a numeric prediction, and the same
    number (with the same unit/metric word) appears in the chapter text before
    the block. True = likely spoiled."""
    if not think_block:
        return False
    idx = text.find(think_block[:80])
    before = text[:idx] if idx > 0 else ""
    nums = re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|×|x|tok/s|ms|s\b|nats|GB/s|TFLOPS)", think_block)
    return any(n in before for n in nums)


def score_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    name = path.name
    if name in NO_THREAD:
        return {"file": name, "status": "n/a", "score": None, "missing": [], "blocks": {}}
    two = name.startswith(TWO_BLOCK_PREFIXES)
    wanted = ["do", "act"] if two else list(BLOCKS)
    blocks = split_blocks(text)
    got, total, missing = 0, 0, []
    per_block = {}
    for key in wanted:
        btext = blocks.get(key, "")
        checks = CHECKS[key]
        wsum = sum(w for _, _, w in checks)
        total += wsum
        if not btext:
            missing.append(f"{BLOCKS[key]} block absent")
            per_block[key] = {"present": False, "score": 0, "missing": [c[0] for c in checks]}
            continue
        hit = 0
        miss = []
        for label, rx, w in checks:
            if re.search(rx, btext):
                hit += w
            else:
                miss.append(label)
        per_block[key] = {"present": True, "score": round(100 * hit / wsum), "missing": miss,
                          "words": len(btext.split())}
        got += hit
        missing.extend(f"{BLOCKS[key]} {m}" for m in miss)
    spoiled = prediction_spoiled(text, blocks.get("think", "")) if not two else False
    if spoiled:
        missing.append("🧠 prediction likely spoiled (its number appears earlier in the chapter)")
    score = round(100 * got / total) if total else None
    if spoiled and score is not None:
        score = max(0, score - 10)
    return {"file": name, "status": "two-block" if two else "five-block", "score": score,
            "missing": missing, "blocks": per_block}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="lesson files (default: tutorial/*.md)")
    ap.add_argument("--min", type=int, default=101, help="only print files scoring below this")
    ap.add_argument("--json", help="write the full result to this JSON file")
    ap.add_argument("--verbose", action="store_true", help="print every missing item")
    a = ap.parse_args()
    files = [Path(f) for f in a.files] if a.files else sorted(TUTORIAL.glob("*.md"))
    rows = [score_file(p) for p in files]
    scored = [r for r in rows if r["score"] is not None]
    print(f"{'file':<62} {'kind':<10} {'score':>5}  missing")
    for r in rows:
        if r["score"] is None:
            if a.min > 100:
                print(f"{r['file']:<62} {'n/a':<10} {'-':>5}")
            continue
        if r["score"] >= a.min:
            continue
        miss = "; ".join(r["missing"]) if a.verbose else f"{len(r['missing'])} item(s)"
        print(f"{r['file']:<62} {r['status']:<10} {r['score']:>5}  {miss}")
    if scored:
        mean = sum(r["score"] for r in scored) / len(scored)
        weak = [r for r in scored if r["score"] < 70]
        print(f"\n{len(scored)} lessons scored; mean {mean:.1f}; {len(weak)} below 70")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
