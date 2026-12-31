"""Turn every chapter's "✅ Check yourself" Q&A and whiteboard tasks into an Anki deck.

Chapter 38 (study guide) §38.5. The output is a tab-separated text file that Anki
(2.1.55 or newer) imports with File → Import, no add-on needed:

    .venv/bin/python code/research/anki_export.py                 # writes work/skills/anki/tutorial_deck.txt
    .venv/bin/python code/research/anki_export.py --stats         # per-file card counts, no file written
    .venv/bin/python code/research/anki_export.py --only 06 08 15 # a deck for a few chapters

What it does, step by step:
1. Reads each tutorial/*.md file as text (it never imports or executes chapter code).
2. Finds the "✅ Check yourself" heading and collects the numbered items that follow it,
   up to the next heading or the "Next:" line.
3. Keeps the original inline splits and card fronts, then fills missing backs from
   attached worked-solution blocks, matching numbered answer lists, explicitly
   labelled Check answers, or an inline answer followed by explanation. Ambiguous
   or absent answers keep the original "Answer in ..." back.
4. Finds whiteboard tasks ("Whiteboard task: ...", "**Whiteboard, from memory:** ...") in the
   🗣 Speak blocks and makes one card each; the back tells you how to check yourself.
5. Converts $...$ / $$...$$ to Anki's MathJax delimiters \\(...\\) / \\[...\\], replaces tabs and
   newlines (which would break the TSV), and writes a header Anki reads as import settings.

Tags: `chNN` (the file's chapter key), `check` or `whiteboard`, and `part_<name>`.
The `guid` column (a stable hash of file + kind + question) lets a re-import update cards
instead of duplicating them.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = ROOT / "tutorial"
DEFAULT_OUT = ROOT / "work" / "skills" / "anki" / "tutorial_deck.txt"

HEADING = re.compile(r"^#{1,4}\s")
ITEM = re.compile(r"^\s{0,3}(\d+)[.)]\s+(.*)$")
BOLD_ITEM = re.compile(r"^\s{0,3}\*\*(\d+)[.)]\s+(.*)$")  # `**1. Question?** answer` (Chapter 28c)
WHITEBOARD = re.compile(
    r"\**\s*(?:\(\d\)\s*|\d\.\s*)?Whiteboard(?: task| \(from memory[^)]*\)|, from memory)?\s*[:.]\s*\**\s*(?P<task>.+)"
)
# Phrases that end the task proper and start generic spaced-practice advice.
WB_STOP = re.compile(
    r"\s+(?:Repeat tomorrow|Revisit it|Revisit tomorrow|Do it from memory|Check against|Keep the prompt)\b.*$"
)


@dataclass(frozen=True)
class Card:
    source: str  # file name, e.g. 06_attention_intuition.md
    kind: str  # "check" or "whiteboard"
    front: str
    back: str

    @property
    def key(self) -> str:
        return chapter_key(self.source)

    @property
    def guid(self) -> str:
        h = hashlib.sha1(f"{self.source}|{self.kind}|{self.front}".encode()).hexdigest()
        return h[:16]


def chapter_key(filename: str) -> str:
    """'06_attention_intuition.md' -> 'ch06'; '27b_networking...' -> 'ch27b'; Day 0 files -> 'd0_<slug>'."""
    stem = Path(filename).stem
    if stem.startswith("00_") and not stem.startswith("00_foundations"):
        return "d0_" + stem[3:]
    m = re.match(r"(\d+[a-z]?)_", stem)
    return f"ch{m.group(1)}" if m else stem


def part_of(filename: str) -> str:
    key = chapter_key(filename)
    if key.startswith("d0_"):
        return "day0"
    m = re.match(r"ch(\d+)", key)
    n = int(m.group(1)) if m else -1
    for lo, hi, name in ((0, 13, "I"), (14, 26, "II"), (27, 35, "III"), (36, 38, "IV"), (39, 46, "V"), (47, 55, "VI")):
        if lo <= n <= hi:
            return name
    return "other"


def strip_code_fences(lines: list[str]) -> list[str]:
    """Blank out fenced code so a numbered line inside a code block is never read as an item."""
    out, fence = [], None
    for line in lines:
        s = line.strip()
        if fence is None and (s.startswith("```") or s.startswith("~~~")):
            fence = s[:3]
            out.append("")
            continue
        if fence is not None:
            if s.startswith(fence):
                fence = None
            out.append("")
            continue
        out.append(line)
    return out


def check_yourself_items(text: str) -> list[str]:
    """Return the raw text of each numbered item under every '✅ Check yourself' heading."""
    return [item for _, _, item in _check_yourself_entries(text)]


def _check_yourself_entries(text: str) -> list[tuple[int, int, str]]:
    """The legacy extraction, with source line and item number for answer pairing.

    Keep even old answer-list and bibliography rows: removing or rewriting them
    would change an existing deck's identities. The supplemental parser below
    only supplies answers to actual question rows.
    """
    lines = strip_code_fences(text.splitlines())
    items: list[tuple[int, int, str]] = []
    i = 0
    while i < len(lines):
        if HEADING.match(lines[i]) and "Check yourself" in lines[i]:
            current: list[str] | None = None
            j = i + 1
            while j < len(lines):
                line = lines[j]
                if HEADING.match(line) or line.startswith("Next:"):
                    break
                m = ITEM.match(line)
                mb = BOLD_ITEM.match(line)
                if m or mb:
                    if current:
                        items.append((start, number, " ".join(current)))
                    start, number = j, int((m or mb).group(1))
                    current = [m.group(2).strip()] if m else ["**" + mb.group(2).strip()]
                elif current is not None:
                    if line.strip() == "":
                        items.append((start, number, " ".join(current)))
                        current = None
                    elif not line.lstrip().startswith(("|", ">")):
                        current.append(line.strip())
                j += 1
            if current:
                items.append((start, number, " ".join(current)))
            i = j
        else:
            i += 1
    return items


def split_qa(item: str) -> tuple[str, str]:
    """Split one Check-yourself item into (question, answer); answer may be ''."""
    s = item.strip()
    if "**Answer:**" in s:  # `Question? **Answer:** text`
        q, a = s.split("**Answer:**", 1)
        return q.strip(), a.strip()
    m = re.match(r"^\*\*(.+?)\*\*\s*(.*)$", s)
    if m and m.group(2):  # `**Question?** answer` (answer sometimes italic)
        a = m.group(2).strip()
        if len(a) > 2 and a.startswith("*") and a.endswith("*") and not a.startswith("**"):
            a = a[1:-1].strip()
        return m.group(1).strip(), a
    if s.endswith("**"):  # `Question? **bold answer**`
        k = s.rfind("**", 0, len(s) - 2)
        if k > 0:
            return s[:k].strip(), s[k + 2 : -2].strip()
    if s.endswith(")*"):
        k = s.rfind("*(")
        if k > 0:
            return s[:k].strip(), s[k + 2 : -2].strip()
    if s.endswith("*") and not s.endswith("**"):
        # the last single '*' that opens a run reaching the final '*'
        m = re.search(r"(?<![*\\])\*(?!\*)([^*]+)\*$", s)
        if m and m.start() > 0:
            return s[: m.start()].strip(), m.group(1).strip()
    return s, ""


DETAILS = re.compile(
    r"\s*<details\b[^>]*>\s*<summary\b[^>]*>(.*?)</summary>(.*?)</details>\s*",
    re.DOTALL | re.IGNORECASE,
)
CHECK_ANSWER = re.compile(r"^\s{0,3}\*\*Check (\d+)[.)]\*\*\s*(.*)$")


def _answer_list(body: str, marker: re.Pattern[str]) -> list[tuple[int, str]]:
    """Read complete answer spans; fences hide markers, never answer content."""
    lines = body.splitlines()
    starts = [(i, m) for i, line in enumerate(strip_code_fences(lines))
              if (m := marker.match(line))]
    if not starts or any(line.strip() for line in lines[:starts[0][0]]):
        return []
    answers = []
    for k, (i, m) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        answer = "\n".join([m.group(2), *lines[i + 1:end]]).strip()
        if not answer:
            return []
        answers.append((int(m.group(1)), answer))
    return answers


def _pair_details(pending: list[tuple[int, int, str]], summary: str, body: str) -> dict[int, str]:
    """Require a single attached solution, or unique numbers in matching order."""
    if not pending or not body.strip() or not re.search(r"\b(?:answers?|solutions?)\b", summary, re.I):
        return {}
    numbers = [number for _, number, _ in pending]
    if len(numbers) != len(set(numbers)):
        return {}
    explicit = _answer_list(body, CHECK_ANSWER)
    if explicit:
        # Labels such as **Check 1.** can identify a subset of the question list.
        answers = explicit
        wanted = [number for number, _ in answers]
        if [n for n in numbers if n in wanted] != wanted:
            return {}
    elif len(pending) == 1 and re.search(r"\b(?:answer|solution)\b", summary, re.I):
        # A single worked solution may itself contain numbered steps, tables,
        # several paragraphs, display math and code. Keep all of it.
        return {pending[0][0]: body.strip()}
    else:
        answers = _answer_list(body, ITEM)
        if [number for number, _ in answers] != numbers:
            return {}
    by_number = dict(answers)
    return {line: by_number[number] for line, number, _ in pending if number in by_number}


def supplemental_answers(text: str) -> dict[int, str]:
    """Find unambiguous answers without changing legacy fronts or inline backs.

    Source positions keep repeated questions and numbering local to their own
    check block. Only an immediately attached, labelled details block can supply
    separate answers; unrelated prose clears the pending question list.
    """
    raw = text.splitlines()
    lines = strip_code_fences(raw)
    entries = {line: (line, number, item) for line, number, item in _check_yourself_entries(text)}
    answers: dict[int, str] = {}
    pending: list[tuple[int, int, str]] = []
    active = in_item = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if HEADING.match(line) or line.startswith("Next:"):
            active = bool(HEADING.match(line) and "Check yourself" in line)
            pending = []
            in_item = False
        elif active and re.match(r"\s*<details\b", line, re.I):
            end = i
            while end < len(lines) and not re.search(r"</details>\s*$", lines[end], re.I):
                if end > i and (lines[end].startswith("Next:") or
                                (HEADING.match(lines[end]) and "Check yourself" in lines[end])):
                    break  # An unclosed solution cannot absorb the next check block.
                end += 1
            block = "\n".join(raw[i:end + 1])
            match = DETAILS.fullmatch(block)
            if match and not re.search(r"<details\b", match.group(2), re.I):
                answers.update(_pair_details(pending, *match.groups()))
            pending = []
            in_item = False
            i = end if end == len(lines) or re.search(r"</details>\s*$", lines[end], re.I) else end - 1
        elif active and re.match(r"\s*\*\*(?:Primary )?Sources\b", line, re.I):
            active = False  # Bibliography rows are not questions.
        elif active and i in entries:
            entry = entries[i]
            pending.append(entry)
            in_item = True
            # The old front includes this whole item. Keep it for GUID stability,
            # but copy the complete inline answer AND its following explanation.
            tail = re.search(r"\?\s+\*\((.+?)\)\*(\s+\S.*)$", entry[2])
            if tail and not split_qa(entry[2])[1]:
                answers[i] = tail.group(1) + tail.group(2)
        elif active:
            if not line.strip():
                in_item = False
            elif not in_item:
                pending = []
        i += 1
    return answers


def whiteboard_tasks(text: str) -> list[str]:
    tasks = []
    for line in strip_code_fences(text.splitlines()):
        m = WHITEBOARD.search(line)
        if not m:
            continue
        task = WB_STOP.sub("", m.group("task")).strip().strip("*").strip()
        if len(task) >= 25:
            tasks.append(task)
    return tasks


def to_mathjax(s: str) -> str:
    s = re.sub(r"\$\$(.+?)\$\$", r"\\[\1\\]", s)
    s = re.sub(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$(?!\$)", r"\\(\1\\)", s)
    return s


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\t", " ")).strip()


def cards_for_file(path: Path) -> list[Card]:
    text = path.read_text(encoding="utf-8")
    cards: list[Card] = []
    answers = supplemental_answers(text)
    for line, _, item in _check_yourself_entries(text):
        q, a = split_qa(item)
        if not a:
            a = answers.get(line, "")
        if not a:
            a = f"Answer in {path.name}, '✅ Check yourself' (and the section it points to)."
        cards.append(Card(path.name, "check", clean(q), clean(a)))
    for task in whiteboard_tasks(text):
        back = (
            "Do it from memory on paper, timed. Then open "
            f"{path.name} (🗣 Speak block) and score yourself with rubric B of code/research/rubrics.md."
        )
        cards.append(Card(path.name, "whiteboard", clean("Whiteboard: " + task), back))
    return cards


def collect(files: list[Path]) -> list[Card]:
    seen, cards = set(), []
    for f in files:
        for c in cards_for_file(f):
            if c.guid not in seen:  # identical duplicate item in one file
                seen.add(c.guid)
                cards.append(c)
    return cards


def render(cards: list[Card], mathjax: bool = True) -> str:
    head = [
        "#separator:tab",
        "#html:false",
        "#notetype:Basic",
        "#deck:Transformer tutorial",
        "#guid column:1",
        "#tags column:4",
    ]
    rows = []
    for c in cards:
        front = f"[{c.key}] {c.front}"
        back = c.back
        if mathjax:
            front, back = to_mathjax(front), to_mathjax(back)
        tags = f"{c.key} {c.kind} part_{part_of(c.source)}"
        rows.append("\t".join([c.guid, clean(front), clean(back), tags]))
    return "\n".join(head + rows) + "\n"


def select_files(only: list[str] | None) -> list[Path]:
    files = sorted(TUTORIAL.glob("*.md"))
    if only:
        wanted = {o.lstrip("ch") for o in only}
        files = [f for f in files if re.match(r"(\d+[a-z]?)_", f.name) and re.match(r"(\d+[a-z]?)_", f.name).group(1) in wanted]
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="TSV file to write (default work/skills/anki/tutorial_deck.txt)")
    ap.add_argument("--only", nargs="*", help="chapter numbers to include, e.g. 06 08 27b")
    ap.add_argument("--stats", action="store_true", help="print per-file counts and do not write the deck")
    ap.add_argument("--no-mathjax", action="store_true", help="keep $...$ instead of \\(...\\)")
    args = ap.parse_args(argv)

    files = select_files(args.only)
    cards = collect(files)
    kinds = Counter(c.kind for c in cards)
    no_answer = sum(1 for c in cards if c.kind == "check" and c.back.startswith("Answer in "))
    per_file = Counter(c.source for c in cards)
    if args.stats:
        for f in files:
            print(f"{per_file.get(f.name, 0):4d}  {f.name}")
    print(
        f"files={len(files)} cards={len(cards)} check={kinds['check']} "
        f"whiteboard={kinds['whiteboard']} check_without_inline_answer={no_answer} "
        f"files_without_cards={sum(1 for f in files if per_file.get(f.name, 0) == 0)}"
    )
    if not args.stats:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render(cards, mathjax=not args.no_mathjax), encoding="utf-8")
        print(f"wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
