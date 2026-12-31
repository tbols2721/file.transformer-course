"""Check a reader calendar's completion, not the truth of venue deadlines."""
from pathlib import Path
import datetime as dt
import re

ROOT = Path(__file__).resolve().parents[3]


def check(path: Path) -> list[str]:
    if not path.is_file():
        return ["missing reader calendar; copy templates/conference_calendar.md"]
    text = path.read_text()
    errors = []
    if re.search(r"_{3,}|\{\{.*?\}\}|\b(?:TODO|TBD)\b", text):
        errors.append("fill the calendar's plan placeholders")
    note = re.search(r"^Verification: (\d{4}-\d{2}-\d{2}) — (.+)$", text, re.M)
    if note is None:
        errors.append("add Verification: YYYY-MM-DD — what you checked and any unresolved dates")
    else:
        try:
            dt.date.fromisoformat(note[1])
        except ValueError:
            errors.append("verification date is not a valid date")
        if len(note[2].split()) < 10:
            errors.append("describe your source checks and unresolved dates in at least ten words")
    plan = text.partition("## Your plan")[2]
    rows = [line for line in plan.splitlines() if line.startswith("|")]
    filled = [line for line in rows[2:] if len(line.strip("|").split("|")) == 5
              and all(cell.strip() for cell in line.strip("|").split("|"))]
    if not filled:
        errors.append("add a complete five-column row under ## Your plan")
    return errors


if __name__ == "__main__":
    errors = check(ROOT / "work/phd/conference_calendar.md")
    for error in errors:
        print("FAIL: " + error)
    if not errors:
        print("PASS: calendar completion; manually verify every deadline against its source")
    raise SystemExit(bool(errors))
