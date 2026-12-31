"""Fill the {{SLOTS}} of a Chapter 54 template and print the result.

    python code/research/render_template.py [--whole] TEMPLATE.md KEY=VALUE [KEY=VALUE ...]

VALUE is read from a file when it names an existing file, otherwise used literally.
Unfilled slots are left visible as {{SLOT}} and listed on stderr, so nothing is silently blank.
When the template marks its pasteable part with two lines that are exactly `=====`
(as critique_prompt.md does), only the text between them is printed, so the output
can be pasted as is; --whole prints the entire filled template instead.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SLOT = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def slots(text: str) -> list[str]:
    seen: list[str] = []
    for s in SLOT.findall(text):
        if s not in seen:
            seen.append(s)
    return seen


def render(text: str, values: dict[str, str]) -> str:
    return SLOT.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def pasteable(text: str) -> str:
    """The part between the two `=====` marker lines, or the whole text if there are not exactly two."""
    lines = text.splitlines(keepends=True)
    marks = [i for i, line in enumerate(lines) if line.rstrip("\n") == "====="]
    if len(marks) != 2:
        return text
    return "".join(lines[marks[0] + 1:marks[1]])


def _value(v: str) -> str:
    p = Path(v)
    try:
        if p.is_file():
            return p.read_text(encoding="utf-8").rstrip("\n")
    except OSError:
        pass
    return v


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    whole = "--whole" in argv
    argv = [a for a in argv if a != "--whole"]
    text = Path(argv[0]).read_text(encoding="utf-8")
    if not whole:
        text = pasteable(text)
    values = {}
    for kv in argv[1:]:
        k, _, v = kv.partition("=")
        values[k] = _value(v)
    out = render(text, values)
    missing = [s for s in slots(out)]
    sys.stdout.write(out)
    if missing:
        print(f"unfilled slots: {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
