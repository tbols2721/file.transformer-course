"""lesson_check.py -- prove that the code quoted in the Bedrock lesson runs as written.

* every ```python block in ``tutorial/00_bedrock_from_zero.md`` runs from the repository
  root in its own process, and its output must equal the ```text block that follows it
  (the runner is ``code/cloud/enterprise/lesson_snippets.py``, reused by import);
* a block whose first line starts with ``# not run`` is skipped: it shows code for a
  real account, which must never run here;
* every ```json block must parse as JSON and every ```hcl block as HCL.

    python code/cloud/bedrock/lesson_check.py            # check (exit 1 on a problem)
    python code/cloud/bedrock/lesson_check.py --fill     # author: rewrite the outputs

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LESSON = ROOT / "tutorial" / "00_bedrock_from_zero.md"
ENTERPRISE = ROOT / "code" / "cloud" / "enterprise"
if str(ENTERPRISE) not in sys.path:
    sys.path.append(str(ENTERPRISE))

import lesson_snippets  # noqa: E402

FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.S | re.M)


def fenced(kind: str, path: Path = LESSON) -> list[str]:
    """The body of every fenced block of one kind, in document order."""
    return [m.group(2) for m in FENCE.finditer(path.read_text()) if m.group(1) == kind]


def python_blocks(path: Path = LESSON) -> list[str]:
    return [m.group(2) for m, _ in lesson_snippets.blocks(path.read_text())]


def runnable(code: str) -> bool:
    return not code.lstrip().startswith("# not run")


def check_python(path: Path = LESSON, fill: bool = False) -> list[str]:
    return lesson_snippets.check(path, fill=fill)


def check_json(path: Path = LESSON) -> list[str]:
    problems = []
    for body in fenced("json", path):
        try:
            json.loads(body)
        except ValueError as exc:
            problems.append(f"json block does not parse ({exc}): {body[:80]!r}")
    return problems


def check_hcl(path: Path = LESSON) -> list[str]:
    import hcl2

    problems = []
    for body in fenced("hcl", path):
        try:
            hcl2.loads(body)
        except Exception as exc:  # the parser raises several types
            problems.append(f"hcl block does not parse ({type(exc).__name__}): {body[:80]!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fill", action="store_true", help="rewrite the ```text outputs from a fresh run")
    ap.add_argument("--lesson", default=str(LESSON))
    a = ap.parse_args(argv)
    path = Path(a.lesson)
    problems = check_python(path, fill=a.fill) + check_json(path) + check_hcl(path)
    for p in problems:
        print(p)
    blocks = python_blocks(path)
    print(f"{len(blocks)} python blocks ({sum(map(runnable, blocks))} run, "
          f"{len(blocks) - sum(map(runnable, blocks))} marked not run); "
          f"{len(fenced('json', path))} json blocks; {len(fenced('hcl', path))} hcl blocks; "
          f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
