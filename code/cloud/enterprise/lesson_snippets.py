"""lesson_snippets.py -- run every Python block in the enterprise lesson and compare its
output with the ```text block that follows it.

Rules the lesson follows:
* every ```python block runs from the repository root, as a separate process, with no
  network and with the dummy AWS environment set by the block itself;
* a block whose first line starts with "# not run" is skipped (it shows code for a real
  account, which must never run here);
* if the next fenced block after a Python block is ```text, that is the block's expected
  output and must match exactly.

    python code/cloud/enterprise/lesson_snippets.py            # check (exit 1 on mismatch)
    python code/cloud/enterprise/lesson_snippets.py --fill     # author: rewrite the outputs

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LESSON = ROOT / "tutorial" / "00_aws_terraform_git_enterprise.md"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.S | re.M)


def blocks(text: str):
    """Yield (python_match, text_match_or_None) pairs in document order."""
    found = list(FENCE.finditer(text))
    for i, m in enumerate(found):
        if m.group(1) != "python":
            continue
        nxt = found[i + 1] if i + 1 < len(found) else None
        between = text[m.end(): nxt.start()] if nxt else ""
        paired = nxt if nxt and nxt.group(1) == "text" and len(between.strip().splitlines()) <= 1 else None
        yield m, paired


def run_block(code: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONHASHSEED"] = "0"
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"snippet failed:\n{code}\n--- stderr ---\n{p.stderr}")
    return p.stdout


def check(path: Path = LESSON, fill: bool = False) -> list[str]:
    text = path.read_text()
    problems, out, pos = [], [], 0
    for py, txt in blocks(text):
        code = py.group(2)
        if code.lstrip().startswith("# not run"):
            continue
        got = run_block(code)
        if txt is None:
            continue
        if fill:
            out.append(text[pos:txt.start()])
            out.append(f"```text\n{got}```\n")
            pos = txt.end()
        elif txt.group(2) != got:
            line = text[:py.start()].count("\n") + 1
            problems.append(f"line {line}: output differs\n--- lesson ---\n{txt.group(2)}--- run ---\n{got}")
    if fill:
        out.append(text[pos:])
        path.write_text("".join(out))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--lesson", default=str(LESSON))
    a = ap.parse_args()
    problems = check(Path(a.lesson), fill=a.fill)
    for p in problems:
        print(p)
    n = sum(1 for _ in blocks(Path(a.lesson).read_text()))
    print(f"{n} python blocks; {len(problems)} mismatches")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
