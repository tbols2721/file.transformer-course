#!/usr/bin/env python3
"""Run the named demonstrations of the Git lesson and print their transcripts.

Lesson: tutorial/00_git_for_teams_and_enterprises.md

Each demonstration is a standalone Python file in ``examples/``. The lesson
quotes every file verbatim and quotes its printed transcript. Each one builds
its own throwaway repositories under a new temporary directory, with Git's
global and system configuration replaced (see git_sandbox.py), and removes them
when it finishes.

Usage (from the repository root):
    .venv/bin/python code/day0/git_teams/git_steps.py --list
    .venv/bin/python code/day0/git_teams/git_steps.py --demo three-areas
    .venv/bin/python code/day0/git_teams/git_steps.py --demo all
    .venv/bin/python code/day0/git_teams/git_steps.py --save runs/git_teams_20261208/transcripts

Importing this module runs nothing.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXAMPLES = HERE / "examples"


def demos() -> dict[str, Path]:
    """Map demo name (e.g. 'three-areas') to its example file, in lesson order."""
    out = {}
    for path in sorted(EXAMPLES.glob("[ab][0-9][0-9]_*.py")):
        name = path.stem.split("_", 1)[1].replace("_", "-")
        out[name] = path
    return out


def run_demo(name: str, cwd: Path = ROOT, env: dict | None = None) -> str:
    """Run one demonstration in a fresh interpreter and return what it printed."""
    path = demos()[name]
    proc = subprocess.run([sys.executable, str(path)], cwd=cwd, capture_output=True,
                          text=True, env=env or dict(os.environ), timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"demo {name} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


# ---- the lesson's experiment: how many tests does bisect need? -------------------
TEST_SCRIPT = (
    "import os, sys\n"
    "rev = int(open('rev.txt').read())\n"
    "sys.exit(1 if rev >= int(os.environ['CULPRIT']) else 0)\n"
)


def bisect_experiment(sizes: list[int]) -> list[dict]:
    """For each history length N, plant the culprit at every position 2..N and count tests.

    Commit 1 is marked good and commit N bad, as in the lesson. One test is one
    `git bisect good` or `git bisect bad` decision made by `git bisect run`.
    """
    sys.path.insert(0, str(HERE))
    from git_sandbox import Sandbox
    rows = []
    for n in sizes:
        if n < 2:
            raise ValueError("a history needs at least two commits")
        box = Sandbox.create(prefix="git-bisect-exp-")
        try:
            repo = box.init("history")
            for rev in range(1, n + 1):
                repo.write("rev.txt", f"{rev}\n")
                repo.git("add", "rev.txt")
                repo.git("commit", "-q", "-m", f"Revision {rev}")
            test = box.root / "check.py"
            test.write_text(TEST_SCRIPT)
            ids = repo.git("rev-list", "--reverse", "HEAD").split()
            for culprit in range(2, n + 1):
                env = box.env() | {"CULPRIT": str(culprit)}
                for args in (["bisect", "start", ids[-1], ids[0]],
                             ["bisect", "run", sys.executable, "-B", str(test)]):
                    p = subprocess.run(["git", *args], cwd=repo.path, env=env,
                                       capture_output=True, text=True)
                    if p.returncode:
                        raise RuntimeError(p.stdout + p.stderr)
                log = repo.git("bisect", "log").splitlines()
                tests = sum(1 for line in log if line.startswith(("git bisect good", "git bisect bad")))
                found = repo.git("rev-parse", "refs/bisect/bad")
                repo.git("bisect", "reset")
                rows.append({"commits": n, "culprit": culprit, "tests": tests,
                             "correct": found == ids[culprit - 1]})
        finally:
            box.remove()
    return rows


def summarise(rows: list[dict]) -> list[str]:
    import math
    lines = ["commits  positions  tests_min  tests_mean  tests_max  ceil_log2(commits-1)  all_correct"]
    for n in sorted({r["commits"] for r in rows}):
        t = [r["tests"] for r in rows if r["commits"] == n]
        ok = all(r["correct"] for r in rows if r["commits"] == n)
        lines.append(f"{n:7d}  {len(t):9d}  {min(t):9d}  {sum(t) / len(t):10.2f}  {max(t):9d}  "
                     f"{math.ceil(math.log2(n - 1)) if n > 2 else 0:20d}  {ok}")
    return lines


# ---- the Build artefact check ---------------------------------------------------
PLAYBOOK_HEADERS = ("symptom", "what happened", "safe command", "how to verify")


def check_build(folder: Path) -> list[str]:
    """Return a list of problems with a reader's team-policy folder (empty = done)."""
    sys.path.insert(0, str(HERE))
    from team_rules import parse_codeowners
    problems = []
    owners = folder / "CODEOWNERS"
    playbook = folder / "playbook.md"
    if not owners.is_file():
        problems.append(f"missing {owners}")
    else:
        text = owners.read_text()
        example = (EXAMPLES / "b04_codeowners.py").read_text()
        try:
            rules = parse_codeowners(text)
        except ValueError as err:
            rules = []
            problems.append(f"CODEOWNERS uses unsupported syntax: {err}")
        if len(rules) < 4:
            problems.append("CODEOWNERS needs at least four rules")
        if rules and rules[0].pattern != "*":
            problems.append("start CODEOWNERS with a '*' fallback rule so every file has an owner")
        body = "\n".join(l for l in text.splitlines() if l.strip() and not l.startswith("#"))
        if body and body in example:
            problems.append("CODEOWNERS copies the lesson's example; write rules for your own layout")
    if not playbook.is_file():
        problems.append(f"missing {playbook}")
    else:
        rows = [l for l in playbook.read_text().splitlines() if l.strip().startswith("|")]
        header = rows[0].lower() if rows else ""
        if not all(h in header for h in PLAYBOOK_HEADERS):
            problems.append("playbook.md table needs columns: " + " | ".join(PLAYBOOK_HEADERS))
        if len(rows) - 2 < 6:
            problems.append("playbook.md needs at least six symptom rows")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list demonstration names")
    ap.add_argument("--demo", help="a demonstration name, or 'all'")
    ap.add_argument("--save", help="write every transcript to DIR/<name>.txt")
    ap.add_argument("--experiment", action="store_true", help="run the bisect-cost experiment")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--out", help="with --experiment: also write the per-run CSV here")
    ap.add_argument("--check-build", metavar="DIR", help="check your Build artefact folder")
    a = ap.parse_args(argv)
    names = list(demos())
    if a.experiment:
        rows = bisect_experiment(a.sizes)
        print("\n".join(summarise(rows)))
        if a.out:
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("commits,culprit,tests,correct\n" + "".join(
                f"{r['commits']},{r['culprit']},{r['tests']},{r['correct']}\n" for r in rows))
            print("wrote", out)
        return 0
    if a.check_build:
        problems = check_build(Path(a.check_build))
        print("\n".join(problems) if problems else "ok")
        return 1 if problems else 0
    if a.list or not (a.demo or a.save):
        for n in names:
            print(f"{n:20} {demos()[n].relative_to(ROOT)}")
        return 0
    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            (out / f"{n}.txt").write_text(run_demo(n))
            print("saved", out / f"{n}.txt")
        return 0
    chosen = names if a.demo == "all" else [a.demo]
    for n in chosen:
        if n not in demos():
            ap.error(f"unknown demo {n!r}; use --list")
        if len(chosen) > 1:
            print(f"===== {n} =====")
        print(run_demo(n), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
