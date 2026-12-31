"""repo_tools.py -- a TEACHING MODEL of GitHub CODEOWNERS matching, used to work out who
must approve a pull request.

Simplified pattern rules (enough for the example file; GitHub's full syntax follows
.gitignore rules with some exceptions -- see the about-code-owners page):
* ``*`` matches every file;
* a pattern starting with ``/`` is anchored at the repository root;
* a pattern ending with ``/`` matches everything inside that directory;
* otherwise the pattern is matched with shell wildcards against the whole path and
  against the file name.
The LAST matching line decides the owners, as GitHub documents.

Importing this module has no side effects.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path


def parse_codeowners(text: str) -> list[tuple[str, list[str]]]:
    rules = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            pattern, *owners = line.split()
            rules.append((pattern, owners))
    return rules


def matches(pattern: str, path: str) -> bool:
    path = path.lstrip("/")
    if pattern == "*":
        return True
    anchored = pattern.startswith("/")
    pat = pattern.lstrip("/")
    if pat.endswith("/"):
        return path.startswith(pat) if anchored else ("/" + path).find("/" + pat) >= 0
    if anchored:
        return fnmatch.fnmatchcase(path, pat)
    return fnmatch.fnmatchcase(path, pat) or fnmatch.fnmatchcase(Path(path).name, pat)


def owners_for(path: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    owners: list[str] = []
    for pattern, who in rules:          # later lines override earlier ones
        if matches(pattern, path):
            owners = who
    return owners


def required_reviews(changed: list[str], rules) -> dict[str, list[str]]:
    """For each changed file, the set of code owners from which at least one approval is needed."""
    return {f: owners_for(f, rules) for f in changed}
