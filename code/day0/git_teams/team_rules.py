#!/usr/bin/env python3
"""Small, tested models of team rules: CODEOWNERS, commit messages and versions.

These are teaching models written from the documentation cited in
tutorial/00_git_for_teams_and_enterprises.md. They are not GitHub's code.
Importing this module has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ---- CODEOWNERS -------------------------------------------------------------
# GitHub: "the last matching pattern takes the most precedence"; patterns follow
# most .gitignore rules, but "!" negation, "[ ]" ranges and "\#" escapes do not work.


@dataclass(frozen=True)
class OwnerRule:
    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern
    children_only: bool  # pattern ends in "/*": direct children only


def _pattern_to_regex(pattern: str) -> tuple[re.Pattern, bool]:
    """Translate one CODEOWNERS path pattern into a regular expression.

    * a pattern with no "/" except a trailing one matches at any depth;
    * a pattern with a leading or inner "/" is anchored at the repository root;
    * "*" matches within one path segment, "**" across segments, "?" one character.
    """
    if any(ch in pattern for ch in "![]") or "\\#" in pattern:
        raise ValueError(f"unsupported CODEOWNERS syntax: {pattern!r}")
    directory = pattern.endswith("/")
    body = pattern.rstrip("/") if directory else pattern
    anchored = "/" in body
    body = body.lstrip("/")
    children_only = body.endswith("/*") and "**" not in body
    out, i = [], 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?"); i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*"); i += 3
        elif body.startswith("**", i):
            out.append(".*"); i += 2
        elif body[i] == "*":
            out.append("[^/]*"); i += 1
        elif body[i] == "?":
            out.append("[^/]"); i += 1
        else:
            out.append(re.escape(body[i])); i += 1
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + "".join(out)), children_only


def parse_codeowners(text: str) -> list[OwnerRule]:
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        owners = []
        for tok in tokens[1:]:
            if tok.startswith("#"):
                break  # the rest of the line is a comment
            owners.append(tok)
        regex, children_only = _pattern_to_regex(tokens[0])
        rules.append(OwnerRule(number, tokens[0], tuple(owners), regex, children_only))
    return rules


def rule_matches(rule: OwnerRule, path: str) -> bool:
    """True if the rule's pattern matches the file path or a directory above it."""
    path = path.strip("/")
    if rule.regex.fullmatch(path):
        return True
    if rule.children_only:
        return False
    parts = path.split("/")
    return any(rule.regex.fullmatch("/".join(parts[:k])) for k in range(1, len(parts)))


def owners_for(path: str, codeowners_text: str) -> tuple[tuple[str, ...], int | None]:
    """Return (owners, line number) of the LAST matching rule, or ((), None)."""
    winner = None
    for rule in parse_codeowners(codeowners_text):
        if rule_matches(rule, path):
            winner = rule
    return (winner.owners, winner.line) if winner else ((), None)


# ---- Conventional Commits ---------------------------------------------------
HEADER = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<desc>\S.*)$")


def parse_commit_message(message: str) -> dict:
    """Parse a Conventional Commits 1.0.0 header; raise ValueError if it does not fit."""
    lines = message.splitlines()
    m = HEADER.match(lines[0] if lines else "")
    if not m:
        raise ValueError(f"not a conventional commit header: {lines[0] if lines else ''!r}")
    if len(lines) > 1 and lines[1].strip():
        raise ValueError("the body must be separated from the header by a blank line")
    breaking = bool(m["bang"]) or any(
        ln.startswith(("BREAKING CHANGE:", "BREAKING-CHANGE:")) for ln in lines[1:])
    return {"type": m["type"], "scope": m["scope"], "breaking": breaking,
            "description": m["desc"]}


def bump_for(messages: list[str]) -> str | None:
    """The SemVer bump implied by a list of commit messages: major, minor, patch or None."""
    level = None
    for msg in messages:
        info = parse_commit_message(msg)
        if info["breaking"]:
            return "major"
        if info["type"] == "feat":
            level = "minor"
        elif info["type"] == "fix" and level is None:
            level = "patch"
    return level


# ---- Semantic Versioning ----------------------------------------------------
SEMVER = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
                    r"(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")


def parse_version(text: str) -> tuple[int, int, int, str | None]:
    m = SEMVER.match(text)
    if not m:
        raise ValueError(f"not a semantic version: {text!r}")
    return int(m[1]), int(m[2]), int(m[3]), m[4]


def version_key(text: str):
    """Sort key: a pre-release sorts before the release with the same numbers."""
    major, minor, patch, pre = parse_version(text)
    if pre is None:
        return (major, minor, patch, 1, ())
    ids = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split("."))
    return (major, minor, patch, 0, ids)


def bump(version: str, level: str) -> str:
    major, minor, patch, _ = parse_version(version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(level)
