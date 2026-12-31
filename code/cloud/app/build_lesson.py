#!/usr/bin/env python3
"""Build tutorial/00_aws_applications_from_zero.md from lesson_src/lesson.src.md.

The source holds the prose. Code, outputs and citations are pulled in by
placeholders, so the lesson cannot quote something that is not in the repository:

    {{item:NAME}}            the item's script, the command that runs it, and its recorded output
    {{file:PATH}}            a whole file under code/cloud/app, fenced by type
    {{func:PATH:NAME}}       one function or class from a Python file
    {{text:PATH}}            a recorded text file under the evidence directory, fenced
    {{src:KEY}}              a "[from docs]" link to a page listed in lesson_src/sources.py
    {{list}}                 what app_steps.py --list prints
    {{sources}}              the Sources lists, built from the citations actually used

    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/build_lesson.py            # write the lesson
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/build_lesson.py --check    # exit 1 if it is stale

Importing this module has no side effects.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = HERE / "lesson_src" / "lesson.src.md"
LESSON = ROOT / "tutorial" / "00_aws_applications_from_zero.md"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "lesson_src"))

FENCE = {".py": "python", ".tf": "hcl", ".tfvars": "hcl", ".tfbackend": "hcl", ".yml": "yaml", ".yaml": "yaml", ".json": "json"}
PLACEHOLDER = re.compile(r"\{\{(item|file|func|text|src|sources|list):?([^}]*)\}\}")
RUN = "OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --item {name}"


def function_source(path: Path, name: str) -> str:
    """The source lines of one top-level function or class (decorators included)."""
    text = path.read_text()
    for node in ast.parse(text).body:
        if getattr(node, "name", None) == name:
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            return "\n".join(text.splitlines()[start - 1:node.end_lineno]) + "\n"
    raise KeyError(f"{name} not found in {path}")


def link(rel: str) -> str:
    return f"[`{rel}`](../code/cloud/app/{rel})"


def cite(key: str) -> str:
    import sources
    title, url, _ = sources.SOURCES[key]
    return f"**[from docs]** [{title}]({url}) (accessed {sources.ACCESSED})"


def expand(kind: str, arg: str) -> str:
    import app_steps
    if kind == "item":
        path = app_steps.item_path(arg)
        rel = f"items/{path.name}"
        return (f"File: {link(rel)}\n\n```python\n{path.read_text()}```\n\n**[run here]**\n\n```bash\n{RUN.format(name=arg)}\n```\n\n"
                f"**[run here]** Output:\n\n```text\n{app_steps.transcript(arg).read_text()}```")
    if kind == "file":
        path = HERE / arg
        return f"File: {link(arg)}\n\n```{FENCE.get(path.suffix, 'text')}\n{path.read_text()}```"
    if kind == "func":
        rel, name = arg.split(":")
        return f"From {link(rel)}:\n\n```python\n{function_source(HERE / rel, name)}```"
    if kind == "text":
        return f"```text\n{(app_steps.EVIDENCE / arg).read_text()}```"
    if kind == "src":
        return cite(arg)
    if kind == "list":
        return "".join(f"{name:<24} section {section:<3} items/{filename}\n" for name, filename, section in app_steps.ITEMS)
    raise KeyError(kind)


def sections_by_key(source: str) -> dict[str, list[str]]:
    """Which numbered section (or named block) each citation key is used in, in reading order."""
    used: dict[str, list[str]] = {}
    section = "introduction"
    for line in source.splitlines():
        heading = re.match(r"^## (\d+)\b", line)
        if heading:
            section = heading.group(1)
        elif line.startswith("## "):
            section = line[3:].strip().lower()
        for key in re.findall(r"\{\{src:([^}]+)\}\}", line):
            if section not in used.setdefault(key, []):
                used[key].append(section)
    return used


def sources_block(source: str) -> str:
    import sources
    used = sections_by_key(source)
    lines = []
    for n, (key, where) in enumerate(used.items(), start=1):
        title, url, _ = sources.SOURCES[key]
        places = ", ".join(f"§{w}" if w.isdigit() else w for w in where)
        lines.append(f"{n}. {title}. {sources.publisher(url)}. <{url}>. Accessed {sources.ACCESSED}. Used in: {places}.")
    return "\n".join(lines)


def sources_checked(source: str) -> str:
    """The text of runs/.../sources_checked.md: each URL, where it is used, and the supporting phrase."""
    import sources
    used = sections_by_key(source)
    out = ["# Sources checked for \"Build and ship an AI application on AWS\"", "",
           f"This inventory retains the original {sources.ACCESSED} source record and adds the repair citations.",
           "The outside-review disposition identifies pages reopened during the repair. Each entry gives the URL and the sections",
           "that rely on it, and the sentence or phrase on the page that supports the claim. A phrase that starts",
           "with \"paraphrase:\" is a summary of the page, not a quotation. Three dots mark text left out.", ""]
    for n, (key, where) in enumerate(used.items(), start=1):
        title, url, quote = sources.SOURCES[key]
        out += [f"## {n}. {title}", "", f"- URL: <{url}>", f"- Used in: {', '.join(where)}", f"- Supports: {quote}", ""]
    return "\n".join(out)


def build(source: str | None = None) -> str:
    source = SRC.read_text() if source is None else source

    def replace(match: re.Match) -> str:
        kind, arg = match.group(1), match.group(2)
        return sources_block(source) if kind == "sources" else expand(kind, arg)

    return PLACEHOLDER.sub(replace, source)


def main(argv: list[str]) -> int:
    text = build()
    if "--check" in argv:
        same = LESSON.exists() and LESSON.read_text() == text
        print("lesson is up to date" if same else "lesson is STALE: run build_lesson.py")
        return 0 if same else 1
    LESSON.write_text(text)
    import app_steps
    source_record = app_steps.REVIEW_EVIDENCE / "sources_checked.md"
    record = sources_checked(SRC.read_text())
    if source_record.exists():
        if source_record.read_text() != record:
            raise RuntimeError("source evidence changed: choose a new evidence filename before rebuilding")
    else:
        source_record.write_text(record)
    print(f"wrote {LESSON.relative_to(ROOT)} ({len(text.splitlines())} lines) and sources_checked.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
