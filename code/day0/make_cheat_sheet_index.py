"""Render the program map from chapter headers; no third-party dependencies.

Print by default. --write replaces only the marked map in the cheat sheet;
--check exits nonzero if that map has drifted. Missing planned pages stay visible.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
START = "<!-- BEGIN GENERATED PROGRAM MAP -->"
END = "<!-- END GENERATED PROGRAM MAP -->"
PLANNED = {
    "00_START_HERE.md": ("Hub", "Start here", "Choose your starting path and Day 0 preparation."),
    "00b_diagnostic.md": ("Diagnostic", "Entry diagnostic", "Find prerequisite gaps before choosing a learning path."),
    "00_primer_linux_bash.md": ("Day 0", "Linux and Bash", "Navigate files and run commands on the laptop and Spark."),
    "00_primer_python_uv.md": ("Day 0", "Python and uv", "Choose the project interpreter and manage its packages."),
    "00_primer_git.md": ("Day 0", "Git", "Inspect changes and preserve recoverable source revisions."),
    "00_primer_docker_compose.md": ("Day 0", "Docker and Compose", "Understand images, containers, mounts and service configuration."),
    "00_primer_gpu_quickstart.md": ("Day 0", "GPU quickstart", "Identify the Spark stack and launch bounded work under its lock."),
    "00_primer_math.md": ("Day 0", "Math", "Prepare the notation and arithmetic used by the tutorial."),
    "00_primer_graphing.md": ("Day 0", "Graphing", "Read axes and turn measurements into interpretable plots."),
    "00_bash_fluency.md": ("Day 0 course", "Bash fluency", "Full course; operate-the-machine gate: Bash ladder level 3."),
    "00_linux_mastery.md": ("Day 0 course", "Linux mastery", "Full course; operate-the-machine gate: Linux ladder level 3."),
    "00_primer_python.md": ("Day 0", "Python programming", "Learn values, control flow, functions and small programs."),
    "00_primer_c.md": ("Day 0", "C programming", "Prepare compiled-program and memory vocabulary for CUDA."),
    "00_primer_cuda.md": ("Day 0", "CUDA", "Connect host code, GPU kernels and device memory."),
    "00_primer_nvidia.md": ("Day 0", "NVIDIA", "Distinguish hardware, drivers, runtimes and tools."),
    "00_primer_internet.md": ("Day 0", "Internet", "Understand addresses, ports and remote connections."),
    "00_primer_linux_systems.md": ("Day 0", "Linux systems", "Understand processes, permissions, resources and services."),
    "00_cheat_sheet.md": ("Reference", "Whole-program cheat sheet", "Find commands, formulas, evidence and workflows across the program."),
    "38_study_guide.md": ("38", "Study guide", "Choose a path, check progression gates and revisit the skills matrix."),
}


def clean(value: str) -> str:
    """Keep source text, but remove links/formatting and escape table pipes."""
    value = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", value)
    return value.replace("`", "").replace("**", "").replace("|", "&#124;").strip()


def header(text: str) -> tuple[str, dict[str, str]]:
    title = ""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("## ") or line.strip() == "---":
            break
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        # Supports both chapter blockquotes and compact Day 0 header blocks.
        for match in re.finditer(r"\*\*(Goal|Code|Time|You need|Deep dive):\*\*\s*(.*?)(?=\s*·\s*\*\*|$)", line):
            fields[match[1]] = match[2].strip()
        if "Time:" in line and "Time" not in fields:
            fields["Time"] = line.split("Time:", 1)[1].split("·", 1)[0].strip(" *")
    return title, fields


def part(number: str) -> str:
    n = int(re.match(r"\d+", number)[0])
    if n <= 13:
        return "I"
    if n <= 26 or n == 35:
        return "II"
    if n <= 34:
        return "III"
    if n <= 38:
        return "IV"
    if n <= 46:
        return "V"
    return "VI"


def render(tutorial: Path) -> str:
    rows = []
    files = {p.name: p for p in tutorial.glob("*.md")}
    for name in files.keys() | PLANNED.keys():
        exists = name in files
        title, fields = header(files[name].read_text()) if exists else ("", {})
        chapter = re.match(r"Chapter\s+(\d+[a-z]?):\s*(.*)", title)
        if name in PLANNED:
            number, fallback_title, fallback_goal = PLANNED[name]
            title = chapter[2] if chapter else (title or fallback_title)
            group = part(number) if number.isdigit() else "Preparation"
            sort = (1, int(number), "") if number.isdigit() else (0, list(PLANNED).index(name), "")
        elif chapter:
            number, title = chapter.groups()
            group = part(number)
            fallback_goal = "See the chapter sections; no Goal field in header."
            sort = (1, int(re.match(r"\d+", number)[0]), number.lstrip("0123456789"))
        else:
            number, group = "Guide", "Preparation"
            fallback_goal = "Additional tutorial guide; inspect its header for scope."
            sort = (0, 100, name)
        goal = clean(fields.get("Goal", fallback_goal))
        words = goal.split()
        if len(words) > 12:
            goal = " ".join(words[:12]) + " …"
        raw_code = fields.get("Code", "")
        paths = re.findall(r"`([^`]+)`", raw_code)
        links = re.findall(r"\]\(\.\./(code/[^)]+)\)", raw_code)
        code = clean((links or paths or ["—"])[0])
        # A header can contain a brace family rather than one executable.
        code = f"`{code}`" if raw_code else code
        time = clean(fields.get("Time", "—"))
        if time != "—":
            time = time.split(" hours", 1)[0] + " h" if " hours" in time else time
        state = "" if exists else " **[planned; absent]**"
        label = f"[{clean(title)}]({name})" if exists else f"{clean(title)} (`{name}`)"
        rows.append((sort, f"| {group} | {number} | {label}{state} | {goal} | {code} | {time} |"))
    preface = (
        "> **Day 0 box.** Use the primers for the fast path. The full-course path uses "
        "both ladders: Bash level 3 in `00_bash_fluency.md` and Linux level 3 in "
        "`00_linux_mastery.md` for the study guide’s operate-the-machine gate. "
        "Planned rows are navigation commitments, not delivered lessons.\n\n"
        "Parts: I foundations/original Transformer; II deeper mechanisms/extensions; III Linux/Spark/cloud; IV experiments/capstone; V going deeper; VI becoming a researcher. Available header fields are copied below; missing Day 0 purposes use the assigned scope. "
        "Long goals are clipped, not rewritten. Hours are header estimates, not measured "
        "completion times; missing estimates stay ‘—’. Part boundaries follow "
        "`AUTHORING.md`; Chapter 35 is the Part II addendum.\n\n"
    )
    return preface + "| Part | Number | Title / page | One-line purpose | Code entry from header | Hours / header time |\n|---|---|---|---|---|---|\n" + "\n".join(row for _, row in sorted(rows)) + "\n"


def replace_map(text: str, table: str) -> str:
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("Expected exactly one ordered pair of program-map markers")
    before, rest = text.split(START)
    if END not in rest:
        raise ValueError("Program-map markers are reversed")
    _, after = rest.split(END)
    return before + START + "\n\n" + table + "\n" + END + after


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    table = render(args.root / "tutorial")
    if args.write or args.check:
        sheet = args.root / "tutorial/00_cheat_sheet.md"
        original = sheet.read_text()
        updated = replace_map(original, table)
        if args.check:
            print("Program map is current." if original == updated else "Program map has drifted; run --write.")
            return int(original != updated)
        sheet.write_text(updated)
    else:
        print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
