"""pq_checks.py -- shared checks for the step-by-step layer added to the prereq/ lessons (2026-12-08).

The reader asked for the prerequisite course to be deepened "step by step even if it's painful": how to
think about each idea, how to say it, the mathematics by hand, the code line by line, pictures and
notebooks. A lesson that carries that layer has the line

    <!-- steps-layer: 2026-12-08 -->

near its top. For every such lesson this module checks four things:

1. Every runnable snippet reproduces. A snippet is written in the lesson as

       <!-- run:039-01 -->
       ```python
       print(2 + 3)
       ```
       <!-- out:039-01 -->
       ```text
       5
       ```

   It is run alone, in a new interpreter, in an empty temporary folder, and its standard output must
   equal the text block exactly. So every snippet is complete: it can be pasted into a new file as it is.
2. The depth audit: the labelled teaching blocks are present (see REQUIRED_LABELS and audit()).
3. Every picture the lesson shows exists, and the lesson's figure script draws it again.
4. The lesson's companion notebook is a jupytext pair, in step, executed, with no error output.

Nothing here writes inside the repository: snippets and figure scripts run in temporary folders.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREREQ = ROOT / "prereq"
FIGURES = PREREQ / "figures"
FIGURE_SCRIPTS = Path(__file__).resolve().parent / "figures"
NOTEBOOKS = ROOT / "notebooks" / "prereq_steps"
MARKER = "<!-- steps-layer: 2026-12-08 -->"

RUN_RE = re.compile(
    r"^<!-- run:(?P<id>[A-Za-z0-9_.-]+) -->\n```python\n(?P<code>.*?)\n```\n+"
    r"<!-- out:(?P=id) -->\n```text\n(?P<out>.*?)\n?```$",
    re.DOTALL | re.MULTILINE,
)
RUN_OPEN_RE = re.compile(r"^<!-- run:([A-Za-z0-9_.-]+) -->$", re.MULTILINE)

# Bold lead-ins the audit counts. Each starts a paragraph or a list, exactly as written here.
SAY = "**Say it aloud.**"
THINK = "**How to think about it.**"
HAND = "**By hand, every step.**"
PYTHON = "**In Python, line by line.**"
MISTAKE = "**Common mistake.**"
RESEARCH = "**Why a researcher cares.**"
PICTURE = "**Picture.**"
REQUIRED_LABELS = {SAY: 4, THINK: 4, HAND: 3, PYTHON: 3, MISTAKE: 2, RESEARCH: 1, PICTURE: 1}
MIN_RUN_BLOCKS = 4

# Sections the layer adds at the end of a lesson, in this order.
END_SECTIONS = ("## Thinking like a researcher", "## More practice, fully worked", "## Notebook", "## Sources")

# Scaffolding sections of the original course that need no "Step by step" subsection of their own.
SCAFFOLD = (
    "prerequisites", "learning goals", "mental model", "speaking the language", "translation practice",
    "exercises", "worked solutions", "checkpoint", "thinking like a researcher",
    "more practice, fully worked", "notebook", "sources",
)
STEP_HEADING = "### Step by step"
NO_STEPS = "<!-- steps: none needed -->"   # opt-out for a section with nothing to deepen; say why beside it


@dataclass(frozen=True)
class Block:
    """One runnable snippet of a lesson with the output the lesson shows for it."""
    ident: str
    code: str
    out: str


# Parts of the course outside prereq/lessons/ reuse small numbers (01, 02, ...), so their lesson numbers
# carry a prefix that says which part they belong to. The prefix keeps snippet ids, figure names, figure
# scripts and notebook names unique across the whole course.
PART_PREFIXES = {"neural_networks": "NN", "machine_learning": "ML", "documents": "DOC", "harness": "H",
                 "linux": "LX"}


def lesson_number(path: Path) -> str:
    """The identifier used in a lesson's snippet ids, figure names and notebook name.

    prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md         -> '039'
    prereq/research/neural_networks/04_gradient_audits_and_numerical_failures.md -> 'NN04'
    prereq/research/machine_learning/lessons/ml02_linear_regression_with_qr.md  -> 'ML02'
    prereq/documents/02_adam/TUTORIAL.md                                        -> 'DOC02'
    prereq/harness/lessons/001_state_machines_tools_and_evidence.md             -> 'H001'
    """
    path = Path(path)
    prefix = next((PART_PREFIXES[part] for part in path.parts if part in PART_PREFIXES), "")
    digits = re.match(r"[A-Za-z]*(\d+[a-z]?)_", path.name)
    if digits is None:                                   # TUTORIAL.md: the number is on the folder
        digits = re.match(r"(\d+[a-z]?)_", path.parent.name)
    if digits is None:
        return prefix + path.stem
    return prefix + digits.group(1)


def enhanced_lessons(root: Path = PREREQ) -> list[Path]:
    """Every Markdown file under prereq/ that carries the marker line."""
    found = []
    for path in sorted(root.rglob("*.md")):
        try:
            head = path.read_text(encoding="utf-8")[:1500]
        except (OSError, UnicodeDecodeError):
            continue
        if MARKER in head:
            found.append(path)
    return found


def blocks(text: str) -> list[Block]:
    return [Block(m["id"], m["code"], m["out"]) for m in RUN_RE.finditer(text)]


def run_snippet(code: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    """Run one snippet alone: new interpreter, empty temporary working folder, fixed environment."""
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "4", "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8", "COLUMNS": "100", "NO_COLOR": "1",
    })
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="prereq_step_") as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(code + "\n", encoding="utf-8")
        return subprocess.run([sys.executable, "-B", str(script)], cwd=tmp, env=env, text=True,
                              capture_output=True, timeout=timeout, check=False)


def _norm(text: str) -> list[str]:
    return [line.rstrip() for line in text.rstrip("\n").split("\n")]


def _lines(text: str) -> list[str]:
    """The lines of an output; no output at all is no lines, not one empty line."""
    return [] if text.strip() == "" else _norm(text)


def check_blocks(path: Path, workers: int = 4, same=None) -> list[str]:
    """Problems with a lesson's runnable snippets; an empty list means every snippet reproduces.

    Two output lines count as equal only if they are identical. `same(shown, printed)` can widen that:
    the tests pass a comparison with a stated tolerance on a machine other than the one the outputs
    were recorded on (see test_prereq_steps.py). The command-line checker never passes it.

    Three kinds of output problem, worded differently so that a caller can tell them apart: a line
    that "differs" (one printed line against one shown line), a line that "is missing" and a line
    that "is extra" (the run printed fewer or more lines than the lesson shows). `same` is asked
    about the first kind only.
    """
    text = path.read_text(encoding="utf-8")
    found = blocks(text)
    problems: list[str] = []
    opened = RUN_OPEN_RE.findall(text)
    parsed = [b.ident for b in found]
    for ident in opened:
        if ident not in parsed:
            problems.append(f"{ident}: marker found but the block is malformed (need run marker, ```python block, "
                            f"out marker with the same id, ```text block)")
    if len(set(opened)) != len(opened):
        problems.append("duplicate snippet ids: " + ", ".join(sorted({i for i in opened if opened.count(i) > 1})))
    number = lesson_number(path)
    for b in found:
        if not b.ident.startswith(number + "-"):
            problems.append(f"{b.ident}: id must start with the lesson number, like {number}-01")

    def one(b: Block) -> str | None:
        try:
            done = run_snippet(b.code)
        except subprocess.TimeoutExpired:
            return f"{b.ident}: timed out"
        if done.returncode != 0:
            tail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else ""
            return f"{b.ident}: exit code {done.returncode}: {tail}"
        got, want = _lines(done.stdout), _lines(b.out)
        if got != want:
            for i in range(max(len(got), len(want))):
                if i >= len(got):
                    return (f"{b.ident}: output line {i + 1} is missing: lesson shows {want[i]!r}, "
                            f"the run printed {len(got)} line(s)")
                if i >= len(want):
                    return (f"{b.ident}: output line {i + 1} is extra: the run printed {got[i]!r}, "
                            f"lesson shows {len(want)} line(s)")
                if got[i] != want[i] and not (same is not None and same(want[i], got[i])):
                    return f"{b.ident}: output line {i + 1} differs: lesson shows {want[i]!r}, the run printed {got[i]!r}"
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        problems.extend(p for p in pool.map(one, found) if p)
    return problems


def sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) for every '## ' section, fenced code ignored when looking for headings."""
    out: list[tuple[str, list[str]]] = []
    fenced = False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            out.append((line[3:].strip(), []))
        elif out:
            out[-1][1].append(line)
    return [(h, "\n".join(b)) for h, b in out]


def figure_links(path: Path) -> list[Path]:
    """Image files a lesson shows that live in prereq/figures/."""
    text = path.read_text(encoding="utf-8")
    links = []
    # The description may itself contain square brackets (a matrix written [[5, 2], [4, 1]]), so it is matched
    # up to the first "](" and not up to the first "]".
    for target in re.findall(r"!\[.*?\]\(([^)\s]+)\)", text):
        resolved = (path.parent / target).resolve()
        if resolved.parent == FIGURES.resolve():
            links.append(resolved)
    return links


def notebook_links(path: Path) -> list[Path]:
    text = path.read_text(encoding="utf-8")
    links = []
    for target in re.findall(r"\]\(([^)\s]+\.ipynb)\)", text):
        resolved = (path.parent / target).resolve()
        if resolved.parent == NOTEBOOKS.resolve():
            links.append(resolved)
    return links


def audit(path: Path) -> list[str]:
    """Problems with a lesson's teaching layer; an empty list means the lesson passes the depth audit."""
    text = path.read_text(encoding="utf-8")
    problems: list[str] = []
    head = "\n".join(text.split("\n")[:12])
    if MARKER not in head:
        problems.append("the marker line is not within the first 12 lines")
    for label, minimum in REQUIRED_LABELS.items():
        n = text.count(label)
        if n < minimum:
            problems.append(f"{label} appears {n} times; at least {minimum} needed")
    n_blocks = len(blocks(text))
    if n_blocks < MIN_RUN_BLOCKS:
        problems.append(f"{n_blocks} runnable snippets; at least {MIN_RUN_BLOCKS} needed")
    secs = sections(text)
    names = [h for h, _ in secs]
    for h, body in secs:
        if h.lower() in SCAFFOLD:
            continue
        if STEP_HEADING not in body and NO_STEPS not in body:
            problems.append(f"section '{h}' has no '{STEP_HEADING}: ...' subsection")
    positions = []
    for end in END_SECTIONS:
        name = end[3:]
        if name not in names:
            problems.append(f"missing end section '{end}'")
        else:
            positions.append(names.index(name))
    if positions != sorted(positions):
        problems.append("end sections are out of order; expected " + ", ".join(END_SECTIONS))
    if not figure_links(path):
        problems.append("no picture from prereq/figures/ is shown")
    if not notebook_links(path):
        problems.append("no link to a notebook in notebooks/prereq_steps/")
    by_name = dict(secs)
    src = by_name.get("Sources", "")
    if "Primary sources" not in src or "Secondary sources" not in src:
        problems.append("'## Sources' needs a 'Primary sources' part and a 'Secondary sources' part")
    return problems


def check_figures(path: Path) -> list[str]:
    """Each shown picture exists and is a PNG, and the lesson's figure script draws all of them again."""
    problems: list[str] = []
    shown = figure_links(path)
    number = lesson_number(path)
    for fig in shown:
        if not fig.name.startswith(number + "_"):
            problems.append(f"{fig.name}: figure names start with the lesson number, like {number}_name.png")
        if not fig.exists():
            problems.append(f"{fig.name}: file is missing")
        elif fig.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n" or fig.stat().st_size < 2000:
            problems.append(f"{fig.name}: not a PNG image of a plausible size")
    script = FIGURE_SCRIPTS / f"f{number}.py"
    if not script.exists():
        problems.append(f"figure script {script.relative_to(ROOT)} is missing")
        return problems
    spec = importlib.util.spec_from_file_location(f"prereq_fig_{number}", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix="prereq_fig_") as tmp:
        made = {Path(p).name for p in module.make(Path(tmp))}
        on_disk = {p.name for p in Path(tmp).iterdir()}
    for fig in shown:
        if fig.name not in made or fig.name not in on_disk:
            problems.append(f"{fig.name}: the figure script's make() did not draw it")
    return problems


def check_notebook(path: Path) -> list[str]:
    """The lesson's notebook is a jupytext pair in step, executed, with no error output."""
    import jupytext
    import nbformat

    problems: list[str] = []
    number = lesson_number(path)
    for ipynb in notebook_links(path):
        if not ipynb.name.startswith(f"pq{number}_"):
            problems.append(f"{ipynb.name}: notebook names look like pq{number}_slug.ipynb")
        script = ipynb.with_suffix(".py")
        if not ipynb.exists() or not script.exists():
            problems.append(f"{ipynb.name}: the pair (.py and .ipynb) is incomplete")
            continue
        nb_py = jupytext.read(script, fmt="py:percent")
        nb = nbformat.read(ipynb, as_version=4)
        if nb_py.metadata.get("jupytext", {}).get("formats") != "ipynb,py:percent":
            problems.append(f"{script.name}: header does not declare formats = ipynb,py:percent")
        a = [(c.cell_type, c.source.rstrip()) for c in nb_py.cells if c.source.strip()]
        b = [(c.cell_type, c.source.rstrip()) for c in nb.cells if c.source.strip()]
        if a != b:
            problems.append(f"{ipynb.name}: .py and .ipynb differ (run jupytext --sync, then execute)")
        code_cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
        if not code_cells:
            problems.append(f"{ipynb.name}: no code cells")
        if not any(c.outputs for c in code_cells):
            problems.append(f"{ipynb.name}: no stored outputs")
        if not any(o.get("data", {}).get("image/png") for c in code_cells for o in c.outputs):
            problems.append(f"{ipynb.name}: no stored picture")
        for i, c in enumerate(code_cells):
            if c.execution_count is None:
                problems.append(f"{ipynb.name}: code cell {i} was never executed")
            for o in c.outputs:
                if o.output_type == "error":
                    problems.append(f"{ipynb.name}: cell {i} raised {o.ename}")
                if o.output_type == "stream" and o.name == "stderr":
                    problems.append(f"{ipynb.name}: cell {i} wrote to stderr")
        raw = ipynb.read_text(encoding="utf-8")
        if "/home/" in raw or "/Users/" in raw:
            problems.append(f"{ipynb.name}: a stored output contains a home-directory path")
    return problems


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout


def original_text(path: Path) -> str | None:
    """The lesson as it was before the step-by-step layer: its newest committed version without the marker.

    None when that cannot be known: no git data here, a shallow history, or a page that was born with
    the layer and so has no earlier text to keep."""
    path = Path(path).resolve()
    top = _git(["rev-parse", "--show-toplevel"], path.parent)
    if top is None:
        return None
    top_path = Path(top.strip())
    relative = path.relative_to(top_path).as_posix()
    commits = _git(["log", "--format=%H", "--", relative], top_path)
    if not commits:
        return None
    for commit in commits.split():                      # newest first
        text = _git(["show", f"{commit}:{relative}"], top_path)
        if text is None:                                # the file did not exist under this name there
            return None
        if MARKER not in text[:1500]:
            return text
    return None


def lines_not_kept(original: str, current: str) -> list[str]:
    """Lines of `original` that do not appear, in the same order, among the lines of `current`."""
    now = current.split("\n")
    position = 0
    missing = []
    for line in original.split("\n"):
        found = position
        while found < len(now) and now[found] != line:
            found += 1
        if found == len(now):
            missing.append(line)
        else:
            position = found + 1
    return missing


def check_original_kept(path: Path) -> list[str]:
    """The layer is added around the lesson's text; no original line may be changed, dropped or reordered."""
    original = original_text(path)
    if original is None:
        return []
    missing = lines_not_kept(original, Path(path).read_text(encoding="utf-8"))
    if not missing:
        return []
    shown = missing[0] if len(missing[0]) <= 90 else missing[0][:87] + "..."
    return [f"{len(missing)} original line(s) changed, dropped or out of order; first: {shown!r}"]


def check_lesson(path: Path) -> dict[str, list[str]]:
    return {"snippets": check_blocks(path), "audit": audit(path), "figures": check_figures(path),
            "notebook": check_notebook(path), "original": check_original_kept(path)}


def main(argv: list[str]) -> int:
    """python code/prereq_steps/common.py [lesson.md ...]  -- check the named lessons, or every marked one.

    (common.py is the command-line entry; it loads this file.)"""
    paths = [Path(a).resolve() for a in argv] or enhanced_lessons()
    bad = 0
    for path in paths:
        result = check_lesson(path)
        n = sum(len(v) for v in result.values())
        bad += bool(n)
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"{'FAIL' if n else 'ok  '} {shown}  ({len(blocks(path.read_text(encoding='utf-8')))} snippets)")
        for kind, problems in result.items():
            for p in problems:
                print(f"     {kind}: {p}")
    print(f"{len(paths)} lessons checked; {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
