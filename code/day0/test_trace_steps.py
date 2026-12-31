"""Tests for trace_steps.py and the tracing primer: transcripts, hand traces, tracer behaviour."""
from __future__ import annotations

import ast
import collections
import contextlib
import io
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code/day0/trace_steps.py"
BOOK = ROOT / "tutorial/00_primer_python_tracing.md"
EVIDENCE = ROOT / "runs/day0_python_tracing_20261208"
spec = importlib.util.spec_from_file_location("trace_steps", SCRIPT)
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)
TEXT = BOOK.read_text(encoding="utf-8")

# Every lesson Python block introduced as "Item `name`".
ITEM_BLOCKS = re.findall(r"(?i)\bitem `([a-z0-9-]+)`[^\n]*\n\n```python\n(.*?)\n```", TEXT, re.S)
# Every quoted CLI transcript: a bash fence running trace_steps.py, then a text fence.
CLI_BLOCKS = re.findall(
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python -B code/day0/trace_steps\.py ([^\n]+)\n```\n\n```text\n(.*?)```",
    TEXT, re.S)
TRACEABLE = [n for n in ts.EXAMPLES if n not in ts.MODULE_ITEMS and n != "debug-pdb"]


def cli(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    env = dict(os.environ, OMP_NUM_THREADS="4")
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], capture_output=True, text=True,
                          cwd=cwd, env=env, timeout=60)


# ---------------------------------------------------------------- lesson <-> script
def test_every_item_appears_in_the_lesson_exactly_as_in_the_script():
    found = {}
    for name, code in ITEM_BLOCKS:
        assert name in ts.EXAMPLES, name
        assert code == ts.EXAMPLES[name], name
        found[name] = code
    assert set(found) == set(ts.EXAMPLES)
    # Lesson order follows the script's order.
    first_seen = list(dict.fromkeys(name for name, _ in ITEM_BLOCKS))
    assert first_seen == list(ts.EXAMPLES)


def test_lesson_quotes_many_cli_transcripts():
    assert len(CLI_BLOCKS) >= 45
    quoted = {args.split()[1] for args, _ in CLI_BLOCKS}
    assert quoted == set(ts.EXAMPLES)  # every item's output is quoted at least once


@pytest.mark.parametrize("args,expected", CLI_BLOCKS, ids=[a for a, _ in CLI_BLOCKS])
def test_quoted_transcripts_match_the_cli(args, expected):
    result = cli(*args.split())
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == expected


# ---------------------------------------------------------------- real interpreter
@pytest.mark.parametrize("name", [n for n in ts.EXAMPLES if n not in ts.FOREVER])
def test_items_print_what_the_real_interpreter_prints(name, tmp_path):
    for item in ts.EXAMPLES:
        (tmp_path / ts.filename_for(item)).write_text(ts.EXAMPLES[item] + "\n")
    env = dict(os.environ, PYTHONBREAKPOINT="0", PYTHON_COLORS="0", NO_COLOR="1")
    real = subprocess.run([sys.executable, "-B", ts.filename_for(name)], cwd=tmp_path,
                          capture_output=True, text=True, env=env, timeout=30)
    # A real traceback names the full path; the script names the bare file.
    combined = real.stdout + real.stderr.replace(str(tmp_path) + os.sep, "")
    assert combined == ts.run_item(name)
    assert real.returncode == (1 if name in ts.ERROR_ITEMS else 0)


def test_forever_item_stops_and_says_so():
    out = ts.run_item("while-forever")
    assert out.splitlines()[:4] == ["5", "3", "1", "-1"]
    assert "never ends on its own" in out.splitlines()[-1]


# ---------------------------------------------------------------- hand trace tables
def hand_tables() -> dict[str, list[list[str]]]:
    tables = {}
    for name, body in re.findall(r"<!-- trace: ([a-z0-9-]+) -->\n\n((?:\|[^\n]*\n)+)", TEXT):
        rows = []
        for line in body.splitlines()[2:]:  # skip the header and the separator
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            assert len(cells) == 4, line
            rows.append(cells)
        assert name not in tables, f"two hand tables for {name}"
        tables[name] = rows
    return tables


HAND = hand_tables()


def test_hand_tables_cover_every_traceable_item_with_a_table():
    expected = {"trace-table", "names", "operators", "precedence", "strings", "if-elif", "truthiness",
                "while", "range", "for-range", "off-by-one", "for-list", "lists", "aliasing", "dicts",
                "dict-missing", "functions", "call-frame", "mutate-vs-return", "mutable-default",
                "default-fixed", "err-zero", "debug-print", "debug-assert", "class-counter", "greet",
                "bigrams"}
    assert set(HAND) == expected


@pytest.mark.parametrize("name", sorted(HAND))
def test_hand_table_agrees_with_machine_trace(name):
    rows, _ = ts.trace_item(name, ts.FOREVER.get(name, 500))
    machine = [r for r in rows if r.kind in ("line", "back")]
    hand = [c for c in HAND[name] if re.match(r"\d+", c[0])]
    assert [int(re.match(r"\d+", c[0])[0]) for c in hand] == [r.line for r in machine]
    for cells, row in zip(hand, machine):
        changes = re.findall(r"`([^`]+)`", cells[2])
        assert changes == row.changes, (name, cells)
        output = re.findall(r"`([^`]*)`", cells[3])
        expected = row.output[:-1] if row.output.endswith("\n") else row.output
        assert (output[0] if output else "") == expected.replace("\n", " ⏎ "), (name, cells)
        assert ("back" in cells[0]) == (row.kind == "back"), (name, cells)
        assert ("(in" in cells[0]) == (row.depth > 0), (name, cells)
    kinds = collections.Counter(c[0] for c in HAND[name] if not re.match(r"\d+", c[0]))
    machine_kinds = collections.Counter(r.kind for r in rows if r.kind not in ("line", "back"))
    assert kinds == machine_kinds
    for cells in HAND[name]:
        assert cells[1].startswith('"') and cells[1].endswith('"'), "spoken column is a quoted sentence"


# ---------------------------------------------------------------- tracer behaviour
@pytest.mark.parametrize("name,lines", [
    ("while", [1, 2, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 6]),
    ("for-range", [1, 2, 3, 2, 3, 2, 3, 2, 4]),
    ("off-by-one", [1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 4]),
    ("if-elif", [1, 2, 4, 5, 8]),
])
def test_line_order_of_loops_and_branches(name, lines):
    rows, _ = ts.trace_item(name)
    assert [r.line for r in rows if r.kind == "line"] == lines


def test_else_line_never_gets_a_row_even_when_its_block_runs():
    source = ts.EXAMPLES["if-elif"].replace("temperature = 12", "temperature = 5")
    ts._register("cy_else.py", source)
    rows, out = ts.trace_code(compile(source, "cy_else.py", "exec"), "cy_else.py")
    assert [r.line for r in rows if r.kind == "line"] == [1, 2, 4, 7, 8]
    assert out == "coat\n"


@pytest.mark.parametrize("name", TRACEABLE)
def test_trace_output_column_reassembles_the_real_output(name):
    rows, printed = ts.trace_item(name, ts.FOREVER.get(name, 500))
    assert "".join(r.output for r in rows) == printed
    if name not in ts.FOREVER and name not in ts.ERROR_ITEMS:
        assert printed == ts.run_item(name)
    calls = sum(r.kind == "call" for r in rows)
    ends = sum(r.kind in ("return", "raise") for r in rows)
    assert calls == ends  # every frame that opens also closes
    assert all(r.depth == 0 for r in rows if r.kind in ("stop", "error"))


@pytest.mark.parametrize("name", ["trace-table", "operators", "strings", "while", "for-list", "dicts",
                                  "aliasing", "bigrams", "call-frame"])
def test_last_change_of_each_name_matches_an_independent_run(name):
    rows, _ = ts.trace_item(name)
    namespace: dict = {"__name__": "__main__"}
    exec(ts.EXAMPLES[name], namespace)
    last = {}
    for row in rows:
        if row.depth == 0:
            for change in row.changes:
                key, value = change.split(" → ", 1)
                last[key] = re.sub(r" \(same object as .*\)$", "", value)
    for key, value in namespace.items():
        if key.startswith("__"):
            continue
        assert last[key] == ts.describe(value, set()), key


def test_aliasing_and_cross_frame_sharing_are_marked():
    rows, _ = ts.trace_item("aliasing")
    changes = [c for r in rows for c in r.changes]
    assert "b → [1, 2] (same object as a)" in changes
    assert "c → [1, 2]" in changes  # a copy shares nothing
    rows, _ = ts.trace_item("mutate-vs-return")
    assert "items → [1, 2] (same object as a in the file)" in [c for r in rows for c in r.changes]
    back = [r for r in rows if r.kind == "back" and r.line == 8]
    assert back and back[0].changes == ["a → [1, 2]"]  # the caller sees the mutation on return


def test_mutable_default_is_one_list_shared_by_calls():
    rows, _ = ts.trace_item("mutable-default")
    calls = [r.code for r in rows if r.kind == "call"]
    assert calls == ["call remember(item='a', seen=[])", "call remember(item='b', seen=['a'])"]
    rows, _ = ts.trace_item("default-fixed")
    assert [r.code for r in rows if r.kind == "call"] == ["call remember(item='a', seen=None)",
                                                         "call remember(item='b', seen=None)"]


def test_class_body_init_and_method_frames():
    rows, _ = ts.trace_item("class-counter")
    codes = [r.code for r in rows if r.kind in ("call", "return")]
    assert codes[:2] == ["run the class body of Counter", "class Counter created"]
    assert "call Counter.__init__(self=Counter(), start=10)" in codes
    assert "Counter.add returns 16" in codes


def test_errors_and_limits_become_rows():
    rows, out = ts.trace_item("err-key")
    assert out == "2\n"
    assert rows[-1].kind == "error" and rows[-1].code == "KeyError: 'c'"
    assert rows[-2].kind == "raise"
    rows, out = ts.trace_item("while-forever", max_steps=7)
    assert rows[-1].kind == "stop" and rows[-1].code == "stopped after 7 lines"
    assert sum(r.kind == "line" for r in rows) == 7
    with pytest.raises(ValueError, match="at least 1"):
        ts.trace_item("while", max_steps=0)
    with pytest.raises(KeyError, match="unknown item"):
        ts.trace_item("no-such-item")
    with pytest.raises(ValueError, match="run it without --trace"):
        ts.trace_item("use-greet")


def test_tracer_leaves_interpreter_state_clean():
    before_trace, before_modules, hook = sys.gettrace(), set(sys.modules), sys.breakpointhook
    ts.run_item("use-greet")
    ts.run_item("debug-pdb")
    ts.trace_item("bigrams")
    assert sys.gettrace() is before_trace
    assert "greet" not in sys.modules and set(sys.modules) - before_modules <= {"greet"} | before_modules
    assert sys.breakpointhook is hook


def test_long_values_are_shortened_and_types_described():
    assert ts.describe(list(range(100)), set()).endswith("...")
    assert len(ts.describe(list(range(100)), set())) == 70
    assert ts.describe(len, set()) == repr(len)
    assert ts.describe(ts.describe, set()) == "function describe"
    assert ts.describe(collections, set()) == "module collections"


# ---------------------------------------------------------------- independent cross-checks
def test_bigram_program_against_collections_counter():
    text = "banana"
    out = ts.run_item("bigrams").splitlines()
    assert out[0] == str(dict(collections.Counter(text)))
    pairs = collections.Counter(text[i:i + 2] for i in range(len(text) - 1))
    assert out[1] == str(dict(pairs))
    best = max(pairs.values())
    first_best = next(p for p in pairs if pairs[p] == best)  # Counter keeps insertion order
    assert out[2] == f"most common pair: {first_best} {best}"
    abra = collections.Counter("abracadabra"[i:i + 2] for i in range(10))
    assert ts.run_item("bigrams-ex1") == str(dict(abra)) + "\n"
    after_a = {p[1]: n for p, n in abra.items() if p[0] == "a"}
    total = sum(after_a.values())
    expected = "".join(f"{c} follows a with probability {n / total}\n" for c, n in after_a.items())
    assert ts.run_item("bigrams-ex2") == expected
    assert sum(n / total for n in after_a.values()) == 1.0


def test_arithmetic_items_against_independent_formulas():
    assert ts.run_item("operators") == f"{135 // 60} {135 % 60} {135 / 60}\n"
    for a, b in [(7, 2), (-7, 2), (135, 60)]:
        assert (a // b) * b + a % b == a
    lines = ts.run_item("range").splitlines()
    assert lines[2] == str([0 + 3 * k for k in range(4)])
    assert ts.run_item("off-by-one") == f"{sum(range(1, 5))}\n" and sum(range(1, 6)) == 15
    assert ts.run_item("while") == f"{3 + 2 + 1}\n"


# ---------------------------------------------------------------- CLI edges and side effects
def test_cli_rejects_bad_input():
    assert cli("--item", "unknown").returncode == 2
    assert cli().returncode == 2
    assert cli("--item", "while", "--max-steps", "0").returncode == 2
    result = cli("--item", "use-greet", "--trace")
    assert result.returncode == 2 and "without --trace" in result.stderr
    result = cli("--item", "while", "--compare", str(EVIDENCE / "prose_claims.txt"))
    assert result.returncode == 2 and "not a file under runs/" in result.stderr


def test_compare_counts_exact_lines(tmp_path):
    right = tmp_path / "right.txt"
    right.write_text("10\nNone 10\n")
    same, total, report = ts.compare_prediction("functions", right.read_text())
    assert (same, total) == (2, 2) and report.endswith("agreement: 2 of 2 lines\n")
    same, total, _ = ts.compare_prediction("functions", "10\n10\n")
    assert (same, total) == (1, 2)
    same, total, report = ts.compare_prediction("functions", "10\nNone 10\nextra\n")
    assert (same, total) == (2, 3) and "(nothing)" in report
    # Give the CLI its own repository root. Test scratch may itself live under
    # the real repository's runs/, which the production CLI correctly refuses.
    isolated_script = tmp_path / "code/day0/trace_steps.py"
    isolated_script.parent.mkdir(parents=True)
    isolated_script.write_bytes(SCRIPT.read_bytes())
    result = subprocess.run([sys.executable, "-B", str(isolated_script), "--item", "functions",
                             "--compare", str(right)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "agreement: 2 of 2 lines"


@pytest.mark.parametrize("actual,prediction,score", [
    ("", "(nothing)\n", (0, 1)),
    ("(nothing)\n", "", (0, 1)),
    ("(nothing)\n", "(nothing)\n", (1, 1)),
    ("x\n", "x\n(nothing)\n", (1, 2)),
    ("x\n(nothing)\n", "x\n", (1, 2)),
    ("\nx\n\n", "\nx\n\n", (3, 3)),
    (" \n", " \n", (1, 1)),
    ("x\n", "x\n\n", (1, 2)),
    ("", "", (0, 0)),
])
def test_comparisons_require_real_lines_and_preserve_whitespace(monkeypatch, actual, prediction, score):
    monkeypatch.setattr(ts, "run_item", lambda name: actual)
    assert ts.compare_prediction("probe", prediction)[:2] == score
    # Load only the notebook's helper; plotting and exercise cells need not run.
    source = (ROOT / "notebooks/nb00p_python_tracing.py").read_text()
    helper = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "compare")
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "notebook_compare", "exec"), namespace)
    with contextlib.redirect_stdout(io.StringIO()) as report:
        assert namespace["compare"](prediction, actual) == score
    assert report.getvalue().endswith(f"agreement: {score[0]} of {score[1]} lines\n")


def test_list_and_show():
    listing = cli("--list").stdout.splitlines()
    assert [line.split()[0] for line in listing] == list(ts.EXAMPLES)
    assert "value_types.py" in listing[1]
    shown = cli("--item", "while", "--show").stdout
    assert shown.splitlines()[2] == "3 | while n > 0:"
    stdlib = set(sys.stdlib_module_names)
    assert not {ts.filename_for(n)[:-3] for n in ts.EXAMPLES} & stdlib  # no file shadows a module


def test_import_and_cli_write_nothing(tmp_path):
    code = f"import importlib.util as u; s = u.spec_from_file_location('m', {str(SCRIPT)!r}); " \
           "m = u.module_from_spec(s); s.loader.exec_module(m); m.run_item('bigrams'); m.trace_item('class-counter')"
    subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, check=True, timeout=30)
    cli("--item", "all", cwd=tmp_path)
    cli("--item", "bigrams", "--trace", cwd=tmp_path)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- recorded interactive sessions
def quoted_block(after: str) -> str:
    return TEXT.split(after, 1)[1].split("```text\n", 1)[1].split("```", 1)[0]


@pytest.mark.skipif(os.name != "posix", reason="pseudo-terminals need Linux or macOS")
def test_pdb_session_is_reproduced_live(tmp_path):
    folder = tmp_path / "code"
    folder.mkdir()
    (folder / "debug_pdb.py").write_text(ts.EXAMPLES["debug-pdb"] + "\n")
    live = ts.pty_session([sys.executable, "-B", "debug_pdb.py"], ts.PDB_COMMANDS, folder)
    live = live.replace(str(tmp_path), "…")
    lesson = quoted_block("pdb_session_pty.txt")
    assert live == lesson
    recorded = re.sub(r'/[^\s"]*?/code/', "…/code/", (EVIDENCE / "pdb_session_pty.txt").read_text())
    assert recorded == lesson
    assert [c for c in re.findall(r"^\(Pdb\) (.*)$", lesson, re.M)] == ts.PDB_COMMANDS


@pytest.mark.skipif(os.name != "posix", reason="pseudo-terminals need Linux or macOS")
def test_repl_session_is_reproduced_live(tmp_path):
    live = ts.pty_session([sys.executable, "-q"], ts.REPL_COMMANDS, tmp_path, prompt=">>> ")
    lesson = quoted_block("repl_session_pty.txt")
    assert live.rstrip("\n") == lesson.rstrip("\n")
    assert (EVIDENCE / "repl_session_pty.txt").read_text().rstrip("\n") == lesson.rstrip("\n")


def test_ctrl_c_tail_matches_its_evidence():
    lesson = quoted_block("ctrl_c_session_tail.txt").splitlines()
    evidence = (EVIDENCE / "ctrl_c_session_tail.txt").read_text()
    shortened = re.sub(r'/[^\s"]*?/code/', "…/code/", evidence).splitlines()
    assert lesson == shortened[-len(lesson):]
    assert lesson[-1] == "KeyboardInterrupt"
    assert "total lines printed: 465260" in evidence and "465,260" in TEXT


# ---------------------------------------------------------------- lesson structure
def test_every_section_has_the_seven_parts():
    sections = re.split(r"^## T\.\d+ ", TEXT, flags=re.M)[1:]
    assert len(sections) == 21
    for number, section in enumerate(sections, 1):
        section = section.split("\n## ", 1)[0]
        labels = ["**In plain words.**", "**Say it aloud.**", "**How to think.**", "**Worked by hand.**",
                  "**Python, line by line.**", "**Common mistake.**", "**Check yourself"]
        positions = [section.find(label) for label in labels]
        assert all(p >= 0 for p in positions), (number, positions)
        assert positions == sorted(positions), number
        assert "<details><summary>Worked solution</summary>" in section, number


def test_assignment_is_read_as_binding_never_as_equals():
    assert TEXT.count("is now bound to") >= 100
    assert 'Never read it as "x equals 3"' in TEXT
    # "x equals 3" may appear only where the text says not to read assignment that way.
    for match in re.finditer(r"\b[a-z] equals (?:\d|[a-z] )", TEXT):
        context = TEXT[max(0, match.start() - 40):match.start()]
        assert "Never" in context or "Not" in context, TEXT[match.start() - 40:match.end() + 20]


def test_reader_paths_prediction_gate_and_run_blocks(tmp_path):
    reader_spec = importlib.util.spec_from_file_location("tracing_lesson_reader", ROOT / "code/research/lesson.py")
    reader = importlib.util.module_from_spec(reader_spec)
    reader_spec.loader.exec_module(reader)
    identifier = reader.lesson_id(BOOK)
    assert identifier == "day0/primer_python_tracing"
    relative = reader.work_path(ROOT, identifier).relative_to(ROOT).as_posix()
    assert relative == "work/day0/primer_python_tracing"
    assert TEXT.count(relative + "/log.md") >= 2
    sections = reader.split_sections(TEXT)
    first, prompt = reader.prediction_prompt(sections)
    assert "🔬 Do" in sections[first].title and prompt.startswith("Prediction")
    assert reader.gate(sections, first, tmp_path) is not None
    (tmp_path / "log.md").write_text("Prediction: before 5 of 12 lines, after 11 of 12.\n")
    assert reader.gate(sections, first, tmp_path) is None
    blocks = list(reader.run_blocks(TEXT))
    commands = [b.command for b in blocks]
    assert all("trace_steps.py" in c or c.startswith("mkdir -p work/day0/primer_python_tracing") for c in commands)
    for block in blocks:
        if block.expected and "--item" in block.command:
            args = block.command.split("trace_steps.py ", 1)[1].split()
            assert block.expected == cli(*args).stdout
    assert not any("runs/" in c for c in commands)


def test_outgoing_links_resolve():
    for raw in re.findall(r"\]\(([^\s)]+)\)", TEXT):
        if "://" in raw:
            continue
        target = (BOOK.parent / raw.split("#", 1)[0]).resolve()
        assert target.exists(), raw
