"""Executed book snippets, published outputs, source explanations and navigation."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BOOKS = sorted((ROOT / "tutorial").glob("00_tokenizer_build_*.md"))
ANNOTATIONS = json.loads((HERE / "annotations.json").read_text())
EVIDENCE = ROOT / "runs/tokenizer_build_20261009"


def load_reader():
    spec = importlib.util.spec_from_file_location("tokenizer_course_reader", ROOT / "code/research/lesson.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def source_blocks():
    result = {}
    for book in BOOKS:
        for file, region, code in re.findall(r"<!-- source: (\w+\.py)#(\w+) -->\n```python\n(.*?)\n```", book.read_text(), re.S):
            assert region not in result
            result[region] = (file, code)
    return result


def test_every_displayed_definition_matches_source_and_every_line_is_explained():
    blocks = source_blocks()
    assert set(blocks) == set(ANNOTATIONS)
    for name, (file, code) in blocks.items():
        actual = re.search(r"^# region " + name + r"\n(.*?)^# endregion", (HERE / file).read_text(), re.M | re.S)[1].rstrip()
        assert code == actual
        lines = (HERE / file).read_text().splitlines()
        entry = ANNOTATIONS[name]
        assert [line["code"] for line in entry["lines"]] == [line for line in code.splitlines() if line.strip()]
        for line in entry["lines"]:
            assert lines[line["number"] - 1] == line["code"]
            assert hashlib.sha256(line["code"].encode()).hexdigest() == line["statement_sha256"]
            assert line["explanation"].strip()
    for file in ("core.py", "model.py"):
        assembled = "\n\n".join(code for filename, code in blocks.values() if filename == file)
        original = ast.parse((HERE / file).read_text())
        if isinstance(original.body[0], ast.Expr) and isinstance(original.body[0].value, ast.Constant):
            original.body.pop(0)  # module documentation is not executable builder code
        # Teaching order can differ, but every top-level executable statement is present.
        assert sorted(map(ast.dump, ast.parse(assembled).body)) == sorted(map(ast.dump, original.body))


@pytest.mark.parametrize("part", range(1, 9))
def test_published_main_and_solution_outputs_run_exactly(part):
    reader = load_reader()
    evidence = json.loads((EVIDENCE / "examples.json").read_text())
    for path, unit in ((BOOKS[part - 1], f"part{part}"),
                       (ROOT / f"tutorial/solutions/tokenizer_build_{part}.md", f"exercise{part}")):
        blocks = list(reader.run_blocks(path.read_text()))
        block = next(block for block in blocks if block.command.strip().endswith("--unit " + unit))
        result = subprocess.run([sys.executable, "-B", str(HERE / "examples.py"), "--unit", unit],
                                text=True, capture_output=True, check=True, timeout=15)
        assert result.stderr == ""
        assert result.stdout == block.expected == evidence[unit]


def test_hand_copied_course_assembles_and_runs_saved_model_recipe(tmp_path):
    blocks = source_blocks()
    for file in ("core.py", "model.py"):
        assembled = "\n\n".join(code for filename, code in blocks.values() if filename == file)
        (tmp_path / file).write_text(assembled)
    recipe = re.search(r"<!-- recipe: save_demo.py -->\n```python\n(.*?)\n```", BOOKS[-1].read_text(), re.S)[1]
    (tmp_path / "save_demo.py").write_text(recipe + "\n")
    result = subprocess.run([sys.executable, "-B", str(tmp_path / "save_demo.py")],
                            text=True, capture_output=True, check=True, timeout=15)
    assert result.stdout == (EVIDENCE / "recipe.txt").read_text()
    assert result.stderr == ""
    data = json.loads((tmp_path / "my-tokenizer.json").read_text())
    assert data["rules"] == [[105, 110], [109, 256], [257, 116], [258, 32], [258, 33], [259, 260]]


def test_independent_lesson_ids_links_and_existing_heading_order():
    reader = load_reader()
    catalogue = reader.catalogue(ROOT)
    ids = [reader.lesson_id(book) for book in BOOKS]
    assert len(set(ids)) == 8
    for identifier, book in zip(ids, BOOKS, strict=True):
        assert identifier.startswith("day0/tokenizer_build_") and catalogue[identifier] == book
        sections = reader.split_sections(book.read_text())
        assert all(section.title for section in sections)
        assert list(reader.run_blocks(book.read_text()))
        assert reader.work_path(ROOT, identifier) == ROOT / "work" / identifier
    prior = json.loads((HERE / "fixtures/navigation.json").read_text())["files"]
    for relative, snapshot in prior.items():
        text = (ROOT / relative).read_text()
        assert re.findall(r"^#{1,6} .+$", text, re.M) == snapshot["headings"]
        assert re.findall(r'<a id="([^\"]+)"', text) == snapshot["anchors"]


def test_course_and_lab_local_links_resolve():
    files = BOOKS + sorted((ROOT / "tutorial/solutions").glob("tokenizer_build_*.md")) + [ROOT / "interactive/tokenizer-lab/README.md"]
    for path in files:
        for link in re.findall(r"\]\(([^\s)]+)\)", path.read_text()):
            if re.match(r"https?://|#", link):
                continue
            assert (path.parent / link.split("#")[0]).exists(), (path, link)


def test_deterministic_lab_rebuild_and_all_fixture_traces():
    result = subprocess.run([sys.executable, "-B", str(ROOT / "interactive/tokenizer-lab/build.py"), "--check"],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    from trace import PRESETS, export_trace
    saved = json.loads((ROOT / "interactive/tokenizer-lab/fixtures/presets.json").read_text())
    assert saved == [export_trace(training, heldout, budget, label) for label, training, heldout, budget in PRESETS]


def test_trace_exporter_cli_matches_canonical_result():
    from trace import export_trace
    result = subprocess.run([sys.executable, "-B", str(HERE / "trace.py"), "--training", "abababcccc",
                             "--heldout", "abcccc", "--merges", "2"], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == export_trace("abababcccc", "abcccc", 2)
    bad = subprocess.run([sys.executable, "-B", str(HERE / "trace.py"), "--training", "x" * 129,
                          "--heldout", "", "--merges", "2"], capture_output=True, text=True)
    assert bad.returncode == 2 and "at most 128" in bad.stderr


@pytest.mark.parametrize("part", range(1, 9))
def test_incremental_learner_reconstruction_passes_without_future_helpers(part, tmp_path):
    snippets = {"core.py": [], "model.py": []}
    for book in BOOKS[:part]:
        for filename, _, code in re.findall(r"<!-- source: (\w+\.py)#(\w+) -->\n```python\n(.*?)\n```", book.read_text(), re.S):
            snippets[filename].append(code)
    for filename, blocks in snippets.items():
        if blocks:
            (tmp_path / filename).write_text("\n\n".join(blocks) + "\n")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = subprocess.run([sys.executable, "-B", str(HERE / "check_learner.py"), "--part", str(part),
                             "--file", str(tmp_path / "core.py")], text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = f"Part {part} checks passed. Explain the invariant before continuing.\n"
    assert result.stdout == expected
    reader = load_reader()
    block = next(block for block in reader.run_blocks(BOOKS[part - 1].read_text()) if "check_learner.py" in block.command)
    assert block.expected == expected
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_learner_checker_fails_fresh_or_wrong_implementation_without_writing(tmp_path):
    command = [sys.executable, "-B", str(HERE / "check_learner.py"), "--part", "1", "--file", str(tmp_path / "core.py")]
    fresh = subprocess.run(command, text=True, capture_output=True)
    assert fresh.returncode == 2 and list(tmp_path.iterdir()) == []
    (tmp_path / "core.py").write_text("def text_bytes(text): return [ord(c) for c in text]\n")
    wrong = subprocess.run(command, text=True, capture_output=True)
    assert wrong.returncode != 0 and "AssertionError" in wrong.stderr


@pytest.mark.parametrize("part,filename,override", [
    (2, "core.py", '''
def require_ids(ids):
    raise ValueError("reject everything")
'''),
    (2, "core.py", '''
original_require_ids = require_ids
def require_ids(ids):
    if not ids:
        raise ValueError("empty sequences rejected")
    return original_require_ids(ids)
'''),
    (2, "core.py", '''
original_require_ids = require_ids
def require_ids(ids):
    if not isinstance(ids, list):
        raise TypeError("lists only")
    return original_require_ids(ids)
'''),
    (2, "core.py", '''
original_require_ids = require_ids
def require_ids(ids):
    if any(value > 255 for value in ids):
        raise ValueError("confuse ordinary IDs with byte values")
    return original_require_ids(ids)
'''),
    (3, "core.py", '''
def replace_pair(ids, pair, new_id):
    output = []
    position = 0
    while position < len(ids):
        if tuple(ids[position:position + 2]) == pair:
            output.append(new_id)
            position += 2
        else:
            if position == len(ids) - 1:
                output.append(ids[position])
            position += 1
    return output
'''),
    (3, "core.py", '''
def replace_pair(ids, pair, new_id):
    return [new_id] * (len(ids) // 2) + (list(ids[-1:]) if len(ids) % 2 else [])
'''),
    (7, "model.py", '''
def dumps_model(rules):
    return json.dumps({"rules": rules})
def loads_model(document):
    return tuple(map(tuple, json.loads(document)["rules"]))
'''),
    (7, "model.py", '''
def loads_model(document):
    return tuple(map(tuple, json.loads(document)["rules"]))
'''),
    (7, "model.py", '''
original_loads_model = loads_model
def loads_model(document):
    return original_loads_model(document.strip())
'''),
], ids=["reject-all", "reject-empty", "reject-tuples", "byte-only-ids",
        "drop-unmatched", "merge-every-two", "metadata-free-model",
        "unvalidated-rules", "ignore-document-byte-limit"])
def test_incremental_checks_reject_incomplete_implementations(part, filename, override, tmp_path):
    snippets = {"core.py": [], "model.py": []}
    for book in BOOKS[:part]:
        for source, _, code in re.findall(r"<!-- source: (\w+\.py)#(\w+) -->\n```python\n(.*?)\n```", book.read_text(), re.S):
            snippets[source].append(code)
    for source, blocks in snippets.items():
        if blocks:
            (tmp_path / source).write_text("\n\n".join(blocks) + "\n")
    path = tmp_path / filename
    path.write_text(path.read_text() + override)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = subprocess.run([sys.executable, "-B", str(HERE / "check_learner.py"),
                             "--part", str(part), "--file", str(tmp_path / "core.py")],
                            text=True, capture_output=True, timeout=15)
    assert result.returncode != 0
    assert f"Part {part} check failed:" in result.stderr
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
