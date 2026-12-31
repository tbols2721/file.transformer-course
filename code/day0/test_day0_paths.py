"""Day 0 scripts write the reader's files under work/day0, never over the author's records in runs/."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DAY0 = ROOT / "code/day0"


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(f"day0_paths_{name}", path or DAY0 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_c_runner_and_makefile_build_in_reader_folder():
    runner = load("run_c_cpu")
    assert runner.DEFAULT_OUT == "work/day0/c"
    assert "runs/day0" not in (DAY0 / "run_c_cpu.py").read_text().replace("runs/day0/c holds", "")
    makefile = (DAY0 / "Makefile").read_text()
    assert "OUT = work/day0/c\n" in makefile and "runs/" not in makefile
    assert "runs/day0/c" not in (DAY0 / "c_vs_numpy.py").read_text()


def test_c_primer_prints_the_makefile_and_runs_reader_binaries():
    lesson = (ROOT / "tutorial/00_primer_c.md").read_text()
    assert "```makefile\n" + (DAY0 / "Makefile").read_text() + "```" in lesson
    for name in ("hello", "sizes", "pointers", "memory", "basics", "add", "oob", "debug", "cpp_reading"):
        assert f"runs/day0/c/{name}" not in lesson, name


@pytest.mark.skipif(not all(shutil.which(t) for t in ("gcc", "g++", "make", "file")), reason="needs gcc, g++, make, file")
def test_c_runner_writes_only_under_the_given_folder(tmp_path):
    def snapshot():
        return {str(p): p.stat().st_mtime_ns for d in ("runs/day0/c", "work/day0/c") if (ROOT / d).exists()
                for p in (ROOT / d).iterdir()}
    before = snapshot()
    try:
        load("run_c_cpu").main(str(tmp_path / "c"))
    except RuntimeError as error:  # a toolchain without the sanitizer runtime cannot finish the tour
        pytest.skip(str(error)[:200])
    assert snapshot() == before
    transcript = (tmp_path / "c/cpu_transcript.txt").read_text()
    assert f"{tmp_path}/c/add" in transcript and "runs/day0" not in transcript
    assert (tmp_path / "c/add").exists() and (tmp_path / "c/cpp_reading").exists()


def test_attention_copy_lands_where_the_primer_reads_it(tmp_path, monkeypatch, capsys):
    module = load("python_attention_copy")
    assert module.DEFAULT_DESTINATION == "work/day0/attention_dk.py"
    lesson = (ROOT / "tutorial/00_primer_python.md").read_text()
    assert f"python -B {module.DEFAULT_DESTINATION} " in lesson
    assert f"saved {module.DEFAULT_DESTINATION}\n" in lesson
    (tmp_path / "code").mkdir()
    shutil.copy(ROOT / "code/01_attention_numpy.py", tmp_path / "code/01_attention_numpy.py")
    monkeypatch.chdir(tmp_path)
    module.main()
    assert (tmp_path / "work/day0/attention_dk.py").exists()
    assert not (tmp_path / "runs").exists()
    assert "saved work/day0/attention_dk.py" in capsys.readouterr().out


def test_cloud_costs_writes_reader_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DAY0))
    module = load("cloud_costs")
    lesson = (ROOT / "tutorial/00_primer_clusters_and_cloud.md").read_text()
    assert f"Open `{module.DEFAULT_OUT}`" in lesson
    monkeypatch.chdir(tmp_path)
    written = module.main()
    assert written == Path("work/day0/p0i/costs.json") and not (tmp_path / "runs").exists()
    rows = json.loads((tmp_path / written).read_text())
    assert len(rows) == 4 and {"provider", "rate", "url"} <= set(rows[0])
    # The author's tracked record is what this arithmetic produces.
    assert rows == json.loads((ROOT / "runs/day0/p0i/costs.json").read_text())


def test_startup_bench_output_defaults_to_reader_folder(tmp_path):
    module = load("startup_bench")
    assert module.output_path([], root=tmp_path) == tmp_path / "work/day0/startup.json"
    assert module.output_path(["elsewhere/s.json"], root=tmp_path) == Path("elsewhere/s.json")
    assert "runs/day0" not in (DAY0 / "startup_bench.py").read_text()


def test_bash_evidence_commands_read_the_tracked_chapter_36_records():
    monkeypatch_path = str(DAY0 / "bash")
    sys.path.insert(0, monkeypatch_path)
    try:
        collector = load("collect_evidence", DAY0 / "bash/collect_evidence.py")
    finally:
        sys.path.remove(monkeypatch_path)
    lesson = (ROOT / "tutorial/00_bash_fluency.md").read_text()
    commands = dict(collector.EX)
    commands.update({f"question {i}": command for i, (_, command) in enumerate(collector.Q, 1)})
    used = {key: command for key, command in commands.items() if "/36" in command or "ch36" in command}
    assert len(used) >= 12
    for key, command in used.items():
        assert "work/chapters/ch36" not in command, key
        assert command.strip() in lesson, key
        record = ROOT / f"runs/day0_bash/evidence/{key}.json"
        if record.exists():
            assert json.loads(record.read_text())["command"] == command, key
