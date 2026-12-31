"""Second pass: Day 0 scripts default to the reader's work/day0, find their inputs on a fresh clone,
and never rewrite the author's tracked records under runs/. CPU only; every write goes to tmp_path."""
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DAY0 = ROOT / "code/day0"
ENV = {**os.environ, "OMP_NUM_THREADS": "4", "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1"}


def load(path, name=None):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name or f"day0_paths2_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stamp(*relative):
    """Modification time and size of tracked files that a reader default must not touch."""
    return {r: ((ROOT / r).stat().st_mtime_ns, (ROOT / r).stat().st_size) for r in relative if (ROOT / r).exists()}


def mirror(tmp_path, *relative):
    """Copy scripts into a throwaway tree with the repository's layout; return its root."""
    for r in relative:
        target = tmp_path / r
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / r, target)
    return tmp_path


# --- 1. CUDA primer -------------------------------------------------------------------------------

FAKE_BINARY = '#!/bin/sh\necho "$(basename "$0") ran $*"\n'


def fake_nvcc(tmp_path):
    tool = tmp_path / "fake-nvcc"
    tool.write_text('#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out=$2; shift; done\n'
                    f"printf '%s' '{FAKE_BINARY}' > \"$out\"; chmod +x \"$out\"\n")
    tool.chmod(0o755)
    return tool


@pytest.mark.parametrize("override", [None, "elsewhere/p0g"])
def test_cuda_ladder_builds_and_runs_in_the_reader_folder(tmp_path, override):
    tree = mirror(tmp_path, "code/day0/cuda/run_ladder.sh")
    script = tree / "code/day0/cuda/run_ladder.sh"
    text = script.read_text()
    assert "runs/" not in text and 'OUT="${P0G_OUT:-work/day0/p0g}"' in text
    script.write_text(text.replace("/usr/local/cuda/bin/nvcc", str(fake_nvcc(tmp_path))))
    for kernel in ("vector_add", "saxpy_bandwidth", "matmul_naive"):
        (tree / f"code/day0/cuda/{kernel}.cu").write_text("// stand-in\n")
    env = {k: v for k, v in ENV.items() if k != "P0G_OUT"}
    if override:
        env["P0G_OUT"] = override
    done = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr
    out = tree / (override or "work/day0/p0g")
    assert sorted(p.name for p in (out / "bin").iterdir()) == ["matmul_naive", "saxpy_bandwidth", "vector_add"]
    assert "vector_add ran 1003 128 --copy" in done.stdout and "matmul_naive ran 33" in done.stdout
    assert not (tree / "runs").exists()
    # The primer runs the binary where the script puts it.
    lesson = (ROOT / "tutorial/00_primer_cuda.md").read_text()
    assert "timeout 120 work/day0/p0g/bin/vector_add 1003 128" in lesson
    assert "runs/day0/p0g/bin" not in lesson


def test_cuda_block_sweep_reads_the_reader_binary(tmp_path):
    tree = mirror(tmp_path, "code/day0/cuda/block_sweep.sh")
    assert "runs/" not in (tree / "code/day0/cuda/block_sweep.sh").read_text()
    binary = tree / "work/day0/p0g/bin/vector_add"
    binary.parent.mkdir(parents=True)
    binary.write_text(FAKE_BINARY)
    binary.chmod(0o755)
    env = {k: v for k, v in ENV.items() if k != "P0G_OUT"}
    done = subprocess.run(["bash", str(tree / "code/day0/cuda/block_sweep.sh")], env=env, text=True,
                          capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("vector_add ran 16777216 ") == 12 and done.stdout.count("trial=") == 3


def test_cuda_python_helpers_cache_in_the_reader_folder(monkeypatch):
    pytest.importorskip("torch")
    for name in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "MAX_JOBS"):  # the script sets these at import
        monkeypatch.setenv(name, os.environ.get(name, ""))
    module = load(DAY0 / "cuda/inline_extension.py")
    assert module.out_dir({}) == ROOT / "work/day0/p0g"
    assert module.out_dir({"P0G_OUT": "runs/day0/p0g"}) == ROOT / "runs/day0/p0g"
    assert module.out_dir({"P0G_OUT": "/abs/p0g"}) == Path("/abs/p0g")
    for name in ("inline_extension.py", "triton_small.py"):
        text = (DAY0 / "cuda" / name).read_text()
        assert "runs/" not in text and '"work/day0/p0g"' in text, name
    assert 'OUT / "triton_cache"' in (DAY0 / "cuda/triton_small.py").read_text()


# --- 2. Slurm template ----------------------------------------------------------------------------

def test_slurm_template_logs_to_the_reader_folder():
    template = (DAY0 / "slurm_job_template.sh").read_text()
    directive = "#SBATCH --output=work/day0/slurm-%A_%a.out"
    assert directive in template.splitlines() and "runs/" not in template
    # Entry 13 of the clusters primer prints the template's directives; its pasted output agrees.
    assert directive in (ROOT / "tutorial/00_primer_clusters_and_cloud.md").read_text().splitlines()


# --- 3. Python tour -------------------------------------------------------------------------------

def test_python_tour_file_sections_write_the_reader_folder(tmp_path, monkeypatch, capsys):
    tour = load(DAY0 / "python_tour.py")
    assert "runs/" not in (DAY0 / "python_tour.py").read_text()
    before = stamp("runs/day0/python_note.txt", "runs/day0/python_config.json")
    lesson = (ROOT / "tutorial/00_primer_python.md").read_text()
    monkeypatch.chdir(tmp_path)
    # pathjson first: on a fresh clone work/day0 does not exist yet, and the section must create it.
    for section, expected in (("pathjson", "work/day0/python_config.json 8\ndict\n"), ("files", "Python on CPU\n")):
        exec(compile(tour.SECTIONS[section], section, "exec"), {"__name__": "__main__"})
        assert capsys.readouterr().out == expected
        assert "```python\n" + tour.SECTIONS[section] + "\n```" in lesson, section
        assert "```text\n" + expected + "```" in lesson, section
    assert sorted(p.name for p in (tmp_path / "work/day0").iterdir()) == ["python_config.json", "python_note.txt"]
    assert not (tmp_path / "runs").exists()
    assert stamp("runs/day0/python_note.txt", "runs/day0/python_config.json") == before


# --- 4. Data tools --------------------------------------------------------------------------------

def test_data_tools_entries_use_one_output_folder(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    if not (ROOT / "runs/36/seed-0/metrics.jsonl").exists() or not (ROOT / "runs/multigpu").is_dir():
        pytest.skip("recorded Chapter 36 inputs absent on this machine")
    source = (DAY0 / "data_tools_demo.py").read_text()
    assert "os.environ.get('DATA_TOOLS_OUT', 'work/day0/p0i')" in source and "runs/day0" not in source
    before = stamp("runs/day0/p0i/multi.parquet", "runs/day0/p0i/multi.csv", "runs/day0/p0i/loss.png")
    out = tmp_path / "p0i"
    printed = {}
    for entry in ("18", "19", "20"):
        done = subprocess.run([sys.executable, str(DAY0 / "data_tools_demo.py"), entry], cwd=ROOT, text=True,
                              capture_output=True, timeout=120, env={**ENV, "DATA_TOOLS_OUT": str(out)})
        assert done.returncode == 0, done.stderr
        printed[entry] = done.stdout
    assert printed["19"].split() == ["rows", "960"]          # entry 19 read the file entry 18 just wrote
    assert printed["20"].strip() == f"wrote {out}/loss.png"
    assert {"multi.csv", "multi.parquet", "loss.png"} <= {p.name for p in out.iterdir()}
    assert stamp("runs/day0/p0i/multi.parquet", "runs/day0/p0i/multi.csv", "runs/day0/p0i/loss.png") == before
    lesson = (ROOT / "tutorial/00_primer_data_tools.md").read_text()
    assert "read_parquet('work/day0/p0i/multi.parquet')" in lesson
    assert "```text\nwrote work/day0/p0i/loss.png\n```" in lesson
    assert "read_parquet('runs/day0" not in lesson and "wrote runs/day0" not in lesson


# --- 5. Internet primer ---------------------------------------------------------------------------

def test_internet_server_failure_names_the_reader_log(tmp_path, monkeypatch):
    module = load(DAY0 / "internet.py", "day0_paths2_internet")
    assert module.OUT == module.ROOT / "work/day0/p0h"
    assert "runs/day0/p0h" not in (DAY0 / "internet.py").read_text()
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 8033))
        except OSError:
            pytest.skip("port 8033 is in use on this machine")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "OUT", tmp_path / "work/day0/p0h")
    real = subprocess.Popen
    monkeypatch.setattr(module.subprocess, "Popen",
                        lambda *a, **k: real([sys.executable, "-c", "raise SystemExit(3)"]))
    with pytest.raises(RuntimeError, match=r"inspect work/day0/p0h/cpu-server\.log$"):
        with module.server():
            pass
    assert (tmp_path / "work/day0/p0h/cpu-server.log").exists()


# --- 6. Linux mastery -----------------------------------------------------------------------------

def test_linux_evidence_renderer_reads_the_tracked_record():
    renderer = load(DAY0 / "linux/render_evidence.py")
    assert renderer.EVIDENCE == "runs/day0_linux"
    assert "work/day0/linux'" not in (DAY0 / "linux/render_evidence.py").read_text()
    lesson_path = ROOT / "tutorial/00_linux_mastery.md"
    lesson = lesson_path.read_text()
    # On a fresh clone the tracked evidence renders the very blocks the lesson shows.
    for name in ("identity", "startup", "demo_trace", "packages", "performance"):
        block = renderer.block(name)
        assert f"[{name}.json](../runs/day0_linux/{name}.json)" in block
        assert block in lesson, name
    assert renderer.render("a {{identity}} b") == "a " + renderer.block("identity") + " b"
    # The lesson holds no placeholder, so the default run changes nothing.
    before = lesson_path.stat().st_mtime_ns
    renderer.main([])
    assert lesson_path.stat().st_mtime_ns == before and lesson_path.read_text() == lesson


def test_linux_renderer_fills_a_named_chapter_from_a_named_folder(tmp_path, capsys):
    renderer = load(DAY0 / "linux/render_evidence.py")
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev/one.json").write_text(json.dumps({"command": "echo hi", "output": "hi\n", "status": 0}))
    chapter = tmp_path / "chapter.md"
    chapter.write_text("before\n{{one}}\nafter\n")
    monkeypatch_root = renderer.ROOT
    try:
        renderer.ROOT = tmp_path
        renderer.main(["--evidence", "ev", "--chapter", "chapter.md"])
    finally:
        renderer.ROOT = monkeypatch_root
    text = chapter.read_text()
    assert "[one.json](../ev/one.json)" in text and "```bash\necho hi\n```" in text and "{{" not in text
    assert "placeholders replaced" in capsys.readouterr().out


def test_linux_readmes_and_startup_use_reader_words():
    readme = (DAY0 / "linux/README.md").read_text()
    drills = (DAY0 / "linux/drills/README.md").read_text()
    assert "under `work/day0/linux/` only" in readme
    assert "`LINUX_DRILL_ROOT` below `work/day0/linux/`" in drills and "runs/day0_linux" not in drills
    # drill.py enforces the folder the README names.
    assert "ROOT/'work/day0/linux'" in (DAY0 / "linux/drills/drill.py").read_text()
    for script in sorted((DAY0 / "linux").glob("*.sh")):
        text = script.read_text().lower()
        for stale in ("executor", "the owner", "the integrator", "this assignment"):
            assert stale not in text, (script.name, stale)
    assert "printf 'calling shell tty: '" in (DAY0 / "linux/startup.sh").read_text()
    lesson = (ROOT / "tutorial/00_linux_mastery.md").read_text()
    assert "the script now labels the tty line `calling shell tty:`" in lesson


# --- 7. benchmark_paths.sh ------------------------------------------------------------------------

def counts(stdout):
    return [int(line) for line in stdout.splitlines() if line.strip().isdigit()]


def test_benchmark_paths_times_the_checkout_that_holds_it(tmp_path):
    assert "$HOME/file.transformer" not in (DAY0 / "benchmark_paths.sh").read_text()
    tree = mirror(tmp_path / "checkout with space", "code/day0/benchmark_paths.sh")
    for name in ("a.txt", "b.txt", "sub/c.txt"):
        (tree / name).parent.mkdir(exist_ok=True)
        (tree / name).write_text("x")
    expected = int(subprocess.run(f'find "{tree}" | wc -l', shell=True, text=True, capture_output=True).stdout)
    env = {k: v for k, v in ENV.items() if k != "BENCH_ROOT"}
    env["HOME"] = str(tmp_path / "no-such-home")      # the old script needed $HOME/file.transformer
    done = subprocess.run(["bash", str(tree / "code/day0/benchmark_paths.sh")], env=env, text=True,
                          capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr
    found = counts(done.stdout)
    assert len(found) == 4 and found.count(expected) == 2, done.stdout   # two find counts, two ls -R counts
    assert done.stderr.count("elapsed=") == 4
    other = tmp_path / "other"
    other.mkdir()
    (other / "only.txt").write_text("x")
    done = subprocess.run(["bash", str(tree / "code/day0/benchmark_paths.sh")], env={**env, "BENCH_ROOT": str(other)},
                          text=True, capture_output=True, timeout=30)
    assert counts(done.stdout) == [2, 2, 2, 2]        # the folder and its one file, for both commands
    missing = subprocess.run(["bash", str(tree / "code/day0/benchmark_paths.sh")],
                             env={**env, "BENCH_ROOT": str(tmp_path / "absent")}, text=True, capture_output=True)
    assert missing.returncode == 1 and "Missing tree" in missing.stderr


# --- 8. Bash fluency author tools -----------------------------------------------------------------

@pytest.fixture
def collector(monkeypatch):
    monkeypatch.syspath_prepend(str(DAY0 / "bash"))
    return load(DAY0 / "bash/collect_evidence.py")


def test_bash_question_12_prunes_the_tracked_course_folder(collector):
    command = collector.EX["q12"]
    assert "-path runs/day0_bash -prune" in command and "work/day0/bash" not in command
    assert command.strip() in (ROOT / "tutorial/00_bash_fluency.md").read_text()
    assert json.loads((ROOT / "runs/day0_bash/evidence/q12.json").read_text())["command"] == command
    if shutil.which("find") and (ROOT / "runs/day0_bash").is_dir():
        listed = subprocess.run(["bash", "-c", "find runs -path runs/day0_bash -prune -o -type f -print"],
                                cwd=ROOT, text=True, capture_output=True).stdout
        assert "runs/day0_bash/" not in listed and "runs/" in listed


def test_bash_collector_creates_its_folder_and_falls_back_for_shellcheck(collector, tmp_path, monkeypatch, capsys):
    assert collector.OUT == ROOT / "work/day0/bash/evidence"
    absent = tmp_path / "no-pinned-binary"
    monkeypatch.setattr(collector.shutil, "which", lambda name: "/somewhere/shellcheck")
    assert collector.shellcheck_tool(absent) == "/somewhere/shellcheck"
    pinned = tmp_path / "shellcheck"
    pinned.write_text("#!/bin/sh\n")
    assert collector.shellcheck_tool(pinned) == str(pinned)
    # No ShellCheck at all: the examples are still captured into a folder that did not exist.
    monkeypatch.setattr(collector, "PINNED", absent)
    monkeypatch.setattr(collector.shutil, "which", lambda name: None)
    out = tmp_path / "new/evidence"
    collector.collect(out=out, examples={"one": "printf 'a b\\n'"})
    assert json.loads((out / "one.json").read_text()) == {"command": "printf 'a b\\n'", "output": "a b\n", "returncode": 0}
    assert (out / "questions.json").exists() and not (out / "shellcheck-nvidia.txt").exists()
    assert "ShellCheck is absent" in capsys.readouterr().out
    # A stand-in analyzer: the summary names the version it reported.
    fake = tmp_path / "fake-shellcheck"
    fake.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo "version: 9.9.9"; else echo "[]"; fi\n')
    fake.chmod(0o755)
    collector.collect(out=out, examples={}, tool=str(fake))
    assert (out / "shellcheck-nvidia.txt").read_text().startswith("ShellCheck 9.9.9: ")
    assert ", 0 findings, exit 0" in (out / "shellcheck-nvidia.txt").read_text()


def test_bash_renderer_links_exist_and_the_lesson_is_not_the_default_target(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DAY0 / "bash"))
    renderer = load(DAY0 / "bash/render_course.py")
    lesson_path = ROOT / "tutorial/00_bash_fluency.md"
    lesson = lesson_path.read_text()
    assert len(renderer.sections) == 3
    for section in renderer.sections:
        heading = section.splitlines()[0]
        target = heading.split("](")[1].split(")")[0]
        assert (ROOT / "tutorial" / target).is_file(), target       # the old link named a folder that never existed
        assert heading in lesson
    assert renderer.DEFAULT_OUT.startswith("work/day0/bash/") and renderer.EVIDENCE == "runs/day0_bash/evidence"
    before = lesson_path.stat().st_mtime_ns
    renderer.main(["--out", str(tmp_path / "rendered.md")])          # reads the tracked evidence on a clone
    rendered = (tmp_path / "rendered.md").read_text()
    assert "{{" not in rendered and "work/day0/bash/sources" not in rendered and len(rendered.split()) > 5000
    assert lesson_path.stat().st_mtime_ns == before
