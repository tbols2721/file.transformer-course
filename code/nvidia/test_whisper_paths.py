"""The speech-to-text scripts write the reader's files under work/day0/whisper and leave the tracked
receipts in runs/whisper, runs/karpathy and tutorial/figures/day0 alone.

CPU only. No model, GPU or audio decoding runs here: these tests cover argument and path resolution,
the launcher with a stand-in command, and the summary arithmetic on copies of the recorded results."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = HERE / 'whisper'
TRACKED = ['runs/whisper/comparison.md', 'runs/whisper/summary.json', 'runs/whisper/gpu-jobs.jsonl',
           'runs/whisper/comparisons/turbo-1.json', 'runs/whisper/parakeet-result.json',
           'runs/whisper/failures.jsonl', 'runs/karpathy/whisper_log.tsv',
           'tutorial/figures/day0/whisper_audio.png', 'tutorial/figures/day0/whisper_samples.png']


def load(path, name):
    sys.path.insert(0, str(HERE))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(HERE))


def stamps():
    return {r: ((ROOT / r).stat().st_mtime_ns, (ROOT / r).stat().st_size) for r in TRACKED if (ROOT / r).exists()}


@pytest.fixture
def untouched():
    before = stamps()
    assert len(before) >= 6          # the tracked receipts this file protects are present
    yield
    assert stamps() == before


def env(**extra):
    base = {k: v for k, v in os.environ.items() if k not in ('WHISPER_OUT', 'WHISPER_FIG')}
    return {**base, 'OMP_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1', **extra}


def test_shared_default_is_the_reader_folder():
    paths = load(HERE / 'whisper_paths.py', 'whisper_paths_under_test')
    assert paths.out_dir({}) == ROOT / 'work/day0/whisper'
    assert paths.out_dir({'WHISPER_OUT': ''}) == ROOT / 'work/day0/whisper'
    assert paths.out_dir({'WHISPER_OUT': 'runs/whisper'}) == ROOT / 'runs/whisper'
    assert paths.out_dir({'WHISPER_OUT': '/abs/out'}) == Path('/abs/out')
    assert paths.fig_dir({}) == ROOT / 'work/day0/whisper/figures'
    assert paths.fig_dir({'WHISPER_OUT': '/abs/out'}) == Path('/abs/out/figures')
    assert paths.fig_dir({'WHISPER_FIG': 'tutorial/figures/day0'}) == ROOT / 'tutorial/figures/day0'
    assert paths.shown(ROOT / 'work/day0/whisper/a.wav') == 'work/day0/whisper/a.wav'
    assert paths.shown('/abs/out') == '/abs/out'


@pytest.mark.parametrize('name', ['benchmark.py', 'gpu_run.py', 'summarize_runs.py', 'parakeet.py', 'watch.py', 'audio_lab.py'])
def test_no_script_names_a_tracked_folder_as_its_target(name):
    code = [line for line in (SCRIPTS / name).read_text().splitlines()
            if not line.lstrip().startswith('#') and 'WHISPER_FIG=' not in line]
    for line in code:
        assert "'runs/" not in line and '"runs/' not in line and "/'runs" not in line, (name, line)
        assert 'tutorial/figures' not in line, (name, line)
    assert 'whisper_paths' in (SCRIPTS / name).read_text()
    batch = (HERE / 'whisper_transcribe.py').read_text()
    assert "ROOT / 'runs" not in batch and "'runs/karpathy" not in batch


def test_benchmark_arguments_resolve_under_one_folder(monkeypatch, tmp_path):
    monkeypatch.delenv('WHISPER_OUT', raising=False)
    benchmark = load(SCRIPTS / 'benchmark.py', 'whisper_benchmark_under_test')
    a = benchmark.parse_args([])
    assert a.out == ROOT / 'work/day0/whisper'
    assert a.audio == str(ROOT / 'work/day0/whisper/audio/ten_minutes.wav')
    assert a.model_cache == str(ROOT / 'work/day0/whisper/model-cache')
    monkeypatch.setenv('WHISPER_OUT', str(tmp_path / 'env'))
    assert benchmark.parse_args([]).audio == str(tmp_path / 'env/audio/ten_minutes.wav')
    a = benchmark.parse_args(['--out', str(tmp_path / 'flag'), '--audio', 'my.wav', '--name', 'turbo-2'])
    assert (a.out, a.audio, a.model_cache, a.name) == (tmp_path / 'flag', 'my.wav', str(tmp_path / 'flag/model-cache'), 'turbo-2')


def test_benchmark_and_parakeet_stop_before_any_model_when_audio_is_absent(tmp_path, untouched):
    for script, needle in (('benchmark.py', 'audio/ten_minutes.wav'), ('parakeet.py', 'audio/original.wav')):
        done = subprocess.run([sys.executable, str(SCRIPTS / script)], text=True, capture_output=True,
                              env=env(WHISPER_OUT=str(tmp_path / 'out')), timeout=60)
        assert done.returncode == 1 and needle in done.stderr and 'audio_lab.py' in done.stderr, done.stderr
        assert 'Traceback' not in done.stderr
    assert not (tmp_path / 'out').exists()
    default = subprocess.run([sys.executable, str(SCRIPTS / 'benchmark.py')], text=True, capture_output=True,
                             env=env(), timeout=60)
    if not (ROOT / 'work/day0/whisper/audio/ten_minutes.wav').exists():
        assert 'audio not found: work/day0/whisper/audio/ten_minutes.wav' in default.stderr


def test_gpu_run_writes_its_ledger_where_told_and_hands_the_folder_to_its_command(tmp_path, untouched):
    fake = tmp_path / 'bin/nvidia-smi'
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "10.0, 100, 5"\n')
    fake.chmod(0o755)
    out = tmp_path / 'deep/out'
    done = subprocess.run([sys.executable, str(SCRIPTS / 'gpu_run.py'), '--inside', 'demo', 'sh', '-c',
                           'echo "out=$WHISPER_OUT locked=$WHISPER_GPU_LOCKED"'], text=True, capture_output=True,
                          env=env(WHISPER_OUT=str(out), PATH=f"{fake.parent}:{os.environ['PATH']}"), timeout=60)
    assert done.returncode == 0, done.stderr
    assert (out / 'demo.stdout.txt').read_text() == f'out={out} locked=1\n'
    assert sorted(p.name for p in out.iterdir()) == ['demo.stdout.txt', 'demo.telemetry.csv', 'gpu-jobs.jsonl']
    record = json.loads((out / 'gpu-jobs.jsonl').read_text())
    assert record['name'] == 'demo' and record['exit_code'] == 0


def test_summary_reads_and_writes_one_folder_and_matches_the_recorded_table(tmp_path, untouched):
    out = tmp_path / 'out'
    shutil.copytree(ROOT / 'runs/whisper/comparisons', out / 'comparisons')
    shutil.copy(ROOT / 'runs/whisper/gpu-jobs.jsonl', out / 'gpu-jobs.jsonl')
    done = subprocess.run([sys.executable, str(SCRIPTS / 'summarize_runs.py')], text=True, capture_output=True,
                          env=env(WHISPER_OUT=str(out)), timeout=60)
    assert done.returncode == 0, done.stderr
    assert (out / 'comparison.md').read_text() == (ROOT / 'runs/whisper/comparison.md').read_text()
    mine, recorded = (json.loads(p.read_text()) for p in (out / 'summary.json', ROOT / 'runs/whisper/summary.json'))
    for key in ('synthetic_turbo_rtf_mean', 'synthetic_turbo_rtf_median', 'synthetic_turbo_rtf_stdev', 'metered_gpu_job_minutes'):
        assert mine[key] == pytest.approx(recorded[key], rel=1e-12), key
    empty = subprocess.run([sys.executable, str(SCRIPTS / 'summarize_runs.py')], text=True, capture_output=True,
                           env=env(WHISPER_OUT=str(tmp_path / 'empty')), timeout=60)
    assert empty.returncode == 1 and 'holds 0 turbo result(s)' in empty.stderr and 'Traceback' not in empty.stderr
    assert not (tmp_path / 'empty').exists()


def test_batch_log_and_failure_records_default_to_the_reader_folder(tmp_path, monkeypatch, untouched):
    monkeypatch.delenv('WHISPER_OUT', raising=False)
    batch = load(HERE / 'whisper_transcribe.py', 'whisper_transcribe_under_test')
    assert batch.parser().parse_args([]).log is None and batch.out_dir() == ROOT / 'work/day0/whisper'
    # A local-only run with no audio fails for its one lecture; every record lands in --out.
    shelf = tmp_path / 'shelf/01_fixture'
    shelf.mkdir(parents=True)
    (shelf / 'README.md').write_text('https://www.youtube.com/watch?v=VMj-3S1tku0')
    out = tmp_path / 'out'
    batch.main(['--folders', str(tmp_path / 'shelf'), '--audio-dir', str(tmp_path / 'audio'), '--local-only',
                '--device', 'cpu', '--out', str(out)])
    assert json.loads((out / 'failures.jsonl').read_text())['id'] == 'VMj-3S1tku0'
    assert (out / 'whisper_log.tsv').read_text().splitlines()[0].split('\t')[0] == 'id'
    # WHISPER_OUT gives the same folder; --log still names another table.
    monkeypatch.setenv('WHISPER_OUT', str(tmp_path / 'env-out'))
    batch.main(['--folders', str(tmp_path / 'shelf'), '--audio-dir', str(tmp_path / 'audio'), '--local-only',
                '--device', 'cpu', '--log', str(tmp_path / 'named.tsv')])
    assert (tmp_path / 'env-out/failures.jsonl').exists() and (tmp_path / 'named.tsv').exists()
    assert not (tmp_path / 'env-out/whisper_log.tsv').exists()


def test_lesson_commands_and_notes_match_the_defaults():
    lesson = (ROOT / 'tutorial/00_speech_to_text_on_spark.md').read_text()
    assert '--audio work/day0/whisper/audio/ten_minutes.wav' in lesson
    assert 'these scripts write under `work/day0/whisper`' in lesson
    assert 'still write under `runs/whisper`' not in lesson
    assert 'its two figures to `work/day0/whisper/figures`' in lesson
    assert 'The recorded last line predates that move' in lesson
    # The recorded Spark output block is kept as it was.
    assert 'Saved tutorial/figures/day0/whisper_audio.png and whisper_samples.png\n```' in lesson
    assert 'to `work/day0/whisper/whisper_log.tsv`' in lesson
