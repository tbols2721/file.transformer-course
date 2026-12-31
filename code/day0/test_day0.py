"""Fast CPU checks for Day 0 primers."""
# P0F owns the C imports, fixture, and tests before the P0A block below.
# Preserve other primer authors' additions to this shared test file.
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("day0_c_vs_numpy", HERE / "c_vs_numpy.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture(scope="module")
def matmul(tmp_path_factory):
    # Build products go to a temporary directory, never into the tracked tree.
    path = tmp_path_factory.mktemp("tests_c") / "matmul.so"
    return bench.load_matmul(bench.build_library("O2", path))


@pytest.mark.parametrize("n", [1, 2, 7])
def test_matmul_reference_and_input_preservation(matmul, n):
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    b = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    original_a, original_b = a.copy(), b.copy()
    out = np.full_like(a, np.nan)
    bench.call_matmul(matmul, a, b, out)
    np.testing.assert_allclose(out, a.astype(np.float64) @ b.astype(np.float64),
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)


@pytest.mark.parametrize("bad", ["dtype", "stride", "shape", "overlap", "readonly", "empty"])
def test_boundary_rejects_unsafe_buffers(matmul, bad):
    a = np.ones((4, 4), dtype=np.float32)
    b, out = a.copy(), np.empty_like(a)
    if bad == "dtype": a = a.astype(np.float64)
    if bad == "stride": a = a[:, ::-1]
    if bad == "shape": b = b[:2, :].copy()
    if bad == "overlap": out = a
    if bad == "readonly": out.flags.writeable = False
    if bad == "empty": a = b = out = np.empty((0, 0), dtype=np.float32)
    with pytest.raises(ValueError):
        bench.call_matmul(matmul, a, b, out)


def test_null_and_overflow_rejected(matmul):
    assert matmul(None, None, None, 1) == -1
    item = ctypes.c_float(1)
    ptr = ctypes.pointer(item)
    assert matmul(ptr, ptr, ptr, ctypes.c_size_t(-1).value) == -1


def test_memory_and_pointer_teaching_examples(tmp_path):
    outdir = tmp_path
    for name, expected in [("pointers", "p[1]=20 *(p+1)=20 equal=1"),
                           ("memory", "free(heap) done")]:
        executable = outdir / name
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", str(HERE / f"{name}.c"),
                        "-o", str(executable)], check=True, timeout=30)
        result = subprocess.run([str(executable)], check=True, text=True,
                                capture_output=True, timeout=5)
        assert expected in result.stdout


# P0A owns only the test_linux_day0_* tests below; preserve other primer tests.
import os as _linux_os
import tempfile as _linux_tempfile


def _linux_day0_fixture():
    # The space in the prefix tests quoting; the system temp dir keeps runs/ untouched.
    return _linux_tempfile.TemporaryDirectory(prefix="hello test ")


def _linux_day0_run(work, gpu_status=0, missing_gpu=False):
    """Mock every survey utility: this test cannot reach the real GPU."""
    root = Path(work)
    location = root / "code/day0"
    location.mkdir(parents=True)
    script = location / "hello_spark.sh"
    script.write_bytes((HERE / "hello_spark.sh").read_bytes())
    bindir = root / "bin"
    bindir.mkdir()
    (bindir / "dirname").symlink_to("/usr/bin/dirname")
    programs = {
        "hostname": 'printf "test-host\\n"',
        "uname": 'test "$1" = -m || exit 90; printf "aarch64\\n"',
        "uptime": 'printf "test uptime\\n"',
        "free": 'test "$1" = -g || exit 90; printf "test memory\\n"',
        "df": 'test "$1" = -h && test "$2" = "$HELLO_REPO" || exit 90; printf "test disk\\n"',
        "flock": 'test "$1" = -w && test "$2" = 10 && test "$3" = "$HELLO_REPO/.gpu.lock" || exit 90; printf "lock checked\\n"; shift 3; exec "$@"',
        "timeout": 'test "$1" = 300 || exit 90; printf "timeout checked\\n"; shift; exec "$@"',
        "nvidia-smi": f'test "$1" = -L || exit 90; printf "test GPU\\n"; exit {gpu_status}',
    }
    for name, body in programs.items():
        if name == "nvidia-smi" and missing_gpu:
            continue
        path = bindir / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)
    environment = dict(_linux_os.environ, PATH=str(bindir), HELLO_REPO=str(root))
    environment.pop("BASH_ENV", None)
    return subprocess.run(["/bin/bash", "--noprofile", "--norc", str(script)],
                          cwd=ROOT, env=environment, capture_output=True,
                          text=True, timeout=5)


def test_linux_day0_survey_from_other_directory_and_path_with_spaces():
    with _linux_day0_fixture() as directory:
        result = _linux_day0_run(directory)
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        assert "test-host\naarch64\n" in result.stdout
        assert "lock checked\ntimeout checked\ntest GPU\n" in result.stdout
        assert result.stdout.endswith("test disk\n")


def test_linux_day0_failed_gpu_query_is_not_reported_as_success():
    with _linux_day0_fixture() as directory:
        result = _linux_day0_run(directory, gpu_status=7)
        assert result.returncode == 7
        assert "test disk" not in result.stdout


def test_linux_day0_missing_utility_is_explicit():
    with _linux_day0_fixture() as directory:
        result = _linux_day0_run(directory, missing_gpu=True)
        assert result.returncode == 127
        assert result.stdout == ""
        assert "required command missing: nvidia-smi" in result.stderr

# P0C owns only TestP0CDay0 below; preserve all other primer authors' tests.
import unittest as _p0c_unittest

_p0c_spec = importlib.util.spec_from_file_location('p0c_gpu_hello', HERE / 'gpu_hello.py')
_p0c_gpu = importlib.util.module_from_spec(_p0c_spec)
_p0c_spec.loader.exec_module(_p0c_gpu)


class TestP0CDay0(_p0c_unittest.TestCase):
    def test_flop_count(self):
        self.assertEqual(_p0c_gpu.gemm_flops(4096), 137438953472)

    def test_rate_units(self):
        self.assertAlmostEqual(_p0c_gpu.tflops(4096, .001), 137.438953472)

    def test_invalid_measurements(self):
        with self.assertRaises(ValueError):
            _p0c_gpu.gemm_flops(0)
        with self.assertRaises(ValueError):
            _p0c_gpu.tflops(1024, 0)

    def test_unsafe_cli_rejected_before_torch_import(self):
        import sys
        for args in [['--sizes', '8192'], ['--reps', '0'], ['--warmup', '21']]:
            result = subprocess.run([sys.executable, str(HERE/'gpu_hello.py'), *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b'Day 0' if args[0] == '--sizes' else b'must be', result.stderr)

    def test_container_probe(self):
        import sys
        result = subprocess.run([sys.executable, str(HERE/'container_probe.py')], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn(b'OK', result.stderr)


# P0G-owned tests: CPU arithmetic only; do not import or initialize CUDA.
_p0g_spec = importlib.util.spec_from_file_location(
    'day0_p0g_measurements', HERE / 'cuda/measurements.py')
_p0g_measurements = importlib.util.module_from_spec(_p0g_spec)
_p0g_spec.loader.exec_module(_p0g_measurements)


@pytest.mark.parametrize('n', [1, 31, 32, 33, 1003, 1024, 1025])
@pytest.mark.parametrize('threads', [32, 128, 256, 1024])
def test_p0g_grid_covers_each_valid_index_once(n, threads):
    blocks, padding = _p0g_measurements.launch_geometry(n, threads)
    valid = [block*threads+thread for block in range(blocks)
             for thread in range(threads) if block*threads+thread < n]
    assert valid == list(range(n))
    assert 0 <= padding < threads


def test_p0g_rates_count_traffic_and_fused_arithmetic():
    # 1000 fp32 elements, 1 ms: 12000 bytes / .001 s and 1000/2000 FLOPs.
    assert _p0g_measurements.rates(1000, 1, 'add') == (0.012, 0.001)
    assert _p0g_measurements.rates(1000, 1, 'saxpy') == (0.012, 0.002)
    # Matmul reports minimum logical bytes, independently of inner rereads.
    assert _p0g_measurements.rates(10, 1, 'matmul') == (0.0012, 0.002)


@pytest.mark.parametrize('size,ms,op', [(0, 1, 'add'), (1, 0, 'add'),
                                      (1, -1, 'saxpy'), (1, 1, 'unknown')])
def test_p0g_invalid_measurements_rejected(size, ms, op):
    with pytest.raises(ValueError):
        _p0g_measurements.rates(size, ms, op)


def test_p0g_matmul_fixture_reference_is_exact():
    # Check the host verification formula against an independent matrix product.
    n = 33
    rows = (np.arange(n) % 7 + 1).astype(np.float32) * .25
    cols = (np.arange(n) % 5 + 1).astype(np.float32) * .5
    a = np.repeat(rows[:, None], n, axis=1)
    b = np.repeat(cols[None, :], n, axis=0)
    np.testing.assert_array_equal(a @ b, n * rows[:, None] * cols[None, :])

# P0H internet/systems contracts; additive alongside other Day 0 tests.
def _p0h_http_module():
    import importlib.util
    from pathlib import Path
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('p0h_internet', here / 'internet.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p0h_html_title_entities_and_links():
    page = _p0h_http_module().Page()
    page.feed('<title>A &amp; B</title><a href="/x">x</a><a>missing</a>')
    assert page.title == 'A & B'
    assert page.links == ['/x']


def test_p0h_rejects_invalid_api_identifiers():
    import pytest
    module = _p0h_http_module()
    docs = [{'full_name': 'pytorch/pytorch'}, {'id': 'openai-community/gpt2'},
            {'data': [{'id': 'local-model'}]}]
    assert module.rows(docs)[-1] == ('local', 'local-model')
    docs[-1] = {'data': []}
    with pytest.raises(ValueError):
        module.rows(docs)
    docs[-1] = {'data': [{'id': 7}]}
    with pytest.raises(ValueError):
        module.rows(docs)


def test_p0h_exec_identity_and_collection():
    from pathlib import Path
    import subprocess
    import sys
    script = Path(__file__).resolve().parent / 'fork_exec.py'
    result = subprocess.run([sys.executable, str(script)], text=True,
                            capture_output=True, check=True, timeout=5)
    lines = result.stdout.splitlines()
    assert lines[1].split()[3] == lines[2].split()[3] == lines[3].split()[2]
    assert lines[4] == 'exit code: 0'


def test_p0h_socket_complete_message_and_exit():
    from pathlib import Path
    import subprocess
    import sys
    script = Path(__file__).resolve().parent / 'socket_pair.py'
    result = subprocess.run([sys.executable, str(script)], text=True,
                            capture_output=True, check=True, timeout=7)
    assert result.stdout == 'hello\n'

# P0I: log conversion preserves provenance and fails on damaged evidence.
def _p0i_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p0i_log_shapes_and_provenance(tmp_path):
    pytest.importorskip('pandas')
    import json
    convert = _p0i_module('logs_to_table').logs_to_table
    (tmp_path / 'metrics.jsonl').write_text(json.dumps({'step': 1, 'loss': 2.5, 'ok': True}) + '\n')
    (tmp_path / 'summary.json').write_text(json.dumps([{'step': 2, 'nested': {'score': 3}}, {'elapsed': 4}]))
    table = convert(tmp_path)
    assert len(table) == 3
    assert set(table.metric) == {'loss', 'nested.score', 'elapsed'}
    assert set(table.source) == {'metrics.jsonl', 'summary.json'}
    assert table.step.isna().sum() == 1
    assert str(table.step.dtype) == 'Int64'
    pytest.importorskip('pyarrow')  # Parquet engine
    parquet = tmp_path / 'result.parquet'
    table.to_parquet(parquet, index=False)
    import pandas as pd
    pd.testing.assert_frame_equal(table, pd.read_parquet(parquet))


def test_p0i_bad_input_and_empty_directory(tmp_path):
    pytest.importorskip('pandas')
    convert = _p0i_module('logs_to_table').logs_to_table
    assert convert(tmp_path).empty
    (tmp_path / 'broken.jsonl').write_text('{bad json}\n')
    with pytest.raises(ValueError, match='broken.jsonl'):
        convert(tmp_path)


def test_p0i_cost_units_and_overhead():
    costs = _p0i_module('cloud_costs')
    hours, total = costs.estimate(2, seconds_per_step=1, steps=3600, overhead_hours=.5)
    assert hours == 1
    assert total == 3
    assert len({row[0] for row in costs.RATES}) == 4


# ---------------------------------------------------------------------------
# Restored primer checks (lost when the primers' blocks were merged into this
# shared file). Each block loads its own module, so blocks stay independent.
# ---------------------------------------------------------------------------
def _day0_load(name):
    spec = importlib.util.spec_from_file_location(f'day0_{name}', HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Python/uv primer (00_primer_python_uv.md): the four first_python.py contracts.
def test_first_python_small_product_matches_scalar_calculation():
    first = _day0_load('first_python')
    elapsed, witness = first.measure(3, repeats=2)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 3))
    b = rng.standard_normal((3, 3))
    by_hand = sum(a[0, k] * b[k, 0] for k in range(3))  # one cell, scalar loop
    assert witness == pytest.approx(by_hand, rel=1e-12)
    assert elapsed >= 0


def test_first_python_rejects_invalid_sizes():
    first = _day0_load('first_python')
    for size in (0, -1):
        with pytest.raises(ValueError):
            first.measure(size)
    result = subprocess.run([sys.executable, str(HERE / 'first_python.py'), '--sizes', '0'],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and 'positive' in result.stderr


def test_first_python_multiple_sizes_print_one_row_each():
    result = subprocess.run([sys.executable, str(HERE / 'first_python.py'),
                             '--sizes', '2', '3', '--repeats', '1'],
                            capture_output=True, text=True, check=True, timeout=60)
    lines = result.stdout.splitlines()
    header = lines.index('size median_ms first_cell')
    rows = [line.split() for line in lines[header + 1:]]
    assert [row[0] for row in rows] == ['2', '3']
    assert all(len(row) == 3 and float(row[1]) >= 0 for row in rows)


def test_first_python_rejects_zero_repetitions():
    first = _day0_load('first_python')
    with pytest.raises(ValueError):
        first.measure(2, repeats=0)
    result = subprocess.run([sys.executable, str(HERE / 'first_python.py'), '--repeats', '0'],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and 'positive' in result.stderr


# Python-language primer (00_primer_python.md): sums, rejected inputs,
# defaults, and source preservation.
def test_python_sum_matches_hand_calculation():
    result = _day0_load('python_sum_bench').measure(n=4, repeats=2)
    assert result['sum'] == 0 + 1 + 2 + 3
    assert all(len(samples) == 2 for samples in result['samples_seconds'].values())


@pytest.mark.parametrize('n,repeats', [(0, 1), (1, 0), (-1, 1)])
def test_python_invalid_benchmark_counts(n, repeats):
    with pytest.raises(ValueError):
        _day0_load('python_sum_bench').measure(n, repeats)


def test_python_default_and_input_preservation():
    namespace = {}
    exec(_day0_load('python_tour').SECTIONS['functions'], namespace)
    remember = namespace['remember']
    assert remember('a') == ['a']
    assert remember('b') == ['b']  # no state leaks through the default
    old = ['start']
    assert remember('c', old) == ['start', 'c']
    assert old == ['start']  # the caller's list is not mutated


def test_python_copy_preserves_original(tmp_path):
    source = tmp_path / 'original.py'
    original = 'for d_k in [4, 64, 512]:\n    pass\n' * 2
    source.write_text(original)
    destination = tmp_path / 'copy.py'
    _day0_load('python_attention_copy').make_copy(source, destination)
    assert source.read_text() == original
    assert destination.read_text().count('[8, 32, 128]') == 2


def test_python_changed_source_is_rejected(tmp_path):
    source = tmp_path / 'original.py'
    source.write_text("print('changed')\n")
    destination = tmp_path / 'copy.py'
    with pytest.raises(ValueError):
        _day0_load('python_attention_copy').make_copy(source, destination)
    assert not destination.exists()


# Math primer (00_primer_math.md): code/day0/math_check.py.
def test_softmax_shift_and_normalization():
    m = _day0_load('math_check')
    values = m.softmax([1, 2, 3])
    assert sum(values) == pytest.approx(1)
    assert values == pytest.approx(m.softmax([1001, 1002, 1003]))
    assert all(0 < x < 1 for x in values)
    assert values[0] < values[1] < values[2]


@pytest.mark.parametrize('values', [[], [float('inf')], [float('nan')]])
def test_softmax_rejects_invalid_input(values):
    with pytest.raises(ValueError):
        _day0_load('math_check').softmax(values)


def test_rectangular_matmul_and_bad_shapes():
    m = _day0_load('math_check')
    assert m.matmul([[1, 2, 3], [4, 5, 6]], [[1], [0], [-1]]) == [[-2], [-2]]
    for a, b in [([[1, 2]], [[3, 4]]), ([[1], [2, 3]], [[4]]), ([], [[1]])]:
        with pytest.raises(ValueError):
            m.matmul(a, b)
    with pytest.raises(ValueError):
        m.dot([1], [1, 2])


def test_population_variance_translation_invariant():
    m = _day0_load('math_check')
    mean, variance = m.mean_variance([1, 2, 3, 4, 5])
    shifted_mean, shifted_variance = m.mean_variance([11, 12, 13, 14, 15])
    assert mean == 3 and variance == 2
    assert shifted_mean == mean + 10 and shifted_variance == variance
    assert m.mean_variance([8]) == (8, 0)


# Graphing primer (00_primer_graphing.md): code/day0/plot_basics.py joins JSON to logs.
def _plot_basics(monkeypatch, tmp_path):
    pytest.importorskip('pandas')
    monkeypatch.setenv('MPLCONFIGDIR', str(tmp_path / 'mplconfig'))  # never write under runs/
    return _day0_load('plot_basics')


def test_archive_join_rejects_wrong_run(tmp_path, monkeypatch):
    import json
    p = _plot_basics(monkeypatch, tmp_path)
    for world in (1, 2, 4):
        (tmp_path / f'big-ddp-{world}.json').write_text(json.dumps([{'step': 60, 'loss': 2.123456}]))
        (tmp_path / f'big-ddp-{world}.txt').write_text('step 60 loss 2.1235 lr 0.001 5.0s 100 tok/s\n')
    frame = p.scaling_rows(tmp_path)
    assert frame.ideal.tolist() == [100, 200, 400]
    assert frame.efficiency.tolist() == [1, .5, .25]
    (tmp_path / 'big-ddp-4.txt').write_text('step 60 loss 3.1235 lr 0.001 5.0s 100 tok/s\n')
    with pytest.raises(ValueError, match='do not match'):
        p.scaling_rows(tmp_path)


def test_actual_archive_rates_are_valid(tmp_path, monkeypatch):
    import math
    if not (ROOT / 'runs/multigpu2/big-ddp-4.txt').exists():
        pytest.skip('runs/multigpu2 archive absent in this checkout')
    frame = _plot_basics(monkeypatch, tmp_path).scaling_rows()
    assert frame.gpus.tolist() == [1, 2, 4]
    assert all(math.isfinite(x) and x > 0 for x in frame.tokens_per_second)
    assert frame.ideal.tolist() == [int(frame.tokens_per_second.iloc[0]) * w for w in [1, 2, 4]]


# Cheat sheet (00_cheat_sheet.md): the generated program map.
def test_cheat_map_orders_companions_and_preserves_headers(tmp_path):
    index = _day0_load('make_cheat_sheet_index')
    for number in ('28', '27b', '27', '28b', '29'):
        (tmp_path / f'{number}_test.md').write_text(
            f'# Chapter {number}: Test title\n> **Goal:** Preserve a | symbol.\n'
            '> **Code:** `code/example.py`\n> **Time:** 2–4 hours with exercises.\n'
            '---\n## Body\n> **Time:** 999 hours\n'
        )
    rendered = index.render(tmp_path)
    positions = [rendered.index(f'| {n} |') for n in ('27', '27b', '28', '28b', '29')]
    assert positions == sorted(positions)
    assert 'Preserve a &#124; symbol.' in rendered
    assert '`code/example.py` | 2–4 h' in rendered
    assert '999' not in rendered


def test_cheat_planned_page_promoted_once(tmp_path):
    index = _day0_load('make_cheat_sheet_index')
    name = '00_primer_cuda.md'
    assert f'(`{name}`) **[planned; absent]**' in index.render(tmp_path)
    (tmp_path / name).write_text('# Day 0 primer: CUDA\n> **Time:** ~90 min · **You need:** CPU\n')
    rendered = index.render(tmp_path)
    assert rendered.count(f']({name})') == 1
    assert f'(`{name}`)' not in rendered
    assert '~90 min' in rendered


def test_cheat_update_preserves_other_sections_and_is_idempotent():
    index = _day0_load('make_cheat_sheet_index')
    text = f'Intro\n{index.START}\nold\n{index.END}\nFormulas\n'
    result = index.replace_map(text, 'new table\n')
    assert result.startswith('Intro\n') and result.endswith('\nFormulas\n')
    assert index.replace_map(result, 'new table\n') == result
    for invalid in ('no markers', index.START + index.START + index.END, index.END + index.START):
        with pytest.raises(ValueError):
            index.replace_map(invalid, 'table')


def test_cheat_all_real_pages_and_gate_are_indexed():
    index = _day0_load('make_cheat_sheet_index')
    tutorial = ROOT / 'tutorial'
    rendered = index.render(tutorial)
    for path in tutorial.glob('*.md'):
        assert f']({path.name})' in rendered
    assert 'Bash level 3' in rendered and 'Linux level 3' in rendered
    assert 'II | 35 |' in rendered
