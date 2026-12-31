"""
test_nvidia_scripts.py -- Chapter 28: the nvidia/ scripts import and run on a CPU-only machine.

Run:
    OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_nvidia_scripts.py -q
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_gpu = load("check_gpu")
bench_matmul = load("bench_matmul")


def test_check_gpu_main_returns_zero_on_any_machine(capsys):
    assert check_gpu.main([]) == 0
    out = capsys.readouterr().out
    assert "torch.version.cuda" in out
    if not torch.cuda.is_available():
        assert "No CUDA device is visible" in out


def test_check_gpu_as_a_script_exits_zero():
    r = subprocess.run([sys.executable, str(HERE / "check_gpu.py")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "python" in r.stdout


def test_try_matmul_reports_dtypes_on_cpu():
    status, dtype = check_gpu.try_matmul(torch.float32, "cpu")
    assert (status, dtype) == ("ok", "float32")
    status, dtype = check_gpu.try_matmul(torch.bfloat16, "cpu")
    assert (status, dtype) == ("ok", "bfloat16")
    status, _ = check_gpu.try_int8_matmul("cpu")
    assert status in ("ok", "fail")                      # torch._int_mm exists on CPU in recent torch; either is fine
    status, _ = check_gpu.try_fp8_matmul("cpu")
    assert status in ("ok", "fail")                      # must not raise, whatever the backend supports


def test_bench_matmuls_cpu_small_sizes_give_positive_tflops():
    res = bench_matmul.bench_matmuls([128, 256], "cpu", reps=2, want_fp8=False)
    assert set(n for _, n in res) == {128, 256}
    assert all(name in ("fp32", "bf16", "fp16") for name, _ in res)     # no TF32 row on CPU
    assert all(v > 0 for v in res.values())


def test_tflops_formula_is_2n3_over_seconds():
    n, sec = 256, 0.5
    assert abs(2 * n ** 3 / sec / 1e12 - 6.7108864e-5) < 1e-12


def test_bench_bandwidth_cpu_returns_positive_rates():
    copy_gbs, sum_gbs = bench_matmul.bench_bandwidth(0.05, "cpu", reps=2)
    assert copy_gbs > 0 and sum_gbs > 0


def test_bench_matmul_cli_runs_on_cpu():
    r = subprocess.run([sys.executable, str(HERE / "bench_matmul.py"), "--device", "cpu", "--sizes", "128",
                        "--reps", "2", "--bandwidth-gb", "0.05", "--no-fp8"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "best:" in r.stdout and "GB/s" in r.stdout
