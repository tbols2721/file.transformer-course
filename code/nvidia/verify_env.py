"""
verify_env.py -- print the versions that matter for GPU PyTorch work and run a
one-second GPU smoke test (Chapter 29).

    python code/nvidia/verify_env.py              # table + smoke test; exit 0 even without a GPU
    python code/nvidia/verify_env.py --require-gpu   # exit 1 if torch.cuda.is_available() is False
    python code/nvidia/verify_env.py --json       # machine-readable, for logs

The table answers the questions of Chapter 29.2-29.4 in one screen: which Python,
which torch build (+cu130 = CUDA 13.0 wheel, +cpu = CPU wheel), which cuDNN / NCCL /
Triton the wheel bundles, what the driver reports, and whether the GPU actually works.
"""

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time


def _version(module_name, attr="__version__"):
    """Return the module's version string, or 'not installed'."""
    try:
        mod = importlib.import_module(module_name)
    except Exception as e:                       # ImportError, or a broken native extension
        return f"not installed ({type(e).__name__})"
    return str(getattr(mod, attr, "?"))


def _nvidia_smi():
    """Driver version and CUDA driver API version from nvidia-smi, or 'nvidia-smi not found'."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return "nvidia-smi not found", "-"
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        driver = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "?"
        head = subprocess.run([exe], capture_output=True, text=True, timeout=10).stdout
        cuda_drv = "?"
        if "CUDA Version:" in head:
            cuda_drv = head.split("CUDA Version:")[1].split()[0]
        return driver, cuda_drv
    except Exception as e:
        return f"error ({type(e).__name__})", "-"


def collect():
    """Gather every version into a dict (strings only, so it serializes)."""
    info = {
        "python": platform.python_version(),
        "python_exe": sys.executable,
        "machine": platform.machine(),                      # aarch64 on the Spark, x86_64 on a PC
        "os": platform.platform(),
        "numpy": _version("numpy"),
        "torch": _version("torch"),
        "torchvision": _version("torchvision"),
        "triton": _version("triton"),
        "transformers": _version("transformers"),
    }
    driver, cuda_drv = _nvidia_smi()
    info["driver (nvidia-smi)"] = driver
    info["cuda driver API (nvidia-smi)"] = cuda_drv
    try:
        import torch
        info["torch.version.cuda"] = str(torch.version.cuda)      # None for a CPU wheel
        info["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "n/a"
        info["cuda available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["capability"] = f"{p.major}.{p.minor}"
            info["SMs"] = str(p.multi_processor_count)
            info["total_memory GiB"] = f"{p.total_memory / 2**30:.1f}"
            info["arch list in wheel"] = " ".join(torch.cuda.get_arch_list())
            try:
                info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
            except Exception:
                info["nccl"] = "n/a"
        else:
            info["gpu"] = "none"
    except Exception as e:
        info["torch error"] = f"{type(e).__name__}: {e}"
    return info


def smoke_test(seconds=1.0):
    """bf16 matmuls for about one second; checks the result against the CPU in fp32."""
    import torch
    n = 2048
    a = torch.randn(n, n, device="cuda")                         # (n, n) fp32
    b = torch.randn(n, n, device="cuda")                         # (n, n)
    ref = (a[:64].cpu() @ b.cpu())                               # (64, n) fp32 on the CPU
    got = (a[:64] @ b).cpu()                                     # (64, n) fp32 on the GPU
    ok = torch.allclose(ref, got, rtol=1e-3, atol=1e-2)          # fp32 cuBLAS vs CPU BLAS: tiny summation-order diffs
    a16, b16 = a.bfloat16(), b.bfloat16()
    _ = a16 @ b16                                                # warm-up: loads the kernel
    torch.cuda.synchronize()
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _ = a16 @ b16
        reps += 1
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    tflops = 2 * n ** 3 / dt / 1e12
    return ok, reps, dt, tflops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true", help="exit 1 if no CUDA device")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-smoke", action="store_true")
    args = ap.parse_args()

    info = collect()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        width = max(len(k) for k in info)
        for k, v in info.items():
            print(f"{k:<{width}}  {v}")

    has_gpu = info.get("cuda available") == "True"
    if has_gpu and not args.no_smoke:
        ok, reps, dt, tflops = smoke_test()
        print(f"smoke test: {reps} bf16 2048^3 matmuls in ~1 s, {dt * 1e3:.2f} ms each = {tflops:.1f} TFLOPS; "
              f"fp32 result matches CPU: {ok}")
        if not ok:
            print("FAIL: GPU matmul does not match CPU")
            sys.exit(2)
    elif not has_gpu:
        print("no CUDA device: skipping smoke test" + (" (FAIL: --require-gpu)" if args.require_gpu else ""))
        if args.require_gpu:
            sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
