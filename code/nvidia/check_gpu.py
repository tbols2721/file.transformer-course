"""
check_gpu.py -- Chapter 28: print what the NVIDIA stack on this machine is, layer by layer.

    python code/nvidia/check_gpu.py            # on the Spark: driver, CUDA, cuDNN, GPU properties, memory, precisions
    python code/nvidia/check_gpu.py            # on a CPU-only machine: prints the versions and a clear "no CUDA" message, exit 0

Everything printed comes from torch, the CUDA driver (through torch) or nvidia-smi; nothing is hard-coded.
The precision block really runs a tiny matmul in every format and reports whether it worked.
"""

import platform
import shutil
import subprocess
import sys

import torch

GIB = 1024 ** 3


def nvidia_smi_query(fields):
    """Ask nvidia-smi for a few fields (comma separated); returns a list of strings, or None if it is absent."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return [s.strip() for s in out.strip().splitlines()[0].split(",")]


def try_matmul(dtype, device, n=64):
    """Run one n x n matmul in `dtype`; return ('ok', result dtype) or ('fail', error message)."""
    try:
        a = torch.randn(n, n, device=device).to(dtype)         # (n, n)
        b = torch.randn(n, n, device=device).to(dtype)         # (n, n)
        c = a @ b                                              # (n, n)
        torch.cuda.synchronize() if device == "cuda" else None
        return "ok", str(c.dtype).replace("torch.", "")
    except Exception as e:                                     # noqa: BLE001  (we want to report any failure)
        return "fail", str(e).splitlines()[0][:90]


def try_fp8_matmul(device, n=64):
    """fp8 matmul through torch._scaled_mm (E4M3 inputs, per-tensor fp32 scales, bf16 output)."""
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return "fail", "torch has no _scaled_mm / float8_e4m3fn"
    try:
        a = torch.randn(n, n, device=device).to(torch.float8_e4m3fn)        # (n, n)  row-major
        b = torch.randn(n, n, device=device).to(torch.float8_e4m3fn).t()    # (n, n)  column-major (a transposed view)
        one = torch.ones((), device=device, dtype=torch.float32)
        c = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)   # (n, n)
        torch.cuda.synchronize() if device == "cuda" else None
        return "ok", str(c.dtype).replace("torch.", "")
    except Exception as e:                                     # noqa: BLE001
        return "fail", str(e).splitlines()[0][:90]


def try_int8_matmul(device, n=64):
    """int8 x int8 -> int32 through torch._int_mm."""
    if not hasattr(torch, "_int_mm"):
        return "fail", "torch has no _int_mm"
    try:
        a = torch.randint(-127, 128, (n, n), device=device, dtype=torch.int8)   # (n, n)
        b = torch.randint(-127, 128, (n, n), device=device, dtype=torch.int8)   # (n, n)
        c = torch._int_mm(a, b)                                                 # (n, n) int32
        torch.cuda.synchronize() if device == "cuda" else None
        return "ok", str(c.dtype).replace("torch.", "")
    except Exception as e:                                     # noqa: BLE001
        return "fail", str(e).splitlines()[0][:90]


def main(argv=None):
    print("== software ==")
    print(f"python          {sys.version.split()[0]}  ({platform.machine()}, {platform.system()} {platform.release()})")
    print(f"torch           {torch.__version__}")
    print(f"torch.version.cuda   {torch.version.cuda}      (the CUDA *runtime/toolkit* this torch wheel was built against)")
    print(f"cuDNN (torch)   {torch.backends.cudnn.version()}")
    smi = nvidia_smi_query("driver_version,name,compute_cap,pstate,temperature.gpu,power.draw")
    if smi:
        print(f"nvidia-smi      driver {smi[0]}, GPU {smi[1]}, compute cap {smi[2]}, pstate {smi[3]}, "
              f"{smi[4]} C, {smi[5]}")
    else:
        print("nvidia-smi      not found on PATH")

    if not torch.cuda.is_available():
        print("\nNo CUDA device is visible to torch (torch.cuda.is_available() is False).")
        print("This is expected on a CPU-only machine or with a CPU-only torch wheel; nothing is wrong with the script.")
        print("On the DGX Spark, run it from ~/file.transformer/.venv (torch +cu130) to see the GPU sections.")
        return 0

    print("\n== GPU ==")
    p = torch.cuda.get_device_properties(0)
    print(f"name            {p.name}")
    print(f"capability      {p.major}.{p.minor}   (torch.cuda.get_arch_list(): {torch.cuda.get_arch_list()})")
    print(f"SMs             {p.multi_processor_count}")
    extra = []
    for attr in ("L2_cache_size", "max_threads_per_multi_processor", "regs_per_multiprocessor",
                 "shared_memory_per_multiprocessor", "warp_size", "is_integrated"):
        if hasattr(p, attr):
            extra.append(f"{attr}={getattr(p, attr)}")
    if extra:
        print("properties      " + ", ".join(extra))

    print("\n== memory ==")
    free, total = torch.cuda.mem_get_info(0)
    print(f"total_memory    {p.total_memory:,} bytes = {p.total_memory / GIB:.1f} GiB = {p.total_memory / 1e9:.1f} GB (decimal)")
    print(f"mem_get_info    free {free / GIB:.1f} GiB of {total / GIB:.1f} GiB")
    print(f"torch allocated {torch.cuda.memory_allocated() / GIB:.3f} GiB, reserved {torch.cuda.memory_reserved() / GIB:.3f} GiB")

    print("\n== precision support (one 64x64 matmul each) ==")
    print(f"bf16 supported  {torch.cuda.is_bf16_supported()}")
    print(f"float32 matmul precision: {torch.get_float32_matmul_precision()!r}; "
          f"allow_tf32 (matmul) {torch.backends.cuda.matmul.allow_tf32}, (cudnn) {torch.backends.cudnn.allow_tf32}")
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        status, info = try_matmul(dtype, "cuda")
        print(f"{name:6s} matmul   {status:4s} {info}")
    status, info = try_fp8_matmul("cuda")
    print(f"fp8    _scaled_mm {status:4s} {info}   (E4M3 inputs, fp32 scales)")
    status, info = try_int8_matmul("cuda")
    print(f"int8   _int_mm  {status:4s} {info}")
    print(f"fp4 dtype in torch: {hasattr(torch, 'float4_e2m1fn_x2')}   (storage only; NVFP4 matmuls need a kernel library)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
