"""Focused evidence queries. metadata does not allocate a tensor; still use flock."""
import argparse
import importlib.metadata as md
import shutil
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["metadata","packages","tools","matmul","streams"])
args = parser.parse_args()
if args.mode == "packages":
    for package in ("torch", "triton", "jax", "tensorrt", "tensorrt_llm", "vllm", "nemo_toolkit", "megatron-core", "transformer-engine", "nvidia-dali-cuda130", "cudf-cu13"):
        try: version=md.version(package)
        except md.PackageNotFoundError: version="not installed in this venv"
        print(f"{package}: {version}")
elif args.mode == "tools":
    for tool in ("nvcc", "nsys", "ncu", "dcgmi", "nvidia-ctk", "brev"):
        print(f"{tool}: {shutil.which(tool) or 'not on PATH'}")
    for name in ("nvcc", "nsys", "ncu"):
        p=Path("/usr/local/cuda/bin")/name
        print(f"{p}: {'present' if p.exists() else 'absent'}")
else:
    import torch
    if args.mode == "metadata":
        p=torch.cuda.get_device_properties(0)
        print(f"torch={torch.__version__} wheel_cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()} nccl={torch.cuda.nccl.version()}")
        print(f"device={p.name} capability={p.major}.{p.minor} SMs={p.multi_processor_count} warp={p.warp_size} max_block={p.max_threads_per_block}")
    elif args.mode == "matmul":
        torch.manual_seed(0)
        x=torch.arange(6,device="cuda",dtype=torch.float32).reshape(2,3)  # (2,3)
        y=torch.ones((3,2),device="cuda")  # (3,2)
        z=x@y  # (2,2)
        torch.cuda.synchronize()
        print(f"matmul device={z.device} shape={tuple(z.shape)} result={z.tolist()}")
    elif args.mode == "streams":
        s=torch.cuda.Stream()
        with torch.cuda.stream(s):
            x=torch.ones(1003,device="cuda")  # (1003,)
            y=x+2  # (1003,)
        s.synchronize()
        print(f"stream checked sum={y.sum().item():.1f}")
