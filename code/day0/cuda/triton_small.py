"""Call Chapter 31's existing kernel without its large benchmark suite."""
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
# Reader cache goes to work/day0/p0g; P0G_OUT names another folder, TRITON_CACHE_DIR overrides both.
OUT = ROOT / os.environ.get("P0G_OUT", "work/day0/p0g")
os.environ.setdefault("TRITON_CACHE_DIR", str(OUT / "triton_cache"))
sys.path.insert(0, str(ROOT / "code/nvidia"))
import torch
from triton_kernels import triton_add
torch.manual_seed(0)
x = torch.arange(1003, device="cuda", dtype=torch.float32)  # (1003,)
y = torch.ones_like(x)  # (1003,)
z = triton_add(x, y, BLOCK=128)  # (1003,)
torch.cuda.synchronize()
torch.testing.assert_close(z, x+y, rtol=0, atol=0)
print(f"triton n={x.numel()} BLOCK=128 max_error={(z-x-y).abs().max().item():.1f} last={z[-1].item():.1f}")
