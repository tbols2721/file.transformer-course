"""Small stream-correct CUDA extension; run under the shared lock."""
import os
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]


def out_dir(environ=None, root=ROOT):
    """Reader builds go to work/day0/p0g; P0G_OUT names another folder (relative paths start at the repository root)."""
    return root / (os.environ if environ is None else environ).get("P0G_OUT", "work/day0/p0g")


os.environ["CUDA_HOME"] = "/usr/local/cuda"
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1"
os.environ["MAX_JOBS"] = "2"
import torch
from torch.utils.cpp_extension import load_inline

CPP = "torch::Tensor day0_add(torch::Tensor x, torch::Tensor y);"
CUDA = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
__global__ void add(const float* x,const float* y,float* z,int n) {
  int i=threadIdx.x+blockIdx.x*blockDim.x;
  if(i<n) z[i]=x[i]+y[i];
}
torch::Tensor day0_add(torch::Tensor x,torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda() && x.device()==y.device(), "same CUDA device required");
  TORCH_CHECK(x.scalar_type()==torch::kFloat32 && y.scalar_type()==torch::kFloat32, "float32 required");
  TORCH_CHECK(x.sizes()==y.sizes() && x.is_contiguous() && y.is_contiguous(), "equal contiguous shapes required");
  TORCH_CHECK(x.numel()<=2147483647, "input too large");
  c10::cuda::CUDAGuard guard(x.device());
  auto z=torch::empty_like(x); int n=x.numel();
  if(n) { add<<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),y.data_ptr<float>(),z.data_ptr<float>(),n); C10_CUDA_KERNEL_LAUNCH_CHECK(); }
  return z;
}
"""

def main():
    build = out_dir() / "inline_build"
    build.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    ext = load_inline(name="day0_p0g_add", cpp_sources=CPP, cuda_sources=CUDA,
                      functions=["day0_add"], build_directory=str(build), extra_cuda_cflags=["-O2"])
    print(f"inline build_or_load_s={time.perf_counter()-start:.3f}")
    torch.manual_seed(0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(1003, device="cuda", dtype=torch.float32)  # (1003,)
        y = torch.ones_like(x)  # (1003,)
        z = ext.day0_add(x, y)  # (1003,)
    stream.synchronize()
    torch.testing.assert_close(z, x+y, rtol=0, atol=0)
    torch.cuda.synchronize()
    print(f"inline n={x.numel()} max_error={(z-x-y).abs().max().item():.1f} last={z[-1].item():.1f} nondefault_stream=PASS")
    try:
        ext.day0_add(x.double(), y.double())
    except RuntimeError:
        print("inline dtype_guard=PASS")
    else:
        raise AssertionError("dtype guard failed")

if __name__ == "__main__":
    main()
