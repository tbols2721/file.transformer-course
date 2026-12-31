"""Fresh process import/first call, then repeated warm operations. No cache flush."""
import time
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
torch.manual_seed(0)
x = torch.ones(256, device="cuda")  # (256,)
torch.cuda.synchronize()
t2 = time.perf_counter()
print(f"process_cold import_s={t1-t0:.6f} first_cuda_s={t2-t1:.6f}")
for i in range(3):
    start = time.perf_counter()
    import torch
    imported = time.perf_counter()
    y = torch.ones(256, device="cuda")  # (256,)
    torch.cuda.synchronize()
    print(f"warm_{i+1} import_s={imported-start:.6f} cuda_s={time.perf_counter()-imported:.6f}")
