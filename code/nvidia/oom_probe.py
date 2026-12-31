"""
oom_probe.py -- what happens when a CUDA allocation cannot be satisfied on the Spark's unified memory (32.8).

    flock ~/file.transformer/.gpu.lock timeout 120 python code/nvidia/oom_probe.py; echo "exit $?"

Allocates 1 GiB tensors one at a time, printing torch.cuda.mem_get_info() (free, total) every 10, until
torch.OutOfMemoryError is raised (caught and printed) or the OS kills the process (then `exit` is 137 and the
last line is missing). On CPU it prints "needs CUDA".
"""

import sys

import torch


def main():
    if not torch.cuda.is_available():
        print("needs CUDA")
        return
    free, total = torch.cuda.mem_get_info()
    print(f"start: free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB", flush=True)
    chunks = []
    try:
        for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 160):
            chunks.append(torch.empty(2**30, dtype=torch.uint8, device="cuda"))
            chunks[-1].fill_(1)                                       # touch it: unified memory is lazy
            if (i + 1) % 10 == 0:
                free, total = torch.cuda.mem_get_info()
                print(f"  {i + 1:4d} GiB allocated: free {free / 2**30:6.1f} GiB, "
                      f"allocated {torch.cuda.memory_allocated() / 2**30:6.1f} GiB", flush=True)
    except torch.OutOfMemoryError as e:
        print(f"torch.OutOfMemoryError after {len(chunks)} GiB:\n  {str(e)[:400]}", flush=True)
    finally:
        del chunks
        torch.cuda.empty_cache()
        print("released; exiting normally", flush=True)


if __name__ == "__main__":
    main()
