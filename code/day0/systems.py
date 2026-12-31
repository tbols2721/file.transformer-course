"""Small owned CPU demonstrations; no host settings or unrelated signals."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/day0/p0h"


def memory_lines():
    return [line for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith(("VmSize:", "VmRSS:"))]


def mmap_demo():
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "mapped.bin"
    mapped = np.memmap(path, dtype="int32", mode="w+", shape=(1024,))
    mapped[:] = np.arange(1024, dtype="int32")
    mapped.flush()
    print("file bytes:", path.stat().st_size)
    print("slice:", mapped[10:15].tolist())
    print("sum:", int(mapped.sum()))
    for line in memory_lines():
        print(line)
    del mapped
    reopened = np.memmap(path, dtype="int32", mode="r", shape=(1024,))
    print("reopened last:", int(reopened[-1]))
    del reopened


def worker(seconds, device):
    import torch
    if device != "cpu":
        raise ValueError("This Day 0 worker is CPU-only")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    print(f"rank={os.environ.get('RANK')} pid={os.getpid()} ppid={os.getppid()} device={device}", flush=True)
    time.sleep(seconds)


def tree():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "torchrun-workers.txt").open("w") as log:
        child = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                  "--nnodes=1", "--nproc_per_node=2", __file__, "worker",
                                  "--device", "cpu", "--seconds", "20"],
                                 env=dict(os.environ, OMP_NUM_THREADS="4"), stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 25
            while (OUT / "torchrun-workers.txt").read_text().count("device=cpu") < 2:
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("workers failed to become ready")
                time.sleep(.1)
            ids = [int(x) for x in Path(f"/proc/{child.pid}/task/{child.pid}/children").read_text().split()]
            # Query only the process family we created.
            result = subprocess.run(["ps", "--forest", "-o", "pid,ppid,pgid,sid,tty,comm,args",
                                     "-p", ",".join(str(x) for x in [child.pid] + ids)],
                                    text=True, capture_output=True, check=True)
            print(result.stdout, end="")
            child.wait(timeout=30)
            if child.returncode:
                raise RuntimeError(f"torchrun returned {child.returncode}")
            print((OUT / "torchrun-workers.txt").read_text(), end="")
        finally:
            if child.poll() is None:
                # TERM to launcher lets torchrun supervise its own workers.
                child.terminate()
                child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["mmap", "tree", "worker"])
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    if args.task == "worker":
        worker(args.seconds, args.device)
    else:
        globals()[args.task + ("_demo" if args.task == "mmap" else "")]()


if __name__ == "__main__":
    main()
