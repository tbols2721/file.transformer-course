"""CPU arithmetic for the benchmark counters and launch coordinates."""
from pathlib import Path
import json
import re
import statistics

def launch_geometry(n, threads):
    if n < 1 or not 1 <= threads <= 1024:
        raise ValueError("positive n and threads in [1,1024] required")
    blocks = (n + threads - 1) // threads
    return blocks, blocks*threads-n

def rates(n, ms, operation):
    if n < 1 or ms <= 0:
        raise ValueError("positive size and duration required")
    if operation in ("add", "saxpy"):
        byte_count = 3*n*4
        flop_count = n*(1 if operation=="add" else 2)
    elif operation=="matmul":
        byte_count = 3*n*n*4  # minimum logical traffic, not actual DRAM
        flop_count = 2*n**3
    else:
        raise ValueError("unknown operation")
    return byte_count/(ms*1e6), flop_count/(ms*1e6)

def main():
    root=Path(__file__).resolve().parents[3]
    base=root/"runs/day0/p0g"
    blocks, padding=launch_geometry(1003,128)
    print(f"n=1003 threads=128 blocks={blocks} padded_threads={padding}")
    print(f"block=7 thread=106 global_index={7*128+106} valid={7*128+106<1003}")
    print(f"block=7 thread=107 global_index={7*128+107} valid={7*128+107<1003}")
    print(f"add n=16777216 logical_bytes={3*16777216*4} logical_flops={16777216}")
    text=json.loads((base/"ladder.json").read_text())["stdout"]
    for op,name in (("add","vector_add"),("saxpy","saxpy"),("matmul","matmul_naive")):
        line=next(line for line in text.splitlines() if line.startswith(name))
        n=int(re.search(r"n=(\d+)",line)[1]); ms=float(re.search(r"ms=([\d.]+)",line)[1])
        gb,gf=rates(n,ms,op)
        print(f"{op}: logical_GB/s={gb:.2f} GFLOP/s={gf:.2f} reference_fraction={gb/262 if op!='matmul' else gf/98000:.4f}")
    if (base/"sweep.json").exists():
        sweep=json.loads((base/"sweep.json").read_text())["stdout"]
        for threads in (32,128,256,1024):
            times=[float(re.search(r"ms=([\d.]+)",line)[1]) for line in sweep.splitlines() if f"threads={threads} " in line]
            print(f"threads={threads} trials={len(times)} median_ms={statistics.median(times):.6f} min_ms={min(times):.6f} max_ms={max(times):.6f}")
if __name__=="__main__":
    main()
