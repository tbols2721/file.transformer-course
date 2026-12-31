#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Reader builds go to work/day0/p0g. The author names another folder with P0G_OUT=...
OUT="${P0G_OUT:-work/day0/p0g}"
mkdir -p "$OUT/bin"
for kernel in vector_add saxpy_bandwidth matmul_naive; do
  /usr/local/cuda/bin/nvcc -arch=sm_121 -O2 "code/day0/cuda/$kernel.cu" -o "$OUT/bin/$kernel"
  printf 'compiled %s sm_121\n' "$kernel"
done
"$OUT"/bin/vector_add
"$OUT"/bin/saxpy_bandwidth
"$OUT"/bin/matmul_naive
# Partial final blocks test the bounds guards, rather than just divisible sizes.
"$OUT"/bin/vector_add 1003 128 --copy
"$OUT"/bin/matmul_naive 33
