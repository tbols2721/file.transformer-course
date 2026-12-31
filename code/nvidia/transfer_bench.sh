#!/usr/bin/env bash
# Upload ONE closed/immutable file to HOST using four transports.
# Usage on the Spark: transfer_bench.sh FILE LAPTOP_SSH_ALIAS
# Both machines need python3, rsync, tar, zstd, sha256sum; HOST needs key auth.
# Destinations: unique directories under HOST:~/file.transformer/work/chapters/ch27b/; RUNS_DIR=DIR (repo-relative) names another, e.g. the author's runs/27b.
# Deliberately do not delete remote results: inspect them before cleanup.
set -euo pipefail
(($# == 2)) || { echo 'Usage: transfer_bench.sh FILE HOST' >&2; exit 2; }
file=$(realpath -- "$1"); host=$2
[[ -f "$file" && "$host" != -* && "$host" != *$'\n'* ]] || exit 2
# A restricted basename keeps the remote shell and scp path unambiguous.
base=${file##*/}
[[ "$base" =~ ^[a-zA-Z0-9._-]+$ ]] || { echo 'Use a simple basename (letters, digits, dot, underscore, dash).' >&2; exit 2; }
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
runs_dir=${RUNS_DIR:-work/chapters/ch27b}; runs_dir=${runs_dir%/}; [[ "$runs_dir" =~ ^[a-zA-Z0-9._/-]+$ && "$runs_dir" != /* && "$runs_dir" != *..* ]] || { echo 'RUNS_DIR must be a simple path relative to the repository root.' >&2; exit 2; }; mkdir -p "$root/$runs_dir"
ssh_opts=(-o BatchMode=yes -o RequestTTY=no -o ClearAllForwardings=yes)
# Disabling multiplexing measures a new SSH connection for each transport.
ssh_opts+=(-o ControlMaster=no -o ControlPath=none)
remote="file.transformer/$runs_dir/transfer-$(date +%Y%m%dT%H%M%S)-$$"
ssh "${ssh_opts[@]}" "$host" "mkdir -p '$remote'/scp '$remote'/rsync '$remote'/rsync-z '$remote'/tar-zstd"
bytes=$(stat -c %s "$file"); checksum=$(sha256sum "$file" | awk '{print $1}')
clock() { python3 -c 'import time; print(time.monotonic_ns())'; }
printf 'method\tseconds\tMB/s\tsha256\n'
# -a does not imply compression. Remote rsync enables its delta algorithm, but a
# fresh destination has no basis file, so every byte is still sent.
for method in scp rsync rsync-z tar-zstd; do
    start=$(clock)
    case "$method" in
        scp) scp -q "${ssh_opts[@]}" "$file" "$host:$remote/$method/$base" ;;
        rsync) rsync -a -e 'ssh -o BatchMode=yes -o RequestTTY=no -o ClearAllForwardings=yes -o ControlMaster=no -o ControlPath=none' "$file" "$host:$remote/$method/" ;;
        rsync-z) rsync -az -e 'ssh -o BatchMode=yes -o RequestTTY=no -o ClearAllForwardings=yes -o ControlMaster=no -o ControlPath=none' "$file" "$host:$remote/$method/" ;;
        tar-zstd) tar -C "$(dirname "$file")" -cf - -- "$base" | zstd -q -T1 | \
            ssh "${ssh_opts[@]}" "$host" "zstd -dq | tar -xf - -C '$remote/$method'" ;;
    esac
    end=$(clock)
    got=$(ssh "${ssh_opts[@]}" "$host" "sha256sum '$remote/$method/$base'" | awk '{print $1}')
    [[ "$got" == "$checksum" ]] || { echo "Checksum failed: $method" >&2; exit 1; }
    python3 - "$method" "$bytes" "$start" "$end" <<'PY'
import sys
method, size, start, end = sys.argv[1:]
seconds = (int(end) - int(start)) / 1e9
print(f'{method}\t{seconds:.3f}\t{int(size)/1e6/seconds:.2f}\tOK')
PY
 done
printf 'Results retained at %s:%s\n' "$host" "$remote"
