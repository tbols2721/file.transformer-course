#!/usr/bin/env bash
# Named, loopback-bound local forwards. State stays under this repository.
# open NAME HOST LOCAL:DEST_HOST:DEST_PORT [...]; close NAME; list
# HOST should have no configured LocalForward (e.g. spark-batch in Ch27).
# State (control sockets) lives in work/chapters/ch27b/tunnels (your lesson folder);
# RUNS_DIR=DIR uses DIR/tunnels (the author's runs used RUNS_DIR=runs/27b).
# Keep DIR short: a Unix socket path must stay under 108 bytes.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
state="${RUNS_DIR:-$root/work/chapters/ch27b}/tunnels"
umask 077
mkdir -p "$state"
usage() { echo 'Usage: tunnel.sh open NAME HOST LOCAL:DEST_HOST:DEST_PORT [...] | close NAME | list' >&2; exit 2; }
(($#)) || usage
action=$1; shift
if [[ "$action" == list ]]; then
    (($# == 0)) || usage
    shopt -s nullglob
    found=0
    for meta in "$state"/*.host; do
        name=${meta##*/}; name=${name%.host}; host=$(cat "$meta")
        if ssh -S "$state/$name.sock" -O check "$host" >/dev/null 2>&1; then
            echo "$name: active ($host)"; else echo "$name: stale ($host)"; fi
        found=1
    done
    ((found)) || echo 'No named tunnels.'
    exit 0
fi
(($#)) || usage
name=$1; shift
[[ "$name" =~ ^[a-zA-Z0-9_-]{1,24}$ ]] || usage
sock="$state/$name.sock"; meta="$state/$name.host"
# Serialize operations for this name; never close an unrelated SSH master.
exec 9>"$state/$name.lock"
flock 9
case "$action" in
    open)
        (($# >= 2)) || usage
        host=$1; shift
        [[ "$host" != -* && "$host" != *$'\n'* && -n "$host" ]] || usage
        [[ ! -e "$meta" && ! -e "$sock" ]] || { echo 'Name already exists; close it first.' >&2; exit 1; }
        forwards=()
        for spec in "$@"; do
            # This beginner helper accepts DNS/IPv4 destinations. IPv6: use ssh directly.
            [[ "$spec" =~ ^([0-9]{1,5}):([a-zA-Z0-9._-]+):([0-9]{1,5})$ ]] || usage
            local_port=${BASH_REMATCH[1]}; remote_port=${BASH_REMATCH[3]}
            ((10#$local_port >= 1024 && 10#$local_port <= 65535 && 10#$remote_port >= 1 && 10#$remote_port <= 65535)) || usage
            forwards+=(-L "127.0.0.1:$spec")
        done
        if ! ssh -M -N -f -S "$sock" -o ControlMaster=yes -o ControlPersist=no \
            -o BatchMode=yes -o ExitOnForwardFailure=yes "${forwards[@]}" "$host"; then
            # This name was unused before our attempt; remove only our socket.
            rm -f -- "$sock"
            echo "Could not open $name; no named tunnel recorded." >&2
            exit 1
        fi
        printf '%s\n' "$host" > "$meta"
        echo "Opened $name ($host)."
        ;;
    close)
        (($# == 0)) || usage
        [[ -f "$meta" ]] || { echo 'Unknown named tunnel.' >&2; exit 1; }
        host=$(cat "$meta")
        if ssh -S "$sock" -O check "$host" >/dev/null 2>&1; then
            ssh -S "$sock" -O exit "$host"
        fi
        rm -f -- "$sock" "$meta"
        echo "Closed $name."
        ;;
    *) usage ;;
esac
