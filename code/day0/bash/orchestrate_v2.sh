#!/usr/bin/env bash
# Existing, approved host only. Default preview has no network effects.
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
# Readers write under work/day0/bash; tests point BASH_COURSE_OUT at a temporary directory.
course_out=${BASH_COURSE_OUT:-$ROOT/work/day0/bash}
mkdir -p "$course_out/tmp"
# shellcheck source=code/day0/bash/lib.sh
source "$ROOT/code/day0/bash/lib.sh"
dry=1; host=''; seconds=120
while (($#)); do
    case $1 in
        --execute) dry=0; shift;; --dry-run) dry=1; shift;;
        --host|--seconds)
            (($# >= 2)) || die "$1 needs a value"
            case $1 in --host) host=$2;; --seconds) seconds=$2;; esac; shift 2;;
        --help) printf 'Usage: orchestrate_v2.sh --host SSH_ALIAS [--seconds N] [--execute]\n'; exit 0;;
        *) die "unknown option $1";;
    esac
done
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die 'use an SSH alias'
small_uint "$seconds" || die 'invalid deadline'
seconds=$((10#$seconds))
ssh_cmd=(ssh -o BatchMode=yes -o ConnectTimeout=5 "$host")
# Intentionally evaluated by the remote shell.
# shellcheck disable=SC2016
remote='cd "$HOME/file.transformer" || exit; mkdir -p runs/multigpu || exit; if test -e runs/multigpu/session.log; then echo "Refusing stale session.log; archive the previous run first" >&2; exit 64; fi; { MULTIGPU_SESSION_APPROVED=1 nohup bash code/nvidia/multi_gpu_session.sh </dev/null >runs/multigpu/nohup.out 2>&1 & }'
show "${ssh_cmd[@]}" "$remote"
if ((dry)); then printf 'preview: wait for SSH, sync source, launch, await marker, retrieve logs\n'; exit 0; fi
[[ ${MULTIGPU_SESSION_APPROVED:-0} == 1 ]] || die 'owner approval marker required for cloud work'
require ssh; require rsync; require timeout
start=$SECONDS; delay=1
until timeout 7 "${ssh_cmd[@]}" true; do
    ((SECONDS - start < seconds)) || { log 'SSH deadline exceeded'; exit 124; }
    sleep "$delay"; if ((delay < 8)); then delay=$((delay * 2)); fi
done
rsync -az --exclude .venv --exclude runs --exclude '*.pt' --exclude .git -- "$ROOT/" "$host:file.transformer/"
"${ssh_cmd[@]}" "$remote"
start=$SECONDS; delay=1
# Keep HOME for the remote shell.
# shellcheck disable=SC2016
until timeout 7 "${ssh_cmd[@]}" 'grep -Fq ":: done ===" "$HOME/file.transformer/runs/multigpu/session.log"'; do
    ((SECONDS - start < seconds)) || { log 'completion deadline exceeded; inspect remote logs'; exit 124; }
    sleep "$delay"; if ((delay < 8)); then delay=$((delay * 2)); fi
done
mkdir -p "$course_out/remote-results"
rsync -az --exclude '*.pt' -- "$host:file.transformer/runs/multigpu/" "$course_out/remote-results/"
log 'results retrieved; cloud lifetime remains the owner responsibility'
