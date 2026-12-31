#!/usr/bin/env bash
# brev_sync.sh -- rsync between this repo (on the laptop or the Spark) and a Brev instance. Chapter 34.
#
# It is code/nvidia/sync.sh (Chapter 27) pointed at a Brev instance instead of the Spark, plus the
# reverse direction for bringing checkpoints home. The instance is addressed by the SSH alias that
# `brev login` / `brev refresh` write into ~/.brev/ssh_config (included from ~/.ssh/config), so
# plain `ssh <name>` and therefore plain rsync work; no brev command runs here.
#
# usage:
#   code/nvidia/brev_sync.sh [-n|--dry-run] [--delete] [--host] push <instance> [--data]
#   code/nvidia/brev_sync.sh [-n|--dry-run] [--host]            pull <instance> [REL ...]
#
#   push             repo -> <instance>:$BREV_DIR/   (no .venv, no .git, no runs/, no *.pt)
#   push --data      also code/wmt14/data/wmt14/ (the prepared WMT14 set, ~2 GB, includes train.pt)
#   pull             <instance>:$BREV_DIR/{code/wmt14/runs,runs,work/chapters}/  (work/chapters = your lesson folders)
#                    -> ./runs/brev/<instance>/{wmt14_runs,runs,work/chapters}/   (checkpoints, logs, figures)
#   pull REL ...     explicit paths relative to the remote repo -> ./runs/brev/<instance>/REL
#   --dry-run / -n   show what WOULD be copied, copy nothing
#   --delete         push only: also remove remote files that no longer exist locally
#   --host           use the "<instance>-host" alias (the VM, not the container; container mode only)
#   <instance>       the Brev instance name, or user@host for any other machine
#
# environment:  BREV_DIR  remote repo path (default workspace/file.transformer, relative to the
#                         remote $HOME; /home/ubuntu/workspace is what Brev keeps across stop/start)
#
# Brev's generated ssh config sets "RequestTTY yes"; rsync has no terminal, so we pass
# -o RequestTTY=no to keep ssh quiet about it.
set -euo pipefail

DRY=""
DELETE=""
HOST_SUFFIX=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n) DRY="--dry-run" ;;
        --delete)     DELETE="--delete" ;;
        --host)       HOST_SUFFIX="-host" ;;
        -h|--help)    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: $1" >&2; exit 2 ;;
        *) break ;;
    esac
    shift
done
if [[ $# -lt 2 ]]; then
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
ACTION="$1"; INSTANCE="$2"; shift 2
REMOTE_DIR="${BREV_DIR:-workspace/file.transformer}"
if [[ "$INSTANCE" == *@* ]]; then TARGET="$INSTANCE"; else TARGET="${INSTANCE}${HOST_SUFFIX}"; fi

# Repo root = two directories above this script, wherever it is called from.
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RSYNC=(rsync -azh --partial --itemize-changes -e "ssh -o RequestTTY=no" $DRY)
# -a archive  -z compress  -h human sizes  --partial keep a half-sent 779 MB train.pt on a dropped
# connection and resume it next time  --itemize-changes show WHY each file is sent

# Things that must not travel: the venv (wrong architecture: aarch64 on the Spark, x86_64 on Brev),
# Python bytecode, run outputs and checkpoints (they come BACK with pull), editor/VCS state.
EXCLUDES=(
    --exclude .venv
    --exclude .git
    --exclude __pycache__
    --exclude '*.pyc'
    --exclude .pytest_cache
    --exclude .ipynb_checkpoints
    --exclude runs/
    --exclude '*.pt'
    --exclude .gpu.lock
    --exclude .brev_env.sh
)

case "$ACTION" in
  push)
    WITH_DATA=0
    for a in "$@"; do [[ "$a" == "--data" ]] && WITH_DATA=1; done
    echo "push $SRC/ -> $TARGET:$REMOTE_DIR/ ${DRY:+(dry run)} ${DELETE:+(with --delete)}"
    "${RSYNC[@]}" $DELETE "${EXCLUDES[@]}" "$SRC/" "$TARGET:$REMOTE_DIR/"
    if [[ $WITH_DATA -eq 1 ]]; then
        DATA="code/wmt14/data/wmt14"
        [[ -d "$SRC/$DATA" ]] || { echo "no $DATA here; run it on the machine that prepared WMT14 (the Spark)" >&2; exit 1; }
        echo "push $SRC/$DATA/ -> $TARGET:$REMOTE_DIR/$DATA/ ${DRY:+(dry run)}"
        # no *.pt exclude here: train.pt / valid.pt / test.pt ARE the data
        "${RSYNC[@]}" --info=progress2 "$SRC/$DATA/" "$TARGET:$REMOTE_DIR/$DATA/"
    fi
    ;;
  pull)
    DEST="$SRC/runs/brev/${INSTANCE}"
    if [[ $# -eq 0 ]]; then set -- code/wmt14/runs runs work/chapters; fi
    for REL in "$@"; do
        case "$REL" in
            code/wmt14/runs) LOCAL="$DEST/wmt14_runs" ;;
            runs)            LOCAL="$DEST/runs" ;;
            *)               LOCAL="$DEST/$REL" ;;
        esac
        echo "pull $TARGET:$REMOTE_DIR/$REL/ -> $LOCAL/ ${DRY:+(dry run)}"
        [[ -n "$DRY" ]] || mkdir -p "$LOCAL"
        # ckpt_*.pt are NOT excluded here: the checkpoints are what we are bringing home.
        "${RSYNC[@]}" --info=progress2 --exclude hf_cache/ --exclude bin/ --exclude __pycache__ \
            "$TARGET:$REMOTE_DIR/$REL/" "$LOCAL/" || echo "  (nothing at $REL, or the instance is unreachable)"
    done
    ;;
  *)
    echo "action must be push or pull (got '$ACTION')" >&2; exit 2 ;;
esac
