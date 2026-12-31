#!/usr/bin/env bash
# Bounded lifecycle: the lock stays held until the detached container is removed.
# Usage: start_nemotron.sh [--print-paths] [32k|256k] [dspark|none] [label] [client command...]
# Outputs go to $RUN_ROOT/<label>/. RUN_ROOT defaults to work/chapters/ch57/runs, so
# reader runs never write the author's evidence. The reference evidence in runs/57/
# (dspark-01, none-01, dspark-followup) was produced with RUN_ROOT=runs/57.
# CACHE_DIR (compilation caches, writable mount) defaults to runs/57/cache.
# Relative RUN_ROOT/CACHE_DIR values are resolved against the repository root.
# --print-paths resolves and prints the paths, then exits without locking or starting anything.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
entry=''
case ${1:-} in --locked|--print-paths) entry=$1; shift;; esac
if [[ -z $entry ]]; then
  # 45 s after TERM, KILL; internal deadlines below leave >=30 s for cleanup before TERM.
  exec flock "$ROOT/.gpu.lock" timeout --signal=TERM --kill-after=45 600 bash "$0" --locked "$@"
fi
preset=${1:-32k}; mode=${2:-dspark}; label=${3:-$(date +%Y%m%dT%H%M%S)}
client_command=()
if (( $# > 3 )); then client_command=("${@:4}"); fi
[[ $label =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Unsafe run label'; exit 2; }
case $preset in 32k) context=32768;; 256k) context=262144;; *) exit 2;; esac
case $mode in dspark) spec=(--speculative-config '{"model":"/draft","num_speculative_tokens":3}');; none) spec=();; *) exit 2;; esac
abspath() { if [[ $1 == /* ]]; then printf '%s' "$1"; else printf '%s/%s' "$ROOT" "$1"; fi; }
RUN_ROOT=$(abspath "${RUN_ROOT:-work/chapters/ch57/runs}")
CACHE_DIR=$(abspath "${CACHE_DIR:-runs/57/cache}")
MODEL_DIR=${MODEL_DIR:-$HOME/data/models/nemotron35-lightning/bee7596271d1495f6992ae224aefde4410e816b8}
DRAFT_DIR=${DRAFT_DIR:-$HOME/data/models/nemotron35-lightning-dspark/8a0177116d138011e63103110f136ec0ca09ebbf}
REPORT_DIR="$RUN_ROOT/$label"
CONTAINER=ch57-nemotron
IMAGE=vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967
export REPORT_DIR CONTAINER
if [[ $entry == --print-paths ]]; then
  printf 'REPORT_DIR=%s\nCACHE_DIR=%s\nEXISTS=%s\n' "$REPORT_DIR" "$CACHE_DIR" "$([[ -e $REPORT_DIR ]] && echo yes || echo no)"
  exit 0
fi
[[ ! -e $REPORT_DIR ]] || { echo 'Run label already exists'; exit 1; }
[[ -f $MODEL_DIR/model.safetensors.index.json && -f $DRAFT_DIR/model.safetensors ]] || exit 1
# Refuse coexistence, occupied ports, and pre-existing objects; never remove them.
for name in nemotron35-lightning-local qwen38-nvfp4-local "$CONTAINER"; do
  if docker container inspect "$name" >/dev/null 2>&1; then echo "Container exists: $name"; exit 1; fi
done
systemctl --user list-units --no-pager >/dev/null
if systemctl --user is-active --quiet qwen38-hauhaucs-local.service; then exit 1; fi
[[ -z $(ss -Hltn 'sport = :8020') ]] || { echo 'Port occupied'; exit 1; }
compute=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $compute ]] || { echo 'GPU compute busy'; exit 1; }
docker image inspect "$IMAGE" >/dev/null # no implicit pull
mkdir -p "$CACHE_DIR" "$REPORT_DIR"
start=$(date +%s)
owned=0; monitor=''
cleanup() {
  rc=$?
  trap - EXIT TERM INT
  [[ -z $monitor ]] || { kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
  if [[ $owned == 1 ]]; then bash "$ROOT/code/nemotron/stop.sh"; fi
  printf 'STOP %s elapsed_seconds=%s exit=%s\n' "$(date -Iseconds)" "$(( $(date +%s)-start ))" "$rc" | tee -a "$REPORT_DIR/lifecycle.txt"
  docker ps -a | tee "$REPORT_DIR/cleanup.txt"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 124' TERM INT
printf 'START %s mode=%s context=%s\n' "$(date -Iseconds)" "$mode" "$context" | tee "$REPORT_DIR/lifecycle.txt"
free -b > "$REPORT_DIR/memory-before.txt"
# A label establishes ownership for cleanup. Weight mounts are immutable.
owned=1
docker run --pull never --detach --name "$CONTAINER" --label local.ch57.managed=nemotron \
 --platform linux/arm64 --device nvidia.com/gpu=all --shm-size 8g \
 --user "$(id -u):$(id -g)" --security-opt no-new-privileges:true \
 --publish 127.0.0.1:8020:8000 \
 --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
 --mount "type=bind,src=$DRAFT_DIR,dst=/draft,readonly" \
 --mount "type=bind,src=$CACHE_DIR,dst=/cache" \
 --env HOME=/tmp --env HF_HOME=/cache/huggingface --env HF_HUB_OFFLINE=1 \
 --env VLLM_NO_USAGE_STATS=1 --env DO_NOT_TRACK=1 \
 --env VLLM_CACHE_ROOT=/cache/vllm --env TRITON_CACHE_DIR=/cache/triton \
 --env TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor --env CUDA_CACHE_PATH=/cache/cuda \
 "$IMAGE" /model --served-model-name nemotron35-lightning \
 --host 0.0.0.0 --port 8000 --max-model-len "$context" \
 --gpu-memory-utilization 0.50 --max-num-seqs 1 --max-num-batched-tokens 8192 \
 --moe-backend marlin --kv-cache-dtype fp8 --enable-prefix-caching \
 --mamba-backend flashinfer --mamba-cache-mode align \
 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
 --default-chat-template-kwargs '{"enable_thinking":false}' \
 --generation-config auto --override-generation-config '{"temperature":1.0,"top_p":0.95}' "${spec[@]}"
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,temperature.gpu --format=csv -l 1 > "$REPORT_DIR/power.csv" & monitor=$!
# Reserve cleanup time within the outer ten-minute deadline.
until curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8020/health >/dev/null 2>&1; do
 [[ $(docker inspect -f '{{.State.Running}}' "$CONTAINER") == true ]] || exit 1
 (( $(date +%s)-start < 550 )) || { echo 'Readiness budget exhausted'; exit 124; }
 sleep 2
done
printf 'READY %s load_seconds=%s\n' "$(date -Iseconds)" "$(( $(date +%s)-start ))" | tee -a "$REPORT_DIR/lifecycle.txt"
curl --noproxy '*' -fsS http://127.0.0.1:8020/v1/models > "$REPORT_DIR/models.json"
free -b > "$REPORT_DIR/memory-ready.txt"
remaining=$(( 570 - ($(date +%s)-start) ))
((remaining > 0)) || exit 124
# The lab is a foreground child; signals terminate it before cleanup.
if (( ${#client_command[@]} )); then
 OMP_NUM_THREADS=4 timeout "$remaining" "${client_command[@]}"
else
 OMP_NUM_THREADS=4 timeout "$remaining" "$ROOT/.venv/bin/python" "$ROOT/code/nemotron/lab.py" --out "$REPORT_DIR" --mode "$mode" --context "$context"
fi
free -b > "$REPORT_DIR/memory-after.txt"
