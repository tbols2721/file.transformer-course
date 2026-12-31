#!/usr/bin/env bash
# Bounded foreground lifecycle. Optional arguments are a client command to run
# after readiness; they are never interpreted as shell source or vLLM flags.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ ${1:-} != --locked ]]; then
  exec flock "$root/.gpu.lock" timeout --signal=TERM 600 bash "$0" --locked "$@"
fi
shift
: "${MODEL_DIR:?Set MODEL_DIR to an existing local checkpoint directory}"
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967}
NAME=ch56-vllm
PORT=${PORT:-8019}
MODEL_NAME=${MODEL_NAME:-local-model}
CONTEXT=${CONTEXT:-4096}
UTIL=${UTIL:-0.5}
PROFILE=${PROFILE:-generic}
EAGER=${EAGER:-0}
# profile preserves the recorded default; none is a matched no-speculation control.
SPEC=${SPEC:-profile}
[[ $SPEC == profile || $SPEC == none ]] || exit 2
[[ $EAGER == 0 || $EAGER == 1 ]] || exit 2
export OMP_NUM_THREADS=4
[[ $IMAGE =~ ^vllm/vllm-openai@sha256:[a-f0-9]{64}$ ]] || { echo 'Use an inspected vLLM digest'; exit 2; }
[[ $PORT =~ ^[0-9]+$ && $CONTEXT =~ ^[0-9]+$ ]] || exit 2
(( PORT >= 1024 && PORT <= 65535 && CONTEXT > 0 )) || exit 2
awk -v u="$UTIL" 'BEGIN {exit !(u ~ /^0?\.[0-9]+$/ && u>0 && u<=0.5)}' || { echo 'UTIL must be in (0, 0.5]'; exit 2; }
[[ -f $MODEL_DIR/config.json ]] || { echo 'Missing checkpoint config'; exit 2; }
[[ $PROFILE == generic || $PROFILE == qwen38 ]] || exit 2
# Fail closed if Docker, NVIDIA telemetry or the user bus is inaccessible.
docker image inspect "$IMAGE" >/dev/null
[[ -z $(docker ps -q) ]] || { echo 'Stop the other container first'; exit 1; }
if docker inspect "$NAME" >/dev/null 2>&1; then echo 'Existing chapter container needs inspection'; exit 1; fi
systemctl --user list-units --no-pager >/dev/null
if systemctl --user is-active --quiet qwen38-hauhaucs-local.service; then echo 'HauhauCS is active'; exit 1; fi
compute=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $compute ]] || { echo 'Another GPU compute process is active'; exit 1; }
[[ -z $(ss -Hltn "sport = :$PORT") ]] || { echo 'Port occupied'; exit 1; }
run="$root/runs/56/general-$(date +%Y%m%dT%H%M%S)-$$"
cache="$root/runs/56/general-cache"
mkdir -p "$run" "$cache"
extra=()
if [[ $PROFILE == qwen38 ]]; then
  extra=(--language-model-only --no-enable-prefix-caching --no-async-scheduling
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
    --default-chat-template-kwargs '{"enable_thinking":false}'
    --generation-config vllm
    --override-generation-config '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1.0}')
  [[ $SPEC == none ]] || extra+=(--speculative-config '{"method":"mtp","num_speculative_tokens":4}')
fi
[[ $EAGER == 0 ]] || extra+=(--enforce-eager)
echo "START $(date -Is)"
owned=0
cleanup() {
  trap - EXIT TERM INT
  if [[ $owned == 1 ]]; then
    docker logs --timestamps "$NAME" > "$run/server.log" 2>&1 || true
    docker stop -t 5 "$NAME" >/dev/null || true
    docker rm "$NAME" >/dev/null || true
  fi
  date -Is
  docker ps -a
}
trap cleanup EXIT
trap 'exit 124' TERM INT
# No implicit downloads; immutable inputs and workspace-only writable cache.
owned=1
docker run -d --pull never --name "$NAME" --label tutorial.chapter=56 \
  --platform linux/arm64 --device nvidia.com/gpu=all --shm-size 8g \
  --user "$(id -u):$(id -g)" --security-opt no-new-privileges:true \
  -p "127.0.0.1:$PORT:8000" \
  --mount "type=bind,src=$(realpath "$MODEL_DIR"),dst=/model,readonly" \
  --mount "type=bind,src=$cache,dst=/cache" \
  -e HOME=/tmp -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e OMP_NUM_THREADS=4 \
  -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor -e CUDA_CACHE_PATH=/cache/cuda \
  "$IMAGE" /model --served-model-name "$MODEL_NAME" --host 0.0.0.0 --port 8000 \
  --max-model-len "$CONTEXT" --gpu-memory-utilization "$UTIL" \
  --max-num-seqs 1 --max-num-batched-tokens 8192 "${extra[@]}"
start=$SECONDS
until curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$PORT/health" > "$run/health.txt" 2>/dev/null; do
  (( SECONDS-start < 480 )) || { echo 'Load exceeded eight minutes'; exit 1; }
  [[ $(docker inspect -f '{{.State.Running}}' "$NAME") == true ]] || exit 1
  sleep 2
done
echo "Ready on http://127.0.0.1:$PORT/v1; logs: $run"
if (( $# )); then "$@"; else docker wait "$NAME"; fi
