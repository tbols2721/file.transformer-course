#!/usr/bin/env bash
# Transparent Transformers server from Chapter 33; uses only existing HF cache.
# Logs, benchmark JSON and evaluation output go to CH56_OUT (default work/chapters/ch56, your folder).
# runs/56 holds the recorded session and the task definition; the script reads the task from there
# and writes there only if you set CH56_OUT=runs/56.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=${CH56_OUT:-work/chapters/ch56}
[[ $out == /* ]] || out="$root/$out"
if [[ ${1:-} == --print-out ]]; then echo "$out"; exit 0; fi   # where the outputs would go; starts nothing
if [[ ${1:-} != --locked ]]; then
  exec flock "$root/.gpu.lock" timeout 300 bash "$0" --locked
fi
cd "$root"
export OMP_NUM_THREADS=4 HF_HOME="$root/runs/hf_cache" HF_HUB_OFFLINE=1
export CUDA_CACHE_PATH="$out/small-cuda-cache"
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || exit 1
[[ -z $(docker ps -q) && -z $(ss -Hltn 'sport = :8019') ]] || exit 1
mkdir -p "$out"
label=${CH56_LABEL:-small-hf}
[[ $label =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
start=$SECONDS
echo "START $(date -Is)"
.venv/bin/python code/nvidia/serve_hf_model.py --model Qwen/Qwen2.5-0.5B-Instruct --device cuda --dtype bf16 --port 8019 > "$out/$label-server.log" 2>&1 & server=$!
cleanup() {
  trap - EXIT TERM INT
  kill "$server" 2>/dev/null || true
  wait "$server" 2>/dev/null || true
  echo "STOP $(date -Is) elapsed_seconds=$((SECONDS-start))"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
}
trap cleanup EXIT
trap 'exit 124' TERM INT
until curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8019/health > /dev/null 2>&1; do
  kill -0 "$server" 2>/dev/null || { cat "$out/$label-server.log"; exit 1; }
  (( SECONDS-start < 120 )) || exit 1
  sleep 1
done
echo "READY $(date -Is) load_seconds=$((SECONDS-start))"
bash code/local_llms/health_check.sh http://127.0.0.1:8019
.venv/bin/python code/local_llms/client.py --model Qwen/Qwen2.5-0.5B-Instruct 'Reply with exactly READY'
.venv/bin/python code/local_llms/bench_local.py --url http://127.0.0.1:8019 --tokens 32 --repeats 1 --output "$out/$label-bench.json"
env -u OPENAI_API_KEY .venv/bin/python -m lm_eval --model local-chat-completions --model_args 'model=Qwen/Qwen2.5-0.5B-Instruct,base_url=http://127.0.0.1:8019/v1/chat/completions,num_concurrent=1,max_retries=1,tokenized_requests=False' --apply_chat_template --include_path runs/56/tasks --tasks ch56_smoke --limit 2 --output_path "$out/eval" --log_samples > "$out/$label-eval.txt" 2>&1
cat "$out/$label-eval.txt"
