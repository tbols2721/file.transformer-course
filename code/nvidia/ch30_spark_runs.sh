#!/usr/bin/env bash
# ch30_spark_runs.sh -- the Chapter 30 "inside the container" commands, run for
# real on the DGX Spark once nvcr.io/nvidia/pytorch:26.09-py3 is pulled.
# Every GPU-touching docker run is wrapped in flock on the shared GPU lock.
#
#   bash ~/file.transformer/code/nvidia/ch30_spark_runs.sh 2>&1 | tee ~/file.transformer/runs/ch30/spark_runs.log
set -uo pipefail
cd ~/file.transformer
LOCK=~/file.transformer/.gpu.lock
RUN=code/nvidia/run_container.sh
IMAGE=nvcr.io/nvidia/pytorch:26.09-py3

step() { echo; echo "################ $*"; }

step "docker images (after the pull)"
docker images

step "nvidia-smi / uptime before GPU work"
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv; uptime

step "1. first shell: banner + the three layers (run_container.sh -- ...)"
flock "$LOCK" timeout 300 bash "$RUN" -- bash -c 'nvidia-smi --query-gpu=name,driver_version --format=csv; python -c "import torch; print(torch.cuda.is_available(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"; env | grep -E "^(NVIDIA_PYTORCH_VERSION|CUDA_VERSION|CUDNN_VERSION|NCCL_VERSION|JUPYTER_PORT|HF_HOME)="; id; ls /workspace | head; df -h /dev/shm | tail -1; python -c "import platform; print(platform.machine())"'

step "2. the test suite inside, as my uid (run_container.sh --user)"
flock "$LOCK" timeout 600 bash "$RUN" --user -- python -m pytest code/test_transformer.py -q

step "3. Chapter 29 verify_env.py inside (if present)"
if [ -f code/nvidia/verify_env.py ]; then flock "$LOCK" timeout 300 bash "$RUN" --user -- python code/nvidia/verify_env.py; else echo "(no verify_env.py)"; fi

step "4. a Chapter 9 training run on the GPU inside (02_train_reverse_task.py)"
flock "$LOCK" timeout 600 bash "$RUN" --user -- python code/02_train_reverse_task.py 2>&1 | tail -8

step "5. JupyterLab inside: start detached, curl the API through the published loopback port, stop"
docker rm -f tutorial-jupyter >/dev/null 2>&1 || true
flock "$LOCK" timeout 180 bash -c '
  NAME=tutorial-jupyter JUPYTER_PORT=8888 bash '"$RUN"' --dry-run --user --jupyter
  docker run -d --rm --name tutorial-jupyter --gpus all --ipc=host \
     -v ~/file.transformer:/workspace -w /workspace \
     -v ~/.cache/huggingface:/hf_cache -e HF_HOME=/hf_cache \
     -p 127.0.0.1:8888:8888 --user "$(id -u):$(id -g)" -e HOME=/tmp \
     '"$IMAGE"' jupyter lab --ip 0.0.0.0 --port 8888 --no-browser --notebook-dir /workspace
  for i in $(seq 1 30); do sleep 1; curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8888/api >/dev/null 2>&1 && break; done
  echo "$ curl -s http://127.0.0.1:8888/api"; curl -s http://127.0.0.1:8888/api; echo
  echo "$ curl -s http://127.0.0.1:8888/lab (first line)"; curl -s -o /dev/null -w "HTTP %{http_code}\n" http://127.0.0.1:8888/lab
  echo "$ docker logs tutorial-jupyter | grep -E \"http://|token\" | head -3"; docker logs tutorial-jupyter 2>&1 | grep -E "http://|token" | head -3
  echo "$ docker ps --format ..."; docker ps --format "{{.Names}} {{.Image}} {{.Ports}} {{.Status}}"
  echo "$ docker stop tutorial-jupyter"; docker stop tutorial-jupyter
'

step "6. build code/nvidia/Dockerfile on top of the pulled image (pip only; no image pull)"
mkdir -p runs/ch30/ctx && cp requirements.txt runs/ch30/ctx/ && cp code/nvidia/.dockerignore runs/ch30/ctx/.dockerignore
( time docker build -f code/nvidia/Dockerfile -t transformer-tutorial:ngc runs/ch30/ctx ) 2>&1 | grep -vE "^#[0-9]+ (sha256|extracting|DONE|CACHED|resolve|transferring)" | tail -40

step "7. run the built image: extras import + tests (IMAGE=transformer-tutorial:ngc)"
flock "$LOCK" timeout 600 bash -c 'IMAGE=transformer-tutorial:ngc bash '"$RUN"' --user -- python -c "import torch, transformers, datasets, sacrebleu, sentencepiece; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, datasets.__version__)"'
flock "$LOCK" timeout 600 bash -c 'IMAGE=transformer-tutorial:ngc bash '"$RUN"' --user -- python -m pytest code/test_transformer.py -q'

step "8. ownership check on the bind mount after the --user runs"
ls -ln runs/ | head -5; find code -maxdepth 2 -user root 2>/dev/null | head -5 || true

step "9. final state"
docker images; docker ps -a --format "{{.Names}} {{.Status}}"; echo "(no containers should remain)"
