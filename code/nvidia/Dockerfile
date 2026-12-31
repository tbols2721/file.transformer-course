# Dockerfile -- the tutorial's GPU image: NGC PyTorch + this repo's extra requirements.
#
# Chapter 30.10 explains every line. Build from the repo root so that
# requirements.txt is in the build context (copy code/nvidia/.dockerignore to
# the repo root first, or the whole repo is uploaded to the builder):
#
#   docker build -f code/nvidia/Dockerfile -t transformer-tutorial:ngc .
#   docker build -f code/nvidia/Dockerfile --build-arg NGC_TAG=26.09-py3 -t transformer-tutorial:ngc .
#
# Lint without building (needs Buildx >= 0.15):
#   docker build --check -f code/nvidia/Dockerfile .
#
# Run it with code/nvidia/run_container.sh (IMAGE=transformer-tutorial:ngc).

# check=error=true

# The base image is pinned by tag. 26.09-py3 is the newest tag on 2026-10-06:
# PyTorch 2.14.0a0+b2c75dd, CUDA 13.4.1, cuDNN 9.26.0, NCCL 2.31.2, Ubuntu 24.04,
# published for linux/amd64 and linux/arm64 (the Spark pulls arm64 automatically).
# To pin harder, use the index digest: nvcr.io/nvidia/pytorch:26.09-py3@sha256:6e8c...
ARG NGC_TAG=26.09-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}

# An ARG declared before FROM is only visible to FROM; re-declare it to use it
# below. (`docker build --check` flagged exactly this: UndefinedVar.)
ARG NGC_TAG

LABEL org.opencontainers.image.title="transformer-tutorial" \
      org.opencontainers.image.description="NGC PyTorch ${NGC_TAG} plus the tutorial's Chapter 11/23/26 requirements"

# HF_HOME is where transformers/datasets cache downloads. run_container.sh
# bind-mounts ~/.cache/huggingface from the host here, so models survive
# `docker run --rm`.
ENV HF_HOME=/hf_cache \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install the tutorial's extras WITHOUT touching the container's own PyTorch.
# 1. Write a constraints file pinning torch/torchvision to the versions that
#    NVIDIA built into the image (pip then refuses to replace them).
# 2. Drop the torch/torchvision lines from requirements.txt (they point at the
#    CPU wheels on the authoring machine).
# 3. Install the rest under those constraints and prove the imports work.
COPY requirements.txt /tmp/requirements.txt
RUN set -eux; \
    python -c "import importlib, importlib.util; \
        [print(f'{n}=={importlib.import_module(n).__version__}') \
         for n in ('torch', 'torchvision', 'numpy') if importlib.util.find_spec(n)]" \
        > /tmp/constraints.txt; \
    cat /tmp/constraints.txt; \
    grep -vE '^[[:space:]]*(torch|torchvision)([<>=!~ ]|$)' /tmp/requirements.txt > /tmp/req.txt; \
    pip install -c /tmp/constraints.txt -r /tmp/req.txt; \
    python -c "import torch, transformers, datasets, sacrebleu, sentencepiece; print('torch', torch.__version__, 'transformers', transformers.__version__)"

# The repo is bind-mounted here at run time (nothing from it is baked in).
WORKDIR /workspace

# JupyterLab is already installed in the NGC image and listens on 8888;
# the base image's ENTRYPOINT (/opt/nvidia/nvidia_entrypoint.sh) prints the
# version banner and then runs this command.
CMD ["bash"]
