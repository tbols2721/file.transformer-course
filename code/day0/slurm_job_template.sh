#!/usr/bin/env bash
# Documentation template: replace gpu partition/account with your lab's values.
#SBATCH --job-name=day0-proof
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:02:00
#SBATCH --output=work/day0/slurm-%A_%a.out
# Optional at submission: --array=0-2%1 (three tasks, one at a time).
# Create work/day0 BEFORE sbatch: Slurm opens output before this script starts.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
export OMP_NUM_THREADS=4
# module load <site-python-or-cuda-module>  # ask your lab; not universal
# CPU proof inside a GPU allocation, intentionally no training yet.
srun .venv/bin/python -c 'import os, platform; print(platform.node()); print("array_index=" + os.environ.get("SLURM_ARRAY_TASK_ID", "none"))'
# Replace proof only after validating paths, environment, checkpoints and budget.
