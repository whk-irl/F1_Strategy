#!/bin/bash -l
#SBATCH --job-name=f1-fresh-vegas
#SBATCH --partition=dgxq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment snapshot}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"${PYTHON:?Set PYTHON to the project environment}" -m scripts.evaluate_fresh_vegas \
  --world "${ENERGY_WORLD:?Set the gated world directory}" \
  --runs "${ENERGY_RUN_PREFIX:?Set the training-run prefix}-42" \
    "${ENERGY_RUN_PREFIX}-11" "${ENERGY_RUN_PREFIX}-23" \
  --output "${ENERGY_OUTPUT:?Set an output path}"
