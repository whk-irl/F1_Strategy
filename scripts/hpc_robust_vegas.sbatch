#!/bin/bash -l
#SBATCH --job-name=f1-robust-vegas
#SBATCH --partition=dgxq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment snapshot}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DISABLE_PANDERA_IMPORT_WARNING=True
"${PYTHON:?Set PYTHON}" -m scripts.evaluate_robust_vegas \
  --world "${ENERGY_WORLD:?Set the gated world}" \
  --previous "${ENERGY_PREVIOUS:?Set the previous policy}" \
  --runs "${ENERGY_RUN_PREFIX:?Set run prefix}-42" "${ENERGY_RUN_PREFIX}-11" "${ENERGY_RUN_PREFIX}-23" \
  --output "${ENERGY_OUTPUT:?Set output path}"
