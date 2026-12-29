#!/bin/bash -l
#SBATCH --job-name=f1-2023-world
#SBATCH --partition=dgxq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment snapshot}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DISABLE_PANDERA_IMPORT_WARNING=True
"${PYTHON:?Set PYTHON}" -m ml.pipelines.energy_fresh_world \
  --config "${ENERGY_CONFIG:-configs/training.energy.json}" --output "${ENERGY_WORLD_OUTPUT:?Set output}" \
  --extra-sprint-holdout data/holdout_2025_sprints \
  --extra-sprint-holdout data/holdout_2024_sprints \
  --extra-sprint-holdout data/holdout_2023_sprints
