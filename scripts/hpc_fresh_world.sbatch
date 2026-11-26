#!/bin/bash -l
#SBATCH --job-name=f1-fresh-world
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment snapshot}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY="${PYTHON:?Set PYTHON to the project environment}"
"$PY" -m ml.pipelines.energy_fresh_world --config configs/training.energy.json \
  --output "${ENERGY_WORLD_OUTPUT:-runs/energy-fresh-world}" ${ENERGY_PRACTICE:-}
