#!/bin/bash -l
#SBATCH --job-name=f1-energy-refine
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
"$PY" -m ml.pipelines.energy_refinement \
  --config configs/training.energy.json \
  --previous runs/energy-research-20261124 \
  --output "${ENERGY_OUTPUT:?Set a new output path}" \
  --epochs "${ENERGY_EPOCHS:-15}" \
  --seed "${ENERGY_SEED:-42}" ${ENERGY_VALIDATION_ONLY:-} ${ENERGY_EXTRA_OPTIONS:-}
