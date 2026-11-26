#!/bin/bash -l
#SBATCH --job-name=f1-adaptive-energy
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
"${PYTHON:?Set PYTHON}" -m scripts.train_energy_adaptive \
  --config configs/training.energy.json \
  --world "${ENERGY_WORLD:?Set gated world}" \
  --output "${ENERGY_OUTPUT:?Set a new output directory}" \
  --seed "${ENERGY_SEED:-42}" --epochs "${ENERGY_EPOCHS:-20}" \
  --probe-window "${ENERGY_PROBE_WINDOW:-12}" --pace-threshold "${ENERGY_PACE_THRESHOLD:-0.30}" \
  ${ENERGY_VALIDATION_ONLY:-}
