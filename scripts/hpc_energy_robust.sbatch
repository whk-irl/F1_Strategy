#!/bin/bash -l
#SBATCH --job-name=f1-robust-energy
#SBATCH --partition=dgxq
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
export DISABLE_PANDERA_IMPORT_WARNING=True
"${PYTHON:?Set PYTHON to the project environment}" -m ml.pipelines.energy_robust_policy \
  --config configs/training.energy.json \
  --world "${ENERGY_WORLD:?Set the gated world}" \
  --previous "${ENERGY_PREVIOUS:?Set the previous policy}" \
  --output "${ENERGY_OUTPUT:?Set a new output directory}" \
  --epochs "${ENERGY_EPOCHS:-20}" --seed "${ENERGY_SEED:-42}" \
  ${ENERGY_VALIDATION_ONLY:-}
