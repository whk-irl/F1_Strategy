#!/bin/bash -l
#SBATCH --job-name=f1-2023-previous
#SBATCH --partition=dgxq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment snapshot}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DISABLE_PANDERA_IMPORT_WARNING=True
"${PYTHON:?Set PYTHON}" -m scripts.evaluate_2023_previous_model \
  --world "${ENERGY_WORLD:?Set gated world}" --run "${ENERGY_RUN:?Set selected run}" \
  --output "${ENERGY_OUTPUT:?Set new output}" --previous "${ENERGY_PREVIOUS:?Set previous run}"
