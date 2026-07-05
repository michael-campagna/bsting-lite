#!/bin/bash
# Single-GPU SLURM job template for bsting_rf validation/production runs.
#
# Usage:
#   sbatch bsting_rf/cluster/run_gpu.sbatch <config.yaml-or-py-module> [extra args...]
#
# Every validation run (see the plan's Validation record-keeping section)
# should go through this template (or a copy of it) so the exact settings,
# job script, and logs can be archived under
# tests/validation_runs/<component>/<run_id>/ alongside the run's outputs.
#
# Confirmed available on this cluster (see `sinfo`): partition "gpu" with
# gpu:a100:2 / gpu:a100:8 GRES.

#SBATCH --job-name=bsting_rf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

module load cudatoolkit/12.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate bsting

cd "$(dirname "$0")/../.."   # repo root (bsting_rf/)

echo "Job: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Started: $(date -Is)"
python -c "import jax; print('JAX devices:', jax.devices())"

python "$@"

echo "Finished: $(date -Is)"
