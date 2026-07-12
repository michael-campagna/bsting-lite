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

# No `module load cudatoolkit` here: jax[cuda12] bundles its own CUDA 12.9
# runtime libs (cudnn/cublas/cusparse/etc. via pip, no system module needed).
# Loading the system cudatoolkit module shadows those bundled libs on
# LD_LIBRARY_PATH and breaks GPU detection (cusparseGetProperty fails,
# jax falls back to CPU) even though the library is present in the env.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate bsting

cd "$SLURM_SUBMIT_DIR"   # repo root (bsting_rf/) -- $0 is unreliable: SLURM copies
                          # the batch script to a spool dir before executing it, so
                          # dirname "$0" does not point back at the original checkout.

# bsting_rf is not pip-installed in the env, and `python <script>.py` puts the
# *script's* directory on sys.path, not cwd -- so scripts under tests/ can't
# `import bsting_rf` without this.
export PYTHONPATH="$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "Job: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Started: $(date -Is)"
python -c "import jax; print('JAX devices:', jax.devices())"

python "$@"

echo "Finished: $(date -Is)"
