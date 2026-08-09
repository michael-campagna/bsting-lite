#!/bin/bash
# Single-GPU SLURM job template for bsting_lite validation/production runs.
#
# Usage:
#   sbatch bsting_lite/cluster/run_gpu.sbatch <config.yaml-or-py-module> [extra args...]
#
# Also works for pytest suites -- anything that ends up calling build_rhs()
# with real curved-grid physics (vorticity/chebyshev especially) JIT-
# compiles a large computational graph that is dramatically slower on the
# CPU-only interactive/sandbox environment than on a real GPU (confirmed:
# tests/parity/test_cli_restart.py -- 2 tests, 3 full CLI() calls each
# triggering its own from-scratch JIT compile -- took 3h23m on CPU-only
# hardware). For any test file/directory that exercises the CLI or
# build_rhs on a real grid, prefer:
#
#   cd bsting_rf && sbatch bsting_lite/cluster/run_gpu.sbatch -m pytest <path> [-v]
#
# over running pytest directly in an interactive/sandboxed session. MUST be
# submitted from the repo root (bsting_rf/) -- $SLURM_SUBMIT_DIR (used
# below for both `cd` and PYTHONPATH) is wherever `sbatch` was invoked
# from, not where this script lives. Pure-CPU/no-grid tests (most of
# tests/unit/) are fast either way and don't need this.
#
# Every validation run (see the plan's Validation record-keeping section)
# should go through this template (or a copy of it) so the exact settings,
# job script, and logs can be archived under
# tests/validation_runs/<component>/<run_id>/ alongside the run's outputs.
#
# Confirmed available on this cluster (see `sinfo`): partition "gpu" with
# gpu:a100:2 / gpu:a100:8 GRES.

#SBATCH --job-name=bsting_lite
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

# bsting_lite is not pip-installed in the env, and `python <script>.py` puts the
# *script's* directory on sys.path, not cwd -- so scripts under tests/ can't
# `import bsting_lite` without this.
export PYTHONPATH="$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "Job: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Started: $(date -Is)"
python -c "import jax; print('JAX devices:', jax.devices())"

python "$@"

echo "Finished: $(date -Is)"
