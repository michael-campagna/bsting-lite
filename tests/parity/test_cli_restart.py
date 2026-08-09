"""Task #187: validates restart=true's core claim -- resuming from a
run's own dump partway through gives (very nearly) the same trajectory as
running straight through, with no separate restart-file format needed.

Reuses trajectory_all_physics_curved_with_sheath's own archived BOUT.inp
(same fixture test_cli_run.py already uses) -- a real, non-trivial physics
combo (h+/e density+momentum+pressure, collisions, vorticity with the
default chebyshev+warm-start Laplacian method, sheath_boundary_parallel,
diamagnetic_drift_fci), run via the actual CLI entrypoint both ways:

- straight: cold start, NOUT outputs in one process.
- split: cold start for NOUT_SPLIT outputs, then a *second*, independent
  `run()` call with restart=true on the same directory for the remaining
  outputs.

Not expected to be bit-identical: diffrax's adaptive step-size controller
loses its own internal step-size history across the restart seam (starts
back at dt0=1e-6 rather than whatever step size it had converged to just
before t0) -- exactly the same non-issue real hermes-3's own CVODE-based
restart already accepts (see PARITY.md's task #187 entry). The physical
state itself should still match closely, since restart's whole point is
that no information about the physical state itself is lost.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

xhermes = pytest.importorskip("xhermes")

from bsting_lite.cli.run import run

REF_RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
REF_BOUT_INP = REF_RUN_DIR / "data" / "BOUT.inp"
REF_DMP = REF_RUN_DIR / "data" / "BOUT.dmp.0.nc"

NOUT_TOTAL = 4
NOUT_SPLIT = 2
TOL = {"Nh+": 1e-6, "NVh+": 1e-4, "Ph+": 1e-6, "Ne": 1e-6, "Vort": 1e-6}


@pytest.fixture(scope="module")
def straight_dir(tmp_path_factory):
    if not REF_DMP.exists():
        pytest.skip(f"validation run not present: {REF_DMP}")
    data_dir = tmp_path_factory.mktemp("cli_restart_straight")
    shutil.copyfile(REF_BOUT_INP, data_dir / "BOUT.inp")
    run(data_dir, overrides={"nout": str(NOUT_TOTAL)})
    return data_dir


@pytest.fixture(scope="module")
def split_dir(tmp_path_factory):
    if not REF_DMP.exists():
        pytest.skip(f"validation run not present: {REF_DMP}")
    data_dir = tmp_path_factory.mktemp("cli_restart_split")
    shutil.copyfile(REF_BOUT_INP, data_dir / "BOUT.inp")
    run(data_dir, overrides={"nout": str(NOUT_SPLIT)})
    run(data_dir, overrides={"nout": str(NOUT_TOTAL - NOUT_SPLIT), "restart": "true"})
    return data_dir


def test_restart_preserves_pre_restart_history(split_dir):
    ds = xhermes.open(str(split_dir), unnormalise=False)
    # t=0 (prepended) + NOUT_TOTAL outputs, continuous, not just the
    # post-restart tail -- confirms load_restart_trajectory's whole-history
    # reload actually keeps the dump one single growing file.
    assert ds.sizes["t"] == NOUT_TOTAL + 1


def test_restart_matches_straight_through_trajectory(straight_dir, split_dir):
    straight = xhermes.open(str(straight_dir), unnormalise=False)
    split = xhermes.open(str(split_dir), unnormalise=False)
    assert straight.sizes["t"] == split.sizes["t"] == NOUT_TOTAL + 1

    for name in TOL:
        mine_straight = straight[name].values
        mine_split = split[name].values
        for t_index in range(NOUT_TOTAL + 1):
            diff = np.abs(mine_straight[t_index] - mine_split[t_index])
            scale = np.maximum(np.abs(mine_straight[t_index]), 1e-10)
            rel = diff / scale
            assert rel.max() < TOL[name], (
                f"{name} t_index={t_index}: max rel diff {rel.max():.3e} (tolerance {TOL[name]})"
            )
