"""Task #51: the CLI's own genuine end-to-end test -- BOUT.inp in,
bsting_rf.cli.run's own config loading + build_rhs + diffrax integration +
io/output.py writer out, no synthetic shortcuts. Every earlier parity test
in this project either hand-built a RunConfig in Python or assembled a
trajectory from a real hermes-3 dump directly; this drives the actual CLI
entrypoint unattended, the same way a real user would.

Reuses trajectory_all_physics_curved_with_sheath's own archived BOUT.inp
(copied unmodified) as input, with nout overridden down to 2 for speed
(matching hermes-3's own command-line key=value override convention).
Compares the written output against that same run's real hermes-3
reference dump. Not expected to be machine precision (see
tests/validation_runs/cli_end_to_end_curved/metadata.json): the CLI now
reads this file's own [solver] rtol/atol (tighter than the original
validated test's hand-picked settings), so the resulting trajectory
differs from hermes-3's own by the same "different adaptive-stepping
settings, same correct RHS" divergence this project's own multi-step
trajectory checks already documented -- checked here only for staying
well-bounded, not for matching the tighter machine-precision bars used
elsewhere.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

xhermes = pytest.importorskip("xhermes")

from bsting_rf.cli.run import run
from bsting_rf.grid.gridfile import load_raw_grid
from bsting_rf.io.hermes3_dump import get_field

REF_RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
REF_BOUT_INP = REF_RUN_DIR / "data" / "BOUT.inp"
REF_DMP = REF_RUN_DIR / "data" / "BOUT.dmp.0.nc"
GRID_FILE = REF_RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"

NOUT = 2
TOL = {"Nh+": 1e-4, "NVh+": 1e-2, "Ph+": 1e-4, "Ne": 1e-3, "Vort": 1e-3}


@pytest.fixture(scope="module")
def cli_output_dir(tmp_path_factory):
    if not REF_DMP.exists():
        pytest.skip(f"validation run not present: {REF_DMP}")

    data_dir = tmp_path_factory.mktemp("cli_run")
    shutil.copyfile(REF_BOUT_INP, data_dir / "BOUT.inp")
    run(data_dir, overrides={"nout": str(NOUT)})
    return data_dir


def test_cli_produces_xhermes_readable_output(cli_output_dir):
    ds = xhermes.open(str(cli_output_dir / "data"))
    assert set(ds.attrs["components"]) == {
        "h+", "e", "collisions", "vorticity", "sheath_boundary_parallel", "diamagnetic_drift_fci",
    }
    for name in ("Nh+", "NVh+", "Ph+", "Ne", "NVe", "Pe", "Vort", "phi"):
        assert name in ds.data_vars
    assert ds.sizes["t"] == NOUT + 1  # t=0 (prepended) + NOUT integrated outputs


def test_cli_trajectory_tracks_hermes3_reference(cli_output_dir):
    raw_grid = load_raw_grid(GRID_FILE)
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    ds = xhermes.open(str(cli_output_dir / "data"), unnormalise=False)
    for name in TOL:
        mine = ds[name].values
        for t_index in range(NOUT + 1):
            theirs = get_field(REF_DMP, name, t_index=t_index)
            diff = np.abs(mine[t_index] - theirs)[interior_x]
            assert diff.max() < TOL[name], (
                f"{name} t_index={t_index}: max abs diff {diff.max():.3e} (tolerance {TOL[name]})"
            )
