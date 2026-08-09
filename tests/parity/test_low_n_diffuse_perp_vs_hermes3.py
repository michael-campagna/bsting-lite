"""Tier-2/3 parity check (task #177): bsting_lite's low_n_diffuse_perp term
(evolve_density.cxx:319-322, via operators/perpendicular.py::
div_perp_lap_fv_index) against the real, compiled hermes-3 binary.

Two real hermes-3 runs, identical BOUT.inp except [h+] low_n_diffuse_perp=
false/true (data_off/data_on). Their ddt(Nh+) difference isolates exactly
this term from every other (already independently validated) contribution
to the density RHS -- the same isolation strategy the earlier
diffusion-flow-evolveT/anomalous_diffusion checks use, and more robust here
than a direct whole-ddt(Nh+) comparison since it doesn't require every other
term active in this minimal config to already be bit-exact.

Found and worked around while building this test: div_perp_lap_fv_index
reads i-1/i+1 (x) and z+-1 (periodic) neighbours, so even the first/last
interior-x cell's own output depends on one guard-cell value -- same
"doubly safe interior" requirement as
test_anomalous_diffusion_3d_vs_hermes3.py's own div_a_grad_perp_fv check
(see that file's docstring). This BOUT.inp leaves [Nh+] boundary conditions
unset, so real hermes-3's raw guard-cell N is exactly 0.0 (not a smooth
extrapolation) -- comparing at the plain interior_x = slice(mxg, nx - mxg)
picks up a huge, real-but-boundary-condition-driven gradient at the two
edge-adjacent cells that has nothing to do with the operator's own
correctness (confirmed directly: a standalone numpy reimplementation of
Div_Perp_Lap_FV_Index, fed hermes-3's own dumped N field including its zero
guard cells, reproduces hermes-3's ddt(Nh+) diff to a ratio of
1.0000000000000002 -- the operator formula itself was never wrong).
Restricting to doubly_safe_interior_x = slice(mxg + 1, nx - mxg - 1) removes
this guard-cell dependency and gives machine-precision agreement.
"""

import dataclasses
from pathlib import Path

import numpy as np

from bsting_lite.config.loader import load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "low_n_diffuse_perp_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_OFF = RUN_DIR / "data_off" / "BOUT.dmp.0.nc"
DMP_ON = RUN_DIR / "data_on" / "BOUT.dmp.0.nc"
BOUT_INP_OFF = RUN_DIR / "data_off" / "BOUT.inp"


def test_low_n_diffuse_perp_matches_hermes3():
    if not DMP_OFF.exists() or not DMP_ON.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_OFF} / {DMP_ON}")

    raw_grid = load_raw_grid(GRID_FILE)
    config_off = load_run_config(BOUT_INP_OFF, raw_grid)
    geometry = build_geometry(raw_grid, toroidal_y=False)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    state0 = load_initial_state(BOUT_INP_OFF, raw_grid, config_off, geometry)

    config_on = dataclasses.replace(
        config_off,
        species_config=tuple(
            dataclasses.replace(sp, low_n_diffuse_perp=True) if sp.name == "h+" else sp
            for sp in config_off.species_config
        ),
    )

    rhs_off = build_rhs(geometry, transform, fv_geometry, config_off)
    rhs_on = build_rhs(geometry, transform, fv_geometry, config_on)
    ddt_off_mine = np.asarray(rhs_off(0.0, state0, None)["species"]["h+"]["density"])
    ddt_on_mine = np.asarray(rhs_on(0.0, state0, None)["species"]["h+"]["density"])
    diff_mine = ddt_on_mine - ddt_off_mine

    ddt_off_hermes3 = get_field(DMP_OFF, "ddt(Nh+)", t_index=0)
    ddt_on_hermes3 = get_field(DMP_ON, "ddt(Nh+)", t_index=0)
    diff_hermes3 = ddt_on_hermes3 - ddt_off_hermes3

    mxg = raw_grid.mxg
    doubly_safe_interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)

    diff = np.abs(diff_mine - diff_hermes3)[doubly_safe_interior_x]
    # Measured achieved precision here is ~7.9e-23 (machine epsilon).
    assert diff.max() < 1e-12, f"max abs diff {diff.max():.3e} (tolerance 1e-12)"
