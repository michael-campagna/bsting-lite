"""Tier-3 curved-grid parity check (task #177 follow-up): bsting_lite's
low_n_diffuse_perp term on the real curved W7-X FCI grid
(``fci-example-1``/``transport-emc3``'s own grid), completing the flat-grid
check in ``test_low_n_diffuse_perp_vs_hermes3.py`` -- every other operator in
this project gets both a flat and a curved validation, and this one's own
"ported bug-for-bug" Z-direction quirk (see ``operators/perpendicular.py::
div_perp_lap_fv_index``'s docstring) is exactly the kind of thing that could
only show up once the Jacobian genuinely varies with y/z, which a flat
straight-slab grid can't exercise.

Same two-run on/off isolation strategy as the flat-grid check, reusing the
combined h+/e evolve_density/momentum/pressure + collisions +
sheath_boundary_parallel + electron_force_balance config from
``rhs_combined_fci_example_1_curved`` (whose own ``bndry_all = neumann``
choice for Nh+/NVh+/Ph+ avoids the zero-guard-cell artifact documented in the
flat-grid test's docstring -- confirmed here too via the same doubly-safe
interior restriction).
"""

import dataclasses
from pathlib import Path

import numpy as np

from bsting_lite.config.loader import load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "low_n_diffuse_perp_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_OFF = RUN_DIR / "data_off" / "BOUT.dmp.0.nc"
DMP_ON = RUN_DIR / "data_on" / "BOUT.dmp.0.nc"
BOUT_INP_OFF = RUN_DIR / "data_off" / "BOUT.inp"


def test_low_n_diffuse_perp_matches_hermes3_curved():
    if not DMP_OFF.exists() or not DMP_ON.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_OFF} / {DMP_ON}")

    raw_grid = load_raw_grid(GRID_FILE)
    config_off = load_run_config(BOUT_INP_OFF, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), config_off.normalization)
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
    # Measured achieved precision here is ~5.3e-20 absolute (~6.6e-9
    # relative -- the curved grid's own Jacobian variation, unlike the flat
    # grid, means the term's magnitude is small enough that a purely
    # absolute tolerance would be needlessly tight; tolerance chosen to
    # match every other curved-grid check in this project).
    assert diff.max() < 1e-12, f"max abs diff {diff.max():.3e} (tolerance 1e-12)"
