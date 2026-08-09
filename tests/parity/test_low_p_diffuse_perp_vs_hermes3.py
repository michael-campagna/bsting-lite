"""Tier-2/3 parity check (task #177 follow-up): bsting_lite's
low_p_diffuse_perp term -- the sibling of low_n_diffuse_perp
(evolve_density.cxx:324-326, evolve_momentum.cxx:278-281,
evolve_pressure.cxx:390-393), same operator
(operators/perpendicular.py::div_perp_lap_fv_index), but triggered by/applied
via a pressure-driven coefficient (``pressure_floor / floor(P, 1e-3*
pressure_floor)``) instead of low_n_diffuse_perp's density-driven one --
against the real, compiled hermes-3 binary, on all three of ddt(N)/ddt(NV)/
ddt(P) at once (unlike low_n_diffuse_perp, which only needed its own
ddt(Nh+) test since the density/momentum/pressure sites all share that same
formula).

Same on/off isolation strategy and BOUT.inp as
test_low_n_diffuse_perp_vs_hermes3.py (identical MMS_straight_slab grid/
profile), just toggling low_p_diffuse_perp instead -- see that file's own
docstring for the "doubly safe interior" and unset-boundary-condition
findings this reuses.

``pressure_floor = density_floor / Tnorm`` (real hermes-3's own formula,
``density_floor * (1./eV)`` with ``eV = Tnorm``) is computed at the
``physics/rhs.py::_finally_pass`` call site from ``sp.density_floor``/
``config.normalization.Tnorm`` -- not itself a real BOUT.inp option, so
nothing to parse here; this test just needs ``low_p_diffuse_perp=true`` in
the BOUT.inp used to generate the reference dumps.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "low_p_diffuse_perp_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_OFF = RUN_DIR / "data_off" / "BOUT.dmp.0.nc"
DMP_ON = RUN_DIR / "data_on" / "BOUT.dmp.0.nc"
BOUT_INP_OFF = RUN_DIR / "data_off" / "BOUT.inp"

_FIELD_TO_HERMES3_VAR = {"density": "Nh+", "momentum": "NVh+", "pressure": "Ph+"}


def test_low_p_diffuse_perp_matches_hermes3():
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
            dataclasses.replace(sp, low_p_diffuse_perp=True) if sp.name == "h+" else sp
            for sp in config_off.species_config
        ),
    )

    rhs_off = build_rhs(geometry, transform, fv_geometry, config_off)
    rhs_on = build_rhs(geometry, transform, fv_geometry, config_on)
    results_off = rhs_off(0.0, state0, None)
    results_on = rhs_on(0.0, state0, None)

    mxg = raw_grid.mxg
    doubly_safe_interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)

    for field, hermes3_var in _FIELD_TO_HERMES3_VAR.items():
        diff_mine = (
            np.asarray(results_on["species"]["h+"][field]) - np.asarray(results_off["species"]["h+"][field])
        )[doubly_safe_interior_x]

        ddt_off_hermes3 = get_field(DMP_OFF, f"ddt({hermes3_var})", t_index=0)
        ddt_on_hermes3 = get_field(DMP_ON, f"ddt({hermes3_var})", t_index=0)
        diff_hermes3 = (ddt_on_hermes3 - ddt_off_hermes3)[doubly_safe_interior_x]

        diff = np.abs(diff_mine - diff_hermes3)
        # Measured achieved precision here is ~1e-20-1e-21 (machine
        # epsilon) for all three fields.
        assert diff.max() < 1e-12, f"{field}: max abs diff {diff.max():.3e} (tolerance 1e-12)"
