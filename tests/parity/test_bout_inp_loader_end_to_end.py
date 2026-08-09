"""BOUT.inp loader, stage 6+7: the capstone test. Loads one of this
project's own archived, real hermes-3 BOUT.inp files -- the exact same
file fed to hermes-3 itself, not a hand-transcribed Python RunConfig --
through config/loader.py, and checks two things against hermes-3's own
dump:

1. The loader's evaluated initial-condition arrays (config/loader.py::
   load_initial_state, which evaluates each [N<sp>]/[NV<sp>]/[P<sp>]
   function= expression via config/expressions.py+coordinates.py+
   resolve.py) match hermes-3's own t=0 dumped state exactly -- proof
   the FieldFactory port produces the same numbers hermes-3's own
   FieldFactory did, not just "the parser runs without error".
2. Feeding that loaded state into physics/rhs.py::build_rhs (built from
   the loader's own RunConfig, with zero hand-written Python config)
   reproduces hermes-3's own ddt() diagnostics to the same machine
   precision every other parity test in this project achieves --
   confirming the *component selection* (species discovery, type=
   parsing, charge/AA, thermal_conduction, boundary conditions) was
   assembled correctly too, not just the arithmetic.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.loader import load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "thermal_conduction_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
BOUT_INP = RUN_DIR / "data" / "BOUT.inp"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

TOL = {"density": 1e-12, "momentum": 1e-11, "pressure": 1e-12}
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}


def test_loaded_initial_state_matches_hermes3_dump_exactly():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    state = load_initial_state(BOUT_INP, raw_grid, run_config, geometry)

    # Full array, guard cells included: task #142 (2026-07-16) found the
    # earlier guard-cell exclusion here was covering up a real bug, not a
    # genuine hermes-3/bsting_lite coordinate-convention difference --
    # config/loader.py::load_initial_state now applies each species'
    # declared boundary condition (physics/boundary_x.py::apply_x_boundary)
    # to the freshly-evaluated function=, exactly matching what real
    # hermes-3 does at init(), confirmed here (a pure-neumann case) and
    # separately against a real Helios G1600 run (a mixed dirichlet_o2/
    # neumann case) to machine precision -- see PARITY.md's task #142 entry.
    for name in ("h+", "e"):
        for field, prefix in (("density", "N"), ("momentum", "NV"), ("pressure", "P")):
            mine = np.asarray(state["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"{prefix}{name}", t_index=0)
            diff = np.abs(mine - hermes3)
            assert diff.max() < 1e-13, (
                f"{name}.{field}: initial condition max abs diff {diff.max():.3e} vs hermes-3's own dump"
            )


def test_loaded_run_config_produces_correct_rhs():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)

    assert set(run_config.species) == {"h+", "e"}
    assert run_config.include_collisions is True
    h_plus = next(sp for sp in run_config.species_config if sp.name == "h+")
    electron = next(sp for sp in run_config.species_config if sp.name == "e")
    assert h_plus.thermal_conduction is True
    assert electron.thermal_conduction is True
    assert h_plus.charge == 1.0 and h_plus.AA == 1.0
    assert electron.is_electron is True
    assert abs(electron.AA - 1.0 / 1836.0) < 1e-15

    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    rhs = build_rhs(geometry, transform, fv_geometry, run_config)

    state = load_initial_state(BOUT_INP, raw_grid, run_config, geometry)
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    for name in ("h+", "e"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({FIELD_KEY[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, (
                f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol}) -- "
                "RunConfig assembled entirely from BOUT.inp, no hand-written Python config"
            )
