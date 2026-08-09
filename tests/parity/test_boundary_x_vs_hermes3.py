"""Tier-2/3 parity check: bsting_lite's x-direction (radial/plasma-edge)
boundary conditions (physics/boundary_x.py, wired into physics/rhs.py via
``SpeciesConfig.{density,momentum,pressure}_bc``) against a real, compiled
hermes-3 run on the curved fci-example-1 grid.

Found missing entirely on 2026-07-06 (see PARITY.md) while validating on a
real non-orthogonal grid for the first time: every straight-slab test grid
used until then never had a field line reach into the x guard cells, so
this was invisible. Two things are checked here:

1. ``apply_x_boundary`` reproduces hermes-3's own guard-cell values
   directly (not just the resulting ddt()) -- the load-bearing check, since
   a guard-cell formula that's subtly wrong could still coincidentally
   produce a small ddt() error that's easy to miss.
2. The full ``build_rhs`` pipeline (evolve_density/momentum/pressure + FCI
   interpolation) matches hermes-3's real ddt() using the *full* interior
   mask (no extra excluded layer near the x edge, unlike
   ``test_rhs_vs_hermes3_curved_grid.py``, which predates this port and
   still needs the extra margin).

Only ``dirichlet``/``dirichlet_o2`` and ``neumann``/``neumann_o2`` are
covered -- confirmed (by grepping every real ``examples/{fci,
stellarator}/*/BOUT.inp``) to be the only two boundary operators any real
FCI/stellarator config actually uses, and both pairs are literal synonyms
in hermes-3's own ``boundary_factory.cxx``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "x_boundary_conditions_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0

DIRICHLET_1 = (XBoundaryCondition("dirichlet", 1.0), XBoundaryCondition("neumann", 0.0))
DIRICHLET_NV = (XBoundaryCondition("dirichlet", 0.02), XBoundaryCondition("neumann", 0.0))
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
TOL = {"density": 1e-11, "momentum": 1e-11, "pressure": 1e-11}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_apply_x_boundary_matches_hermes3_guard_cells():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    mxg = raw_grid.mxg
    N_bc = np.asarray(
        apply_x_boundary(jnp.asarray(N), geometry.dx, mxg, *DIRICHLET_1)
    )
    diff = np.abs(N_bc - N)
    assert diff.max() < 1e-9, f"guard-cell max abs diff {diff.max():.3e} (tolerance 1e-9)"


def test_rhs_matches_hermes3_with_x_boundary_conditions():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=DIRICHLET_1, momentum_bc=DIRICHLET_NV, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=DIRICHLET_1, pressure_bc=NEUMANN_0),
        ),
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    # Full interior mask -- no extra excluded layer near the x edge needed
    # now that x boundary conditions are ported (contrast
    # test_rhs_vs_hermes3_curved_grid.py's mxg+1 margin).
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    for name in ("h+", "e"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
