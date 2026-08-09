"""Tier-2/3 parity check: bsting_lite's thermal_force (physics/thermal_force.py,
wired into physics/rhs.py via ``config.include_thermal_force``) against a
real, compiled hermes-3 run on the curved fci-example-1 grid.

hermes-3's own ``thermal_force.cxx`` is not used by any real FCI/stellarator
example (confirmed by grepping every ``examples/{fci,stellarator}/*/
BOUT.inp``) -- ported anyway per the project's "include all the same
physics" scope. Two independent pieces are both exercised in one run:

- h+/e: the electron_ion branch (0.71 Z^2 n Grad_par(Te)).
- h+/c: the ion_ion branch, where "c" is a fake AA=12/Z=6 "carbon-like"
  species (not otherwise used anywhere in this project) purely to satisfy
  thermal_force.cxx's AA<4 (light) / AA>10 (heavy) trace-impurity
  criterion -- h+/e (AA=1, AA=1/1836) don't fit that pattern at all, so
  the ion_ion branch is otherwise silently skipped (matching
  thermal_force.cxx's own behaviour for combinations that don't fit).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "thermal_force_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
TOL = {"density": 1e-11, "momentum": 1e-11, "pressure": 1e-11}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_thermal_force_matches_hermes3_via_rhs():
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
            SpeciesConfig(name="h+", charge=1.0, AA=1.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="c", charge=6.0, AA=12.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
        ),
        include_thermal_force=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {
            "h+": _species_state(DMP_FILE, "h+"),
            "e": _species_state(DMP_FILE, "e"),
            "c": _species_state(DMP_FILE, "c"),
        },
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    for name in ("h+", "e", "c"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
