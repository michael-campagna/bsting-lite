"""Tier-2/3 parity check: bsting_lite's Braginskii parallel viscosity
(physics/electron_viscosity.py, physics/ion_viscosity.py, wired into
physics/rhs.py via config.include_{electron,ion}_viscosity) against a
real, compiled hermes-3 run on the curved fci-example-1 grid.

Neither component is used by any real FCI/stellarator example in hermes-3
(confirmed by grepping every ``examples/{fci,stellarator}/*/BOUT.inp``) --
ported anyway per the project's "include all the same physics" scope, and
restricted to the parallel-only piece (``ion_viscosity``'s real default,
``perpendicular=false``) -- the perpendicular stress-tensor piece needs a
curvature vector (``bxcv``, a tokamak-equilibrium-grid field no real
FCI/stellarator grid provides) plus a ``DivJextra``/vorticity coupling and
z-averaged (``DC()``) quantities that don't make sense for a genuinely 3D
stellarator field.

This also exercises a new prerequisite: ``physics/rhs.py::_apply_collisions``
now accumulates each species' ``collision_frequency`` (self-collisions plus
every cross pair's asymmetric ``nu2_contribution``, previously computed by
``collide()`` but discarded since nothing consumed it) -- both viscosity
components need ``tau = 1/collision_frequency``.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "viscosity_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
TOL = {"density": 1e-11, "momentum": 1e-11, "pressure": 1e-11}
# The momentum residual (~2.27e-10 after the Bxy fix, down from ~7.85e-9)
# was root-caused and fixed 2026-07-06: BOUT-dev's Field3D operator/ and
# operator* propagate parallel slices as (a/b).yup() = a.yup()/b.yup() (and
# likewise for *) -- ion_viscosity.py/electron_viscosity.py were computing
# k=eta/Bxy and f=sqrt(Bxy)*V as combined fields *before* interpolating,
# but FCI interpolation doesn't commute with division/multiplication on a
# curved grid. See operators/finite_volume.py::div_par_k_grad_par_mod's
# docstring for the full derivation. Now genuine machine precision.


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_viscosity_matches_hermes3_via_rhs():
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
        ),
        include_collisions=True,
        include_electron_viscosity=True,
        include_ion_viscosity=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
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
    for name in ("h+", "e"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
