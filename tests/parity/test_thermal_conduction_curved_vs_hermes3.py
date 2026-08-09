"""Task #37: evolve_pressure.cxx's thermal_conduction term, wired to a
real collision-frequency-derived kappa_par (physics/rhs.py::
_apply_thermal_conduction) instead of the pre-existing evolve_pressure.py
kappa_par parameter's only prior exercise -- reading kappa_par directly off
a hermes-3 dump (test_evolve_pressure_conduction_vs_hermes3.py, a flat MMS
grid). This test isolates the term on the real curved, non-orthogonal
fci-example-1 W7-X grid, with collisions on, on both h+ (ion,
kappa_coefficient=3.9) and e (electron, kappa_coefficient=3.16/sqrt(2)) --
exercising both default-coefficient branches in one run.

kappa_par is built here as a product/quotient of tracked fields (Pfloor,
tau=1/collision_frequency), the same structural shape as
ion_viscosity.py's eta/Bxy -- so it needs the same separately-interpolated-
factors treatment (see evolve_pressure.py's and ion_viscosity.py's own
docstrings for the FCI-interpolation-doesn't-commute-with-division/
multiplication finding). This is the first real test of that fix applied
to kappa_par specifically, on a grid curved enough to actually expose it.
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
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "thermal_conduction_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
TOL = {"density": 1e-12, "momentum": 1e-11, "pressure": 1e-12}
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}


def _species_state(dmp_file, name, t_index):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=t_index),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=t_index),
        "pressure": get_field(dmp_file, f"P{name}", t_index=t_index),
    }


def test_thermal_conduction_matches_hermes3():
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
                          thermal_conduction=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          thermal_conduction=True),
        ),
        include_collisions=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    for t_index in (0, 1, 2):
        state = {
            "species": {"h+": _species_state(DMP_FILE, "h+", t_index), "e": _species_state(DMP_FILE, "e", t_index)},
            "fields": {},
        }
        dstate = rhs(0.0, state, None)

        for name in ("h+", "e"):
            for field in ("density", "momentum", "pressure"):
                mine = np.asarray(dstate["species"][name][field])
                hermes3 = get_field(DMP_FILE, f"ddt({FIELD_KEY[field]}{name})", t_index=t_index)
                diff = np.abs(mine - hermes3)[mask]
                tol = TOL[field]
                assert diff.max() < tol, (
                    f"t_index={t_index} {name}.{field}: max abs diff {diff.max():.3e} "
                    f"(tolerance {tol})"
                )
