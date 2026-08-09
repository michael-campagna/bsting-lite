"""Tier-2/3 parity check: bsting_lite's ExB drift (physics/drifts.py::
exb_advection_term/exb_parallel_force, wired through physics/rhs.py's
``config.drift.enable_exb_drift``) against a real, compiled hermes-3 run.

ExB drift needs an electrostatic potential Phi -- normally produced by the
vorticity/Laplacian solve, deliberately not ported yet (see the plan's build
order: drifts come before vorticity). hermes-3's ``adhoc_potential``
component supplies a real, non-solved Phi = lambda*Te instead (no PETSc/
Laplacian involved at all), which is exactly the "prescribed Phi" scope
implemented here -- validated the same way ``thermal_conduction``'s
``kappa_par`` was validated against a reference-supplied field before
``collisions`` computed it self-consistently.

Both h+ and e get real x/y/z-varying initial profiles here (unlike
anomalous_diffusion_3d_ny16/diamagnetic_drift_ny16's y-independent
isolation trick) so that evolve_momentum's ``-charge*N*Grad_par(phi)`` force
term is genuinely nonzero (it needs real y-variation in Phi/Te) alongside
the perpendicular ExB bracket and the already-validated parallel-advection
term -- this is a full end-to-end check of the sum of all active terms, not
an isolated single-term check.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "exb_drift_ny32"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
TOL = {"density": 1e-9, "momentum": 1e-9, "pressure": 1e-9}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_exb_drift_matches_hermes3_via_rhs():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        drift=DriftConfig(enable_exb_drift=True),
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    phi = get_field(DMP_FILE, "phi", t_index=0)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
        "fields": {"phi": phi},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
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
