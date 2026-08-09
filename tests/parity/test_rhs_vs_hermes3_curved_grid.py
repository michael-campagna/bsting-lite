"""Tier-3 parity check: bsting_lite's assembled physics/rhs.py pipeline
against a real, compiled hermes-3 run on a genuinely non-orthogonal,
curved FCI grid (hermes-3's own tests/integrated/fci-example-1, which
reuses examples/stellarator/transport-emc3's zoidberg-w7x-generated
W7-X_smooth.nc grid: nx=36 ny=8 nz=128, real major radius R in
[4.5, 6.4] m, nonzero g13/G1/G3).

Every earlier parity test in this project used a flat/orthogonal
straight-slab MMS test grid, where g13=0, no field line ever leaves the
domain in x, and g_22 is a trivial constant -- none of that is
representative of the real stellarator geometry this project's whole
purpose is to simulate. This test is the first check of build_rhs's
correctness on real, non-orthogonal geometry.

Getting this run to agree took two real fixes, both documented in
tests/validation_runs/rhs_combined_fci_example_1_curved/metadata.json in
detail:

1. A genuine port bug: bsting_lite/fci/transform.py's x out-of-domain check
   was computed from the *floored* corner index rather than the raw
   xt_prime value, unlike hermes-3's own fci.cxx (`xt_prime[i] < xstart or
   xt_prime[i] > xend`, checked before flooring). Invisible on every flat
   test grid (no field line there ever approached the domain edge);
   real on this grid (~5% of interior points affected).
2. A test-setup gap, not a port bug: this run's own BOUT.inp needs an
   explicit `bndry_all = neumann` on every evolved field (matching
   transport-emc3's real config) instead of BOUT++'s dirichlet(0) default
   -- x-direction boundary conditions aren't ported at all yet (only
   sheath_boundary_parallel's y/parallel boundary is), and dirichlet(0)
   guard cells get pulled into FCI's 4-point stencil at interior points
   near the (real, curved) domain edge, contaminating the comparison with
   an unrelated, out-of-scope feature.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "rhs_combined_fci_example_1_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
TOL = {"density": 1e-11, "momentum": 1e-11, "pressure": 1e-11}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_rhs_matches_hermes3_on_curved_non_orthogonal_grid():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    # toroidal_y is irrelevant here: this grid carries a complete metric
    # (grid_metric is not None), so build_geometry trusts g_22 straight
    # from the file rather than recomputing it -- see grid/geometry.py.
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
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
        include_collisions=True,
        include_sheath_boundary_parallel=True,
        include_electron_force_balance=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    # Tighter than most other rhs() parity tests: exclude one extra layer
    # (mxg+1) beyond the guard cells, since this grid's field lines
    # genuinely shear across x and FCI's 4-point stencil for points right
    # at the edge of "interior" can still touch a real sheath-boundary
    # point flagged by transform.*.is_boundary (correctly excluded via
    # not_boundary below) or, one point further, a guard cell whose
    # x-direction boundary condition bsting_lite doesn't model (not an
    # is_boundary flag at all -- see module docstring point 2).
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
