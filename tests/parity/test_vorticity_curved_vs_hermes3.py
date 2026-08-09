"""Tier-2/3 parity check: bsting_lite's vorticity component
(physics/vorticity.py, wired into physics/rhs.py via
``config.include_vorticity``) on a REAL curved, non-orthogonal FCI grid
(fci-example-1's W7-X grid) -- test_vorticity_vs_hermes3.py only exercised
this on a flat/orthogonal straight-slab MMS grid.

Same component set and physics as vorticity_ny16 (every real *default*
vorticity term on: diamagnetic, diamagnetic_polarisation, exb_advection+
simplified; every real default-off term left off; phi_dissipation off to
avoid needing an unrelated sound_speed component, confirmed a genuine
no-op for FCI meshes regardless -- see that test's own note).

Real-world PETSc note found while setting this run up: the default
``pctype = jacobi`` preconditioner (which works fine on every flat MMS
test grid used until now) hits ``KSPConvergedReason: DIVERGED_BREAKDOWN``
on this real curved grid's more coupled Laplacian operator once Vort has
genuine x-dependence at the same amplitude used elsewhere -- confirmed by
bisecting the perturbation term-by-term (y-only and z-only terms were
fine at full amplitude; adding x broke it; smaller x-amplitude alone was
fine; the full x+y+z combination needed a stronger preconditioner
regardless of amplitude). ``pctype = ilu`` converges cleanly with the
exact same physics/tolerances/amplitude as vorticity_ny16 -- a solver
robustness issue, not a sign of an ill-posed problem or a bsting_lite bug.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
# Slightly looser than vorticity_ny16's flat-grid tolerances -- this grid's
# Laplacian invert converges to PETSc's own rtol=1e-14 (see BOUT.inp), and
# the curved metric's extra cross-terms (g13 etc.) propagate a slightly
# larger, still tiny floor through phi into the ExB/parallel terms,
# consistent with every other curved-grid test in this project needing a
# few more digits of slack than its flat-grid counterpart.
#
# Two real bugs were found and fixed here (2026-07-07), both confirmed by
# direct hermes-3 C++ instrumentation rather than assumption -- see
# PARITY.md's 2026-07-07 entry for the full writeup:
#   1. operators/perpendicular.py::bracket_std needed BOUT-dev's real
#      first-order-upwind VDDX/VDDZ combination, not a central difference.
#   2. physics/vorticity.py::diamagnetic_energy_source was missing a
#      second factor of bracket_factor (BOUT-dev's bracket(f,g) already
#      applies bracket_factor once internally; hermes-3's own source line
#      applies it again explicitly). An earlier, WRONG diagnosis blamed
#      ComponentScheduler ordering (species' EvolvePressure::finally()
#      supposedly running before Vorticity's write) -- disproven by a
#      direct call-counter probe: transform() and finally() are two fully
#      separate passes over ALL components, so the write is always visible.
# These two fixes brought density/momentum/pressure to genuine machine
# precision (~1e-14 to 1e-18 relative).
#
# A third, independent bug in physics/vorticity.py::parallel_current_vort_source
# (also 2026-07-07) was the actual source of a ~1.2e-6 relative ddt(Vort)
# residual that survived the pressure fix above: hermes-3's real
# species["momentum"] (as read by Vorticity::finally() for jpar) is not
# the solver's raw evolved NV -- EvolveMomentum::transform() reconstructs
# NV = AA*N*V (N = the *already density-floored* state density, V =
# NV_solver/(AA*Nlim)), and BOUT-dev's floor(N, 0.0) floors N's own
# already-interpolated parallel slices directly, not a re-interpolation of
# an already-floored centre field. Confirmed by instrumenting
# evolve_density.cxx/evolve_momentum.cxx: a raw FCI-interpolated N.ydown()
# of -1.012 (an ordinary Hermite-spline undershoot near low density) was
# clipped to exactly 0.0 by floor(), then propagated through NV=AA*N*V's
# slice-multiply to give NV.ydown() == exactly 0.0 -- which the previous
# "FCI-interpolate the raw NV directly" implementation here didn't
# reproduce (interpolation and multiplication don't commute, and only the
# N slice gets floored, not the raw NV slice). Fixed by reconstructing
# jpar's slices the same way: floor(interpolate(N)) * interpolate(V), per
# species. ddt(Vort) now matches at ~1e-17 absolute / ~1e-11 relative
# (max over 29133 masked points, 0 exceeding 1e-10 relative) -- genuine
# machine precision, not the ~1e-6 that a looser tolerance was previously
# masking. density/momentum/pressure themselves are also genuine machine
# precision (observed max abs diff: density ~1.4e-17, momentum ~9.4e-15,
# pressure ~7.8e-18) -- tolerances below give ~100x margin over each.
TOL = {"density": 1e-13, "momentum": 1e-12, "pressure": 1e-13, "vorticity": 1e-13}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=1),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=1),
        "pressure": get_field(dmp_file, f"P{name}", t_index=1),
    }


def test_vorticity_matches_hermes3_on_curved_grid():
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
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
        ),
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    Vort = get_field(DMP_FILE, "Vort", t_index=1)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
        "fields": {"vorticity": Vort},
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
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=1)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"

    ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
    ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=1)
    diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
    tol = TOL["vorticity"]
    assert diff.max() < tol, f"ddt(Vort): max abs diff {diff.max():.3e} (tolerance {tol})"
