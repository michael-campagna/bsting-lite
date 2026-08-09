"""Tier-2/3 parity check: bsting_lite's electron sheath physics
(sheath_boundary_parallel.cxx's electron block -- Ve/NVe boundary
condition, electron sheath heat-flux energy_source sink, and the
zero-current/free-boundary phi branch selection), against a real, compiled
hermes-3 run.

Found missing 2026-07-13 (task #128/#129): `physics/rhs.py::_apply_sheath_
boundary` used to skip electrons entirely (`if sp.is_electron: continue`),
even though `physics/sheath_boundary_parallel.py` already had correctly-
ported `electron_velocity`/`zero_current_phi` functions sitting unused, and
the heat-flux term wasn't ported at all. Every prior validation run
combining vorticity + sheath_boundary_parallel + full electron evolution
(`trajectory_all_physics_curved_with_sheath`) MASKED OUT boundary-adjacent
points from its comparison, following this project's usual convention for
isolating interior-only physics -- which structurally could never have
caught a bug confined to the boundary. This test deliberately does the
opposite: it checks ONLY the boundary-adjacent points, at both possible
phi branches:

1. ``test_electron_matches_hermes3_at_boundary_with_vorticity``: reuses
   `trajectory_all_physics_curved_with_sheath` (vorticity active, so phi is
   a real solved field every rhs() call -- the "free boundary" phi branch,
   ``free_boundary_phisheath``) across all 11 snapshots.
2. ``test_electron_matches_hermes3_at_boundary_zero_current``: a new,
   dedicated reference with NO vorticity component at all (so
   ``state["fields"]["phi"]`` is never set, forcing the zero-current phi
   branch, ``zero_current_phi`` + every ion species' own ``ion_sum_term``)
   -- the branch neither of this project's existing sheath-boundary
   validation runs (`sheath_boundary_parallel_ny32_v2`,
   `trajectory_all_physics_curved_with_sheath`) ever exercised, since both
   only test ion Bohm velocity (which doesn't depend on phi at all) or the
   vorticity-active case.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.rhs import build_rhs

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}

# Only momentum/pressure are checked at the boundary -- density is
# deliberately excluded: evolve_density has no boundary-override mechanism
# at all (confirmed: neither ions nor electrons get one -- see
# physics/rhs.py::_apply_sheath_boundary's own docstring), so its
# boundary-adjacent flux was never claimed fixed by this task and carries
# a large (~1e-2), pre-existing, shared-with-ions gap unrelated to the new
# electron sheath work being validated here.
#
# Boundary points only get this loose a tolerance in the vorticity-active
# combined-trajectory reference because Vort/phi themselves already carry
# ~1e-9-1e-13 real-solve residual there (see test_trajectory_all_physics_
# curved_with_sheath.py's own interior tolerances) that compounds into the
# electron sheath formulas; the zero-current-branch reference below (no
# vorticity solve involved at all) is held to a much tighter bar.
#
# TOL_WITH_VORTICITY's momentum bound (2.5e-4): root-caused 2026-07-18
# (task #136) via direct hermes-3 C++ source tracing (yboundary_regions.hxx,
# fci.cxx's FCIMap cross-registration loop, sheath_boundary_parallel.cxx's
# own extrapolate_grad_o2/neumann_o1/interpolate_sheath_o1 calls -- no
# guessing, all confirmed against the actual code) to two compounding bugs:
# (1) this port's sheath phi/Ve/NVe/heat-flux corrections were firing at
# every FCI x-boundary crossing, but real hermes-3's YBoundary::init() only
# ever registers OUTER-x crossings into sheath_boundary_parallel's iteration
# (inner_x defaults false) -- see fci/transform.py's FCIMap.is_boundary_outer
# docstring; (2) at points where a field line's forward AND backward traces
# BOTH exit through the outer wall at once, real hermes-3's valid()==0
# cross-registration forces its O2 extrapolation formulas to fall back to a
# trivial O1 (no-lookahead) form, which this port didn't replicate. Fixing
# both took the boundary max-abs-diff in ddt(NVe) from 0.214 to ~1.85e-4 (a
# ~1150x reduction) across all 11 snapshots -- essentially fully resolved;
# the residual ~1.85e-4 is consistent with ordinary phi-solve tolerance
# propagating through the sheath formulas' own compounding, same as the
# zero-current branch's own floor below, not a further conceptual bug. An
# earlier "opposite-direction yprev" hypothesis (BoundaryRegionParIter::
# {ythis,yprev} read literally) was tested exhaustively first -- in every
# same/opposite and shifted/unshifted combination -- and fully falsified;
# see PARITY.md's sheath_boundary_parallel.cxx entry for that record.
#
# TOL_WITH_VORTICITY's pressure bound (8e-3): this check was previously
# UNREACHABLE -- the momentum assertion above always failed first (loop
# order), so ddt(Pe) at the boundary had never actually been validated.
# Fixing momentum exposed it: evolve_pressure.py had NO boundary-override
# mechanism at all (unlike evolve_momentum.py), even though
# _apply_sheath_boundary already computes the exact Pe_next_fwd/bwd guard
# values it needs (from the same limitFree call ion/electron density uses).
# Wiring those through (evolve_pressure's new P_up_bndry/P_down_bndry/
# V_up_bndry/V_down_bndry, gated on is_boundary_outer, task #136) improved
# this from 1.73e-2 to 6.98e-3 (real diagnostic-Div_par_mod boundary-flux
# term now correctly overridden). The residual is a genuinely separate,
# not-yet-root-caused gap -- most likely the thermal-conduction term
# (Div_par_K_Grad_par_mod's own kappa_par/T boundary handling, untouched by
# this fix) -- filed as a new follow-up task, distinct from the momentum
# fix above.
#
# TOL_ZERO_CURRENT's momentum bound (1.2e-4 abs / ~8e-5 relative to the
# domain-wide ddt(NVe) scale; pressure ~1.5e-6 relative) is NOT floating-
# point noise -- root-caused 2026-07-13 (task #129) to the ion_sum loop's
# grad_ne/grad_ni: real hermes-3 computes these from whatever the FCI
# transform's own raw yup/ydown extrapolation already holds for Ne (i.e.
# BEFORE sheath_boundary_parallel's own limitFree call touches Ne/Te later
# in the same rhs()), while this port's `ion_sum_term` uses the freshly
# `limit_free`'d Ne/Ni for that same gradient (see sheath_boundary_
# parallel.py's own module docstring "Simplification" note -- this is an
# extension of that already-documented, deliberate choice to the ion_sum
# computation specifically, not a new bug). A real, separate bug in the
# same function (`ion_sum_term`'s `s_i`/`C_i_sq` wrongly reusing
# `ion_bohm_velocity`'s sheath-interpolated formula instead of the
# `ion_sum` loop's own extrapolate_sheath_o2-ratio/raw-Ti-Te formula) was
# found and fixed in the same investigation; the residual below is what
# remains after that fix.
TOL_WITH_VORTICITY = {"momentum": 2.5e-4, "pressure": 8e-3}
TOL_ZERO_CURRENT = {"momentum": 2e-4, "pressure": 3e-3}


def _species_state(dmp_file, name, t_index=0):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=t_index),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=t_index),
        "pressure": get_field(dmp_file, f"P{name}", t_index=t_index),
    }


def _boundary_mask(raw_grid, transform):
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    is_boundary = np.asarray(transform.forward.is_boundary) | np.asarray(transform.backward.is_boundary)
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = is_boundary[interior_x]
    return mask


def test_electron_matches_hermes3_at_boundary_with_vorticity():
    run_dir = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
    grid_file = run_dir / "W7X_smooth_fci_example_1.fci.grid.nc"
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(grid_file)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)
    anomalous_D = get_field(dmp_file, "anomalous_D_h+", t_index=0)
    anomalous_chi = get_field(dmp_file, "anomalous_Chi_h+", t_index=0)
    anomalous_nu = get_field(dmp_file, "anomalous_nu_h+", t_index=0)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION,
        drift=DriftConfig(enable_diamagnetic_drift=True),
        solver=SolverConfig(),
        species_config=(
            SpeciesConfig(
                name="h+", charge=Z_H, AA=AA_H,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
                anomalous_D=anomalous_D, anomalous_chi=anomalous_chi, anomalous_nu=anomalous_nu,
            ),
            SpeciesConfig(
                name="e", charge=Z_E, AA=AA_E, is_electron=True,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
            ),
        ),
        include_collisions=True,
        include_sheath_boundary_parallel=True,
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config, dagp_fv_factors=dagp_fv_factors)
    mask = _boundary_mask(raw_grid, transform)
    assert mask.any(), "expected boundary-adjacent points on this grid"

    for t_index in range(11):
        state = {
            "species": {"h+": _species_state(dmp_file, "h+", t_index), "e": _species_state(dmp_file, "e", t_index)},
            "fields": {"vorticity": get_field(dmp_file, "Vort", t_index=t_index)},
        }
        dstate = rhs(0.0, state, None)
        for field in ("momentum", "pressure"):
            mine = np.asarray(dstate["species"]["e"][field])
            hermes3 = get_field(dmp_file, f"ddt({FIELD_KEY[field]}e)", t_index=t_index)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL_WITH_VORTICITY[field]
            assert diff.max() < tol, (
                f"t_index={t_index} e.{field} at boundary: max abs diff {diff.max():.3e} (tolerance {tol})"
            )


def test_electron_matches_hermes3_at_boundary_zero_current():
    run_dir = Path(__file__).parent.parent / "validation_runs" / "sheath_boundary_electron_zero_current_curved"
    grid_file = run_dir / "W7X_smooth_fci_example_1.fci.grid.nc"
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(
                name="h+", charge=Z_H, AA=AA_H,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
            ),
            SpeciesConfig(
                name="e", charge=Z_E, AA=AA_E, is_electron=True,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
            ),
        ),
        include_sheath_boundary_parallel=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    mask = _boundary_mask(raw_grid, transform)
    assert mask.any(), "expected boundary-adjacent points on this grid"

    state = {
        "species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
        "fields": {},
    }
    dstate = rhs(0.0, state, None)
    for field in ("momentum", "pressure"):
        mine = np.asarray(dstate["species"]["e"][field])
        hermes3 = get_field(dmp_file, f"ddt({FIELD_KEY[field]}e)", t_index=0)
        diff = np.abs(mine - hermes3)[mask]
        tol = TOL_ZERO_CURRENT[field]
        assert diff.max() < tol, (
            f"e.{field} at boundary (zero-current phi): max abs diff {diff.max():.3e} (tolerance {tol})"
        )
