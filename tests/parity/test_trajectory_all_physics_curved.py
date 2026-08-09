"""Task #36: multi-step trajectory check -- several major independently-
validated components (collisions, diamagnetic_drift_fci, h+'s
anomalous_diffusion_3d, vorticity) running simultaneously on the real
curved, non-orthogonal fci-example-1 W7-X grid, across multiple real
hermes-3 output steps (nout=2 -> t=0, 0.001, 0.002).

Two genuinely different checks, per the user's explicit request to do both:

1. ``test_rhs_matches_hermes3_at_each_snapshot``: at each of hermes-3's own
   real evolved snapshots (t_index=0,1,2), feed hermes-3's dumped state
   into bsting_lite's rhs() and compare ddt(N/NV/P/Vort) against hermes-3's
   own ddt() diagnostics at that same snapshot. This isolates RHS
   correctness from integrator differences -- since it never touches
   bsting_lite's own integrator, it CAN be (and is) held to genuine machine
   precision, same as every earlier RHS-only parity test, and specifically
   checks the RHS stays correct as the state evolves away from the initial
   condition (different regime, accumulated asymmetry, etc.), not just at
   t=0.

2. ``test_integrated_trajectory_tracks_hermes3``: starting from hermes-3's
   own t=0 state, integrate forward with bsting_lite's own diffrax
   integrator (Kvaerno5, adaptive) to real times t=0.001 and t=0.002, and
   compare the resulting N/NV/P/Vort against hermes-3's dumped state at
   those same times. This tests the integrator+RHS combination together.
   hermes-3 itself uses adaptive SUNDIALS CVODE (BDF/Newton) internally,
   with its own independent adaptive step sequence -- even a perfectly
   correct RHS is NOT expected to reproduce hermes-3's trajectory to
   machine precision here (the project plan's own Validation Strategy
   section flags this as expected/qualitative-only), so this test reports
   the actual achieved closeness rather than asserting a machine-precision
   bound, and only asserts a much looser sanity bound (no blowup/NaN,
   diffs the same order of magnitude as the fields themselves).

Two component combinations were found (2026-07-08) to be genuinely
incompatible in real hermes-3 -- see this run's BOUT.inp header comment
for the full detail -- and are deliberately left out of this first combined
run: electron_force_balance (mutually exclusive with vorticity's own phi
solve) and sheath_boundary_parallel (a real component-ordering conflict
with vorticity over state["fields"]["phi"], not yet resolved). Candidates
for a follow-up once this run's core methodology is proven.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))

# Genuine machine precision, matching test_vorticity_curved_vs_hermes3.py's
# tightened (2026-07-07) bars.
TOL = {"density": 1e-13, "momentum": 1e-12, "pressure": 1e-13, "vorticity": 1e-13}

FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}


def _build_config(anomalous_D, anomalous_chi, anomalous_nu) -> RunConfig:
    # anomalous_D/chi/nu are read directly from hermes-3's own dumped
    # anomalous_{D,Chi,nu}_h+ diagnostics (see test_anomalous_diffusion_3d_
    # vs_hermes3.py's own note on why: BOUT.inp's x/z-dependent FieldFactory
    # expressions aren't re-implemented in Python here, sidestepping any
    # expression-evaluation mismatch entirely).
    return RunConfig(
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
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
    )


def _species_state(dmp_file, name, t_index):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=t_index),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=t_index),
        "pressure": get_field(dmp_file, f"P{name}", t_index=t_index),
    }


def _full_state(dmp_file, t_index):
    return {
        "species": {
            "h+": _species_state(dmp_file, "h+", t_index),
            "e": _species_state(dmp_file, "e", t_index),
        },
        "fields": {"vorticity": get_field(dmp_file, "Vort", t_index=t_index)},
    }


def _setup():
    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)
    anomalous_D = get_field(DMP_FILE, "anomalous_D_h+", t_index=0)
    anomalous_chi = get_field(DMP_FILE, "anomalous_Chi_h+", t_index=0)
    anomalous_nu = get_field(DMP_FILE, "anomalous_nu_h+", t_index=0)
    config = _build_config(anomalous_D, anomalous_chi, anomalous_nu)
    rhs = build_rhs(geometry, transform, fv_geometry, config, dagp_fv_factors=dagp_fv_factors)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]
    return raw_grid, geometry, transform, rhs, mask


def test_rhs_matches_hermes3_at_each_snapshot():
    """Check 1: RHS-only correctness at every real hermes-3 snapshot along
    the trajectory (t_index=0, 1, 2), not just the initial condition."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    _, _, _, rhs, mask = _setup()

    for t_index in (0, 1, 2):
        state = _full_state(DMP_FILE, t_index)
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

        ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
        ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=t_index)
        diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
        tol = TOL["vorticity"]
        assert diff.max() < tol, (
            f"t_index={t_index} vorticity: max abs diff {diff.max():.3e} (tolerance {tol})"
        )


def test_integrated_trajectory_tracks_hermes3():
    """Check 2: bsting_lite's own diffrax-integrated trajectory vs hermes-3's
    dumped state at t=0.001 and t=0.002, starting from hermes-3's own t=0
    state. Reports (prints) the actual achieved closeness rather than
    asserting machine precision -- see module docstring for why exact
    agreement isn't expected here (independent adaptive integrators)."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    import diffrax

    from bsting_lite.integrate.diffrax_backend import integrate

    _, _, _, rhs, mask = _setup()

    state0 = _full_state(DMP_FILE, 0)
    t_targets = [0.001, 0.002]

    # Kvaerno5 (diffrax's default here, an implicit solver) needs a Newton
    # solve per step; diffrax's default linear solver for that is a *dense*
    # direct solve, which is O(N^2) memory for this problem's N=229376
    # state -- confirmed infeasible (attempted ~22TB allocation) rather
    # than assumed. Tsit5 (explicit, adaptive) sidesteps this for this
    # first, short (2-step) trajectory check. Kvaerno5 itself has since
    # been fixed (2026-07-08, integrate/diffrax_backend.py) by swapping in
    # a matrix-free lineax.GMRES linear solver -- see
    # test_trajectory_all_physics_curved_longer.py's module docstring and
    # test_integrated_trajectory_tracks_hermes3_longer_kvaerno5, which
    # exercises the fixed Kvaerno5 across 10 real steps at full problem
    # size instead of this Tsit5 workaround.
    sol = integrate(
        rhs, state0, t0=0.0, t1=t_targets[-1], dt0=1e-6,
        solver_name="Tsit5",
        rtol=1e-8, atol=1e-12, max_steps=200_000,
        saveat=diffrax.SaveAt(ts=t_targets),
    )

    print("\nIntegrated-trajectory vs hermes-3 dumped state (max abs diff over masked interior):")
    for i, (t_target, t_index) in enumerate(zip(t_targets, (1, 2))):
        mine_state = {
            "species": {sp: {k: v[i] for k, v in fields.items()} for sp, fields in sol.ys["species"].items()},
            "fields": {k: v[i] for k, v in sol.ys["fields"].items()},
        }
        for name in ("h+", "e"):
            for field in ("density", "momentum", "pressure"):
                mine = np.asarray(mine_state["species"][name][field])
                hermes3 = get_field(DMP_FILE, f"{FIELD_KEY[field]}{name}", t_index=t_index)
                diff = np.abs(mine - hermes3)[mask]
                rel_scale = np.maximum(np.abs(hermes3)[mask], 1e-8)
                rel = diff / rel_scale
                print(f"  t={t_target} {name}.{field}: max abs={diff.max():.3e} max rel={rel.max():.3e}")
                assert np.isfinite(diff).all(), f"t={t_target} {name}.{field}: NaN/inf in bsting_lite trajectory"
                assert diff.max() < 1.0, (
                    f"t={t_target} {name}.{field}: max abs diff {diff.max():.3e} -- trajectory has "
                    "diverged by an O(1) amount, not just accumulated integrator-difference error"
                )

        vort_mine = np.asarray(mine_state["fields"]["vorticity"])
        vort_hermes3 = get_field(DMP_FILE, "Vort", t_index=t_index)
        diff = np.abs(vort_mine - vort_hermes3)[mask]
        print(f"  t={t_target} vorticity: max abs={diff.max():.3e}")
        assert np.isfinite(diff).all(), f"t={t_target} vorticity: NaN/inf in bsting_lite trajectory"
        assert diff.max() < 1.0, f"t={t_target} vorticity: max abs diff {diff.max():.3e} -- diverged"
