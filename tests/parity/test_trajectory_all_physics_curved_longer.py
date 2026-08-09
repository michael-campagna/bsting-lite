"""Task #36 follow-up: the same combined-physics check as
test_trajectory_all_physics_curved.py, extended to 10 real hermes-3 output
steps (t=0..0.01) instead of 2, and using the now-fixed Kvaerno5 (implicit)
diffrax solver instead of the Tsit5 workaround.

Kvaerno5's Newton iteration previously defaulted to a *dense* direct linear
solve (`lineax.AutoLinearSolver`): it materializes and factorizes the full
neq x neq Jacobian. At this problem's real size (neq=258048) that attempted
a ~22 TB allocation and OOM'd instantly -- infeasible on any hardware, not
just this cluster. Fixed in bsting_lite/integrate/diffrax_backend.py by
passing `optimistix.Newton(..., linear_solver=lineax.GMRES(...))` as
Kvaerno5's root_finder: GMRES is a matrix-free iterative solver that only
ever needs Jacobian-vector products (available via autodiff), so the
Jacobian is never formed as a matrix. (diffrax's own default root_finder,
VeryChord, caches the Jacobian/linear-solver state across Newton iterations
as a "chord" optimization; that cached state isn't a valid pytree when the
linear solver is GMRES in this diffrax/lineax version combination (0.7.2 /
0.1.0), so optimistix.Newton -- which recomputes the matrix-free
Jacobian-vector product each iteration instead of caching it -- is used as
the root_finder instead.) Confirmed working at full problem size on a GPU
node; needs >7.5GB host RAM (SLURM's srun default) once the dense-solve
allocation is gone, not the ~22TB the dense path wanted.
"""

from pathlib import Path

import diffrax
import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.integrate.diffrax_backend import integrate
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_longer"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))

TOL = {"density": 1e-13, "momentum": 1e-12, "pressure": 1e-13, "vorticity": 1e-13}
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}
N_STEPS = 10  # t=0, 0.001, ..., 0.01


def _build_config(anomalous_D, anomalous_chi, anomalous_nu) -> RunConfig:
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


def test_rhs_matches_hermes3_at_each_snapshot_longer():
    """Same check as the short run's test, over all 11 real snapshots
    (t_index=0..10) instead of 3 -- confirms RHS correctness doesn't decay
    as the trajectory runs further from the initial condition."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    _, _, _, rhs, mask = _setup()

    for t_index in range(N_STEPS + 1):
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


def test_integrated_trajectory_tracks_hermes3_longer_kvaerno5():
    """Check 2, extended: bsting_lite's own diffrax-integrated trajectory,
    now via the fixed Kvaerno5 (implicit, matrix-free GMRES Newton solve)
    instead of the Tsit5 workaround, across 10 real steps (t=0.001..0.01).
    Still not held to machine precision against hermes-3's own independent
    adaptive CVODE integrator (see this module's docstring and the short
    run's test for why) -- reports achieved closeness, asserts only a loose
    no-blowup/no-NaN sanity bound."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    _, _, _, rhs, mask = _setup()

    state0 = _full_state(DMP_FILE, 0)
    t_targets = [0.001 * i for i in range(1, N_STEPS + 1)]

    sol = integrate(
        rhs, state0, t0=0.0, t1=t_targets[-1], dt0=1e-6,
        solver_name="Kvaerno5",
        rtol=1e-6, atol=1e-9, max_steps=200_000,
        newton_max_steps=50,
        saveat=diffrax.SaveAt(ts=t_targets),
    )

    print("\nIntegrated-trajectory (Kvaerno5+GMRES) vs hermes-3 dumped state "
          "(max abs diff over masked interior):")
    for i, (t_target, t_index) in enumerate(zip(t_targets, range(1, N_STEPS + 1))):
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
                print(f"  t={t_target:.3f} {name}.{field}: max abs={diff.max():.3e} max rel={rel.max():.3e}")
                assert np.isfinite(diff).all(), f"t={t_target} {name}.{field}: NaN/inf in bsting_lite trajectory"
                assert diff.max() < 1.0, (
                    f"t={t_target} {name}.{field}: max abs diff {diff.max():.3e} -- trajectory has "
                    "diverged by an O(1) amount, not just accumulated integrator-difference error"
                )

        vort_mine = np.asarray(mine_state["fields"]["vorticity"])
        vort_hermes3 = get_field(DMP_FILE, "Vort", t_index=t_index)
        diff = np.abs(vort_mine - vort_hermes3)[mask]
        print(f"  t={t_target:.3f} vorticity: max abs={diff.max():.3e}")
        assert np.isfinite(diff).all(), f"t={t_target} vorticity: NaN/inf in bsting_lite trajectory"
        assert diff.max() < 1.0, f"t={t_target} vorticity: max abs diff {diff.max():.3e} -- diverged"
