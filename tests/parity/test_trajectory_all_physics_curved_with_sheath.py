"""Task #36 follow-up: the sheath_boundary_parallel/vorticity "ordering
conflict" flagged in trajectory_all_physics_curved/metadata.json is NOT an
architectural incompatibility in hermes-3 -- it was a component-LIST-ORDER
bug in that run's own BOUT.inp, traced (2026-07-08) to the exact lines in
hermes-3's write-once Options tracking (include/component.hxx):

- `Vorticity::transform()` (vorticity.cxx:713) calls plain `set()` on
  `fields["phi"]` -- `set()` only *checks* for prior finality via
  `setCheck()`, it does not itself mark anything final.
- `SheathBoundaryParallel::transform()` reads phi via
  `IS_SET_NOBOUNDARY`/`getNoBoundary` (sheath_boundary_parallel.cxx:132,
  341), which only marks the `"final-domain"` attribute, then calls
  `setBoundary(phi)` (line 345), which only checks the `"final"` attribute
  (not `"final-domain"`) -- so a prior `"final-domain"` marking doesn't
  block it.
- `Vorticity::finally()` (vorticity.cxx:720) is the ONLY call that reads
  phi via a plain `get<Field3D>()`, which marks BOTH `"final"` and
  `"final-domain"` -- but `ComponentScheduler::transform()`
  (component_scheduler.cxx) runs every component's `transform()` before
  ANY `finally()`, so this always happens after sheath's `setBoundary()`
  call regardless of list order, and nothing sets/setBoundary's phi
  afterward in this run -- no conflict.

Therefore: listing `vorticity` BEFORE `sheath_boundary_parallel` avoids
the conflict entirely. (The original failing attempt had the reverse
order, hitting "Setting value of phi but it has already been used in
sheath_boundary_parallel.cxx:341" -- sheath's `IS_SET_NOBOUNDARY` read
marks `"final-domain"` first, then vorticity's plain `set()` throws
because `setCheck()` checks BOTH `"final"` and `"final-domain"`.)
`diamagnetic_drift_fci` still needs to come AFTER `sheath_boundary_parallel`
(already established in the original run): `diamagnetic_drift_fci.cxx`
reads species density via `IS_SET`/`GET_VALUE`, marking BOTH attributes,
which would block sheath's later `setBoundary(density)` if reversed.

Verified empirically, not just by re-reading the source: with
`h+, e, collisions, vorticity, sheath_boundary_parallel,
diamagnetic_drift_fci`, hermes-3 runs cleanly for all 10 steps, and at
this project's own masked (non-guard-cell, non-parallel-boundary) interior
points, ddt(Vort) is numerically indistinguishable from the sheath-free
trajectory_all_physics_curved_longer run -- confirming
sheath_boundary_parallel's effect stays confined to the boundary-adjacent
region, exactly as physically expected.

(The masked-out guard-cell region isn't just "usually similar" -- an
unmasked check turns up a large, t=0-only value at an x=0 guard cell,
traced by directly instrumenting hermes-3's C++ Vorticity::transform()/
finally() to exactly one term: bracket(logB, P, BRACKET_ARAKAWA)
[vorticity.cxx:670]. Its result Field3D is allocated via emptyFrom()
[BOUT-dev include/bout/field.hxx:186 -- "allocated but not initialised"],
and its Arakawa kernel [BOUT-dev src/mesh/difops.cxx:1012] only ever
writes RGN_NOBNDRY, never guard cells, so whatever was already in that
memory slot on the process's first-ever allocation of that shape (t=0
only; later calls reuse a "warmed" buffer) is what gets added into
ddt(Vort) unmasked. This is genuinely present in hermes-3 -- confirmed by
reading ddt(Vort) out of hermes-3's own C++ object directly, not the
dumped file -- but it is uninitialized memory, not a computed value;
hermes-3 defines no answer for ddt(Vort) at these cells, so masking them
out is the only correct comparison. See
trajectory_all_physics_curved_with_sheath/metadata.json's
guard_cell_uninitialized_memory_investigation for the full trace.)

Same two checks as the other trajectory tests in this directory, against
this new reference run (t=0..0.01, 10 steps,
tests/validation_runs/trajectory_all_physics_curved_with_sheath).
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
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
        include_sheath_boundary_parallel=True,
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


def test_rhs_matches_hermes3_at_each_snapshot_with_sheath():
    """Same RHS-only check as the other trajectory tests, now with
    sheath_boundary_parallel included, over all 11 real snapshots."""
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


def test_integrated_trajectory_tracks_hermes3_with_sheath():
    """Same integrated-trajectory check as
    test_trajectory_all_physics_curved_longer.py, now with
    sheath_boundary_parallel included, via the fixed Kvaerno5+GMRES
    solver, across all 10 steps."""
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

    print("\nIntegrated-trajectory (Kvaerno5+GMRES, with sheath) vs hermes-3 dumped state "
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
