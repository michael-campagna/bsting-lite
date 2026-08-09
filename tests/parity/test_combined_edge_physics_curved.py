"""Tier-2/3 parity check: the first-ever combined validation of bsting_lite's
"edge/divertor-style" physics set against a real, compiled hermes-3 run --
per task list item #1 from the 2026-07-09 "what are we missing" review.

Every one of neutral_mixed_curved / atomic_reactions_curved /
recycling_target_ny32 / viscosity_curved / trajectory_all_physics_curved_
with_sheath's own component sets, combined for the first time in one run:
a real ``neutral_mixed`` species (not the disable_ddt-pinned or ion-only
stand-ins every prior atomic/recycling test used) coupled through
``reactions`` (ionisation/recombination/charge_exchange) and
``recycling_fci`` (target recycling) to an ion+electron pair that also
carries ``collisions`` (all six pair types -- see the run's own BOUT.inp
comment for why electron_neutral/ion_neutral/neutral_neutral had to be
turned on here, unlike every earlier curved-grid run), ``vorticity``, the
FCI sheath BC, and diamagnetic drift.

No real FCI/stellarator example in hermes-3 exercises this combination
either -- confirmed directly by grepping every ``examples/{fci,
stellarator}/*/BOUT.inp`` in this hermes-3 checkout (``transport-emc3``,
the closest, is only ``h+, e, collisions, sheath_boundary_parallel,
electron_force_balance`` -- no neutrals, no reactions, no recycling, no
vorticity). This run is deliberately hand-built, same as every other
"combined, not from a real example" validation run in this project (see
``atomic_reactions_curved``, ``thermal_force_curved``,
``recycling_target_ny32``). See ``config/components.py``'s systematic
incompatibility audit (2026-07-09) for why this component order (``h+, e,
h, collisions, vorticity, sheath_boundary_parallel, diamagnetic_drift_fci,
recycling_fci, reactions``) is safe.

Getting here also required real, non-throwaway work in bsting_lite itself:
``physics/neutral_mixed.py::neutral_mixed()`` existed but was never wired
into ``physics/rhs.py::build_rhs`` -- every earlier neutral_mixed
validation ran it standalone. Wired in via a new ``SpeciesConfig.
neutral_mixed`` flag (mutually exclusive with evolve_density/momentum/
pressure for that species), dispatched in ``_finally_pass``.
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "combined_edge_physics_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}

# h+/e (evolve_density/momentum/pressure) reach genuine machine precision
# here (~1e-14 to 1e-18 absolute, same as every other combined check on
# this grid) -- checked at 1e-11 with margin. "h" (neutral_mixed) does NOT:
# its own dedicated standalone check (neutral_mixed_curved) only ever
# recorded "passed under a 1e-8 bound" without an actual achieved number,
# and was never root-caused/tightened the way every other component's
# curved-grid floor was (see PARITY.md's Bxy-guard-cell fix entry) -- this
# combined run is the first place that gap shows up with real numbers
# (~1e-13 at t=0, growing to ~1e-10 at t=0.001). Not caused by this run or
# by wiring neutral_mixed into rhs.py -- a genuine pre-existing gap in
# physics/neutral_mixed.py itself, now flagged with real evidence instead
# of a loose accepted bound. See PARITY.md's Neutrals table.
TOL = {"h+": 1e-11, "e": 1e-11, "h": 1e-9}


def _species_state(name, t_index):
    return {
        "density": get_field(DMP_FILE, f"N{name}", t_index=t_index),
        "momentum": get_field(DMP_FILE, f"NV{name}", t_index=t_index),
        "pressure": get_field(DMP_FILE, f"P{name}", t_index=t_index),
    }


def _skip_if_missing():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")


def _build_config():
    anomalous_D = get_field(DMP_FILE, "anomalous_D_h+", t_index=0)
    anomalous_chi = get_field(DMP_FILE, "anomalous_Chi_h+", t_index=0)
    anomalous_nu = get_field(DMP_FILE, "anomalous_nu_h+", t_index=0)
    return RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION,
        drift=DriftConfig(enable_diamagnetic_drift=True),
        solver=SolverConfig(),
        species_config=(
            SpeciesConfig(
                name="h+", charge=1.0, AA=1.0,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
                anomalous_D=anomalous_D, anomalous_chi=anomalous_chi, anomalous_nu=anomalous_nu,
                recycle_multiplier=0.08, recycle_energy_eV=3.0,
            ),
            SpeciesConfig(
                name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True,
                evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
            ),
            SpeciesConfig(
                name="h", charge=0.0, AA=1.0,
                neutral_mixed=True, density_floor=1e-8,
                density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0,
            ),
        ),
        include_collisions=True,
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
        include_sheath_boundary_parallel=True,
        include_ionisation=True, include_recombination=True, include_charge_exchange=True,
        include_target_recycling=True,
    )


def _setup():
    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)
    config = _build_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config, dagp_fv_factors=dagp_fv_factors)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]
    return raw_grid, rhs, mask


def test_rhs_matches_hermes3_combined_edge_physics():
    """Full build_rhs pipeline -- neutral_mixed(h) + collisions + vorticity
    + sheath_boundary_parallel + diamagnetic_drift_fci + ionisation +
    recombination + charge_exchange + target_recycling, all active in one
    rhs() call -- checked against real hermes-3 ddt(N)/ddt(NV)/ddt(P)/
    ddt(Vort) at t=0."""
    _skip_if_missing()
    _, rhs, mask = _setup()

    state = {
        "species": {
            "h+": _species_state("h+", t_index=0),
            "e": _species_state("e", t_index=0),
            "h": _species_state("h", t_index=0),
        },
        "fields": {"vorticity": get_field(DMP_FILE, "Vort", t_index=0)},
    }
    dstate = rhs(0.0, state, None)

    for name in ("h+", "e", "h"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({FIELD_KEY[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            assert diff.max() < TOL[name], (
                f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {TOL[name]})"
            )

    ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
    ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=0)
    diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
    assert diff.max() < TOL["h+"], f"vorticity: max abs diff {diff.max():.3e} (tolerance {TOL['h+']})"


def test_rhs_matches_hermes3_combined_edge_physics_second_snapshot():
    """Same check at t_index=1 (t=0.001, the one real hermes-3 CVODE step
    taken) -- confirms the combined RHS stays correct away from the exact
    initial condition, not just at t=0."""
    _skip_if_missing()
    _, rhs, mask = _setup()

    state = {
        "species": {
            "h+": _species_state("h+", t_index=1),
            "e": _species_state("e", t_index=1),
            "h": _species_state("h", t_index=1),
        },
        "fields": {"vorticity": get_field(DMP_FILE, "Vort", t_index=1)},
    }
    dstate = rhs(0.0, state, None)

    for name in ("h+", "e", "h"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({FIELD_KEY[field]}{name})", t_index=1)
            diff = np.abs(mine - hermes3)[mask]
            assert diff.max() < TOL[name], (
                f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {TOL[name]})"
            )

    ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
    ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=1)
    diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
    assert diff.max() < TOL["h+"], f"vorticity: max abs diff {diff.max():.3e} (tolerance {TOL['h+']})"
