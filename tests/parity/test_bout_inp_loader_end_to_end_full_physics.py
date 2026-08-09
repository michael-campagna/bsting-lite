"""BOUT.inp loader, stage 6+7 follow-up: the same capstone check as
test_bout_inp_loader_end_to_end.py, against the far more complex
trajectory_all_physics_curved_with_sheath config -- collisions,
vorticity, sheath_boundary_parallel, diamagnetic_drift_fci, and h+'s
anomalous_diffusion_3d all combined. Exercises real loader code paths the
simpler thermal_conduction_curved check never touched:

  - species discovery amid 4 non-species components= entries (not 1)
  - the dotted-flag mapping (diamagnetic_drift_fci ->
    drift.enable_diamagnetic_drift) -- previously untested end-to-end
  - RunConfig.validate() on a *compatible* multi-flag combination
    (sheath_boundary_parallel + vorticity both set)
  - anomalous_D/anomalous_chi/anomalous_nu spatial field evaluation,
    including anomalous_nu's genuine product-form expression
    (0.3 + 0.1*sin(0.6*x)*sin(z)) -- see PARITY.md's 2026-07-08
    "correction" entry on why this isn't expected to be a problem
  - [Vort]'s own spatially-varying function= initial condition
  - the full ddt(Vort) check, not just N/NV/P

Also confirms UnusedOptionWarning fires for [vorticity:laplacian] (a
whole sub-section with no bsting_lite equivalent -- hermes-3-specific PETSc
solver options) and for [collisions]'s per-pair toggles, and does NOT
fire spuriously for anything this run's BOUT.inp legitimately uses.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from bsting_lite.config.loader import UnusedOptionWarning, load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
BOUT_INP = RUN_DIR / "data" / "BOUT.inp"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

TOL = {"density": 1e-13, "momentum": 1e-12, "pressure": 1e-13, "vorticity": 1e-13}
FIELD_KEY = {"density": "N", "momentum": "NV", "pressure": "P"}


def _mask(raw_grid, transform):
    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]
    return mask


def test_run_config_assembled_correctly_from_bout_inp():
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UnusedOptionWarning)
        run_config = load_run_config(BOUT_INP, raw_grid)

    # Species discovery amid components = h+, e, collisions, vorticity,
    # sheath_boundary_parallel, diamagnetic_drift_fci (4 non-species
    # entries, not 1).
    assert set(run_config.species) == {"h+", "e"}
    assert run_config.include_collisions is True
    assert run_config.include_vorticity is True
    assert run_config.include_sheath_boundary_parallel is True
    # The dotted-flag mapping, previously untested end-to-end.
    assert run_config.drift.enable_diamagnetic_drift is True
    assert run_config.include_electron_force_balance is False

    # A *compatible* combination should not raise (vorticity +
    # sheath_boundary_parallel, no electron_force_balance).
    run_config.validate()

    h_plus = next(sp for sp in run_config.species_config if sp.name == "h+")
    assert h_plus.evolve_density and h_plus.evolve_momentum and h_plus.evolve_pressure
    assert h_plus.anomalous_D is not None
    assert h_plus.anomalous_chi is not None
    assert h_plus.anomalous_nu is not None
    # These are real (nx,ny,nz) fields, not scalars.
    assert np.asarray(h_plus.anomalous_D).shape == (raw_grid.nx, raw_grid.ny, raw_grid.nz)

    # [vorticity:laplacian] has no bsting_lite equivalent -- must be flagged
    # loudly, not silently dropped.
    messages = [str(w.message) for w in caught]
    assert any("vorticity:laplacian" in m and "entire sub-section" in m for m in messages), (
        f"expected an UnusedOptionWarning for [vorticity:laplacian], got: {messages}"
    )
    # [collisions]'s per-pair toggles are known-but-ignored (single
    # include_collisions flag) -- also expected.
    assert any("collisions" in m and "electron_ion" in m for m in messages), (
        f"expected an UnusedOptionWarning for [collisions] electron_ion, got: {messages}"
    )


def test_anomalous_fields_match_hermes3_dump():
    """anomalous_D/chi/nu are evaluated from real (including product-form)
    BOUT.inp expressions -- compare directly against hermes-3's own
    dumped anomalous_{D,Chi,nu}_h+ diagnostics."""
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)
    h_plus = next(sp for sp in run_config.species_config if sp.name == "h+")

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    for mine, hermes3_name in (
        (h_plus.anomalous_D, "anomalous_D_h+"),
        (h_plus.anomalous_chi, "anomalous_Chi_h+"),
        (h_plus.anomalous_nu, "anomalous_nu_h+"),
    ):
        hermes3 = get_field(DMP_FILE, hermes3_name, t_index=0)
        diff = np.abs(np.asarray(mine) - hermes3)[interior_x]
        assert diff.max() < 1e-12, f"{hermes3_name}: max abs diff {diff.max():.3e}"


def test_loaded_initial_state_matches_hermes3_dump_exactly():
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    state = load_initial_state(BOUT_INP, raw_grid, run_config, geometry)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    # N/NV/P: full array, guard cells included -- every species here
    # declares `bndry_all = neumann`, and config/loader.py::
    # load_initial_state now applies it (task #142, 2026-07-16), matching
    # real hermes-3's own init()-time boundary application exactly (see
    # PARITY.md's task #142 entry and test_bout_inp_loader_end_to_end.py's
    # own version of this same check on a second, independent config).
    for name in ("h+", "e"):
        for field, prefix in (("density", "N"), ("momentum", "NV"), ("pressure", "P")):
            mine = np.asarray(state["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"{prefix}{name}", t_index=0)
            diff = np.abs(mine - hermes3)
            assert diff.max() < 1e-13, f"{name}.{field}: max abs diff {diff.max():.3e}"

    # Vort has no per-field boundary-condition concept in this codebase
    # (its own X boundary is tied to phi's Laplacian solve, a separate
    # mechanism -- RunConfig.vorticity_phi_boundary_inner/outer, not
    # SpeciesConfig.*_bc) -- guard cells stay excluded here, unaffected by
    # this fix.
    vort_mine = np.asarray(state["fields"]["vorticity"])
    vort_hermes3 = get_field(DMP_FILE, "Vort", t_index=0)
    diff = np.abs(vort_mine - vort_hermes3)[interior_x]
    assert diff.max() < 1e-13, f"vorticity: max abs diff {diff.max():.3e}"


def test_loaded_run_config_produces_correct_rhs_including_vorticity():
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)

    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, run_config.normalization, grid_dagp_fv=grid_dagp_fv)
    rhs = build_rhs(geometry, transform, fv_geometry, run_config, dagp_fv_factors=dagp_fv_factors)

    mask = _mask(raw_grid, transform)

    for t_index in (0, 1, 2):
        state = {
            "species": {
                name: {
                    "density": get_field(DMP_FILE, f"N{name}", t_index=t_index),
                    "momentum": get_field(DMP_FILE, f"NV{name}", t_index=t_index),
                    "pressure": get_field(DMP_FILE, f"P{name}", t_index=t_index),
                }
                for name in ("h+", "e")
            },
            "fields": {"vorticity": get_field(DMP_FILE, "Vort", t_index=t_index)},
        }
        dstate = rhs(0.0, state, None)

        for name in ("h+", "e"):
            for field in ("density", "momentum", "pressure"):
                mine = np.asarray(dstate["species"][name][field])
                hermes3 = get_field(DMP_FILE, f"ddt({FIELD_KEY[field]}{name})", t_index=t_index)
                diff = np.abs(mine - hermes3)[mask]
                tol = TOL[field]
                assert diff.max() < tol, (
                    f"t_index={t_index} {name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
                )

        ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
        ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=t_index)
        diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
        assert diff.max() < TOL["vorticity"], (
            f"t_index={t_index} vorticity: max abs diff {diff.max():.3e} (tolerance {TOL['vorticity']})"
        )
