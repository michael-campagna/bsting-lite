"""Tier-3 parity check: bsting_lite's assembled physics/rhs.py pipeline
against real, compiled hermes-3 runs -- built up incrementally, one global
component at a time, each reusing an *already-validated* archived run
rather than requiring new hermes-3 runs (every one of these configs was
individually validated by an earlier, single-component parity test; this
file checks that composing them through build_rhs's two-pass orchestration
reproduces the *same* real hermes-3 output all at once, for every species'
ddt(N)/ddt(NV)/ddt(P) simultaneously).

Progression, matching how build_rhs's pieces were added:
    1. evolve_density/momentum/pressure + sound_speed only (no cross terms)
    2. + collisions
    3. + sheath_boundary_parallel
    4. + electron_force_balance
    5. quasineutral + zero_current (species-level closures, always active
       when configured -- no separate "include" toggle)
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

VALIDATION_RUNS = Path(__file__).parent.parent / "validation_runs"

# Configs without a sound_speed component fall back to each species' own
# sqrt(T/AA) wave-speed, matching evolve_{density,momentum,pressure}.cxx's
# own per-species fallback exactly (physics/rhs.py::_finally_pass) -- not a
# separate, looser precision band. An earlier version of this fallback used
# wave_speed=0 instead, which left a spurious ~5e-6 residual in momentum
# that was wrongly attributed to geometry precision (see PARITY.md's
# 2026-07-06 entry); with the real fallback, momentum matches to the same
# machine-precision band as density/pressure.
TOL_NO_SOUND_SPEED = {"density": 1e-9, "momentum": 1e-9, "pressure": 1e-9}
NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0


def _load(run_name: str, grid_name: str):
    run_dir = VALIDATION_RUNS / run_name
    grid_file = run_dir / grid_name
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    return raw_grid, geometry, transform, fv_geometry, dmp_file


def _mask(raw_grid, transform, extra_boundary_ok: bool = False):
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    if extra_boundary_ok:
        mask[interior_x] = True
    else:
        not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
            transform.backward.is_boundary
        )
        mask[interior_x] = not_boundary[interior_x]
    return mask


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def _check(dstate, dmp_file, name, mask, tol, checks=("density", "momentum", "pressure")):
    """``tol`` is either a single tolerance for every field, or a dict
    keyed by field name."""
    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    tol_map = tol if isinstance(tol, dict) else {f: tol for f in checks}
    for field in checks:
        mine = np.asarray(dstate["species"][name][field])
        hermes3 = get_field(dmp_file, f"ddt({field_key[field]}{name})", t_index=0)
        diff = np.abs(mine - hermes3)[mask]
        field_tol = tol_map[field]
        assert diff.max() < field_tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {field_tol})"


def test_rhs_matches_hermes3_density_momentum_pressure_and_sound_speed():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "sound_speed_ny16", "MMS_straight_slab_6_16_4.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        include_sound_speed=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
             "fields": {}}
    dstate = rhs(0.0, state, None)

    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, 1e-9)
    _check(dstate, dmp_file, "e", mask, 1e-9)


def test_rhs_matches_hermes3_with_collisions():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "collisions_ny16", "MMS_straight_slab_6_16_4.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        include_collisions=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
             "fields": {}}
    dstate = rhs(0.0, state, None)

    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED)
    _check(dstate, dmp_file, "e", mask, TOL_NO_SOUND_SPEED)


def test_rhs_matches_hermes3_with_sheath_boundary_parallel():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "sheath_boundary_parallel_ny32_v2", "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        include_sheath_boundary_parallel=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
             "fields": {}}
    dstate = rhs(0.0, state, None)

    # This archived run's own BOUT.inp sets disable_ddt=true on every field
    # except NVh+ (Nh+/Ph+/Ne/Pe/NVe are all MMS "solution" profiles kept
    # fixed) -- hermes-3's real ddt there is force-zeroed, not a physics
    # result, so only NVh+ is meaningful to compare (matches the scope of
    # test_sheath_boundary_parallel_vs_hermes3.py, which checks the same
    # thing directly against evolve_momentum rather than through rhs()).
    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED, checks=("momentum",))


def test_rhs_matches_hermes3_with_electron_force_balance():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "electron_force_balance_ny16", "MMS_straight_slab_6_16_4.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            # e has no evolve_momentum in this config -- electron_force_balance
            # computes Epar directly from Pe, no Ve needed.
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_pressure=True),
        ),
        include_electron_force_balance=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    # e has no evolve_momentum in this config, so there's no NVe in the dump
    # at all -- momentum is an unused placeholder (never read, since
    # electron_force_balance_epar doesn't take Ve).
    Ne_density = get_field(dmp_file, "Ne", t_index=0)
    Ne_state = {
        "density": Ne_density,
        "momentum": np.zeros_like(Ne_density),
        "pressure": get_field(dmp_file, "Pe", t_index=0),
    }
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": Ne_state}, "fields": {}}
    dstate = rhs(0.0, state, None)

    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED)
    _check(dstate, dmp_file, "e", mask, TOL_NO_SOUND_SPEED, checks=("density", "pressure"))


def test_rhs_matches_hermes3_with_quasineutral_and_zero_current():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "electron_closures_ny16", "MMS_straight_slab_6_16_4.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          quasineutral=True, zero_current=True),
        ),
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    Nh_state = _species_state(dmp_file, "h+")
    e_state = {
        "density": np.zeros_like(Nh_state["density"]),
        "momentum": np.zeros_like(Nh_state["density"]),
        "pressure": np.zeros_like(Nh_state["density"]),
    }
    state = {"species": {"h+": Nh_state, "e": e_state}, "fields": {}}
    dstate = rhs(0.0, state, None)

    # quasineutral/zero_current are algebraic (not ddt-producing), so
    # rhs()'s return value doesn't expose Ne/Ve directly -- re-derive them
    # the same way physics/rhs.py does and compare against the real dumped
    # Ne/Ve (the same check test_electron_closures_vs_hermes3 already does
    # for the bare functions; this confirms build_rhs wires them the same
    # way).
    from bsting_lite.physics.quasineutral import quasineutral_density
    from bsting_lite.physics.zero_current import zero_current_velocity

    Nh, Vh = Nh_state["density"], Nh_state["momentum"] / (AA_H * np.maximum(Nh_state["density"], 1e-5))
    Ne_mine = np.asarray(quasineutral_density(Z_H * Nh, Z_E))
    Ve_mine = np.asarray(zero_current_velocity(Z_H * Nh * Vh, Ne_mine, Z_E))

    Ne_hermes3 = get_field(dmp_file, "Ne", t_index=0)
    Ve_hermes3 = get_field(dmp_file, "Ve", t_index=0)
    assert np.abs(Ne_mine - Ne_hermes3).max() < 1e-12
    assert np.abs(Ve_mine - Ve_hermes3).max() < 1e-12

    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED)


def test_rhs_matches_hermes3_with_diamagnetic_drift():
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "diamagnetic_drift_ny16", "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

    from bsting_lite.config.schema import DriftConfig

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        drift=DriftConfig(enable_diamagnetic_drift=True),
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
             "fields": {}}
    dstate = rhs(0.0, state, None)

    # e's own fields are spatially uniform in this run, so its diamagnetic
    # contribution is identically zero too (Arakawa bracket of two constants
    # in x/z).
    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED)


def test_rhs_matches_hermes3_combined_collisions_sheath_and_electron_force_balance():
    """The real integration test: collisions + sheath_boundary_parallel +
    electron_force_balance all active *together* in one real hermes-3 run
    (tests/validation_runs/rhs_combined_ny32/), matching how a genuine
    production config combines them (e.g. $SCRATCH/bsting_runs/
    helios_test_4) far more closely than any single-cross-term test above.
    """
    raw_grid, geometry, transform, fv_geometry, dmp_file = _load(
        "rhs_combined_ny32", "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    )
    if not dmp_file.exists():
        import pytest

        pytest.skip(f"validation run not present: {dmp_file}")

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
    state = {"species": {"h+": _species_state(dmp_file, "h+"), "e": _species_state(dmp_file, "e")},
             "fields": {}}
    dstate = rhs(0.0, state, None)

    mask = _mask(raw_grid, transform)
    _check(dstate, dmp_file, "h+", mask, TOL_NO_SOUND_SPEED)
    _check(dstate, dmp_file, "e", mask, TOL_NO_SOUND_SPEED)
