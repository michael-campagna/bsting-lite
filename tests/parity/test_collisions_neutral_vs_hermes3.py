"""Tier-2/3 parity check: bsting_lite's electron-neutral/ion-neutral/neutral-
neutral collision formulas (physics/collisions.py's three newest functions,
wired into physics/rhs.py::_apply_collisions) against a real, compiled
hermes-3 run with a genuine neutral species (h, via neutral_mixed) mixed
in alongside h+ and e.

Two halves:

1. h+/e's ddt(N)/ddt(NV)/ddt(P) via ``build_rhs`` with
   ``include_collisions=True`` and a (charge=0, inert) SpeciesConfig entry
   for "h" -- this exercises electron-neutral/ion-neutral's contribution to
   the *charged* species' momentum_source/energy_source end-to-end through
   the real rhs.py wiring, same as every other collisions cross-check.
2. "h"'s own ddt(N)/ddt(NV)/ddt(P) -- neutral_mixed.py isn't wired into
   ``_finally_pass`` yet (it's a self-contained function, not an
   evolve_density/momentum/pressure composition -- see its own module
   docstring), so this half re-derives the same electron-neutral/ion-
   neutral momentum_source/energy_source contribution to "h" directly
   (mirroring _apply_collisions' own neutral loops) and feeds it into
   neutral_mixed() directly, then compares against the real total ddt --
   validating the collision formulas' *other* side (the ``nu2_contribution``-
   affected species), not just the charged-species side already covered by
   half 1.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.collisions import (
    collide,
    electron_neutral_collision_frequency,
    ion_neutral_collision_frequency,
    neutral_neutral_collision_frequency,
)
from bsting_lite.physics.neutral_mixed import neutral_mixed
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "collisions_neutral_ny32"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
AA_N, Z_N = 1.0, 0.0
TEMPERATURE_FLOOR_NORM = 0.1 / NORMALIZATION.Tnorm
NEUTRAL_LMAX_NORM = 0.1 / NORMALIZATION.rho_s0
TOL = {"density": 1e-14, "momentum": 1e-14, "pressure": 1e-14}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def test_collisions_neutral_matches_hermes3_charged_species_via_rhs():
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
            SpeciesConfig(name="h", charge=Z_N, AA=AA_N),  # inert: not wired into _finally_pass
        ),
        include_collisions=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {
            "h+": _species_state(DMP_FILE, "h+"),
            "e": _species_state(DMP_FILE, "e"),
            "h": _species_state(DMP_FILE, "h"),
        },
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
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


def test_collisions_neutral_matches_hermes3_neutral_species_directly():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)

    Nh_plus = get_field(DMP_FILE, "Nh+", t_index=0)
    NVh_plus = get_field(DMP_FILE, "NVh+", t_index=0)
    Ph_plus = get_field(DMP_FILE, "Ph+", t_index=0)
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    NVe = get_field(DMP_FILE, "NVe", t_index=0)
    Pe = get_field(DMP_FILE, "Pe", t_index=0)
    Nh = get_field(DMP_FILE, "Nh", t_index=0)
    NVh = get_field(DMP_FILE, "NVh", t_index=0)
    Ph = get_field(DMP_FILE, "Ph", t_index=0)

    Ni_lim = np.maximum(Nh_plus, 1e-5)
    Vi = NVh_plus / (AA_H * Ni_lim)
    Ti = Ph_plus / Ni_lim
    Ne_lim = np.maximum(Ne, 1e-5)
    Ve = NVe / (AA_E * Ne_lim)
    Te = Pe / Ne_lim
    # neutral_mixed's own density_floor default is 1e-8, not evolve_momentum/
    # evolve_pressure's 1e-5 -- "h"'s velocity/temperature (as hermes-3's
    # own neutral_mixed.transform() computes and stores into state, which
    # is what collisions.cxx actually reads) use *its* floor, not the ion/
    # electron default.
    Nn_lim = np.maximum(Nh, 1e-8)
    Vn = NVh / (AA_N * Nn_lim)
    Tn = Ph / Nn_lim

    nu_en = electron_neutral_collision_frequency(Te, Nh, NORMALIZATION)
    nu2_en, _, mom_n_en, _, en_n_en = collide(
        nu_en, AA_E, AA_N, Ne, Nh, momentum_coefficient=1.0, V1=Ve, V2=Vn, T1=Te, T2=Tn,
    )
    nu_in = ion_neutral_collision_frequency(Ti, AA_H, Tn, AA_N, Nh, NORMALIZATION)
    nu2_in, _, mom_n_in, _, en_n_in = collide(
        nu_in, AA_H, AA_N, Nh_plus, Nh, momentum_coefficient=1.0, V1=Vi, V2=Vn, T1=Ti, T2=Tn,
    )
    momentum_source_n = np.asarray(mom_n_en + mom_n_in)
    energy_source_n = np.asarray(en_n_en + en_n_in)
    # neutral-neutral *self*-collision (h with itself): collisions.cxx's own
    # collide() does `add(species1["collision_frequency"], nu_12)`
    # unconditionally, *before* the `species1 != species2` guard that skips
    # momentum/energy exchange -- so even though a neutral species colliding
    # with itself exchanges no momentum/energy, its own nu_12 (not a
    # nu2_contribution -- this species *is* species1 here) still adds
    # directly to its own collision_frequency. Confirmed as the second
    # (of two) missing pieces: omitting collision_frequency entirely gave
    # ~3.3e-8, omitting just this self-term still gave ~1.0e-8.
    nu_nn_self = neutral_neutral_collision_frequency(Tn, AA_N, Tn, AA_N, Nh, NORMALIZATION)
    # collide()'s ``nu2_contribution`` (species2's own collision_frequency,
    # accumulated unconditionally regardless of momentum/energy exchange --
    # see collisions.cxx's own ``add(species2["collision_frequency"], nu)``)
    # feeds directly into neutral_mixed's own Dnn formula (``Dnn =
    # (Tnlim/AA)/(collision_frequency + Rnn)`` instead of plain ``.../Rnn``)
    # -- omitting this was the first (failed) attempt at this test, off by
    # a smooth, density-perpendicular-term-shaped ~3e-8.
    collision_frequency_n = np.asarray(nu2_en + nu2_in + nu_nn_self)

    ddt_N, ddt_NV, ddt_P = neutral_mixed(
        Nh, NVh, Ph, AA=AA_N, geometry=geometry, transform=transform, fv_geometry=fv_geometry,
        dagp_fv_factors=dagp_fv_factors, momentum_source=momentum_source_n,
        energy_source=energy_source_n, collision_frequency=collision_frequency_n,
        temperature_floor_eV_normalized=TEMPERATURE_FLOOR_NORM, neutral_lmax=NEUTRAL_LMAX_NORM,
    )
    ddt_N, ddt_NV, ddt_P = np.asarray(ddt_N), np.asarray(ddt_NV), np.asarray(ddt_P)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    for name, mine, key in (
        ("density", ddt_N, "ddt(Nh)"), ("momentum", ddt_NV, "ddt(NVh)"), ("pressure", ddt_P, "ddt(Ph)"),
    ):
        hermes3 = get_field(DMP_FILE, key, t_index=0)
        diff = np.abs(mine - hermes3)[mask]
        assert diff.max() < 1e-14, f"{name}: max abs diff {diff.max():.3e} (tolerance 1e-14)"
