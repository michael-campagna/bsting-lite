"""Tier-2/3 parity check: bsting_lite's collisions (physics/collisions.py)
against the real, compiled hermes-3 binary.

Two runs, isolating different pieces:

- ``collisions_ny16``: h+ and e both with real evolve_density/momentum/
  pressure and smooth (non-MMS) "function" profiles, plus the real
  ``collisions`` component (electron_electron, electron_ion, ion_ion all
  on). Validates the three collision-frequency formulas directly against
  hermes-3's own ``K<pair>_coll`` diagnostics, and the energy-exchange half
  of ``collide()`` via ``ddt(Pe)``/``ddt(Ph+))`` (with vs without the
  collisions energy_source, comparing against hermes-3's real value).

  Getting the energy-exchange check to pass surfaced a real bug in
  evolve_pressure.py: ``energy_source`` (a true energy-rate, e.g. from
  collisions) was being added to ``ddt(P)`` directly, but hermes-3 applies
  a 2/3 energy-to-pressure conversion first (confirmed:
  ``Sp = final_source; Sp += (2./3)*energy_source; ddt(P) += Sp;``) --
  fixed by splitting evolve_pressure's ``energy_source`` parameter from a
  new ``source`` parameter (already a pressure-rate, e.g. MMS/adaptive
  sources, added with no conversion).

- ``collisions_momentum_ny16``: a second run with every profile spatially
  *uniform*, which makes evolve_momentum's own advection/pressure-gradient
  terms exactly zero, isolating the momentum-exchange half of ``collide()``
  as the *only* nonzero contribution to ``ddt(NVh+)``/``ddt(NVe)`` --
  needed because hermes-3's own ``SNVh+``/``SNVe`` diagnostics stay exactly
  zero in every run tried (the same diagnostic-population gap seen
  elsewhere in this project), so there's no direct diagnostic to check
  against otherwise.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.collisions import (
    collide,
    electron_electron_collision_frequency,
    electron_ion_collision_frequency,
    electron_ion_momentum_coefficient,
    ion_ion_collision_frequency,
)
from bsting_lite.physics.evolve_momentum import evolve_momentum
from bsting_lite.physics.evolve_pressure import evolve_pressure

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
A_E, A_H, Z_H = 1.0 / 1836.0, 1.0, 1.0

FREQ_RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "collisions_ny16"
FREQ_GRID_FILE = FREQ_RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
FREQ_DMP_FILE = FREQ_RUN_DIR / "data" / "BOUT.dmp.0.nc"

MOM_RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "collisions_momentum_ny16"
MOM_DMP_FILE = MOM_RUN_DIR / "data" / "BOUT.dmp.0.nc"
MOM_GRID_FILE = MOM_RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"


def test_collision_frequencies_match_hermes3():
    if not FREQ_DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {FREQ_DMP_FILE}")

    Ne = get_field(FREQ_DMP_FILE, "Ne", t_index=0)
    Te = get_field(FREQ_DMP_FILE, "Te", t_index=0)
    Nh = get_field(FREQ_DMP_FILE, "Nh+", t_index=0)
    Th = get_field(FREQ_DMP_FILE, "Th+", t_index=0)

    Kee_hermes3 = get_field(FREQ_DMP_FILE, "Kee_coll", t_index=0)
    Keh_hermes3 = get_field(FREQ_DMP_FILE, "Keh+_coll", t_index=0)
    Khe_hermes3 = get_field(FREQ_DMP_FILE, "Kh+e_coll", t_index=0)
    Khh_hermes3 = get_field(FREQ_DMP_FILE, "Kh+h+_coll", t_index=0)

    nu_ee = np.asarray(electron_electron_collision_frequency(Te, Ne, NORMALIZATION))
    assert np.abs(nu_ee - Kee_hermes3).max() < 1e-15

    nu_ei = np.asarray(electron_ion_collision_frequency(Te, Ne, Th, Nh, Z_H, A_H, NORMALIZATION))
    assert np.abs(nu_ei - Keh_hermes3).max() < 1e-15

    mom_coeff = electron_ion_momentum_coefficient(Z_H)
    nu2_contrib, _, _, _, _ = collide(nu_ei, A_E, A_H, Ne, Nh, momentum_coefficient=mom_coeff)
    assert np.abs(np.asarray(nu2_contrib) - Khe_hermes3).max() < 1e-13

    # Kh+h+_coll's max diff over the FULL array (not masked) is dominated by
    # a guard-cell diagnostic artifact at x=0 (N=T=0 there, outside the
    # physical domain -- see PRECISION_AUDIT.md category 4), not a real
    # precision issue -- interior points match to ~1e-19.
    nu_hh = np.asarray(ion_ion_collision_frequency(Th, Nh, A_H, Z_H, Th, Nh, A_H, Z_H, NORMALIZATION))
    assert np.abs(nu_hh - Khh_hermes3).max() < 1e-8
    assert np.abs(nu_hh - Khh_hermes3)[2:-2].max() < 1e-15


def test_collisions_energy_exchange_matches_hermes3_via_evolve_pressure():
    if not FREQ_DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {FREQ_DMP_FILE}")

    raw_grid = load_raw_grid(FREQ_GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    Ne = get_field(FREQ_DMP_FILE, "Ne", t_index=0)
    Te = get_field(FREQ_DMP_FILE, "Te", t_index=0)
    Ve = get_field(FREQ_DMP_FILE, "Ve", t_index=0)
    Pe = get_field(FREQ_DMP_FILE, "Pe", t_index=0)
    Nh = get_field(FREQ_DMP_FILE, "Nh+", t_index=0)
    Th = get_field(FREQ_DMP_FILE, "Th+", t_index=0)
    Vh = get_field(FREQ_DMP_FILE, "Vh+", t_index=0)
    Ph = get_field(FREQ_DMP_FILE, "Ph+", t_index=0)

    ddt_Ph_hermes3 = get_field(FREQ_DMP_FILE, "ddt(Ph+)", t_index=0)
    ddt_Pe_hermes3 = get_field(FREQ_DMP_FILE, "ddt(Pe)", t_index=0)

    nu_ei = np.asarray(electron_ion_collision_frequency(Te, Ne, Th, Nh, Z_H, A_H, NORMALIZATION))
    mom_coeff = electron_ion_momentum_coefficient(Z_H)
    _, _, _, en_e, en_h = collide(
        nu_ei, A_E, A_H, Ne, Nh, momentum_coefficient=mom_coeff, V1=Ve, V2=Vh, T1=Te, T2=Th,
    )

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    ddt_Ph_mine = np.asarray(
        evolve_pressure(Nh, Ph, Vh, A_H, geometry, transform, fv_geometry, energy_source=en_h)
    )
    ddt_Pe_mine = np.asarray(
        evolve_pressure(Ne, Pe, Ve, A_E, geometry, transform, fv_geometry, energy_source=en_e)
    )

    assert np.abs(ddt_Ph_mine - ddt_Ph_hermes3)[mask].max() < 1e-11
    assert np.abs(ddt_Pe_mine - ddt_Pe_hermes3)[mask].max() < 1e-11


def test_collisions_momentum_exchange_matches_hermes3_via_evolve_momentum():
    if not MOM_DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {MOM_DMP_FILE}")

    raw_grid = load_raw_grid(MOM_GRID_FILE)

    Ne = get_field(MOM_DMP_FILE, "Ne", t_index=0)
    Te = get_field(MOM_DMP_FILE, "Te", t_index=0)
    Ve = get_field(MOM_DMP_FILE, "Ve", t_index=0)
    Nh = get_field(MOM_DMP_FILE, "Nh+", t_index=0)
    Th = get_field(MOM_DMP_FILE, "Th+", t_index=0)
    Vh = get_field(MOM_DMP_FILE, "Vh+", t_index=0)

    ddt_NVh_hermes3 = get_field(MOM_DMP_FILE, "ddt(NVh+)", t_index=0)
    ddt_NVe_hermes3 = get_field(MOM_DMP_FILE, "ddt(NVe)", t_index=0)

    nu_ei = np.asarray(electron_ion_collision_frequency(Te, Ne, Th, Nh, Z_H, A_H, NORMALIZATION))
    mom_coeff = electron_ion_momentum_coefficient(Z_H)
    _, mom_e, mom_h, _, _ = collide(
        nu_ei, A_E, A_H, Ne, Nh, momentum_coefficient=mom_coeff, V1=Ve, V2=Vh, T1=Te, T2=Th,
    )
    mom_e, mom_h = np.asarray(mom_e), np.asarray(mom_h)

    # Every profile in this run is spatially uniform, so evolve_momentum's
    # own advection/pressure-gradient terms are exactly zero -- mom_h/mom_e
    # (collisions' momentum_source) should equal ddt(NVh+)/ddt(NVe) exactly.
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    assert np.abs(mom_h - ddt_NVh_hermes3)[interior_x].max() < 1e-13
    assert np.abs(mom_e - ddt_NVe_hermes3)[interior_x].max() < 1e-13
