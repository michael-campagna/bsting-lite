"""Tier-2/3 parity check: bsting_lite's sound_speed against the real, compiled
hermes-3 binary.

sound_speed.cxx has no outputVars() override, so its ``sound_speed``/
``fastest_wave`` state fields never appear in a BOUT.dmp -- there is no
direct diagnostic to check. Validated indirectly instead, the same way
collisions' momentum exchange was: evolve_momentum.cxx reads
``state["fastest_wave"]`` (set by sound_speed) as the wave-speed input to
its always-on Div_par_fvv dissipation term; feeding this port's own
sound_speed() output into evolve_momentum and comparing the resulting
ddt(NVh+)/ddt(NVe) against hermes-3's real values is a faithful,
sensitive check -- confirmed sensitive by also checking evolve_momentum's
own per-species default (sqrt(T/AA)) against the same reference, which is
close but measurably wrong (~5e-4, vs ~5e-12 using sound_speed's fastest_wave).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.evolve_momentum import evolve_momentum
from bsting_lite.physics.sound_speed import sound_speed

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "sound_speed_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_E = 1.0 / 1836.0
AA_H = 1.0


def test_sound_speed_matches_hermes3_via_evolve_momentum():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    Th = get_field(DMP_FILE, "Th+", t_index=0)
    Ph = get_field(DMP_FILE, "Ph+", t_index=0)
    NVh = get_field(DMP_FILE, "NVh+", t_index=0)

    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    Pe = get_field(DMP_FILE, "Pe", t_index=0)
    NVe = get_field(DMP_FILE, "NVe", t_index=0)

    ddt_NVh_hermes3 = get_field(DMP_FILE, "ddt(NVh+)", t_index=0)
    ddt_NVe_hermes3 = get_field(DMP_FILE, "ddt(NVe)", t_index=0)

    species = [
        {"density": Nh, "pressure": Ph, "temperature": Th, "AA": AA_H, "is_electron": False},
        {"density": Ne, "pressure": Pe, "temperature": Te, "AA": AA_E, "is_electron": True},
    ]
    _, fastest_wave = sound_speed(species)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    ddt_NVh_mine = np.asarray(
        evolve_momentum(Nh, NVh, Ph, AA_H, geometry, transform, wave_speed=fastest_wave)
    )
    ddt_NVe_mine = np.asarray(
        evolve_momentum(Ne, NVe, Pe, AA_E, geometry, transform, wave_speed=fastest_wave)
    )

    assert np.abs(ddt_NVh_mine - ddt_NVh_hermes3)[mask].max() < 1e-9
    assert np.abs(ddt_NVe_mine - ddt_NVe_hermes3)[mask].max() < 1e-9
