"""Tier-2/3 parity check: bsting_lite's evolve_momentum against the real,
compiled hermes-3 binary, on hermes-3's own MMS momentum test case
(tests/integrated/1D-momentum-fci, which fixes density/pressure via
disable_ddt=true and evolves only momentum).

Two things had to be worked out before this passed, both recorded here
rather than silently fixed, per the "test as you go" pipeline
(tests/parity/README.md):

1. ``isMMS=true`` is set on ``[NVh+]`` in the original test config. Per
   evolve_momentum.cxx, that makes hermes-3 use ``Div_par(NV*V)`` instead of
   the production ``Div_par_fvv`` path this module ports -- so the original
   config would validate the wrong code path. This test's archived run
   (tests/validation_runs/evolve_momentum_ny16/) uses ``isMMS=false``
   instead, exercising the actual production formula.
2. hermes-3's own ``SNVh+`` diagnostic (species["momentum_source"]) stays
   *exactly zero* here -- it's only populated when ``tracking`` is enabled
   (evolve_momentum.cxx), which this run doesn't do. The actual MMS source
   from ``[NVh+] source = ...`` is instead injected by BOUT++'s generic
   solver-level MMS machinery, invisible to the physics-model source code.
   Confirmed by evaluating the source formula directly (at BOUT++'s
   cell-centre y-location, ``(index + 0.5) * dy`` -- confirmed by checking
   that this location makes the dumped Ph+ match its "solution" formula
   exactly) and checking the residual drops by ~10x once it's included.

Found 2026-07-06 (see PARITY.md change log): the remaining ~5.2e-6 residual
(after fix #2 above) was NOT a geometry-precision floor as originally
claimed here -- that explanation was wrong and has been retracted (g_22 was
independently confirmed to match hermes-3 exactly on this grid). The real
cause: this run's ``[hermes] components = h+`` has no ``sound_speed``
component, so hermes-3's evolve_momentum.cxx falls back to
``fastest_wave = sqrt(T / AA)`` (its own species temperature/mass) instead
of reading a shared ``state["fastest_wave"]`` -- see
evolve_momentum.cxx/evolve_density.cxx/evolve_pressure.cxx's identical
``if (state.isSet("fastest_wave")) {...} else { fastest_wave = sqrt(T /
AA); }`` pattern. This test passed ``wave_speed=None`` (-> zero), silently
dropping ``Div_par_fvv``'s whole numerical-dissipation term. With the
correct fallback, achieved precision is ~4.0e-13 (machine precision). The
same fallback is now implemented for the general RHS orchestration in
``physics/rhs.py::_finally_pass``.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.evolve_momentum import evolve_momentum

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "evolve_momentum_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def _mms_momentum_source(ny: int) -> np.ndarray:
    """[NVh+] source = ... from this run's BOUT.inp, evaluated at BOUT++'s
    cell-centre y location (see module docstring point 2)."""
    dy = 2 * np.pi / ny
    y = (np.arange(ny) + 0.5) * dy
    return (
        -6.8541e-5 * np.sin(3.0 * y)
        + 4.5694e-6 * np.sin(y) * np.cos(y) / (0.1 * np.sin(2.0 * y) + 1)
        - 4.5694e-7 * np.sin(y) ** 2 * np.cos(2.0 * y) / (0.1 * np.sin(2.0 * y) + 1) ** 2
    )


def test_evolve_momentum_matches_hermes3_first_rhs_evaluation():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    # toroidal_y=False: straight-slab MMS test grid -- see grid/geometry.py.
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    P = get_field(DMP_FILE, "Ph+", t_index=0)
    NV = get_field(DMP_FILE, "NVh+", t_index=0)
    ddt_NV_hermes3 = get_field(DMP_FILE, "ddt(NVh+)", t_index=0)

    source = _mms_momentum_source(raw_grid.ny).reshape(1, raw_grid.ny, 1)
    source = np.broadcast_to(source, N.shape)

    # No sound_speed component in this run -> hermes-3 falls back to
    # sqrt(T/AA) per species (see module docstring's 2026-07-06 finding).
    AA = 1.0
    wave_speed = np.sqrt(P / N / AA)

    ddt_NV_mine = np.asarray(
        evolve_momentum(
            N, NV, P, AA=AA, geometry=geometry, transform=transform,
            momentum_source=source, wave_speed=wave_speed,
        )
    )

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(ddt_NV_mine - ddt_NV_hermes3)[mask]
    # Machine precision once the sqrt(T/AA) fastest_wave fallback is
    # included (was ~5.2e-6 with wave_speed=0 -- see module docstring).
    assert diff.max() < 1e-9, f"max abs diff {diff.max():.3e} (tolerance 1e-9)"
