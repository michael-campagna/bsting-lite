"""Tier-2/3 parity check: bsting_lite's evolve_pressure against the real,
compiled hermes-3 binary, on hermes-3's own MMS pressure-transport test case
(tests/integrated/1D-pressure-fci, which fixes density/momentum via
disable_ddt=true and evolves only pressure -- isolating the advection +
p_div_v "work done" term; thermal_conduction=false here, validated
separately in test_evolve_pressure_conduction_vs_hermes3.py).

Deliberately uses the ``p_div_v=true`` form (see evolve_pressure.py's module
docstring for why, given it is NOT the C++ default) -- this is also what
1D-pressure-fci's own BOUT.inp sets, so no config deviation was needed here.

Same "evaluate the MMS source formula directly in Python" pattern as
test_evolve_momentum_vs_hermes3.py -- hermes-3's own ``SPh+`` diagnostic
stays exactly zero here because ``[h+] mms=true`` forces evolve_pressure's
internal ``isMMS`` flag, which zeroes its own ``final_source`` (the real
source is instead injected by BOUT++'s generic solver-level MMS mechanism,
invisible to any per-component diagnostic).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.evolve_pressure import evolve_pressure

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "evolve_pressure_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def _mms_pressure_source(ny: int) -> np.ndarray:
    """[Ph+] source = ... from this run's BOUT.inp, evaluated at BOUT++'s
    cell-centre y location (see test_evolve_momentum_vs_hermes3.py for how
    this convention was confirmed)."""
    dy = 2 * np.pi / ny
    y = (np.arange(ny) + 0.5) * dy
    return (
        0.00022847 * (0.1 * np.cos(y) / (0.1 * np.sin(2.0 * y) + 1)
                       - 0.02 * np.sin(y) * np.cos(2.0 * y) / (0.1 * np.sin(2.0 * y) + 1) ** 2)
        * (0.0666666666666667 * np.cos(3.0 * y) + 0.666666666666667)
        + 2.2847e-5 * (0.1 * np.cos(3.0 * y) + 1) * np.cos(y) / (0.1 * np.sin(2.0 * y) + 1)
        - 6.8541e-6 * np.sin(y) * np.sin(3.0 * y) / (0.1 * np.sin(2.0 * y) + 1)
        - 4.5694e-6 * (0.1 * np.cos(3.0 * y) + 1) * np.sin(y) * np.cos(2.0 * y) / (0.1 * np.sin(2.0 * y) + 1) ** 2
    )


def test_evolve_pressure_matches_hermes3_first_rhs_evaluation():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    # toroidal_y=False: straight-slab MMS test grid -- see grid/geometry.py.
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    P = get_field(DMP_FILE, "Ph+", t_index=0)
    V = get_field(DMP_FILE, "Vh+", t_index=0)
    ddt_P_hermes3 = get_field(DMP_FILE, "ddt(Ph+)", t_index=0)

    source = _mms_pressure_source(raw_grid.ny).reshape(1, raw_grid.ny, 1)
    source = np.broadcast_to(source, N.shape)

    ddt_P_mine = np.asarray(
        evolve_pressure(N, P, V, AA=1.0, geometry=geometry, transform=transform,
                         fv_geometry=fv_geometry, source=source)
    )

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(ddt_P_mine - ddt_P_hermes3)[mask]
    # Measured achieved precision here is ~3.1e-13 -- essentially machine
    # epsilon, tighter than evolve_density/evolve_momentum's ~1e-5 (no
    # chord-approximated-g_22 sensitivity shows up in this particular
    # profile/grid combination).
    assert diff.max() < 1e-8, f"max abs diff {diff.max():.3e} (tolerance 1e-8)"
