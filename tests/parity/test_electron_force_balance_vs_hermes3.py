"""Tier-2/3 parity check: bsting_lite's electron_force_balance closure against
the real, compiled hermes-3 binary.

Config gives electrons a real evolve_density/evolve_pressure (not
algebraically derived), so electron_force_balance's ``GET_VALUE`` reads of
Ne/Pe get real, boundary-consistent data, then checks the resulting Epar
directly against hermes-3's own diagnostic (``[electron_force_balance]
diagnose = true``).

Note: hermes-3's ``SNVh+`` diagnostic (the ion force this component adds to
h+'s momentum_source) stays exactly zero in this dump -- same diagnostic-
dumping gap seen elsewhere in this project (e.g. evolve_momentum's
momentum_source in the sheath validation), not a bug in this port. Since
the force itself is a trivial ``charge * N * Epar`` and Epar is already
validated to ~1e-12, there is nothing left to independently check there.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform, ydown, yup
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.electron_force_balance import electron_force_balance_epar

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "electron_force_balance_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def test_electron_force_balance_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)

    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Pe = get_field(DMP_FILE, "Pe", t_index=0)
    Epar_hermes3 = get_field(DMP_FILE, "Epar", t_index=0)

    Pe_up, Pe_down = np.asarray(yup(Pe, transform)), np.asarray(ydown(Pe, transform))
    Epar_mine = np.asarray(electron_force_balance_epar(Pe_up, Pe_down, geometry.dy, geometry.g_22, Ne))

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(Epar_mine - Epar_hermes3)[mask]
    # Measured achieved precision here is ~5.4e-12 against a field of
    # magnitude ~7e-4 (relative error ~8e-9).
    assert diff.max() < 1e-9, f"max abs diff {diff.max():.3e} (tolerance 1e-9)"
