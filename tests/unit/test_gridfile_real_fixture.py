"""Load a real Zoidberg-generated FCI grid file and sanity-check geometry
recomputation against it.

Fixture: tests/fixtures/poloidal_const_4_2_4_1.fci.nc, copied verbatim (read
-only) from zoidberg's own MMS test suite
(zoidberg/zoidberg/test/mms/poloidal_const_4_2_4_1.fci.nc) -- a real,
already-generated small FCI grid, not a synthetic bsting_rf fixture. This is
the first real-file exercise of grid/gridfile.py's NetCDF schema
compatibility with Zoidberg's actual output.

The grid is only 4x2x4 with 1 guard cell each side in x, i.e. just 2 truly
interior radial points -- too small for a tight numerical accuracy check.
This is a loose smoke test (does the loader read the real schema, is the
recomputed Jacobian the same order of magnitude and sign as Zoidberg's own),
not the tight per-operator parity check against hermes-3 that milestone M1's
validation strategy calls for.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from bsting_rf.grid.geometry import build_geometry
from bsting_rf.grid.gridfile import load_raw_grid

FIXTURE = Path(__file__).parent.parent / "fixtures" / "poloidal_const_4_2_4_1.fci.nc"


def test_load_real_zoidberg_grid_schema():
    grid = load_raw_grid(FIXTURE)
    assert (grid.nx, grid.ny, grid.nz) == (4, 2, 4)
    assert grid.mxg == 1
    assert grid.myg == 1
    assert grid.R.shape == (4, 2, 4)
    assert grid.forward_xt_prime.shape == (4, 2, 4)


def test_recomputed_jacobian_same_order_of_magnitude_as_zoidberg():
    grid = load_raw_grid(FIXTURE)
    geom = build_geometry(grid)

    with xr.open_dataset(FIXTURE) as ds:
        J_zoidberg = np.asarray(ds["J"].values)

    # Only interior x points (excluding the 1 guard cell each side) are valid
    # for our central-difference stencil.
    interior = slice(grid.mxg, -grid.mxg)
    J_ours = geom.J[interior]
    J_theirs = J_zoidberg[interior]

    assert np.all(np.isfinite(J_ours))
    assert np.all(J_ours > 0)
    # Loose smoke-test tolerance -- see module docstring. Tight parity is a
    # milestone-M1 concern with a properly resolved grid and the real
    # hermes-3 binary as ground truth, not this coarse bundled fixture.
    ratio = J_ours / J_theirs
    assert np.all(ratio > 0.1) and np.all(ratio < 10.0), (
        f"Recomputed Jacobian off by more than 10x from Zoidberg's own value: "
        f"ratio range [{ratio.min()}, {ratio.max()}]"
    )
