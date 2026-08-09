"""Load a real Zoidberg-generated FCI grid file and sanity-check geometry
recomputation against it.

Fixture: tests/fixtures/poloidal_const_4_2_4_1.fci.nc, copied verbatim (read
-only) from zoidberg's own MMS test suite
(zoidberg/zoidberg/test/mms/poloidal_const_4_2_4_1.fci.nc) -- a real,
already-generated small FCI grid, not a synthetic bsting_lite fixture. This is
the first real-file exercise of grid/gridfile.py's NetCDF schema
compatibility with Zoidberg's actual output.

The grid is only 4x2x4 with 1 guard cell each side in x, i.e. just 2 truly
interior radial points -- too small for a tight numerical accuracy check.
This is a loose smoke test (does the loader read the real schema, is the
recomputed Jacobian the same order of magnitude and sign as Zoidberg's own),
not the tight per-operator parity check against hermes-3 that milestone M1's
validation strategy calls for.
"""

import dataclasses
from pathlib import Path

import numpy as np
import xarray as xr

from bsting_lite.grid.geometry import build_geometry
from bsting_lite.grid.gridfile import load_raw_grid

FIXTURE = Path(__file__).parent.parent / "fixtures" / "poloidal_const_4_2_4_1.fci.nc"

# A grid from this project's own validated straight-slab family -- unlike
# FIXTURE (an older Zoidberg-internal MMS test grid whose own stored `J`
# turns out NOT to be self-consistent with its own g_11/g_13/g_22/g_33/
# g_yy at every point -- confirmed by direct computation, not assumed; not
# something to paper over with a loose tolerance), this one's g11/g13/g22/
# g33/g_11/g_13/g_22/g_33 fields are confirmed exactly self-consistent
# (J = sqrt(g_22*(g_11*g_33 - g_13**2)) reproduces the file's own
# convention bit-for-bit -- there's no separately-stored `J` field to
# compare against here in the first place, which is itself informative).
STRAIGHT_SLAB_GRID = (
    Path(__file__).parent.parent
    / "validation_runs" / "vorticity_ny16" / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
)


def test_load_real_zoidberg_grid_schema():
    grid = load_raw_grid(FIXTURE)
    assert (grid.nx, grid.ny, grid.nz) == (4, 2, 4)
    assert grid.mxg == 1
    assert grid.myg == 1
    assert grid.R.shape == (4, 2, 4)
    assert grid.forward_xt_prime.shape == (4, 2, 4)


def test_grid_metric_trusted_when_complete():
    """STRAIGHT_SLAB_GRID carries a complete metric (g11/g13/g22/g33/
    g_11/g_13/g_22/g_33) -- confirm build_geometry's default (trust it)
    path is actually taken (not silently falling back) and produces a
    finite, positive Jacobian consistent with those trusted components."""
    if not STRAIGHT_SLAB_GRID.exists():
        import pytest

        pytest.skip(f"grid not present: {STRAIGHT_SLAB_GRID}")

    grid = load_raw_grid(STRAIGHT_SLAB_GRID)
    assert grid.grid_metric is not None
    geom = build_geometry(grid)

    # geom's covariant/contravariant components are the file's own raw
    # values verbatim -- not recomputed -- confirming the trust path (not
    # the R/Z-embedding fallback) actually ran.
    np.testing.assert_array_equal(geom.g_11, grid.grid_metric["g_11"])
    np.testing.assert_array_equal(geom.g_13, grid.grid_metric["g_13"])
    np.testing.assert_array_equal(geom.g_22, grid.grid_metric["g_22"])
    np.testing.assert_array_equal(geom.g_33, grid.grid_metric["g_33"])
    np.testing.assert_array_equal(geom.g11, grid.grid_metric["g11"])
    np.testing.assert_array_equal(geom.g13, grid.grid_metric["g13"])
    np.testing.assert_array_equal(geom.g22, grid.grid_metric["g22"])
    np.testing.assert_array_equal(geom.g33, grid.grid_metric["g33"])

    expected_J = np.sqrt(
        grid.grid_metric["g_22"]
        * (grid.grid_metric["g_11"] * grid.grid_metric["g_33"] - grid.grid_metric["g_13"] ** 2)
    )
    np.testing.assert_allclose(geom.J, expected_J, rtol=1e-12)
    assert np.all(np.isfinite(geom.J)) and np.all(geom.J > 0)


def test_recomputed_jacobian_same_order_of_magnitude_as_zoidberg():
    """Forces the fallback (from-scratch R/Z-embedding) computation by
    stripping the fixture's own metric -- see grid/geometry.py's module
    docstring: this recomputation is a much looser approximation on real
    curved grids, this is a loose smoke test of it, not a tight parity
    check (this fixture's grid is too small/coarse for that anyway)."""
    grid = load_raw_grid(FIXTURE)
    grid = dataclasses.replace(grid, grid_metric=None)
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
