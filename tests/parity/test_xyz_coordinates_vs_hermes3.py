"""BOUT.inp loader, stage 2: config/coordinates.py::build_xyz_arrays
against a real hermes-3 run on the curved fci-example-1 W7-X grid.

[Nh+]/[NVh+]/[Ph+] are set to `function = x`/`y`/`z` respectively in this
run's BOUT.inp, so hermes-3's own dumped t=0 state of those three fields
*is* hermes-3's own x/y/z coordinate arrays, straight from its real
FieldFactory -- the strongest possible check, not a re-derivation from
reading source. See config/coordinates.py's module docstring for the
full empirical finding (interior exact match; x guard cells reflect
rather than extrapolate, already excluded by the standard mask; y guard
cells wrap periodically, matched by taking the interior formula mod 2*pi).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.coordinates import build_xyz_arrays
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "xyz_coordinates_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"


def test_xyz_arrays_match_hermes3_at_masked_interior():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    transform = build_fci_transform(raw_grid)
    x, y, z = build_xyz_arrays(raw_grid)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    x_hermes3 = get_field(DMP_FILE, "Nh+", t_index=0)
    y_hermes3 = get_field(DMP_FILE, "NVh+", t_index=0)
    z_hermes3 = get_field(DMP_FILE, "Ph+", t_index=0)

    for name, mine, hermes3 in (
        ("x", np.asarray(x), x_hermes3),
        ("y", np.asarray(y), y_hermes3),
        ("z", np.asarray(z), z_hermes3),
    ):
        diff = np.abs(mine - hermes3)[mask]
        assert diff.max() < 1e-13, f"{name}: max abs diff {diff.max():.3e} (tolerance 1e-13)"


def test_y_guard_cells_also_match_via_periodic_wrap():
    """y is genuinely periodic (toroidal); confirm the wrap-mod-2pi
    convention in build_xyz_arrays matches hermes-3's own periodic-y
    *guard* cells too (index 0 and -1 of hermes-3's own unstripped
    LocalNy axis), not just the masked interior -- reads the dump
    directly via xarray since get_field() strips the y-guard row."""
    import xarray as xr

    raw_grid = load_raw_grid(GRID_FILE)
    _, y, _ = build_xyz_arrays(raw_grid)
    y = np.asarray(y)

    ds = xr.open_dataset(DMP_FILE)
    y_hermes3_full = ds["NVh+"].values[0]  # (nx, LocalNy, nz), guards included
    myg = raw_grid.myg

    # hermes-3's guard row 0 wraps to bsting_lite's interior row ny-1;
    # guard row -1 wraps to interior row 0 (toroidal periodicity).
    np.testing.assert_allclose(y_hermes3_full[:, 0, :], y[:, -1, :], atol=1e-13)
    np.testing.assert_allclose(y_hermes3_full[:, -1, :], y[:, 0, :], atol=1e-13)
    assert myg == 1  # this test's index arithmetic assumes a single guard row
