"""Loader for hermes-3 BOUT.dmp NetCDF output -- the ground-truth side of
the parity-testing pipeline (see tests/parity/README.md).

Confirmed by direct inspection of a real run: BOUT.dmp fields are dumped
with shape (t, nx, ny + 2*MYG, nz) -- x-guard cells are already baked into
the grid file's own "nx" (matching bsting_lite's RawGrid.nx exactly), but y-
guard cells are NOT part of the grid file's "ny" and are added only at
runtime. So loading a field from a dump and lining it up against a
bsting_lite array read from the same grid file requires stripping exactly
MYG planes off each end of the y axis -- get_field does this automatically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr


def get_field(dmp_path: str | Path, name: str, t_index: int = 0) -> np.ndarray:
    """Field at a given time index, with y-guard cells stripped so the
    result lines up with a bsting_lite array read from the same grid file."""
    with xr.open_dataset(dmp_path) as ds:
        myg = int(ds["MYG"].values)
        field = ds[name]
        if "t" in field.dims:
            field = field.isel(t=t_index)
        arr = np.asarray(field.values)
    if myg > 0:
        arr = arr[:, myg:-myg, :]
    return arr
